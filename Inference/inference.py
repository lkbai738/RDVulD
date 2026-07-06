import json
import os
import torch
import argparse
from tqdm import tqdm
from collections import defaultdict
from accelerate import Accelerator
from accelerate.utils import pad_across_processes
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset
from torch.utils.data import DataLoader
from peft import PeftModel
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

instruction = 'Please analyze whether the following functions have security vulnerabilities:\n'
cot_trigger = '\nThe reasoning process is:\n'
answer_trigger = '\nTherefore, the target is: '


def floatify(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def prepare_test_dataset(args, tokenizer):
    with open(args.test_file, 'r', encoding='utf-8') as f:
        raw_dataset = Dataset.from_list(json.load(f))

    def tokenize_fn(batch):
        new_batch = defaultdict(list)
        all_keys = list(batch.keys())
        for item_values in zip(*(batch[k] for k in all_keys)):
            item = {k: item_values[i] for i, k in enumerate(all_keys)}
            item_id, func, target, answers_cot = (
                item['id'],
                item['func'].strip(),
                item['target'],
                item.get('answers_cot', '').strip()
            )
            answers_cot += f'{answer_trigger}{target}'
            
            input_text = f'{instruction}{func}{cot_trigger}'
            output_text = answers_cot
            prefix_text = f'{instruction}{func}{cot_trigger}'
            
            input_encode = tokenizer(input_text, add_special_tokens=False)
            output_encode = tokenizer(output_text, add_special_tokens=False)
            prefix_encode = tokenizer(prefix_text, add_special_tokens=False)
            
            input_ids = input_encode['input_ids'] + output_encode['input_ids'] + [tokenizer.eos_token_id]
            labels = [-100] * len(input_encode['input_ids']) + output_encode['input_ids'] + [tokenizer.eos_token_id]
            attention_mask = [1] * len(input_ids)
            prefix = prefix_encode['input_ids']
            prefix_attention_mask = prefix_encode['attention_mask']
            
            # Truncate to the configured maximum sequence length.
            input_ids = input_ids[:args.max_input_length]
            labels = labels[:args.max_input_length]
            attention_mask = attention_mask[:args.max_input_length]
            prefix = prefix[:args.max_input_length]
            prefix_attention_mask = prefix_attention_mask[:args.max_input_length]
            
            new_batch['input_ids'].append(input_ids)
            new_batch['labels'].append(labels)
            new_batch['attention_mask'].append(attention_mask)
            new_batch['prefix'].append(prefix)
            new_batch['prefix_attention_mask'].append(prefix_attention_mask)
            new_batch['id'].append(item_id)
            new_batch['func'].append(func)
            new_batch['answers_cot'].append(answers_cot)
            new_batch['target'].append(target)
            
        return new_batch
    
    tokenized_dataset = raw_dataset.map(tokenize_fn, batched=True, remove_columns=raw_dataset.column_names)
    
    def collate_fn(batch):
        max_input_length = max(len(item['input_ids']) for item in batch)
        max_target_length = max(len(item['labels']) for item in batch)
        max_prefix_length = max(len(item['prefix']) for item in batch)
        
        input_ids, attention_mask, labels = [], [], []
        labels_left_padded, prefix_left_padded, prefix_attention_mask_left_padded = [], [], []
        
        for item in batch:
            # Right-pad full training sequences.
            input_ids.append(item['input_ids'] + [tokenizer.pad_token_id] * (max_input_length - len(item['input_ids'])))
            attention_mask.append(item['attention_mask'] + [0] * (max_input_length - len(item['attention_mask'])))
            labels.append(item['labels'] + [-100] * (max_target_length - len(item['labels'])))
            
            # Left-pad generation prefixes.
            labels_left_padded.append([-100] * (max_target_length - len(item['labels'])) + item['labels'])
            prefix_left_padded.append([tokenizer.pad_token_id] * (max_prefix_length - len(item['prefix'])) + item['prefix'])
            prefix_attention_mask_left_padded.append([0] * (max_prefix_length - len(item['prefix_attention_mask'])) + item['prefix_attention_mask'])
        
        forward_kwargs = {
            'input_ids': torch.LongTensor(input_ids),
            'attention_mask': torch.BoolTensor(attention_mask),
            'labels': torch.LongTensor(labels)
        }
        
        generate_prefix_kwargs = {
            'input_ids': torch.LongTensor(prefix_left_padded),
            'attention_mask': torch.BoolTensor(prefix_attention_mask_left_padded),
            'labels': torch.LongTensor(labels_left_padded)
        }
        
        return {
            'forward_kwargs': forward_kwargs,
            'generate_prefix_kwargs': generate_prefix_kwargs,
        }
    
    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    return tokenized_dataset, dataloader

def evaluate_generation(args, model, test_dataset, test_dataloader, tokenizer):
    """Evaluate a trained model on the test set."""
    model.eval()
    predictions = []
    for batch in tqdm(test_dataloader, desc='Testing'):
        generate_inputs = {
            'input_ids': batch['generate_prefix_kwargs']['input_ids'],
            'attention_mask': batch['generate_prefix_kwargs']['attention_mask'],
        }
        with torch.no_grad():
            outputs = model.generate(
                **generate_inputs,
                max_new_tokens=args.max_new_tokens,
                num_beams=1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        generated_ids = pad_across_processes(outputs, dim=1, pad_index=tokenizer.pad_token_id, pad_first=True)
        generated_ids = accelerator.gather(generated_ids)

        preds = [
            tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
            for g in generated_ids
        ]
        predictions.extend(preds)
    
    predictions = predictions[:len(test_dataset)]
    
    results = []
    all_preds = []
    all_targets = []
    
    if accelerator.is_main_process:
        for pred, item in zip(predictions, test_dataset):
            prediction_cot = pred.strip().split(cot_trigger)[-1].strip()
            prediction_value = prediction_cot.split(answer_trigger)[-1].strip() if answer_trigger in prediction_cot else ""
            prediction_value = prediction_value.split()[0].strip() if prediction_value else ""
            
            try:
                pred_value = float(prediction_value)
                target_value = float(item['target'])
            except (TypeError, ValueError):
                pred_value = None
                target_value = float(item['target'])
            
            results.append({
                'id': item['id'],
                'func': item['func'],
                'target': target_value,
                'prediction_cot': prediction_cot,
                'prediction_value': pred_value,
                'is_correct': pred_value == target_value if pred_value is not None else False
            })
            
            if pred_value is not None:
                all_preds.append(int(pred_value))
                all_targets.append(int(target_value))
        
        if all_preds:
            value_accuracy = accuracy_score(all_targets, all_preds) * 100
            precision = precision_score(all_targets, all_preds, average='binary', zero_division=0) * 100
            recall = recall_score(all_targets, all_preds, average='binary', zero_division=0) * 100
            f1 = f1_score(all_targets, all_preds, average='binary', zero_division=0) * 100
        else:
            value_accuracy = precision = recall = f1 = 0.0
        
        metrics = {
            'value_accuracy': value_accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        os.makedirs(args.output_dir, exist_ok=True)
        results_path = os.path.join(args.output_dir, args.results_name)
        metrics_path = os.path.join(args.output_dir, args.metrics_name)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Test results saved to {results_path}")
        print(f"Test metrics saved to {metrics_path}")
        print("\nTest Metrics:")
        print(f"Accuracy: {value_accuracy:.2f}%")
        print(f"Precision: {precision:.2f}%")
        print(f"Recall: {recall:.2f}%")
        print(f"F1 Score: {f1:.2f}%")
        
        return metrics
    return {}

def load_model(args):
    print(f"Loading base model from local path: {args.base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16
    )

    if args.use_lora:
        if not args.peft_model_name_or_path:
            raise ValueError("--peft_model_name_or_path is required when --use_lora is true")
        print(f"Loading LoRA adapter from: {args.peft_model_name_or_path}")
        model = PeftModel.from_pretrained(model, args.peft_model_name_or_path)
        if args.merge_lora:
            print("Merging LoRA adapter into the base model...")
            model = model.merge_and_unload()
    
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def main(args):
    global accelerator
    accelerator = Accelerator()

    model, tokenizer = load_model(args)
    test_dataset, test_dataloader = prepare_test_dataset(args, tokenizer)
    model, test_dataloader = accelerator.prepare(model, test_dataloader)
    evaluate_generation(args, model, test_dataset, test_dataloader, tokenizer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test a trained model on the test set')
    parser.add_argument('--base_model_path', type=str, required=True,
                        help='Path to the base causal language model')
    parser.add_argument('--peft_model_name_or_path', type=str, default='',
                        help='Path to the trained PEFT/LoRA adapter')
    parser.add_argument('--tokenizer_name_or_path', type=str, required=True,
                        help='Path or name of the tokenizer')
    parser.add_argument('--test_file', type=str, required=True,
                        help='Path to the test dataset JSON file')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save test results')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='Batch size for testing')
    parser.add_argument('--num_workers', type=int, default=6,
                        help='Number of data loader workers')
    parser.add_argument('--max_input_length', type=int, default=2048,
                        help='Maximum input sequence length')
    parser.add_argument('--max_new_tokens', type=int, default=1024,
                        help='Maximum number of tokens to generate')
    parser.add_argument('--use_lora', type=str2bool, default=True,
                        help='Whether to load a PEFT/LoRA adapter')
    parser.add_argument('--merge_lora', type=str2bool, default=False,
                        help='Whether to merge LoRA adapter weights before testing')
    parser.add_argument('--results_name', type=str, default='test_results.json',
                        help='Output filename for detailed predictions')
    parser.add_argument('--metrics_name', type=str, default='test_metrics.json',
                        help='Output filename for aggregate metrics')
    
    args = parser.parse_args()
    
    main(args)
