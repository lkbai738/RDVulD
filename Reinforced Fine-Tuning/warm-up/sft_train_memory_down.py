import json
import os
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    get_linear_schedule_with_warmup,
)

instruction = 'Please analyze whether the following functions have security vulnerabilities:\n'
cot_trigger = '\nThe reasoning process is:\n'
answer_trigger = '\nTherefore, the target is: '


def floatify(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def plot_training_curves(logs, output_dir):
    """Plot training loss and validation metric curves."""
    try:
        plt.figure(figsize=(15, 10))
        
        # training loss curve
        plt.subplot(2, 1, 1)
        plt.plot(logs['epochs'], logs['train_loss'], 'b-', label='Training Loss', linewidth=2)
        plt.title('Training Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        # validation metrics curve
        plt.subplot(2, 1, 2)
        if logs['val_f1']:
            plt.plot(logs['epochs'], logs['val_value_accuracy'], 'r-', label='Accuracy', linewidth=2)
            plt.plot(logs['epochs'], logs['val_precision'], 'g-', label='Precision', linewidth=2)
            plt.plot(logs['epochs'], logs['val_recall'], 'b-', label='Recall', linewidth=2)
            plt.plot(logs['epochs'], logs['val_f1'], 'm-', label='F1 Score', linewidth=2)
            plt.title('Validation Metrics', fontsize=14, fontweight='bold')
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('Score (%)', fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'training_curves.png')
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"✓ Saved training curves to {plot_path}")
    
    except Exception as e:
        print(f"Warning: Could not generate plot - {e}")

def prepare_datasets_and_data_loaders(args, tokenizer, device):
    print("\n" + "="*70)
    print("Loading datasets...")
    print("="*70)
    with open(args['train_file'], 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(args['test_file'], 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    raw_datasets = DatasetDict({
        'train': Dataset.from_list(train_data),
        'test': Dataset.from_list(test_data),
    })
    print(f"Raw data: {raw_datasets}")

    def preprocess_function(batch, args, tokenizer):
        assert tokenizer.eos_token_id is not None, f"Tokenizer must have an EOS token.eos_token:'{tokenizer.eos_token}',eos_token_id:'{tokenizer.eos_token_id}'"
        
        new_batch = defaultdict(list)
        all_keys = list(batch.keys())
        for item_values in zip(*(batch[k] for k in all_keys)):
            item = {k: item_values[i] for i, k in enumerate(all_keys)}
            item_id = item['id']
            func = item['func'].strip()
            target = item['target']
            answers_cot = item.get('answers_cot', '').strip()

            # Fix: build the complete assistant content once. full_assistant_content is the target generation label.
            if answer_trigger in answers_cot:
                full_assistant_content = answers_cot
            else:
                full_assistant_content = answers_cot + f'{answer_trigger}{target}'

            messages = [
                {"role":"system","content":"You are a vulnerability detection expert."},
                {"role":"user","content":f"{instruction}{func}{cot_trigger}"},
                {"role":"assistant","content":full_assistant_content}
            ]
            # build input/output text for supervised fine-tuning
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            enc = tokenizer(text, truncation=True, max_length=args['max_input_length'])

            input_ids = enc['input_ids']
            labels = enc['input_ids'].copy()
            attention_mask = [1] * len(input_ids)
            
            # locate the start of the assistant response section
            assistant_start_marker = "<|im_start|>assistant"
            if assistant_start_marker in text:
                assistant_start_idx = text.find(assistant_start_marker)
                prefix_text = text[:assistant_start_idx]
                prefix_enc = tokenizer(prefix_text, truncation=False, add_special_tokens=False)
                assistant_token_start = len(prefix_enc['input_ids'])
                # ensure assistant token start is within sequence length
                assistant_token_start = min(assistant_token_start, len(labels))
                # set prefix labels to -100 (ignore for loss)
                for i in range(assistant_token_start):
                    labels[i] = -100
            else:
                # if assistant marker is missing, use a heuristic fallback
                user_content = messages[1]["content"]
                if user_content in text:
                    user_end_idx = text.find(user_content) + len(user_content)
                    user_end_enc = tokenizer(text[:user_end_idx], truncation=False, add_special_tokens=False)
                    assistant_token_start = len(user_end_enc['input_ids'])
                    # ensure assistant token start is within sequence length
                    assistant_token_start = min(assistant_token_start, len(labels))
                    # set user prefix tokens to -100
                    for i in range(assistant_token_start):
                        labels[i] = -100
            
            
            # create generation prefix containing only system and user messages
            prefix_messages = messages[:-1] # remove assistant message
            prefix_text = tokenizer.apply_chat_template(prefix_messages, tokenize=False, add_generation_prompt=True)
            prefix_enc = tokenizer(
                prefix_text,
                truncation=True,
                padding=False,
                max_length=args['max_input_length']
            )
            prefix = prefix_enc['input_ids']
            prefix_attention_mask = prefix_enc['attention_mask']

            input_ids = input_ids[:args['max_input_length']]
            labels = labels[:args['max_input_length']]
            attention_mask = attention_mask[:args['max_input_length']]
            # Ensure the generation prefix stays within the model input limit.
            prefix = prefix[:args['max_input_length']]
            prefix_attention_mask = prefix_attention_mask[:args['max_input_length']]

            # Collect fields used by training and generation evaluation.
            new_batch['id'].append(item_id)
            new_batch['func'].append(func)
            new_batch['answers_cot'].append(full_assistant_content)
            new_batch['target'].append(target)
            
            new_batch['input_ids'].append(input_ids)
            new_batch['labels'].append(labels)
            new_batch['attention_mask'].append(attention_mask)
            new_batch['prefix'].append(prefix)
            new_batch['prefix_attention_mask'].append(prefix_attention_mask)
            new_batch['input_ids_max_length'].append(len(input_ids))
            
        return new_batch   
    # tokenize dataset
    tokenized_dataset = DatasetDict({
        mode: dataset.map(
            preprocess_function,
            fn_kwargs={'args': args, 'tokenizer': tokenizer},
            batched=True,
            remove_columns=dataset.column_names,
            num_proc=None,
            desc=f"Tokenizing {mode} dataset"
        )
        for mode, dataset in raw_datasets.items()
    })
    print(f"\nProcessed data: {tokenized_dataset}")
    def collate_fn(batch, args, tokenizer):
        """Batch collation function."""
        max_input_length = max(len(item['input_ids']) for item in batch)
        max_target_length = max(len(item['labels']) for item in batch)
        max_prefix_length = max(len(item['prefix']) for item in batch)
        
        input_ids = []
        attention_mask = []
        labels = []
        labels_left_padded = []
        prefix_left_padded = []
        prefix_attention_mask_left_padded = []
        
        for item in batch:
            # right-pad sequences for training
            input_ids.append(item['input_ids'] + [tokenizer.pad_token_id] * (max_input_length - len(item['input_ids'])))
            attention_mask.append(item['attention_mask'] + [0] * (max_input_length - len(item['attention_mask'])))
            labels.append(item['labels'] + [-100] * (max_target_length - len(item['labels'])))
            
            # left-pad prefixes for generation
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
    
    # create data loaders
    train_dataloader = DataLoader(
        tokenized_dataset['train'],
        shuffle=True,
        batch_size=args['batch_size'],
        num_workers=args['num_workers'],
        pin_memory=True,
        collate_fn=partial(collate_fn, args=args, tokenizer=tokenizer)
    )
    
    test_dataloader = DataLoader(
        tokenized_dataset['test'],
        shuffle=False,
        batch_size=args['eval_batch_size'],
        num_workers=args['num_workers'],
        pin_memory=True,
        collate_fn=partial(collate_fn, args=args, tokenizer=tokenizer)
    )
    
    return (tokenized_dataset['train'], train_dataloader), (tokenized_dataset['test'], test_dataloader)

def evaluate_generation(args, model, test_dataset, test_dataloader, tokenizer, device):
    """Generation evaluation function."""
    print("\n" + "="*70)
    print("Running Generation Evaluation...")
    print("="*70)

    model.eval()
    predictions = []
    targets = []    
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc='Evaluating', ncols=100):
            # move data to device
            generate_kwargs = {
                k: v.to(device) for k, v in batch['generate_prefix_kwargs'].items()
            }
            # generate outputs
            output_ = model.generate(
                input_ids=generate_kwargs['input_ids'],
                attention_mask=generate_kwargs['attention_mask'],
                max_new_tokens=args['max_generate_max_new_tokens'],
                num_beams=1,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            # decode predictions
            preds = [tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip() 
                     for g in output_]
            predictions.extend(preds) 

    # truncate predictions to dataset size
    predictions = predictions[:len(test_dataset)]
    targets = targets[:len(test_dataset)]

    # process results and compute metrics
    results = []
    all_preds = []
    all_targets = []

    for pred, item in zip(predictions, test_dataset):
        cur_res = {
            'id': item['id'], 
            'func': item['func'],
            'answers_cot': item['answers_cot'],
            'target': item['target']
        }
        
        # print(pred)
        # precisely extract assistant response content
        try:
            # method 1: use Qwen special markers
            if "<|im_start|>assistant" in pred:
                parts = pred.split("<|im_start|>assistant")
                if len(parts) > 1:
                    assistant_content = parts[1]
                    # remove any end markers or other role tokens
                    if "<|im_end|>" in assistant_content:
                        assistant_content = assistant_content.split("<|im_end|>")[0]
                    if "<|im_start|>" in assistant_content:
                        assistant_content = assistant_content.split("<|im_start|>")[0]
                    prediction_cot = assistant_content.strip()
                else:
                    prediction_cot = pred
            
            # method 2: use text pattern matching if no special markers are present
            elif "assistant" in pred.lower():
                import re
                assistant_pattern = r'assistant\s*[:]?\s*\n?(.*)'
                match = re.search(assistant_pattern, pred, re.IGNORECASE | re.DOTALL)
                if match:
                    prediction_cot = match.group(1).strip()
                    if "user:" in prediction_cot.lower() or "system:" in prediction_cot.lower():
                        prediction_cot = re.split(r'(user:|system:)', prediction_cot, flags=re.IGNORECASE)[0].strip()
                else:
                    prediction_cot = pred
            
            # method 3: fall back to the entire text if parsing fails
            else:
                prediction_cot = pred
                
        except Exception as e:
            print(f"Error parsing prediction: {e}")
            prediction_cot = pred
        
        # clean prediction_cot and remove potential extra content
        prediction_cot = prediction_cot.strip()
        # extract final predicted answer
        try:
            if answer_trigger in prediction_cot:
                prediction_value = prediction_cot.split(answer_trigger)[-1].strip()
                prediction_value = prediction_value.split()[0].strip()
                if prediction_value not in ['0', '1']:
                    import re
                    numbers = re.findall(r'\b[01]\b', prediction_cot)
                    prediction_value = numbers[-1] if numbers else "0"
            else:
                import re
                numbers = re.findall(r'\b[01]\b', prediction_cot)
                prediction_value = numbers[-1] if numbers else "0"
        except Exception as e:
            print(f"Error extracting value: {e}")
            prediction_value = "0"
        
        post_process_final_answer_fn_mapper = lambda x: float(x)
        cur_res['target'] = post_process_final_answer_fn_mapper(cur_res['target'])
        cur_res['prediction_cot'] = prediction_cot
        cur_res['prediction_value'] = prediction_value
        results.append(cur_res)

    # save detailed results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res_path = args['model_dir'].rstrip('/')+'/'+f'eval_results_{timestamp}.json'
    with open(res_path, 'w') as f:
        json.dump(results, f, indent=2)

    # extract target values and compute metrics
    execute_fn = lambda answer_cot: [floatify(res.split(answer_trigger)[-1].strip()) for res in answer_cot]
    compare_answer_fn = lambda extracted_ans, target_answer: extracted_ans == target_answer

    corr_value = 0
    for i, prediction_value in enumerate(execute_fn([item['prediction_cot'] for item in results])):
        target_value = results[i]['target']
        is_correct = compare_answer_fn(prediction_value, target_value) if prediction_value is not None else False
        results[i]['is_correct'] = is_correct
        corr_value += is_correct
        
        if prediction_value is not None:
            prediction_value = int(prediction_value)
            target_value = int(target_value)
            assert prediction_value in [0, 1], f"Invalid prediction: {prediction_value}"
            assert target_value in [0, 1], f"Invalid target: {target_value}"
            all_preds.append(int(prediction_value))
            all_targets.append(int(target_value))
    
    # save updated results
    res_path = args['model_dir'].rstrip('/')+'/'+f'eval_results_{timestamp}.json'
    with open(res_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # compute evaluation metrics
    if len(all_preds) > 0:
        value_accuracy = accuracy_score(all_targets, all_preds) * 100
        precision = precision_score(all_targets, all_preds, average='binary', zero_division=0) * 100
        recall = recall_score(all_targets, all_preds, average='binary', zero_division=0) * 100
        f1 = f1_score(all_targets, all_preds, average='binary', zero_division=0) * 100
    else:
        value_accuracy = precision = recall = f1 = 0.0
    
    print(f"\n{'='*70}")
    print(f"Evaluation Results:")
    print(f"  Accuracy:  {value_accuracy:.2f}%")
    print(f"  Precision: {precision:.2f}%")
    print(f"  Recall:    {recall:.2f}%")
    print(f"  F1 Score:  {f1:.2f}%")
    print(f"{'='*70}\n")
    
    model.train()
    return {
        'value_accuracy': value_accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def do_checkpoint(args, model, tokenizer, save_path, most_recent_ckpts_paths=None):
    """Save checkpoint."""
    os.makedirs(save_path, exist_ok=True)
    
    # save model
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    print(f"✓ Checkpoint saved to {save_path}")
    
    # manage checkpoint retention
    if most_recent_ckpts_paths is not None:
        most_recent_ckpts_paths.append(save_path)
        if args['keep_num_ckpt'] is not None and len(most_recent_ckpts_paths) > args['keep_num_ckpt']:
            ckpt_to_be_removed = most_recent_ckpts_paths.pop(0)
            shutil.rmtree(ckpt_to_be_removed)
            print(f"✓ Removed old checkpoint: {ckpt_to_be_removed}")

def train_one_epoch(args, model, train_dataset, train_dataloader, optimizer, scheduler, tokenizer, device, global_step, test_dataset, test_dataloader,
                    prefix,epoch, best_eval_log_dict, summary_log_dict, most_recent_ckpts_paths):
    model_dir = args['model_dir']
    clip_grad_norm = args.get('clip_grad_norm',None)
    evaluating_step_freq = args.get('evaluating_step_freq', None)
    logging_step_freq = args.get('logging_step_freq', None)
    saving_step_freq = args.get('saving_step_freq', None)
    model.train()
    epoch_result_dict = defaultdict(list)

    # create progress bar
    progress_bar = tqdm(
        enumerate(train_dataloader), 
        total=len(train_dataloader), 
        desc=f'Epoch {epoch}',
        ncols=120,
        mininterval=1,
        dynamic_ncols=False,
    )
    for batch_idx, batch in progress_bar:
        # Move tensors to the selected device.
        forward_kwargs = {k: v.to(device) for k, v in batch['forward_kwargs'].items()}
        # forward pass
        output = model(**forward_kwargs)
        loss = output.loss
        gradient_accumulation_steps = args.get('gradient_accumulation_steps',None)
        # gradient accumulation
        loss = loss / gradient_accumulation_steps
        # backpropagation
        loss.backward()
        # update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item() * gradient_accumulation_steps:.4f}'})

        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            # gradient clipping
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()


            global_step += 1
            epoch_result_dict['loss'].append(loss.item() * gradient_accumulation_steps)                

            eval_log_dict = {}
            is_best = False

            # step-level evaluation
            if evaluating_step_freq is not None and global_step % evaluating_step_freq == 0:
                evaluate_result_dict = {
                    f'Eval.Gen.{k}': v 
                    for k, v in evaluate_generation(args, model, test_dataset, test_dataloader, tokenizer, device).items()
                }
                eval_log_dict.update(evaluate_result_dict)
                
                current_f1 = eval_log_dict['Eval.Gen.f1']
                if current_f1 > best_eval_log_dict.get('Eval.Gen.f1_best', 0):
                    is_best = True
                    best_eval_log_dict['Eval.Gen.f1_best'] = current_f1
                    best_eval_log_dict['Eval.Gen.value_accuracy_best'] = eval_log_dict['Eval.Gen.value_accuracy']
                    best_eval_log_dict['Eval.Gen.precision_best'] = eval_log_dict['Eval.Gen.precision']
                    best_eval_log_dict['Eval.Gen.recall_best'] = eval_log_dict['Eval.Gen.recall']
                
                for metric in ['value_accuracy', 'precision', 'recall', 'f1']:
                    if f'Eval.Gen.{metric}' not in summary_log_dict:
                        summary_log_dict[f'Eval.Gen.{metric}'] = []
                    summary_log_dict[f'Eval.Gen.{metric}'].append(eval_log_dict[f'Eval.Gen.{metric}'])

            # step-level logging
            train_log_dict = {}
            if logging_step_freq is not None and global_step % logging_step_freq == 0:
                train_log_dict = {
                    f'T.{k}': sum(v) / len(v) if isinstance(v, list) else v 
                    for k, v in epoch_result_dict.items()
                }
                
                if eval_log_dict or train_log_dict:
                    log_dict = {
                        'step': global_step,
                        'lr': scheduler.get_last_lr()[0],
                        **train_log_dict,
                        **eval_log_dict,
                        **best_eval_log_dict
                    }
                #print(f"\nStep {global_step} - " + " | ".join([f"{k}: {v:.4f}" for k, v in log_dict.items() if isinstance(v, (int, float))]))
        
            # step-level saving
            if saving_step_freq is not None and global_step % saving_step_freq == 0:
                if is_best:
                    save_path = os.path.join(model_dir, 'best')
                    do_checkpoint(args, model, tokenizer, save_path)
                
                if args['keep_num_ckpt'] > 0:
                    save_path = os.path.join(model_dir, f'global_step_{global_step}')
                    do_checkpoint(args, model, tokenizer, save_path, most_recent_ckpts_paths)
            
            # keep history loss records trimmed
            if len(epoch_result_dict['loss']) > 10:
                epoch_result_dict['loss'] = epoch_result_dict['loss'][-10:]

    # compute average loss for the epoch
    epoch_avg_loss = sum(epoch_result_dict['loss']) / len(epoch_result_dict['loss'])
    epoch_result_dict['loss'] = epoch_avg_loss
    return epoch_result_dict, global_step
    
def main(args):
    # set random seed
    torch.manual_seed(args['seed'])
    np.random.seed(args['seed'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"{'='*70}\n")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args['tokenizer_name_or_path'], use_fast=True)
    tokenizer.pad_token_id = 151643
    tokenizer.eos_token_id = 151645 
    (train_dataset, train_dataloader), (test_dataset, test_dataloader) = prepare_datasets_and_data_loaders(args, tokenizer, device)

    print("\n" + "="*70)
    print("Loading model...")
    print("="*70)
    model = AutoModelForCausalLM.from_pretrained(args['model_name_or_path'],low_cpu_mem_usage=True,dtype=torch.bfloat16)
    print(f"Original vocab size: {len(tokenizer)}")
    # verify tokenizer ids
    print(f"eos_token_id: {tokenizer.eos_token_id}")
    print(f"pad_token_id: {tokenizer.pad_token_id}")
    print(f"eos and pad tokens are identical: {tokenizer.eos_token_id == tokenizer.pad_token_id}")
    model.resize_token_embeddings(len(tokenizer))

    print("✓ Gradient checkpointing enabled")

    if args.get('use_lora',False):
        print(f"use_lora = {args.get('use_lora', False)}")
        lora_config = LoraConfig(r = args['lora_r'],
                                 lora_alpha= args['lora_alpha'],
                                 target_modules=args['lora_target_modules'],
                                 lora_dropout= args['lora_dropout'],
                                 bias="none",
                                 task_type='CAUSAL_LM')
        model = get_peft_model(model,lora_config)
        model.print_trainable_parameters()
    model.enable_input_require_grads() 
    # enable gradient checkpointing (reduces activation memory)
    model.gradient_checkpointing_enable()
    model = model.to(device)

    # set optimizer
    if args.get('use_lora', False):
        optimizer_grouped_parameters = [{"params":[p for n, p in model.named_parameters() if 'lora' in n],
                                         "weight_decay": args['weight_decay']}]
    else:
        optimizer_grouped_parameters = [{"params":[p for n, p in model.named_parameters() if not any(nd in n for nd in ["bias", "LayerNorm.weight"])],
                                         "weight_decay": args['weight_decay']},
                                         {"params":[p for n, p in model.named_parameters() if any(nd in n for nd in ["bias", "LayerNorm.weight"])],
                                          "weight_decay": 0.0}]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args['learning_rate'], eps=1e-8)
    
    # set learning rate scheduler    
    n_epochs = args['n_epochs']
    num_training_steps = (len(train_dataloader) * n_epochs) // args['gradient_accumulation_steps']
    if args['warmup_step'] and args['warmup_step'] >= 0:
        warmup_step = args['warmup_step']
    else:
        warmup_step = int(0.1 * num_training_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_step, num_training_steps=num_training_steps)

    print(f"\n{'='*70}")
    print("Training Configuration:")
    print(f"  Num examples = {len(train_dataset)}")
    print(f"  Num Epochs = {n_epochs}")
    print(f"  Batch size per device = {args['batch_size']}")
    print(f"  Gradient Accumulation steps = {args['gradient_accumulation_steps']}")
    print(f"  Total optimization steps = {num_training_steps}")
    print(f"  Warmup steps = {warmup_step}")
    print(f"  Learning rate = {args['learning_rate']}")
    print(f"  Weight decay = {args['weight_decay']}")
    print(f"{'='*70}\n")

    # training loop
    global_step = 0
    evaluating_epoch_freq = args['evaluating_epoch_freq']
    logging_epoch_freq = args['logging_epoch_freq']
    saving_epoch_freq = args['saving_epoch_freq']
    model_dir = args['model_dir']
    best_eval_log_dict = {}
    summary_log_dict = {}
    most_recent_ckpts_paths = []

    os.makedirs(model_dir, exist_ok=True)
    # initialize training logs
    training_logs = {"epochs": [],"train_loss": [],"val_value_accuracy": [],"val_precision": [],"val_recall": [],"val_f1": []}
    log_file = os.path.join(model_dir, 'training_logs.json')
    metrics_file = os.path.join(model_dir, 'validation_metrics.json')
    best_metrics_file = os.path.join(model_dir, 'best_metrics.json')

    # # start training
    # print("="*70)
    # print("Starting Training...")
    # print("="*70 + "\n")
    with tqdm(range(1,n_epochs+1),total=n_epochs,disable=False) as t:
        for epoch in t:
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{n_epochs}")
            print(f"{'='*70}")
            kwargs = {
                'args': args,
                'model': model, 
                'train_dataset': train_dataset, 
                'train_dataloader': train_dataloader, 
                'optimizer': optimizer, 
                'scheduler': scheduler,
                'tokenizer': tokenizer,
                'device': device,
                'global_step': global_step, 
                'test_dataset': test_dataset,
                'test_dataloader': test_dataloader,                
                'prefix':'', 
                'epoch': epoch,
                'best_eval_log_dict': best_eval_log_dict,
                'summary_log_dict': summary_log_dict,
                'most_recent_ckpts_paths': most_recent_ckpts_paths,                
            }
            train_epoch_result_dict,global_step = train_one_epoch(**kwargs) 
            eval_log_dict = {}
            is_best = False   

            # epoch-level evaluation
            if evaluating_epoch_freq is not None and epoch % evaluating_epoch_freq == 0:
                evaluate_result_dict = {f'Eval.Gen.{k}':v for k, v in evaluate_generation(args, model, test_dataset, test_dataloader, tokenizer,device).items()}
                eval_log_dict.update(evaluate_result_dict)
                current_f1 = eval_log_dict['Eval.Gen.f1']
                if current_f1 > best_eval_log_dict.get('Eval.Gen.f1_best', 0):
                    is_best = True
                    best_eval_log_dict['Eval.Gen.f1_best'] = current_f1
                    best_eval_log_dict['Eval.Gen.value_accuracy_best'] = eval_log_dict['Eval.Gen.value_accuracy']
                    best_eval_log_dict['Eval.Gen.precision_best'] = eval_log_dict['Eval.Gen.precision']
                    best_eval_log_dict['Eval.Gen.recall_best'] = eval_log_dict['Eval.Gen.recall']

                    for metric in ['value_accuracy', 'precision', 'recall', 'f1']:
                        if f'Eval.Gen.{metric}' not in summary_log_dict:
                            summary_log_dict[f'Eval.Gen.{metric}'] = []
                        summary_log_dict[f'Eval.Gen.{metric}'].append(eval_log_dict[f'Eval.Gen.{metric}'])

            # epoch-level logging
            train_log_dict = {}
            if logging_epoch_freq is not None and epoch % logging_epoch_freq == 0:
                train_log_dict = {f'T.{k}': sum(v)/len(v) if isinstance(v, list) else v for k, v in train_epoch_result_dict.items()}
            
            # record training logs
            epoch_loss = train_epoch_result_dict.get('loss', 0)
            training_logs['epochs'].append(epoch)
            training_logs['train_loss'].append(epoch_loss)            
    
            if eval_log_dict:
                training_logs['val_value_accuracy'].append(eval_log_dict.get('Eval.Gen.value_accuracy', 0))
                training_logs['val_precision'].append(eval_log_dict.get('Eval.Gen.precision', 0))
                training_logs['val_recall'].append(eval_log_dict.get('Eval.Gen.recall', 0))
                training_logs['val_f1'].append(eval_log_dict.get('Eval.Gen.f1', 0))

            # save logs
            with open(log_file, 'w') as f:
                json.dump(training_logs, f, indent=2)
            
            # print epoch summary
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Train Loss: {epoch_loss:.4f}")
            if eval_log_dict:
                print(f"  Val Accuracy: {eval_log_dict.get('Eval.Gen.value_accuracy', 0):.2f}%")
                print(f"  Val Precision: {eval_log_dict.get('Eval.Gen.precision', 0):.2f}%")
                print(f"  Val Recall: {eval_log_dict.get('Eval.Gen.recall', 0):.2f}%")
                print(f"  Val F1: {eval_log_dict.get('Eval.Gen.f1', 0):.2f}%")
            if is_best:
                print(f"  ★ New best model! (F1: {current_f1:.2f}%)")

            if saving_epoch_freq is not None and epoch % saving_epoch_freq == 0:
                if is_best:
                    save_path = os.path.join(model_dir, f'best')
                    do_checkpoint(args, model, tokenizer, save_path)
                if args['keep_num_ckpt'] > 0:
                    save_path=os.path.join(args['model_dir'], f'global_step_{str(global_step)}_epoch_{epoch}')
                    do_checkpoint(args, model, tokenizer, save_path, most_recent_ckpts_paths)

    # save final results
    print("\n" + "="*70)
    print("Training Completed!")
    print("="*70)

    with open(metrics_file, 'w') as f:
        json.dump(summary_log_dict, f, indent=2)
    with open(best_metrics_file, 'w') as f:
        json.dump(best_eval_log_dict, f, indent=2)

    # Save training and validation curves.
    plot_training_curves(training_logs, args['model_dir'])
    return

if __name__ == '__main__':
    NONE_INT = -100
    NONE_STR = "None"
    
    @dataclass
    class Arguments:
        model_name_or_path: str
        tokenizer_name_or_path: str
        model_dir: str
        train_file: str
        test_file: str
        
        batch_size: int = field(default=8)
        eval_batch_size: int = field(default=16)
        n_epochs: int = field(default=3)
        num_workers: int = field(default=4)
        learning_rate: float = field(default=2e-4)
        weight_decay: float = field(default=1e-6)
        warmup_step: int = field(default=NONE_INT)
        clip_grad_norm: float = field(default=1.0)
        
        evaluating_epoch_freq: int = field(default=1)
        logging_epoch_freq: int = field(default=1)
        saving_epoch_freq: int = field(default=1)
        evaluating_step_freq: int = field(default=NONE_INT)
        logging_step_freq: int = field(default=100)
        saving_step_freq: int = field(default=NONE_INT)
        
        seed: int = field(default=42)
        max_input_length: int = field(default=2048)
        max_generate_max_new_tokens: int = field(default=256)  
        gradient_accumulation_steps: int = field(default=2)
        keep_num_ckpt: int = field(default=2)
        
        use_lora: bool = field(default=True)
        lora_r: int = field(default=8)
        lora_alpha: int = field(default=32)
        lora_dropout: float = field(default=0.05)
        lora_target_modules: List[str] = field(
            default_factory=lambda:  ['q_proj', 'v_proj','k_proj','o_proj']
        )
    
    parser = HfArgumentParser(Arguments)
    (args,) = parser.parse_args_into_dataclasses()
    args = asdict(args)
    
    # Convert sentinel values into Python None.
    for k, v in args.items():
        if v in [NONE_INT, NONE_STR]:
            args[k] = None
    
    # Print training configuration.
    print("\n" + "="*70)
    print("Training Arguments:")
    print("="*70)
    print(json.dumps(args, indent=2, ensure_ascii=False))
    print("="*70 + "\n")
    
    main(args)
