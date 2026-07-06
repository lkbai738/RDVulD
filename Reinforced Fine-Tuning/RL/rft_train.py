import os
import json
import shutil
import torch
import argparse
import numpy as np
from tqdm import tqdm
from functools import partial
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from typing import Optional, List, Dict
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from torch.optim import AdamW
from transformers import AutoTokenizer,AutoModelForCausalLM,get_linear_schedule_with_warmup,HfArgumentParser
from datasets import Dataset, DatasetDict
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model, PeftModel
import matplotlib.pyplot as plt
from datetime import datetime
from trl import AutoModelForCausalLMWithValueHead
from trl.core import masked_mean, masked_var, masked_whiten
from codebert_similarity import SemanticReward
from process_rewards import ProcessSupervisionReward
from process_reward_map import create_reward_mapper
from prompt_constants import instruction, cot_trigger, answer_trigger
import re
from typing import List, Dict, Tuple


def floatify(s):
    try:
        return float(s)
    except:
        return None
    
def plot_training_curves(logs, output_dir):
    """"""
    try:
        plt.figure(figsize=(15, 10))
        
        # 
        plt.subplot(2, 1, 1)
        plt.plot(logs['epochs'], logs['train_loss'], 'b-', label='Training Loss', linewidth=2)
        plt.title('Training Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        # 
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
    raw_datasets = DatasetDict({'train':Dataset.from_list(json.load(open(args['train_file'], 'r'))), 
                                'test':Dataset.from_list(json.load(open(args['test_file'], 'r')))})  # Placeholder for actual dataset loading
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

            # ====== collect current example meta ======
            kws = item.get('kws', {})
            k0_kws = set(kws.get('k0_kws', []))
            k1_kws = set(kws.get('k1_kws', []))
            k2_kws = set(kws.get('k2_kws', []))

            # Use the existing assistant response if it already contains the answer trigger
            if answer_trigger in answers_cot:
                full_assistant_content = answers_cot
            else:
                full_assistant_content = answers_cot + f'{answer_trigger}{target}'

            messages = [
                {"role":"system","content":"You are a vulnerability detection expert."},
                {"role":"user","content":f"{instruction}{func}{cot_trigger}"},
                {"role":"assistant","content":full_assistant_content}
            ]
            # 
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            enc = tokenizer(text, truncation=True, max_length=args['max_input_length'])

            input_ids = enc['input_ids']
            labels = enc['input_ids'].copy()
            attention_mask = [1] * len(input_ids)

            # assistant
            assistant_start_marker = "<|im_start|>assistant"
            if assistant_start_marker in text:
                assistant_start_idx = text.find(assistant_start_marker)
                prefix_text = text[:assistant_start_idx]
                prefix_enc = tokenizer(prefix_text, truncation=False, add_special_tokens=False)
                assistant_token_start = len(prefix_enc['input_ids'])
                # Mask prompt tokens from loss calculation
                assistant_token_start = min(assistant_token_start, len(labels))
                # Set prompt token labels to -100 to ignore them in loss
                for i in range(assistant_token_start):
                    labels[i] = -100
            else:
                # assistant fallback: use user prefix location to mask prompt tokens
                user_content = messages[1]["content"]
                if user_content in text:
                    user_end_idx = text.find(user_content) + len(user_content)
                    user_end_enc = tokenizer(text[:user_end_idx], truncation=False, add_special_tokens=False)
                    assistant_token_start = len(user_end_enc['input_ids'])
                    # Mask all prompt tokens before the assistant response
                    assistant_token_start = min(assistant_token_start, len(labels))
                    for i in range(assistant_token_start):
                        labels[i] = -100
           
            # Build prefix from system and user messages only
            prefix_messages = messages[:-1]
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
            # prefix
            prefix = prefix[:args['max_input_length']]
            prefix_attention_mask = prefix_attention_mask[:args['max_input_length']]

            new_batch['input_ids'].append(input_ids)
            new_batch['labels'].append(labels)
            new_batch['attention_mask'].append(attention_mask)
            new_batch['prefix'].append(prefix)
            new_batch['prefix_attention_mask'].append(prefix_attention_mask)

            new_batch['id'].append(item_id)
            new_batch['func'].append(func)
            new_batch['answers_cot'].append(answers_cot)
            new_batch['target'].append(target)
            new_batch['prefix_text'].append(prefix_text)
            # ====== : batch ======
            new_batch['k0_kws'].append(list(k0_kws))
            new_batch['k1_kws'].append(list(k1_kws))
            new_batch['k2_kws'].append(list(k2_kws))
        return new_batch     
               
    # Tokenize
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
        """"""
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
            # Pad input, attention mask, and labels to the batch maximum length
            input_ids.append(item['input_ids'] + [tokenizer.pad_token_id] * (max_input_length - len(item['input_ids'])))
            attention_mask.append(item['attention_mask'] + [0] * (max_input_length - len(item['attention_mask'])))
            labels.append(item['labels'] + [-100] * (max_target_length - len(item['labels'])))
            
            # Left-pad labels and prefix tensors for PPO batching
            labels_left_padded.append([-100] * (max_target_length - len(item['labels'])) + item['labels'])
            prefix_left_padded.append([tokenizer.pad_token_id] * (max_prefix_length - len(item['prefix'])) + item['prefix'])
            prefix_attention_mask_left_padded.append([0] * (max_prefix_length - len(item['prefix_attention_mask'])) + item['prefix_attention_mask'])

        # ====== preprocess keyword data for batch ======
        keywords_data = []
        for item in batch:
            keywords_data.append({
                'k0_keywords': set(item['k0_kws']),
                'k1_keywords': set(item['k1_kws']),
                'k2_keywords': set(item['k2_kws']),
            })
        # ==================================        
        ppo_forward_kwargs = {
            'query':[item['prefix_text'] for item in batch],
            'query_tensors':torch.LongTensor(prefix_left_padded),
            'query_tensors_attention_mask': torch.BoolTensor(prefix_attention_mask_left_padded),
            'answer_values': [item['target'] for item in batch],
            'item_ids': torch.LongTensor([int(item['id']) for item in batch]),
            'answers_cot':[item['answers_cot'] for item in batch],
            'keywords_data': keywords_data,  # 
        }
        generate_prefix_kwargs = {
            'input_ids': torch.LongTensor(prefix_left_padded),
            'attention_mask': torch.BoolTensor(prefix_attention_mask_left_padded),
            'labels': torch.LongTensor(labels_left_padded)
        }
        
        return {
            'ppo_forward_kwargs': ppo_forward_kwargs,
            'generate_prefix_kwargs': generate_prefix_kwargs,
        }
    
    # 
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
    """"""
    print("\n" + "="*70)
    print("Running Generation Evaluation...")
    print("="*70)

    model.eval()
    predictions = []
    targets = []    
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc='Evaluating', ncols=100):
            # 
            generate_kwargs = {
                k: v.to(device) for k, v in batch['generate_prefix_kwargs'].items()
            }
            # 
            output_ = get_model_for_generate(model).generate(
                input_ids=generate_kwargs['input_ids'],
                attention_mask=generate_kwargs['attention_mask'],
                max_new_tokens=args['max_generate_max_new_tokens'],
                num_beams=1,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            # 
            preds = [tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip() 
                     for g in output_]
            predictions.extend(preds) 

    # 
    predictions = predictions[:len(test_dataset)]
    targets = targets[:len(test_dataset)]

    # 
    results = []
    all_preds = []
    all_targets = []

    for pred,item in zip(predictions, test_dataset):
        cur_res = {
            'id': item['id'],
            'func': item['func'],
            'answers_cot': item['answers_cot'],
            'target': item['target']
        }
        # print(pred)
        # assistant
        try:
            # 1. Qwen assistant format
            if "<|im_start|>assistant" in pred:
                parts = pred.split("<|im_start|>assistant")
                if len(parts) > 1:
                    assistant_content = parts[1]
                    # 
                    if "<|im_end|>" in assistant_content:
                        assistant_content = assistant_content.split("<|im_end|>")[0]
                    if "<|im_start|>" in assistant_content:
                        assistant_content = assistant_content.split("<|im_start|>")[0]
                    prediction_cot = assistant_content.strip()
                else:
                    prediction_cot = pred
            
            # 2. Parse assistant label from free-form text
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
            
            # 3. Otherwise use raw model output
            else:
                prediction_cot = pred
                
        except Exception as e:
            print(f"Error parsing prediction: {e}")
            prediction_cot = pred
        
        # Normalize the extracted prediction text
        prediction_cot = prediction_cot.strip()
        # 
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

        # 
        post_process_final_answer_fn_mapper = lambda x: float(x)
        cur_res['target'] = post_process_final_answer_fn_mapper(cur_res['target'])
        cur_res['prediction_cot'] = prediction_cot
        cur_res['prediction_value'] = prediction_value
        results.append(cur_res)

    # 
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res_path = args['model_dir'].rstrip('/')+'/'+f'eval_results_{timestamp}.json'
    with open(res_path, 'w') as f:
        json.dump(results, f, indent=2)

    # target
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
    
    # 
    res_path = args['model_dir'].rstrip('/')+'/'+f'eval_results_{timestamp}.json'
    with open(res_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # 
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
    """"""
    os.makedirs(save_path, exist_ok=True)
    
    # 
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"✓ Checkpoint saved to {save_path}")
    # 
    if most_recent_ckpts_paths is not None:
        most_recent_ckpts_paths.append(save_path)
        if args['keep_num_ckpt'] is not None and len(most_recent_ckpts_paths) > args['keep_num_ckpt']:
            ckpt_to_be_removed = most_recent_ckpts_paths.pop(0)
            shutil.rmtree(ckpt_to_be_removed)
            print(f"✓ Removed old checkpoint: {ckpt_to_be_removed}")

def logprobs_from_logits(logits, labels, gather=True):
    """
    Compute token log-probabilities from logits.
    This is used in the PPO loss and works on GPU.
    """
    logp = torch.nn.functional.log_softmax(logits, dim=-1)
    if not gather:
        return logp
    logpy = torch.gather(logp, -1, labels.unsqueeze(-1)).squeeze(-1)
    return logpy

def get_model_for_generate(model):
    """
    Return the underlying generation model for inference.
    """
    # GPU: unwrap model if wrapped by value head
    if isinstance(model, AutoModelForCausalLMWithValueHead):
        return model.pretrained_model  # == PeftModel
    return model  # fallback

def discount_cumsum(x, discount):
    """
    Discounted cumulative sum for Generalized Advantage Estimation.
    """
    returns = np.zeros_like(x)
    running_add = 0
    for t in reversed(range(len(x))):
        running_add = x[t] + discount * running_add
        returns[t] = running_add
    return returns

def rollout(args, model, ref_model, tokenizer, query_tensors_attention_mask, query_tensors, answer_values,answers_cot, keywords_data):

    device = query_tensors.device
    # 1. 
    # 
    model.eval()
    with torch.no_grad():
        gen_output = get_model_for_generate(model).generate(
            input_ids=query_tensors,
            attention_mask=query_tensors_attention_mask,
            top_k=30, top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=args['max_generate_max_new_tokens'],
            min_new_tokens=30,
        )
        # prompt 
        completed_tensors = gen_output 

    #    
    completed_texts = tokenizer.batch_decode(completed_tensors.cpu().numpy().tolist(), skip_special_tokens=True)
    #print(f"completed_texts :{completed_texts [0]}")
    #COT
    #COT
    programs = []
    for text in completed_texts:
        try:
            if "<|im_start|>assistant" in text:
                parts = text.split("<|im_start|>assistant")
                if len(parts) > 1:
                    assistant_content = parts[1]
                    if "<|im_end|>" in assistant_content:
                        assistant_content = assistant_content.split("<|im_end|>")[0]
                    if "<|im_start|>" in assistant_content:
                        assistant_content = assistant_content.split("<|im_start|>")[0]
                    prediction_cot = assistant_content.strip()
                    programs.append(prediction_cot)
                else:
                    prediction_cot = text
                    programs.append(prediction_cot)
            elif "assistant" in text.lower():
                import re
                assistant_pattern = r'assistant\s*[:]?\s*\n?(.*)'
                match = re.search(assistant_pattern, text, re.IGNORECASE | re.DOTALL)
                if match:
                    prediction_cot = match.group(1).strip()
                    if "user:" in prediction_cot.lower() or "system:" in prediction_cot.lower():
                        prediction_cot = re.split(r'(user:|system:)', prediction_cot, flags=re.IGNORECASE)[0].strip()
                    programs.append(prediction_cot)
                else:
                    prediction_cot = text
                    programs.append(prediction_cot)
            else:
                prediction_cot = text
                programs.append(prediction_cot)
        except Exception as e:
            print(f"Error parsing prediction: {e}")
            programs.append(text)

    #
    def execute_fn(programs):
        prediction_values = []
        for idx, res in enumerate(programs):
            try:
                # 
                # print(f"=== {idx}program ===")
                # print(f": {repr(res)}")
                # print(f"answer_trigger({answer_trigger}): {answer_trigger in res}")
                
                pred_val = "0"
                
                if answer_trigger in res:
                    parts = res.split(answer_trigger)
                    # print(f"split: {parts}")
                    if len(parts) > 1:
                        last_part = parts[-1].strip()
                        # print(f": {repr(last_part)}")
                        if last_part:
                            first_word = last_part.split()[0].strip() if last_part else "0"
                            pred_val = first_word
                        else:
                            print("Missing answer trigger after split")
                    else:
                        print("split answer_trigger not found properly")
                # ['0','1']
                if pred_val not in ['0', '1']:
                    print(f"pred_val='{pred_val}' not in ['0','1']")
                    import re
                    numbers = re.findall(r'\b[01]\b', res)
                    print(f"numbers found: {numbers}")
                    
                    if numbers:
                        pred_val = numbers[-1]
                        print(f"resolved pred_val={pred_val}")
                    else:
                        pred_val = "0"
                        print("defaulting to 0")
                print(f"parsed pred_val: {pred_val}")
                prediction_values.append(pred_val)
            except Exception as e:
                print(f"Error parsing program {idx}: {e}")
                print(f"program snippet: {repr(res[:100])}...")  # 100
                prediction_values.append("0")
        return prediction_values
    extracted_answers = execute_fn(programs)          
    if len(extracted_answers) != len(answer_values):
        print("Warning: extracted answer count does not match expected values")
        print("This may indicate a parsing or generation issue.")
        print("1. Check model output format.")
        print("2. Check batch alignment.")
        # 
        print(f"query_tensors: {query_tensors.shape}")
        print(f"completed_texts: {len(completed_texts)}")
        for i, text in enumerate(completed_texts):
            print(f"completed_texts[{i}] : {len(text)}, text snippet: {repr(text[:100])}")
        
        # Nonebatch
        return None
    
    post_process_final_answer_fn_mapper = lambda x: float(x)

    # ====== 3.  ======
    if not hasattr(rollout, 'process_reward'):
        rollout.process_reward = ProcessSupervisionReward(
            weight_k0=args.get('process_reward_weight_k0', 0.5),
            weight_k1=args.get('process_reward_weight_k1', 0.3),
            weight_k2=args.get('process_reward_weight_k2', 0.2),
            enable_order_bonus=args.get('process_reward_order_bonus', False),
            enable_coverage_penalty=args.get('process_reward_coverage_penalty', True),
        )
    # ====== 4. Cue preparation ======
    if not hasattr(rollout, 'sem_reward'):
        rollout.sem_reward = SemanticReward(device=device)  

    # Setup reward mapper
    if not hasattr(rollout, 'reward_mapper'):
        rollout.reward_mapper = create_reward_mapper(
            tokenizer, 
            debug=args.get('reward_mapper_debug', False)
        )

    # ====== 4.  ======
    correctness_scores = []
    process_scores = []
    semantic_scores = []   
    total_rewards = []        
    # 
    detailed_logs = []
    process_scores_list = []  # 
    for i, (extracted_ans, pred_cot, ref_cot, keywords) in enumerate(
        zip(extracted_answers, programs, answers_cot, keywords_data)):
        #4.1
        target_value = post_process_final_answer_fn_mapper(answer_values[i])  # true label: 0 / 1       
        if extracted_ans is not None:
            try:
                pred_label = int(extracted_ans)  # 0 or 1
                if target_value == 1 and pred_label == 1:  # TP
                    is_correct = 1.0
                elif target_value == 0 and pred_label == 0:  # TN
                    is_correct = 0.5
                elif target_value == 0 and pred_label == 1:  # False positive
                    is_correct = -0.2
                elif target_value == 1 and pred_label == 0:  # False negative
                    is_correct = -1.0
                else:
                    is_correct = 0  # fallback
            except (ValueError, TypeError):
                print(f"Invalid extracted answer: '{extracted_ans}'")
                is_correct = -1
        else:
            is_correct = -1  # fallback for missing answer
            print("Missing answer, setting is_correct:", is_correct)
        correctness_scores.append(is_correct)

        # 4.2 
        process_score, step_details, order_bonus, coverage_penalty = rollout.process_reward.compute_trajectory_score(
            pred_cot,
            k0_keywords=keywords['k0_keywords'],
            k1_keywords=keywords['k1_keywords'],
            k2_keywords=keywords['k2_keywords']
        )
        process_scores_list.append({
            'total_score': process_score,
            'step_details': step_details,  # 
            'order_bonus': order_bonus,
            'coverage_penalty': coverage_penalty
        })

        # ====== 4.3  ======
        sem_score = rollout.sem_reward(ref_cot, pred_cot)
        semantic_scores.append(sem_score)

        # 
        detailed_logs.append({
            'sample_idx': i,
            'target': target_value,
            'pred': extracted_ans,
            'result_reward': is_correct,
            'process_reward': process_score,
            'semantic_reward': sem_score,
            'order_bonus': order_bonus,
            'coverage_penalty': coverage_penalty,
            'num_steps': len(step_details),
            'step_details': step_details,
        })
        # ======4.4  ======
        result_coef = args.get("result_coef", 1.0)
        process_coef = args.get("process_coef", 0.5)
        semantic_coef = args.get("semantic_coef", 0.3)      
        total_reward = (
            result_coef * correctness_scores[i] +
            process_coef * process_scores_list[i]['total_score'] +
            semantic_coef * semantic_scores[i]
        )
        total_rewards.append(total_reward)

    #====== 7. logprobvalue () ======
    model_input_ids = completed_tensors
    model_attention_mask = (completed_tensors != tokenizer.pad_token_id)

    with torch.no_grad():
        # Get old logprob and val
        lm_logits, _dummy2, val = model(input_ids=model_input_ids, attention_mask=model_attention_mask)
        old_logprob = logprobs_from_logits(lm_logits[:, :-1, :], labels=model_input_ids[:, 1:])  # (bs, seqlen-1)
        if torch.isnan(old_logprob).any():
                print("old_logprob NaN!")
        # Get the ref model logprob
        ref_logprob = None
        if ref_model is not None:
            ref_lm_logits, _dummy2, _dummy3 = ref_model(input_ids=model_input_ids, attention_mask=model_attention_mask)
            ref_logprob = logprobs_from_logits(ref_lm_logits[:, :-1, :], labels=model_input_ids[:, 1:])  # (bs, seqlen-1)

    # ====== 8. maskscore_rew () ======
    prompt_len = query_tensors.size(1)  # 6
    seq_len = model_input_ids.size(1) # 11
    mask = torch.zeros_like(model_input_ids, dtype=torch.bool)

    if prompt_len < seq_len:
        mask[:, prompt_len:seq_len] = True
    else:
        mask[:, prompt_len - 1] = True
        print(f"Warning: Sample with no generation! Forced mask at position {prompt_len - 1}")
        
    score_rew = np.zeros(mask.shape)
    #eosreward
    eos_positions = (model_input_ids == tokenizer.eos_token_id).long().argmax(dim=1)
    for bidx in range(model_input_ids.size(0)):
        eos_pos = eos_positions[bidx].item()
        if eos_pos >= prompt_len:
            mask[bidx, eos_pos:] = False
        #     if eos_pos > 0:
        #         score_rew[bidx, eos_pos - 1] = total_rewards[bidx]
        #     else:
        #         score_rew[bidx, 0] = total_rewards[bidx]
        # else:
        #     last_gen_pos = mask[bidx].nonzero(as_tuple=True)[0]
        #     if len(last_gen_pos) > 0:
        #         score_rew[bidx, last_gen_pos[-1]] = total_rewards[bidx]
        #     else:
        #         score_rew[bidx, prompt_len - 1] = total_rewards[bidx]
        #         mask[bidx, prompt_len - 1] = True

    # ====== 7. token-level reward assignment ======
    score_rew = np.zeros((model_input_ids.size(0), model_input_ids.size(1)))
    result_coef = args.get("result_coef", 1.0)
    process_coef = args.get("process_coef", 0.5)
    semantic_coef = args.get("semantic_coef", 0.3)
    for bidx in range(model_input_ids.size(0)):
        eos_pos = eos_positions[bidx].item()
        
        # 7.1 token
        step_details = process_scores_list[bidx]['step_details']
          
        # Map step-level process rewards to token-level rewards
        token_process_rewards = rollout.reward_mapper.map_step_scores_to_tokens(
            step_scores=step_details,
            generated_text=completed_texts[bidx],
            prompt_len=prompt_len,
            completed_tensor=model_input_ids[bidx],
            method='text_based'  #  'uniform' fallback
        )

        # 7.2 token
        final_reward = (
            result_coef * correctness_scores[bidx] +
            semantic_coef * semantic_scores[bidx]
        )
        
        # 7.3 apply process reward to generated tokens
        for t in range(prompt_len, min(eos_pos, seq_len)):
            score_rew[bidx, t] = process_coef * token_process_rewards[t]
        
        # token
        if eos_pos > 0 and eos_pos < seq_len:
            score_rew[bidx, eos_pos - 1] += final_reward

    # ====== 9. KLreward () ======
    kl_rew = None
    rew = score_rew
    if ref_logprob is not None:
        kl = old_logprob - ref_logprob  # (bs, seqlen-1) token log probability difference
        kl = (kl.float() * mask[:, :-1]).cpu().numpy()  # mask padding tokens
        kl_rew = np.zeros(mask.shape)  # (bs, seqlen)
        kl_rew[:, :-1] = -kl # NOTE the minus sign is required for KL penalty
 
        kl_coef = args["kl_coef"]
        rew = score_rew + kl_coef * kl_rew  # combine process reward with KL penalty

    # ====== 10. GAE () ======
    val = (val.float() * mask).cpu().numpy()
    gamma = args["gamma"]  # discount factor, typically 0.99
    lam = args["lam"]  # GAE lambda
    adv = np.zeros_like(rew)
    # Compute GAE advantage values
    for i in range(len(rew)):
        cur_rew, cur_val = rew[i], val[i]
        cur_delta = -cur_val[:-1] + cur_rew[:-1] + gamma * cur_val[1:]
        cur_adv = discount_cumsum(cur_delta, discount=gamma * lam) #cur_advGAE

        # prompt  advantage
        cur_adv[:prompt_len - 1] = 0
        adv[i][:-1] = cur_adv
    # lambda_return = GAE + values
    ret = adv + val  # (bs, seqlen)  ## return: R_t = A_t + V_t; advantage + value

    # ====== 11.  ======
    rew = torch.tensor(rew, device=mask.device, dtype=old_logprob.dtype) * mask
    score_rew = torch.tensor(score_rew, device=mask.device, dtype=old_logprob.dtype) * mask
    if kl_rew is not None:
        kl_rew = torch.tensor(kl_rew, device=mask.device, dtype=old_logprob.dtype) * mask
    ret = torch.tensor(ret, device=mask.device, dtype=old_logprob.dtype) * mask
    val = torch.tensor(val, device=mask.device, dtype=old_logprob.dtype) * mask
    adv = torch.tensor(adv, device=mask.device, dtype=old_logprob.dtype) * mask
    old_logprob = old_logprob * mask[:, :-1]
    model.train()
    return (total_rewards, correctness_scores, process_scores_list, semantic_scores,
            model_input_ids, model_attention_mask, val, old_logprob, 
            ref_logprob, mask, score_rew, kl_rew, rew, adv, ret)

def print_memory_usage(tag=""):
    """"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"[{tag}] GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

def train_one_epoch(args, model, ref_model, train_dataset, train_dataloader, optimizer, scheduler, tokenizer,global_step, global_iter_num, test_dataset, test_dataloader,
                    prefix, epoch, best_eval_log_dict, summary_log_dict, most_recent_ckpts_paths, device):
    
    model_dir = args['model_dir']
    clip_grad_norm = args.get('clip_grad_norm',None)
    vf_coef = args['vf_coef']
    evaluating_step_freq = args.get('evaluating_step_freq', None)
    logging_step_freq = args.get('logging_step_freq', None)
    saving_step_freq = args.get('saving_step_freq', None)
    log_file_path = os.path.join(args['log_output_dir'], 'training_logs.jsonl')
    os.makedirs(args['log_output_dir'], exist_ok=True)

    model.train()
    epoch_result_dict = defaultdict(list)
    with tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc='Train Loop') as t:
        for idx, batch in t:
            result_dict = defaultdict(list)
            # Do rollout first
            # rollout and get evaluation signals
            model.eval()
            print_memory_usage(f"Before Rollout {idx}")
            with torch.no_grad():
                rollout_results = rollout(
                    args, model, ref_model, tokenizer,
                    query_tensors_attention_mask=batch['ppo_forward_kwargs']['query_tensors_attention_mask'].to(device),
                    query_tensors=batch['ppo_forward_kwargs']['query_tensors'].to(device),
                    answer_values=batch['ppo_forward_kwargs']['answer_values'],
                    answers_cot=batch['ppo_forward_kwargs']['answers_cot'],
                    keywords_data=batch['ppo_forward_kwargs']['keywords_data'],
                )

            # 
            (total_rewards, correctness_scores, process_scores_list, semantic_scores,
            model_input_ids, model_attention_mask, val, old_logprob, ref_logprob, 
            mask, score_rew, kl_rew, rew, adv, ret) = rollout_results
            # summary and diagnostics
            model_input_ids = model_input_ids.detach()
            model_attention_mask = model_attention_mask.detach()
            mask = mask.detach()
            rew = rew.detach()
            score_rew = score_rew.detach()
            if kl_rew is not None:
                kl_rew = kl_rew.detach()
            ret = ret.detach()
            val = val.detach()
            adv = adv.detach()
            old_logprob = old_logprob.detach()
            if ref_logprob is not None:
                ref_logprob = ref_logprob.detach()
            print_memory_usage(f"After Rollout {idx}")

            del batch
            torch.cuda.empty_cache()
            model.train()

            # preprocess advantage values.
            raw_adv = adv.clone()
            if args['adv_whitening'] == 'global':
                # GPU: masked_whiten, allgather
                adv = masked_whiten(adv, mask)  # (mini_bs, seqlen)
            elif args['adv_whitening'] == 'local':
                adv = masked_whiten(adv, mask)

            batch_size = model_input_ids.size(0)
            mini_batch_size = args["mini_batch_size"]
            ppo_epochs = args["ppo_epochs"]
            train_stats = {}
            for ppo_epoch_idx in range(ppo_epochs):
                perms = torch.randperm(batch_size, device=device)

                for mini_idx in range(0, batch_size, mini_batch_size):
                    b_inds = perms[mini_idx: mini_idx + mini_batch_size]
                    cur_val = val[b_inds].contiguous()  # mini_bs x seqlen
                    cur_old_logprob = old_logprob[b_inds].contiguous()  # mini_bs x seqlen
                    cur_mask = mask[b_inds].contiguous()
                    cur_rew = rew[b_inds].contiguous()  # mini_bs x seqlen
                    cur_score_rew = score_rew[b_inds].contiguous() # mini_bs x seqlen
                    cur_kl_rew = None if kl_rew is None else kl_rew[b_inds].contiguous()  # mini_bs x seqlen
                    cur_ret = ret[b_inds].contiguous()  # mini_bs x seqlen
                    cur_adv = adv[b_inds].contiguous()  # mini_bs x seqlen
                    cur_raw_adv = raw_adv[b_inds].contiguous()  # mini_bs x seqlen
                    cur_model_input_ids = model_input_ids[b_inds].contiguous()  # mini_bs x seqlen
                    cur_model_attention_mask = model_attention_mask[b_inds].contiguous()  # mini_bs x seqlen

                    resp_len_per_sample = torch.clamp(torch.sum(cur_mask, dim=1), min=1.0)  # (mini_bs,)
                    cur_query_mask = torch.logical_xor(cur_mask, cur_model_attention_mask)  # (mini_bs, seqlen)
                    query_len_per_sample = torch.clamp(torch.sum(cur_query_mask, dim=1), min=1.0)  # (mini_bs,)

                     # Preprocess advantage and get metrics  
                    cur_mask = cur_mask.type(cur_adv.dtype).contiguous()
                    mean_adv, var_adv = masked_mean(cur_adv, cur_mask), masked_var(cur_adv, cur_mask)

                    # Forward current model
                    #model.eval()
                    lm_logits, _, vpreds = model(input_ids=cur_model_input_ids, attention_mask=cur_model_attention_mask)
                    logprob = logprobs_from_logits(lm_logits[:, :-1, :], cur_model_input_ids[:, 1:])  # (mini_bs, seqlen-1)
                   # model.train()
                    # Compute losses
                    loss = 0
                    # policy gradient loss
                    ratio = torch.exp(logprob - cur_old_logprob)
                    pg_losses = -cur_adv[:, :-1] * ratio
                    clip_range = args.get('clip_range', 0.1)
                    pg_losses2 = -cur_adv[:, :-1] * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                    pg_loss = ((torch.max(pg_losses, pg_losses2) * cur_mask[:, :-1]).sum(dim=-1) / resp_len_per_sample).mean()
                    # value loss
                    vpredclipped = torch.max(torch.min(vpreds, cur_val + 0.2), cur_val - 0.2)
                    vf_losses1 = (vpreds - cur_ret) ** 2
                    vf_losses2 = (vpredclipped - cur_ret) ** 2
                    vf_loss = 0.5 * ((torch.max(vf_losses1, vf_losses2) * cur_mask).sum(dim=-1) / resp_len_per_sample).mean()
                    # total loss
                    loss += pg_loss + vf_coef * vf_loss
                    # token related metrics (GPU: allgather)
                    mean_query_len = torch.mean(query_len_per_sample)
                    std_query_len = torch.std(query_len_per_sample)
                    mean_resp_len = torch.mean(resp_len_per_sample)
                    std_resp_len = torch.std(resp_len_per_sample)
                    # value related metrics
                    # --- compute ret for N-step rollout ---
                    if global_iter_num % args.get("debug_every", 200) == 0:
                        var_ret_dbg = masked_var(cur_ret, cur_mask).item()
                        var_err_dbg = masked_var(cur_ret - vpreds, cur_mask).item()
                        mean_ret_dbg = masked_mean(cur_ret, cur_mask).item()
                        mean_v_dbg = masked_mean(vpreds, cur_mask).item()

                        print(f"[DBG] step={global_iter_num} var_ret={var_ret_dbg:.3e} "
                            f"var_err={var_err_dbg:.3e} mean_ret={mean_ret_dbg:.4f} mean_v={mean_v_dbg:.4f}")
                        
                    vf_expl_var_num = masked_var(cur_ret - vpreds, cur_mask)
                    vf_expl_var_dem = masked_var(cur_ret, cur_mask)
                    vf_expl_var = 1.0 - vf_expl_var_num / (vf_expl_var_dem + 1e-8)
                    vf_expl_var = max(-1.0, vf_expl_var.item())  # the truncated value suffices

                    mean_vpred = masked_mean(vpreds, cur_mask)
                    mean_return = masked_mean(cur_ret, cur_mask)
                    mean_reward = masked_mean(cur_rew, cur_mask)
                    mean_score_reward = masked_mean(cur_score_rew, cur_mask)
                    mean_kl_reward = 0.0 if cur_kl_rew is None else masked_mean(cur_kl_rew, cur_mask)
                    mean_kcxkl_reward = args["kl_coef"] * mean_kl_reward

                    # policy related metrics
                    mean_ratio = masked_mean(ratio, cur_mask[:, :-1])
                    mean_logprob = masked_mean(logprob, cur_mask[:, :-1])

                    # sequence-level kl
                    mean_seq_kl = -1.0
                    if cur_kl_rew is not None:
                        cur_kl = -cur_kl_rew
                        seq_kl = torch.sum(cur_kl * cur_mask, dim=1)  # (mini_bs,)
                        mean_seq_kl = torch.mean(seq_kl)
                    
                    # Update
                    epoch_result_dict['loss'].append(loss.item())
                    loss.backward()
                    #
                    del lm_logits, vpreds, logprob, ratio, pg_losses, pg_losses2, vf_losses1, vf_losses2

                    # 
                    total_grad_norm = 0.0
                    if clip_grad_norm is not None:
                        total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                    else:
                        # debug summary for this PPO step
                        total_grad_norm = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                param_norm = p.grad.data.norm(2)
                                total_grad_norm += param_norm.item() ** 2        
                        total_grad_norm = total_grad_norm ** 0.5 

                    if global_iter_num % args.get("debug_every", 200) == 0:
                        #  value head  grad norm
                        vh_gn = []
                        for n, p in model.named_parameters():
                            if any(k in n for k in ("v_head", "value_head", "critic", "score")):
                                if p.grad is None:
                                    vh_gn.append((n, None))
                                else:
                                    vh_gn.append((n, float(p.grad.data.norm(2).item())))
                        # 
                        print(f"[DBG] step={global_iter_num} value-head grad norms (first 10):")
                        for n, g in vh_gn[:10]:
                            print(f"   - {n:60s} grad_norm={g}")

                    optimizer.step()  # 
                    model.zero_grad()
                    optimizer.zero_grad()  #      

                    # Update running stats (GPU gather, do_gather)
                    n_correct  = sum(1 for x in correctness_scores if x > 0)
                    total = len(correctness_scores)                    
                    train_stats["acc"] = n_correct / total if total > 0 else 0.0
                    train_stats["ncor"] = n_correct
                    train_stats["total"] = total
                    train_stats['pg_loss'] = pg_loss.item()
                    train_stats['vf_loss'] = vf_loss.item()
                    train_stats['vf_expl_var'] = vf_expl_var   
                    for k, v in train_stats.items():
                        result_dict[k].append(v)

                    # 
                    total_param_norm = torch.norm(
                        torch.cat([p.view(-1) for p in model.parameters()]),
                        p=2  # L2 norm
                    ).item()
                    # logging - GPU gather and process main status
                    local_log_dict = {
                        "step": global_iter_num,
                        "nn": {
                            "total_grad_norm": float(total_grad_norm),
                            "total_param_norm": float(total_param_norm),
                            "lr": scheduler.get_last_lr()[0],
                        },
                        "acc": {
                            "acc": float(train_stats["acc"]),
                            "ncor": int(train_stats["ncor"]),
                            "total": int(train_stats["total"]),
                        },
                        "loss": {
                            "loss": float(loss.item()),
                            "pg_loss": float(pg_loss.item()),
                            "vf_loss": float(vf_loss.item()),
                        },
                        "tokens": {
                            "mean_query_len": float(mean_query_len),
                            "std_query_len": float(std_query_len),
                            "mean_resp_len": float(mean_resp_len),
                            "std_resp_len": float(std_resp_len),
                        },
                        "policy": {
                            "mean_ratio": float(mean_ratio),
                            "mean_adv": float(mean_adv),
                            "var_adv": float(var_adv),
                            "mean_logprob": float(mean_logprob),
                            "mean_seq_kl": float(mean_seq_kl),
                        },
                        "value": {
                            "vf_expl_var": float(vf_expl_var),
                            "mean_vpred": float(mean_vpred),
                            "mean_return": float(mean_return),
                            "mean_reward": float(mean_reward),
                            "mean_score_reward": float(mean_score_reward),
                            "mean_kl_reward": float(mean_kl_reward),
                            "mean_kcxkl_reward": float(mean_kcxkl_reward),
                        },
                        "rewards": {
                            "mean_result_reward": float(np.mean([r for r in correctness_scores])),  # 
                            #"mean_process_reward": float(np.mean([r for r in process_scores_list])),      # 
                            "mean_semantic_reward": float(np.mean([r for r in semantic_scores])),    # 
                            "mean_total_reward": float(mean_reward),
                        }
                    }
                    # write JSON Lines per step
                    with open(log_file_path, "a", encoding="utf-8") as f:
                        json.dump(local_log_dict, f, ensure_ascii=False)
                        f.write("\n")
                    # Update iter num
                    global_iter_num += 1
                    #mini-batch
                    torch.cuda.empty_cache()

            del (model_input_ids, model_attention_mask, mask, rew, score_rew, 
                kl_rew, ret, val, adv, old_logprob, ref_logprob, raw_adv)
            torch.cuda.empty_cache()

            scheduler.step()
            global_step += 1
            print_memory_usage(f"After Step {idx}")
            # Step update metric
            epoch_result_dict['loss'].append(loss.item())
            for k, v in train_stats.items():
                epoch_result_dict[k].append(v)

            # Step evaluating
            eval_log_dict = {}
            is_best = False

            # Step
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

            # Step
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
                    log_dict = {k: f'{v:.5g}' if isinstance(v, float) else v for k, v in log_dict.items()}
                    print(f"{prefix}[E={epoch}/{args['n_epochs']}, S={global_step}] {log_dict}")



            # Step
            if saving_step_freq is not None and global_step % saving_step_freq == 0:
                if is_best:
                    save_path = os.path.join(model_dir, 'best')
                    do_checkpoint(args, model, tokenizer, save_path)
                
                if args['keep_num_ckpt'] > 0:
                    save_path = os.path.join(model_dir, f'global_step_{global_step}')
                    do_checkpoint(args, model, tokenizer, save_path, most_recent_ckpts_paths)
            
            # loss
            for k, v in epoch_result_dict.items():
                if len(v) > 1:
                    epoch_result_dict[k] = v[-1:]

    # epochloss
    epoch_result_dict = {
        k: (sum(v) / len(v) if isinstance(v, list) else v) 
        for k, v in epoch_result_dict.items()
    }
    return epoch_result_dict, global_step, global_iter_num

def prepare_ref_model(model):
    """
    GPU
    GPU
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    # 
    for param in model.parameters():
        param.requires_grad = False
    return model  

def debug_value_head_setup(model, optimizer=None, key_patterns=("v_head", "value_head", "critic", "score")):
    # 1)  value head 
    vh_params = []
    for n, p in model.named_parameters():
        if any(k in n for k in key_patterns):
            vh_params.append((n, p))

    print("\n" + "="*70)
    print("[DBG] Value head parameter scan")
    print(f"Found {len(vh_params)} params by patterns {key_patterns}")
    for n, p in vh_params[:20]:
        print(f"  - {n:60s} requires_grad={p.requires_grad} shape={tuple(p.shape)} dtype={p.dtype}")
    if len(vh_params) > 20:
        print(f"  ... ({len(vh_params)-20} more)")
    print("="*70)

    # 2) requires_grad 
    n_trainable = sum(p.requires_grad for p in model.parameters())
    n_total = sum(1 for _ in model.parameters())
    print(f"[DBG] Trainable params tensors: {n_trainable}/{n_total}")

    # 3)  optimizer
    if optimizer is not None and len(vh_params) > 0:
        opt_param_ids = set()
        for g in optimizer.param_groups:
            for p in g["params"]:
                opt_param_ids.add(id(p))
        in_opt = [(n, id(p) in opt_param_ids) for n, p in vh_params]
        num_in_opt = sum(flag for _, flag in in_opt)
        print(f"[DBG] Value head params in optimizer: {num_in_opt}/{len(vh_params)}")
        for n, flag in in_opt[:20]:
            print(f"  - in_optimizer={flag}  {n}")
    print()

def main(args):
        # 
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
    # 1. pad_token setup
    tokenizer.pad_token_id = 151643
    tokenizer.eos_token_id = 151645 
    (train_dataset, train_dataloader), (test_dataset, test_dataloader) = prepare_datasets_and_data_loaders(args, tokenizer, device)

    print("\n" + "="*70)
    print("Loading model...")
    print("="*70)
    base_model = AutoModelForCausalLM.from_pretrained(args['model_name_or_path'], torch_dtype=torch.bfloat16)
    print(f"Original vocab size: {len(tokenizer)}")
    # 
    print(f"eos_token_id: {tokenizer.eos_token_id}")  
    print(f"pad_token_id: {tokenizer.pad_token_id}")  
    print(f": {tokenizer.eos_token_id == tokenizer.pad_token_id}")
    base_model .resize_token_embeddings(len(tokenizer))
    # Enable gradient checkpointing for the base model
    base_model.gradient_checkpointing_enable()
    print("✓ Gradient checkpointing enabled")

    model = PeftModel.from_pretrained(base_model,args['tokenizer_name_or_path'],  is_trainable=True)
    model = AutoModelForCausalLMWithValueHead(model,freeze_model=False)
    model.is_peft_model = True

    model = model.to(device)

    # initialize ref model (if any)
    ref_model = None
    if args['ref_model_name_or_path']:
        ref_model  = AutoModelForCausalLMWithValueHead.from_pretrained(args['ref_model_name_or_path'])
        assert not isinstance(ref_model, PeftModel), "Ref model should be full model"
        ref_model = prepare_ref_model(ref_model)

    #
    if args.get('use_lora', False):
        print(f"use_lora = {args.get('use_lora', False)}")
        optimizer_grouped_parameters = [{"params":[p for n,p in model.named_parameters() if p.requires_grad],
                                         "weight_decay": args['weight_decay']}]
    else:
        optimizer_grouped_parameters = [{"params":[p for n, p in model.named_parameters() if not any(nd in n for nd in ["bias", "LayerNorm.weight"])],
                                         "weight_decay": args['weight_decay']},
                                         {"params":[p for n, p in model.named_parameters() if any(nd in n for nd in ["bias", "LayerNorm.weight"])],
                                          "weight_decay": 0.0}]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args['learning_rate'], eps=1e-8)
    debug_value_head_setup(model, optimizer=optimizer)
    #    
    n_epochs = args['n_epochs']
    num_training_steps = len(train_dataloader) * n_epochs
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
    print(f"  Total optimization steps = {num_training_steps}")
    print(f"  Warmup steps = {warmup_step}")
    print(f"  Learning rate = {args['learning_rate']}")
    print(f"  Weight decay = {args['weight_decay']}")
    print(f"{'='*70}\n")

    # 
    global_step = 0
    global_iter_num = 0
    evaluating_epoch_freq = args['evaluating_epoch_freq']
    logging_epoch_freq = args['logging_epoch_freq']
    saving_epoch_freq = args['saving_epoch_freq']
    model_dir = args['model_dir']
    best_eval_log_dict = {}
    summary_log_dict = {}
    most_recent_ckpts_paths = []

    os.makedirs(model_dir, exist_ok=True)

    # 
    training_logs = {"epochs": [],"train_loss": [],"val_value_accuracy": [],"val_precision": [],"val_recall": [],"val_f1": []}
    os.makedirs(args['model_dir'], exist_ok=True)
    log_file = os.path.join(model_dir, 'training_logs.json')
    metrics_file = os.path.join(model_dir, 'validation_metrics.json')
    best_metrics_file = os.path.join(model_dir, 'best_metrics.json')

    with tqdm(range(1,n_epochs+1),total=n_epochs,disable=False) as t:
        for epoch in t:
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{n_epochs}")
            print(f"{'='*70}")
            kwargs = {
                'args': args,
                'model': model, 
                'ref_model': ref_model,
                'train_dataset': train_dataset, 
                'train_dataloader': train_dataloader, 
                'test_dataset': test_dataset,
                'test_dataloader': test_dataloader,   
                'optimizer': optimizer, 
                'scheduler': scheduler,
                'tokenizer': tokenizer,
                'global_step': global_step, 
                'global_iter_num': global_iter_num,         
                'prefix':'', 
                'epoch': epoch,
                'best_eval_log_dict': best_eval_log_dict,
                'summary_log_dict': summary_log_dict,
                'most_recent_ckpts_paths': most_recent_ckpts_paths,   
                'device': device,             
            }
            train_epoch_result_dict,global_step,global_iter_num = train_one_epoch(**kwargs) 
            eval_log_dict = {}
            is_best = False   

            # Epoch
            #if evaluating_epoch_freq is not None and global_step % logging_epoch_freq == 0: #SFT
            if evaluating_epoch_freq is not None and epoch % evaluating_epoch_freq == 0:
                evaluate_result_dict = {f'Eval.Gen.{k}':v for k, v in evaluate_generation(args, model, test_dataset, test_dataloader,tokenizer,device).items()}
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

            # Epoch
            train_log_dict = {}
            if logging_epoch_freq is not None and epoch % logging_epoch_freq == 0:
                train_log_dict = {f'T.{k}': sum(v)/len(v) if isinstance(v, list) else v for k, v in train_epoch_result_dict.items()}
            
            # 
            epoch_loss = train_epoch_result_dict.get('loss', 0)
            training_logs['epochs'].append(epoch)
            training_logs['train_loss'].append(epoch_loss)            
    
            if eval_log_dict:
                training_logs['val_value_accuracy'].append(eval_log_dict.get('Eval.Gen.value_accuracy', 0))
                training_logs['val_precision'].append(eval_log_dict.get('Eval.Gen.precision', 0))
                training_logs['val_recall'].append(eval_log_dict.get('Eval.Gen.recall', 0))
                training_logs['val_f1'].append(eval_log_dict.get('Eval.Gen.f1', 0))

            # 
            with open(log_file, 'w') as f:
                json.dump(training_logs, f, indent=2)
            
            # Epoch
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

    # 
    print("\n" + "="*70)
    print("Training Completed!")
    print("="*70)

    with open(metrics_file, 'w') as f:
        json.dump(summary_log_dict, f, indent=2)
    with open(best_metrics_file, 'w') as f:
        json.dump(best_eval_log_dict, f, indent=2)

    #     
    plot_training_curves(training_logs, args['model_dir'])
    return

if __name__ == '__main__':
    NONE_INT = -100
    NONE_STR = "None"
    
    @dataclass
    class Arguments:
        model_name_or_path: str
        tokenizer_name_or_path: str
        train_file: str
        test_file: str
        model_dir: str
        log_output_dir:str
        
        ref_model_name_or_path: str = field(default="")
        batch_size: int = field(default=8)
        mini_batch_size: int = field(default=8)
        eval_batch_size: int = field(default=8)
        ppo_epochs: int = field(default=1)
        n_epochs: int = field(default=40)
        num_workers: int = field(default=8)
        learning_rate: float = field(default=2e-5)
        weight_decay: float = field(default=1e-6)
        warmup_step: int = field(default=0)
        clip_grad_norm: float = field(default=1)
        clip_range: float = field(default=0.1)
        vf_coef: float = field(default=1.0)
        kl_coef: float = field(default=0.1)
        gamma: float = field(default=0.98)
        lam: float = field(default=0.95)
        semantic_coef:float = field(default=0.3)
        process_coef:float = field(default=0.5)
        correctness_coef:float = field(default=1.0)
        process_reward_weight_k0: float = field(default=0.5)
        process_reward_weight_k1: float = field(default=0.3)
        process_reward_weight_k2: float = field(default=0.2)
        evaluating_epoch_freq: int = field(default=1)
        logging_epoch_freq: int = field(default=1)
        saving_epoch_freq: int = field(default=1000)
        evaluating_step_freq: int = field(default=NONE_INT)
        logging_step_freq: int = field(default=NONE_INT)
        logging_seq_str_step_freq: int = field(default=NONE_INT)
        logging_values_step_freq: int = field(default=NONE_INT)
        saving_step_freq: int = field(default=NONE_INT)
        seed: int = field(default=42)
        max_input_length: int = field(default=700)
        max_generate_max_new_tokens: int = field(default=256) 
        keep_num_ckpt: int = field(default=5)
        use_lora: bool = field(default=True)
        lora_r: int = field(default=4)
        lora_alpha: int = field(default=32)
        lora_dropout: float = field(default=0.2)
        lora_target_modules: List[str] = field(default_factory=lambda: ['q_proj', 'v_proj','k_proj','o_proj'])#'q_proj', "k_proj",'v_proj',"o_proj","gate_proj","up_proj","down_proj"
        save_merged_model: bool = field(default=False)
        ###
        adv_whitening: str = field(default='global')

    parser = HfArgumentParser(Arguments)
    (args,) = parser.parse_args_into_dataclasses()
    args = asdict(args)
    
    # None
    for k, v in args.items():
        if v in [NONE_INT, NONE_STR]:
            args[k] = None
    
    # 
    print("\n" + "="*70)
    print("Training Arguments:")
    print("="*70)
    print(json.dumps(args, indent=2, ensure_ascii=False))
    print("="*70 + "\n")
    
    main(args)