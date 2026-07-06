#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"

### Required variables
exp_name=${exp_name:-''}
train_file=${train_file:-''}
test_file=${test_file:-''}
model_name_or_path=${model_name_or_path:-''}
tokenizer_name_or_path=${tokenizer_name_or_path:-''}
n_epochs=${n_epochs:-''}

### Default variables
model_dir="${model_dir:-${SCRIPT_DIR}/${exp_name}/}"

batch_size="${batch_size:-8}"
eval_batch_size="${eval_batch_size:-8}"
gradient_accumulation_steps="${gradient_accumulation_steps:-4}"
max_input_length="${max_input_length:-2048}"
max_generate_max_new_tokens="${max_generate_max_new_tokens:-700}"
num_workers="${num_workers:-6}"
learning_rate="${learning_rate:-5e-4}"

weight_decay="${weight_decay:-0}"
warmup_step="${warmup_step:--100}"
clip_grad_norm="${clip_grad_norm:-1.0}"
seed="${seed:-42}"
keep_num_ckpt="${keep_num_ckpt:-40}"

logging_epoch_freq="${logging_epoch_freq:-1}"
evaluating_epoch_freq="${evaluating_epoch_freq:-1}"
saving_epoch_freq="${saving_epoch_freq:-1}"

logging_step_freq="${logging_step_freq:-10}"
evaluating_step_freq="${evaluating_step_freq:--100}"
saving_step_freq="${saving_step_freq:--100}"

lora_r="${lora_r:-8}"
lora_alpha="${lora_alpha:-32}"
lora_dropout="${lora_dropout:-0.05}"

mkdir -p "${model_dir}"
python "${SCRIPT_DIR}/sft_train_memory_down.py" \
            --model_name_or_path "${model_name_or_path}" \
            --tokenizer_name_or_path "${tokenizer_name_or_path}" \
            --train_file "${train_file}" \
            --test_file "${test_file}" \
            --model_dir "${model_dir}" \
            --batch_size "${batch_size}" \
            --eval_batch_size "${eval_batch_size}" \
            --n_epochs "${n_epochs}" \
            --num_workers "${num_workers}" \
            --learning_rate "${learning_rate}" \
            --weight_decay "${weight_decay}" \
            --warmup_step "${warmup_step}" \
            --clip_grad_norm "${clip_grad_norm}" \
            --evaluating_epoch_freq "${evaluating_epoch_freq}" \
            --logging_epoch_freq "${logging_epoch_freq}" \
            --saving_epoch_freq "${saving_epoch_freq}" \
            --evaluating_step_freq "${evaluating_step_freq}" \
            --logging_step_freq "${logging_step_freq}" \
            --saving_step_freq "${saving_step_freq}" \
            --seed "${seed}" \
            --max_input_length "${max_input_length}" \
            --max_generate_max_new_tokens "${max_generate_max_new_tokens}" \
            --gradient_accumulation_steps "${gradient_accumulation_steps}" \
            --keep_num_ckpt "${keep_num_ckpt}" \
            --lora_r "${lora_r}" \
            --lora_alpha "${lora_alpha}" \
            --lora_dropout "${lora_dropout}" \
            1> >(tee "${model_dir}"/"${exp_name}".log) \
            2> >(tee "${model_dir}"/"${exp_name}".err >&2)
