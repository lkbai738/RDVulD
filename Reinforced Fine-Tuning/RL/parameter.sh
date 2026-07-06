#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

### Required variables
exp_name=${exp_name:-''}
train_file=${train_file:-''}
test_file=${test_file:-''}
model_name_or_path=${model_name_or_path:-''}
ref_model_name_or_path=${ref_model_name_or_path:-''}
tokenizer_name_or_path=${tokenizer_name_or_path:-''}
n_epochs=${n_epochs:-''}
kl_coef=${kl_coef:-''} 

### Default variables
model_dir="${model_dir:-${SCRIPT_DIR}/${exp_name}/}"
log_output_dir="${log_output_dir:-${model_dir}}"

batch_size="${batch_size:-4}"
mini_batch_size="${mini_batch_size:-4}"
eval_batch_size="${eval_batch_size:-4}"
ppo_epochs="${ppo_epochs:-1}"
num_workers="${num_workers:-4}"
learning_rate="${learning_rate:-5e-8}"
weight_decay="${weight_decay:-0}"
warmup_step="${warmup_step:-0}"
clip_grad_norm="${clip_grad_norm:-0.5}"
clip_range="${clip_range:-0.1}"
vf_coef="${vf_coef:-1.0}"
gamma="${gamma:-0.99}"
lam="${lam:-0.95}"
semantic_coef="${semantic_coef:-0.3}"
process_coef="${process_coef:-0.5}"
correctness_coef="${correctness_coef:-1.0}"
process_reward_weight_k0="${process_reward_weight_k0:-0.5}"
process_reward_weight_k1="${process_reward_weight_k1:-0.3}"
process_reward_weight_k2="${process_reward_weight_k2:-0.2}"
adv_whitening="${adv_whitening:-local}"
seed="${seed:-42}"
max_input_length="${max_input_length:-1024}"
max_generate_max_new_tokens="${max_generate_max_new_tokens:-512}"
keep_num_ckpt="${keep_num_ckpt:-0}"

evaluating_epoch_freq="${evaluating_epoch_freq:-1}"
logging_epoch_freq="${logging_epoch_freq:-1}"
saving_epoch_freq="${saving_epoch_freq:-1}"

logging_step_freq="${logging_step_freq:-1}"
evaluating_step_freq="${evaluating_step_freq:--100}"
saving_step_freq="${saving_step_freq:--100}"

mkdir -p "${model_dir}"
python "${SCRIPT_DIR}/rft_train.py" \
            --model_name_or_path "${model_name_or_path}" \
            --tokenizer_name_or_path "${tokenizer_name_or_path}" \
            --ref_model_name_or_path "${ref_model_name_or_path}" \
            --train_file "${train_file}" \
            --test_file "${test_file}" \
            --model_dir "${model_dir}" \
            --log_output_dir "${log_output_dir}"\
            --batch_size "${batch_size}" \
            --mini_batch_size "${mini_batch_size}" \
            --eval_batch_size "${eval_batch_size}" \
            --ppo_epochs "${ppo_epochs}" \
            --n_epochs "${n_epochs}" \
            --num_workers "${num_workers}" \
            --learning_rate "${learning_rate}" \
            --weight_decay "${weight_decay}" \
            --warmup_step "${warmup_step}" \
            --clip_grad_norm "${clip_grad_norm}" \
            --clip_range "${clip_range}" \
            --vf_coef "${vf_coef}" \
            --kl_coef "${kl_coef}" \
            --gamma "${gamma}" \
            --lam "${lam}" \
            --semantic_coef "${semantic_coef}" \
            --process_coef "${process_coef}" \
            --correctness_coef "${correctness_coef}" \
            --process_reward_weight_k0 "${process_reward_weight_k0}" \
            --process_reward_weight_k1 "${process_reward_weight_k1}" \
            --process_reward_weight_k2 "${process_reward_weight_k2}" \
            --evaluating_epoch_freq "${evaluating_epoch_freq}" \
            --logging_epoch_freq "${logging_epoch_freq}" \
            --saving_epoch_freq "${saving_epoch_freq}" \
            --evaluating_step_freq "${evaluating_step_freq}" \
            --logging_step_freq "${logging_step_freq}" \
            --saving_step_freq "${saving_step_freq}" \
            --seed "${seed}" \
            --max_input_length "${max_input_length}" \
            --max_generate_max_new_tokens "${max_generate_max_new_tokens}" \
            --adv_whitening "${adv_whitening}" \
            --keep_num_ckpt "${keep_num_ckpt}" \
            1> >(tee "${model_dir}"/"${exp_name}".log) \
            2> >(tee "${model_dir}"/"${exp_name}".err >&2)
