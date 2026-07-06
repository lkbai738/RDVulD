#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Reinforced fine-tuning experiment configuration.
exp_name="${exp_name:-result}"
train_file="${train_file:-${SCRIPT_DIR}/../data/train.json}"
test_file="${test_file:-${SCRIPT_DIR}/../data/test.json}"
model_name_or_path="${model_name_or_path:-${SCRIPT_DIR}/../models/xxx}"
ref_model_name_or_path="${ref_model_name_or_path:-${SCRIPT_DIR}/../models/xxx}"
tokenizer_name_or_path="${tokenizer_name_or_path:-${SCRIPT_DIR}/../tokenizer}"
n_epochs="${n_epochs:-10}"
kl_coef="${kl_coef:-0.5}"

export exp_name train_file test_file model_name_or_path ref_model_name_or_path tokenizer_name_or_path n_epochs kl_coef

bash "${SCRIPT_DIR}/parameter.sh"
