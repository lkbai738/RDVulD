#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Warm-up supervised fine-tuning for policy initialization.
exp_name="${exp_name:-result}"
train_file="${train_file:-${SCRIPT_DIR}/../data/train.json}"
test_file="${test_file:-${SCRIPT_DIR}/../data/test.json}"
model_name_or_path="${model_name_or_path:-${SCRIPT_DIR}/../models/qwen2.5-coder-1.5b-instruct}"
tokenizer_name_or_path="${tokenizer_name_or_path:-${SCRIPT_DIR}/../models/qwen2.5-coder-1.5b-instruct}"
n_epochs="${n_epochs:-3}"

export exp_name train_file test_file model_name_or_path tokenizer_name_or_path n_epochs

bash "${SCRIPT_DIR}/_template.sh"
