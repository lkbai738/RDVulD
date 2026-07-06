# Reinforced Fine-Tuning Training

This folder contains the training code for the RDVulD reinforced fine-tuning stage. The training pipeline follows the two-stage design described in the paper:

1. **Warm-up supervised fine-tuning (SFT)** initializes the policy model with vulnerability reasoning annotations.
2. **Reinforced fine-tuning (RFT)** further optimizes the model with PPO-style policy learning and multi-dimensional rewards.

The goal is to improve both vulnerability detection accuracy and the quality of generated reasoning explanation text.

## Folder Structure

- `warm-up/`: supervised fine-tuning scripts used before reinforcement learning.
  - `sft_train_memory_down.py`: main SFT training script.
  - `_template.sh`: shared SFT launch template and default hyperparameters.
  - `sft.sh`: example SFT launch script.
- `rft_train.py`: main RFT training script.
- `RFT.sh`: example RFT launch script.
- `parameter.sh`: shared RFT launch template and default hyperparameters.
- `prompt_constants.py`: prompt constants used to build model inputs and parse target labels.
- `process_rewards.py`: process structure-aware reward implementation based on K0/K1/K2 keyword matching.
- `process_reward_map.py`: maps step-level process rewards to token-level rewards.
- `codebert_similarity.py`: semantic similarity reward implementation based on Sentence Transformers.

## Training Pipeline

### Stage 1: Warm-up SFT

The warm-up stage trains the model with supervised learning before reinforcement learning. It uses labeled vulnerability detection samples with reasoning explanations.

The SFT script:

1. Loads `train.json` and `test.json`.
2. Builds chat-style inputs from the function code and reasoning annotation.
3. Uses the assistant response as the supervised target.
4. Masks prompt tokens with `-100`, so the loss is computed only on the assistant reasoning and final target.
5. Fine-tunes the base causal language model with LoRA.
6. Evaluates generated outputs by parsing the final vulnerability label and computing Accuracy, Precision, Recall, and F1.

Example:

```bash
cd "Reinforced Fine-Tuning/train/warm-up"
bash sft.sh
```

### Stage 2: Reinforced Fine-Tuning

The RFT stage starts from the warm-up model and optimizes it with PPO-style training. The policy model generates reasoning explanations and final labels. The generated output is scored by a composite reward function, and the reward signal is used to update the policy model.

The main script is `rft_train.py`. It performs:

1. Dataset loading and prompt construction.
2. Rollout generation from the policy model.
3. Reward computation.
4. KL penalty computation against a reference model.
5. Generalized Advantage Estimation (GAE).
6. PPO clipped policy loss and value loss optimization.
7. Periodic evaluation and checkpoint saving.

Example:

```bash
cd "Reinforced Fine-Tuning/train"
bash RFT.sh
```

## Reward Design

RDVulD uses three reward components during RFT.

### 1. Asymmetric Correctness Reward

The correctness reward supervises the final binary vulnerability label. It is asymmetric because false negatives are more harmful than false positives in vulnerability detection.

The implementation in `rft_train.py` uses:

- true positive: `+1.0`
- true negative: `+0.5`
- false positive: `-0.2`
- false negative: `-1.0`

### 2. Process Structure-Aware Reward

`process_rewards.py` implements the process structure-aware reward. It evaluates whether the generated reasoning steps mention code identifiers that are structurally related to the vulnerability.

The input keyword groups are:

- `k0_kws`: keywords from the vulnerable line.
- `k1_kws`: keywords from first-level dependency lines.
- `k2_kws`: keywords from second-level dependency lines.

The default keyword weights are:

- K0: `0.5`
- K1: `0.3`
- K2: `0.2`

The module extracts identifiers, function calls, pointer member accesses, struct member accesses, and array accesses from each reasoning step, then scores each step by matching the extracted keywords against K0/K1/K2.

`process_reward_map.py` maps these step-level scores to token-level rewards. It primarily uses `Step N:` and `Conclusion:` markers to estimate the generated token span for each reasoning step, with a uniform fallback strategy if text-based mapping fails.

### 3. Semantic Consistency Reward

`codebert_similarity.py` implements the semantic consistency reward. Despite the filename, the current implementation uses Sentence Transformers with:

<https://huggingface.co/sentence-transformers/all-mpnet-base-v2>

Long reasoning texts are encoded with sliding-window chunking and mean pooling. The reward is the cosine similarity between the generated reasoning and the reference reasoning annotation.

## PPO Optimization

During rollout, `rft_train.py` combines the rewards as:

```text
total_reward =
  correctness_coef * correctness_reward
  + process_coef * process_reward
  + semantic_coef * semantic_reward
```

The default coefficients in `parameter.sh` are:

- `correctness_coef=1.0`
- `process_coef=0.5`
- `semantic_coef=0.3`

The process reward is assigned across the generated reasoning tokens. The correctness and semantic rewards are added near the end of the generated response. A KL penalty is then computed against the reference model:

```text
reward = score_reward + kl_coef * kl_reward
```

The script uses GAE with `gamma` and `lam`, then optimizes the policy with PPO clipped policy loss and value loss.

## Data Format

The RFT dataset should be a JSON list. Each sample should contain fields similar to:

```json
{
  "id": "1",
  "func": "int example(...) { ... }",
  "target": 1,
  "answers_cot": "Step 1: ...\nConclusion: ...\nTherefore, the target is: 1",
  "kws": {
    "k0_kws": ["buffer", "memcpy"],
    "k1_kws": ["len", "size"],
    "k2_kws": ["input", "offset"]
  }
}
```

Field meanings:

- `id`: sample identifier. The current collate function expects it to be convertible to an integer.
- `func`: function-level C/C++ source code.
- `target`: binary label, where `1` means vulnerable and `0` means non-vulnerable.
- `answers_cot`: reference reasoning explanation text.
- `kws`: keyword groups used by the process structure-aware reward.

## Running RFT

`RFT.sh` is the experiment-level entry point. It sets the required paths and calls `parameter.sh`.

Before running, update the paths in `RFT.sh`:

```bash
exp_name="result"
train_file="../data/train.json"
test_file="../data/test.json"
model_name_or_path="../models/xxx"
ref_model_name_or_path="../models/xxx"
tokenizer_name_or_path="../tokenizer"
n_epochs="10"
kl_coef="0.5"
```

Then run:

```bash
bash RFT.sh
```

`parameter.sh` contains the default training hyperparameters, including PPO settings, reward coefficients, KL coefficient, generation length, and logging frequency.

## Outputs

The training scripts write outputs under `model_dir` / `log_output_dir`, including:

- model checkpoints
- `training_logs.json`
- `training_logs.jsonl`
- `validation_metrics.json`
- `best_metrics.json`
- `eval_results_*.json`
- `training_curves.png`

## Notes

- Run warm-up SFT before RFT. The RFT stage assumes the policy model already has basic reasoning and output-format ability.
- The reference model is used for KL control and should match the policy initialization closely.
- The tokenizer must be compatible with the chat template used by `rft_train.py`.
- The current implementation assumes outputs contain the final label after `Therefore, the target is:`.
- The semantic reward model is `sentence-transformers/all-mpnet-base-v2`, not CodeBERT, although the implementation file is currently named `codebert_similarity.py`.
