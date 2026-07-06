# RDVulD

RDVulD is a reward-driven large language model framework for vulnerability detection and reasoning explanation. It combines reasoning-annotated vulnerability data construction, supervised warm-up, and reinforced fine-tuning with task-specific rewards.

The repository contains the code and data used to construct VDCoT, train RDVulD, and evaluate the trained model on vulnerability detection datasets.

## Repository Structure

```text
.
+-- Dataset construction/
|   +-- Data preprocessing/
|   +-- Constructing reasoning/
|   +-- README.md
+-- Reinforced Fine-Tuning/
|   +-- warm-up/
|   +-- RL/
|   +-- README.md
+-- Inference/
|   +-- inference.py
+-- data/
|   +-- VDCoT/
|   +-- devign/
|   +-- reveal/
+-- environment.yml
+-- requirements.txt
```

## Overview

The full RDVulD pipeline has three main stages:

1. **Dataset construction**
   - Clean BigVul-based function-level samples with three heuristic rules.
   - Generate reasoning explanation text for each sample.
   - Validate reasoning quality.
   - Extract K0/K1/K2 keywords for process structure-aware rewards.

2. **Training**
   - Run supervised fine-tuning as a warm-up stage.
   - Run reinforced fine-tuning with PPO-style optimization.
   - Use asymmetric correctness reward, process structure-aware reward, and semantic consistency reward.

3. **Inference**
   - Load the trained base model and optional LoRA adapter.
   - Generate vulnerability reasoning explanations and final binary labels.
   - Compute Accuracy, Precision, Recall, and F1.

## Environment

You can create the environment with Conda:

```bash
conda env create -f environment.yml
conda activate vulrft
```

Or install Python dependencies with pip:

```bash
pip install -r requirements.txt
```

The main dependencies include:

- `torch`
- `transformers`
- `datasets`
- `peft`
- `trl`
- `accelerate`
- `sentence-transformers`
- `scikit-learn`
- `openai`

## Data

The `data/` folder contains dataset files used by the released code:

- `data/VDCoT/`: reasoning-annotated vulnerability detection data.
- `data/devign/`: Devign test split used for evaluation.
- `data/reveal/`: ReVeal test split used for evaluation.

The expected training sample format is:

```json
{
  "id": "1",
  "func": "int example(...) { ... }",
  "target": 1,
  "answers_cot": "Step 1: ...\nConclusion: ...\nTherefore, the target is: 1",
  "kws": {
    "k0_kws": ["..."],
    "k1_kws": ["..."],
    "k2_kws": ["..."]
  }
}
```

## Dataset Construction

The dataset construction module is located in:

```text
Dataset construction/
```

It includes:

- three preprocessing scripts for semantic filtering, token-length filtering, and semantic completeness checking;
- initial reasoning generation scripts;
- reasoning validation scripts;
- vulnerable-line keyword extraction for K0;
- safe-code keyword prompt for non-vulnerable functions;
- CodeBadger-based K1/K2 dependency keyword extraction notes.

See the detailed documentation:

```text
Dataset construction/README.md
```

## Training

The training module is located in:

```text
Reinforced Fine-Tuning/
```

RDVulD uses a two-stage training procedure.

### Warm-up SFT

```bash
cd "Reinforced Fine-Tuning/warm-up"
bash sft.sh
```

The warm-up stage teaches the model to follow the vulnerability reasoning format and produce the final binary target.

### Reinforced Fine-Tuning

```bash
cd "Reinforced Fine-Tuning/RL"
bash RFT.sh
```

The RFT stage applies PPO-style optimization with:

- asymmetric correctness reward;
- process structure-aware reward based on K0/K1/K2 keywords;
- semantic consistency reward based on `sentence-transformers/all-mpnet-base-v2`.

See the detailed documentation:

```text
Reinforced Fine-Tuning/README.md
```

## Inference

The inference script is located in:

```text
Inference/inference.py
```

Example:

```bash
python Inference/inference.py \
  --base_model_path /path/to/base/model \
  --peft_model_name_or_path /path/to/lora/adapter \
  --tokenizer_name_or_path /path/to/tokenizer \
  --test_file data/devign/devign-test.json \
  --output_dir outputs/devign
```

The script saves detailed predictions and aggregate metrics under the output directory.

## External Tools and Models

- CodeBadger was used to extract dependency keywords for K1 and K2.
  - Repository: <https://github.com/Lekssays/codebadger.git>
  - Version used: `0.3.0-beta`
- Semantic similarity reward uses:
  - <https://huggingface.co/sentence-transformers/all-mpnet-base-v2>

## Notes

- Run warm-up SFT before RFT.
- Update model and tokenizer paths in the shell scripts before training.
- The released scripts assume the final predicted label appears after `Therefore, the target is:`.
- Large pretrained models and generated checkpoints are not included in this repository.

## Citation

If you use this repository, please cite the RDVulD paper.
