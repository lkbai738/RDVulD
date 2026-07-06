# Dataset construction

This folder contains the complete data construction pipeline for VDCoT, including preprocessing and reasoning annotation stages.

## Folder structure

- `Data preprocessing/`: preprocessing scripts that implement the three heuristic data cleaning rules described in the paper.
- `Constructing reasoning/`: reasoning generation, validation, and keyword extraction scripts for producing VDCoT reasoning annotations and PSAR-related keyword fields.

## Data preprocessing

The preprocessing stage extracts high-quality samples from the BigVul dataset using three rules:

1. **Rule 1: Code semantic filtering**
   - Script: `Data preprocessing/01_rule1_semantic_filter.py`
   - Purpose: remove samples that are semantically unrelated to vulnerability analysis, such as constants, configuration-only code, logging/debugging functions, and other noisy fragments. It also filters out samples with missing vulnerability label information such as CWE or CVE.

2. **Rule 2: Function length constraint**
   - Script: `Data preprocessing/02_rule2_token_length_limit.py`
   - Purpose: keep only functions whose token length does not exceed 2048, reducing input length pressure on large language models and limiting irrelevant context.

3. **Rule 3: Semantic completeness check**
   - Script: `Data preprocessing/03_rule3_semantic_integrity.py`
   - Purpose: retain functions with complete logic and clear structure, especially those with control-flow or error-handling semantics, while removing incomplete or overly fragmented code snippets.

### Preprocessing example

```bash
python "Data preprocessing/01_rule1_semantic_filter.py" --input ./input --output ./output/rule1
python "Data preprocessing/02_rule2_token_length_limit.py" --input ./output/rule1 --output ./output/rule2 --max-tokens 2048
python "Data preprocessing/03_rule3_semantic_integrity.py" --input ./output/rule2 --output ./output/rule3
```

## Reasoning annotation

The reasoning stage consists of three steps:

### Stage 1: Initial reasoning generation
- Script: `Constructing reasoning/generate_initial_reasoning.py`
- Prompts: `Constructing reasoning/initial_reasoning_prompts.py`

This stage uses an iterative prompt-based self-checking mechanism to generate initial Chain-of-Thought (CoT) reasoning annotations for preprocessed code samples. It includes:

1. Initial CoT generation from function code and vulnerability label.
2. Few-shot structural consistency refinement.
3. Optional semantic correction using CWE ID and vulnerability description for vulnerable samples.
4. Finalization to ensure the output matches the target label.

### Stage 2: Reasoning quality validation
- Script: `Constructing reasoning/validate_reasoning_quality.py`
- Prompts: `Constructing reasoning/validate_reasoning_prompts.py`

This stage validates Stage 1 CoT outputs using a higher-order verification model. It performs:

1. Semantic consistency verification: check whether each reasoning step corresponds to a concrete code statement and whether the reasoning logic matches the function semantics.
2. Security semantic matching: for vulnerable samples, verify CWE alignment and whether the reasoning explicitly identifies the key vulnerability pattern; for safe samples, verify that the reasoning provides a reasonable security assessment.
3. Final validation decision: mark the reasoning as valid or invalid without modifying the original vulnerability labels.

### Reasoning example

Stage 1:
```bash
python "Constructing reasoning/generate_initial_reasoning.py" --input ./input.json --output ./output.json --api-key-env DEESEEK_API_KEY
```

Stage 2:
```bash
python "Constructing reasoning/validate_reasoning_quality.py" --input ./output.json --output ./validated_output.json --api-key-env DEESEEK_API_KEY
```

### Stage 3: Keyword extraction for PSAR

This stage constructs the keyword fields used by the process structure-aware reward (PSAR) described in the paper.

#### Vulnerable samples: K0 keywords
- Script: `Constructing reasoning/vul_keywords-generate.py`
- Prompt: `Constructing reasoning/vulprompt_keywords.py`

For vulnerable samples, the script compares the vulnerable function version (`func_before`) with the fixed version (`func_after`) and uses the changed lines (`lines_before` and `lines_after`) to identify the vulnerable line in the original function. The extracted vulnerable line and its identifiers form `k0`.

Example:

```bash
python "Constructing reasoning/vul_keywords-generate.py" --input ./validated_output.json --output ./vul_k0.json --api-key-env OPENAI_API_KEY
```

#### Non-vulnerable samples: safe-code keywords
- Prompt: `Constructing reasoning/nonvulprompt_keywords2.py`

For non-vulnerable samples, this prompt is used to extract key lines and identifiers that reflect secure programming practices, such as input validation, boundary checks, resource management, error handling, and safe API usage. These keywords provide safe-code references for the reasoning construction and reward design.

#### Dependency keywords: K1 and K2

For vulnerable samples, we used CodeBadger to analyze the C/C++ function with Joern-based Code Property Graphs (CPGs). Starting from the vulnerable line identified as `k0`, CodeBadger was used to obtain dependency-related code lines through backward program slicing and variable/data dependency analysis. Keywords extracted from the first-level dependency lines are recorded as `k1`, and keywords extracted from the second-level dependency lines are recorded as `k2`.

CodeBadger repository: <https://github.com/Lekssays/codebadger.git>

Version used in this work: `0.3.0-beta`

## Notes

- `Data preprocessing/` contains only preprocessing scripts and does not include CoT or reasoning-specific logic.
- `Constructing reasoning/` contains the reasoning generation, validation, and keyword extraction pipeline.
- `k0` denotes the vulnerable line keywords for vulnerable samples. For non-vulnerable samples, the safe-code keyword prompt extracts security-relevant lines and identifiers from confirmed safe functions.
- `k1` and `k2` denote first-level and second-level dependency keywords extracted with CodeBadger from the CPG-based dependency context of the vulnerable line.
- The root `README.md` is the single documentation file for the `Dataset construction` folder.
