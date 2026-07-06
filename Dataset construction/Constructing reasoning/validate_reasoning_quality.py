import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List

from openai import OpenAI

from validate_reasoning_prompts import PROMPT1, PROMPT2, PROMPT3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Stage 1 reasoning annotations with semantic and security consistency checks."
    )
    parser.add_argument("--input", "-i", required=True, help="Input JSON file containing samples with initial answers_cot")
    parser.add_argument("--output", "-o", required=True, help="Output JSON file with validation results")
    parser.add_argument("--model", default="gpt-5.2", help="Verification model name")
    parser.add_argument("--base-url", default="https://api.deepseek.com", help="API base URL for the model service")
    parser.add_argument("--api-key-env", default="DEESEEK_API_KEY", help="Environment variable name for the API key")
    parser.add_argument("--save-every", type=int, default=50, help="Save checkpoint every N processed samples")
    return parser.parse_args()


def create_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("API key is required. Set the environment variable specified by --api-key-env.")
    return OpenAI(api_key=api_key, base_url=base_url)


def send_prompt(client: OpenAI, messages: List[Dict[str, str]], model: str) -> str:
    response = client.chat.completions.create(model=model, messages=messages, stream=False)
    return response.choices[0].message.content.strip()


def parse_validation_status(text: str) -> str:
    normalized = text.strip().lower()
    if "valid" in normalized and "invalid" not in normalized:
        return "valid"
    if "invalid" in normalized:
        return "invalid"
    return "unknown"


def validate_sample(
    client: OpenAI,
    func: str,
    target: int,
    summary: str,
    cwe_id: str,
    answer_cot: str,
    model: str,
) -> Dict[str, str]:
    conversation = [
        {
            "role": "user",
            "content": PROMPT1.safe_substitute(func=func, answer_cot=answer_cot),
        }
    ]
    response1 = send_prompt(client, conversation, model)
    conversation.append({"role": "assistant", "content": response1})

    conversation.append(
        {
            "role": "user",
            "content": PROMPT2.safe_substitute(target=target, summary=summary, cwe_id=cwe_id),
        }
    )
    response2 = send_prompt(client, conversation, model)
    conversation.append({"role": "assistant", "content": response2})

    conversation.append({"role": "user", "content": PROMPT3.safe_substitute(target=target)})
    final_response = send_prompt(client, conversation, model)

    status = parse_validation_status(final_response)
    return {
        "validation_semantic": response1,
        "validation_security": response2,
        "validation_final": final_response,
        "validation_status": status,
    }


def get_last_processed_id(log_path: str) -> Any:
    if not os.path.exists(log_path):
        return None

    last_id = None
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if "[COMPLETED] ID=" in line:
                try:
                    last_id = line.split("ID=")[1].split()[0]
                except Exception:
                    continue
    return last_id


def find_resume_index(dataset: List[Dict[str, Any]], last_id: Any) -> int:
    for idx, item in enumerate(dataset):
        if str(item.get("id")) == str(last_id):
            return idx + 1
    return 0


def process_dataset(
    client: OpenAI,
    input_path: str,
    output_path: str,
    model: str,
    save_every: int,
) -> None:
    log_path = output_path + ".log"

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of samples")

    start_index = 0
    last_id = get_last_processed_id(log_path)
    if last_id is not None:
        start_index = find_resume_index(data, last_id)
        print(f"Resuming from sample index {start_index} after ID={last_id}")
    else:
        print("Starting validation from the beginning")

    with open(log_path, "a", encoding="utf-8") as log_file:
        log_file.write(f"\n--- Log start {datetime.now().isoformat()} ---\n")
        processed_count = 0

        for item in data[start_index:]:
            sample_id = item.get("id")
            if item.get("validation_status") == "valid" or item.get("validation_status") == "invalid":
                continue
            if not item.get("answers_cot", "").strip():
                log_file.write(f"[SKIP] ID={sample_id} missing answers_cot\n")
                continue

            func = item.get("func_before", "")
            target = int(item.get("vul", 0))
            summary = item.get("Summary", "")
            cwe_id = item.get("CWE ID", "")
            answer_cot = item.get("answers_cot", "")

            try:
                validation = validate_sample(client, func, target, summary, cwe_id, answer_cot, model)
                item.update(validation)
                log_file.write(f"[COMPLETED] ID={sample_id} Status={validation['validation_status']}\n")
            except Exception as exc:
                log_file.write(f"[ERROR] ID={sample_id} Error={exc}\n")
                continue

            processed_count += 1
            if processed_count % save_every == 0:
                with open(output_path, "w", encoding="utf-8") as out_f:
                    json.dump(data, out_f, indent=2, ensure_ascii=False)
                log_file.write(f"[SAVE] Saved {len(data)} samples to {output_path}\n")

        with open(output_path, "w", encoding="utf-8") as out_f:
            json.dump(data, out_f, indent=2, ensure_ascii=False)
        log_file.write(f"\n✅ Completed validation for {len(data)} samples. Output: {output_path}\n")
        log_file.write(f"--- Log end {datetime.now().isoformat()} ---\n")

    print(f"Validation completed. Output saved to {output_path}")
    print(f"Log saved to {log_path}")


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    client = create_client(api_key, args.base_url)
    process_dataset(client, args.input, args.output, args.model, args.save_every)


if __name__ == "__main__":
    main()
