import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

from openai import OpenAI

from initial_reasoning_prompts import PROMPT1, PROMPT2, PROMPT3, PROMPT4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate initial Chain-of-Thought reasoning annotations for preprocessed BigVul samples."
    )
    parser.add_argument("--input", "-i", required=True, help="Input JSON file containing preprocessed samples")
    parser.add_argument("--output", "-o", required=True, help="Output JSON file with generated answer_cot annotations")
    parser.add_argument("--model", default="deepseek-chat", help="Generation model name")
    parser.add_argument("--base-url", default="https://api.deepseek.com", help="DeepSeek API base URL")
    parser.add_argument(
        "--api-key-env",
        default="DEESEEK_API_KEY",
        help="Environment variable name storing the DeepSeek API key",
    )
    parser.add_argument("--save-every", type=int, default=100, help="Save checkpoint every N processed samples")
    return parser.parse_args()


def create_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("API key is required. Set it in the environment variable specified by --api-key-env.")
    return OpenAI(api_key=api_key, base_url=base_url)


def send_prompt(client: OpenAI, messages: List[Dict[str, str]], model: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=False,
    )
    return response.choices[0].message.content.strip()


def is_valid_cot(cot: str) -> bool:
    if not cot or not isinstance(cot, str):
        return False
    steps = sum(1 for line in cot.splitlines() if line.strip().lower().startswith("step"))
    return steps >= 2 and "target is" in cot.lower()


def generate_initial_cot(
    client: OpenAI,
    func: str,
    target: int,
    description: str,
    cwe_id: str,
    model: str,
) -> Tuple[str, str]:
    conversation: List[Dict[str, str]] = []

    conversation.append({
        "role": "user",
        "content": PROMPT1.safe_substitute(func=func, target=target),
    })
    answer_cot = send_prompt(client, conversation, model)
    conversation.append({"role": "assistant", "content": answer_cot})

    conversation.append({"role": "user", "content": PROMPT2.safe_substitute()})
    answer_cot = send_prompt(client, conversation, model)
    conversation.append({"role": "assistant", "content": answer_cot})

    if description.strip() and cwe_id.strip():
        conversation.append(
            {
                "role": "user",
                "content": PROMPT3.safe_substitute(description=description, cwe_id=cwe_id),
            }
        )
        answer_cot = send_prompt(client, conversation, model)
        conversation.append({"role": "assistant", "content": answer_cot})

    conversation.append({"role": "user", "content": PROMPT4.safe_substitute()})
    answer_cot = send_prompt(client, conversation, model)

    status = "valid" if is_valid_cot(answer_cot) else "invalid"
    return answer_cot, status


def get_last_finished_id_from_log(log_path: str) -> Any:
    if not os.path.exists(log_path):
        return None

    last_id = None
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if "[完成] ID=" in line:
                try:
                    last_id = line.split("ID=")[1].split()[0]
                except Exception:
                    continue
    return last_id


def find_start_index_by_id(dataset: List[Dict[str, Any]], last_id: Any) -> int:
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
        dataset = json.load(f)

    if not isinstance(dataset, list):
        raise ValueError("Input JSON must be a list of samples")

    last_finished_id = get_last_finished_id_from_log(log_path)
    start_index = (
        find_start_index_by_id(dataset, last_finished_id)
        if last_finished_id is not None
        else 0
    )

    print(f"Start index: {start_index}")

    with open(log_path, "a", encoding="utf-8") as log_file:
        log_file.write(f"\n--- Log start {datetime.now().isoformat()} ---\n")
        processed_count = 0

        for item in dataset[start_index:]:
            sample_id = item.get("id")
            if item.get("answers_cot", "").strip():
                continue

            func = item.get("func_before", "")
            target = int(item.get("vul", 0))
            description = item.get("Summary", "")
            cwe_id = item.get("CWE ID", "")

            try:
                cot, status = generate_initial_cot(client, func, target, description, cwe_id, model)
                item["answers_cot"] = cot
                log_file.write(f"[COMPLETED] ID={sample_id} Status={status}\n")
            except Exception as exc:
                log_file.write(f"[ERROR] ID={sample_id} Error={exc}\n")
                continue

            processed_count += 1
            if processed_count % save_every == 0:
                with open(output_path, "w", encoding="utf-8") as out_f:
                    json.dump(dataset, out_f, indent=2, ensure_ascii=False)
                log_file.write(f"[SAVE] Saved {len(dataset)} samples to {output_path}\n")

        with open(output_path, "w", encoding="utf-8") as out_f:
            json.dump(dataset, out_f, indent=2, ensure_ascii=False)
        log_file.write(f"\n✅ Completed, total {len(dataset)} samples. Output: {output_path}\n")
        log_file.write(f"--- Log end {datetime.now().isoformat()} ---\n")

    print(f"Completed. Output saved to {output_path}")
    print(f"Log path: {log_path}")


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    client = create_client(api_key, args.base_url)
    process_dataset(client, args.input, args.output, args.model, args.save_every)


if __name__ == "__main__":
    main()
