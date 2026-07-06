import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rule 3: semantic completeness and control-flow integrity filter")
    parser.add_argument("--input", "-i", default="./input", help="Input directory or JSON file")
    parser.add_argument("--output", "-o", default="./output/rule3_semantic_integrity", help="Output directory")
    return parser.parse_args()


def iter_json_files(input_path: str) -> List[Path]:
    path = Path(input_path)
    if path.is_file() and path.suffix.lower() == ".json":
        return [path]
    if path.is_dir():
        return sorted(path.glob("*.json"))
    raise FileNotFoundError(f"Input path not found: {input_path}")


def normalize_code(sample: Dict[str, Any]) -> str:
    for key in ("func_before", "func", "code"):
        value = sample.get(key)
        if isinstance(value, str):
            return value
    return ""


def has_semantic_integrity(code: str) -> bool:
    if not code or not isinstance(code, str):
        return False

    lines = [line for line in code.splitlines() if line.strip()]
    if len(lines) < 5:
        return False

    if "{" not in code or "}" not in code:
        return False

    has_control_flow = bool(re.search(r"\b(if|for|while|switch|goto)\b", code))
    has_error_handling = bool(re.search(r"\b(return\s+NULL|return\s+-|goto\s+\w+|error|fail)\b", code))
    has_resource_ops = bool(re.search(r"\b(malloc|calloc|free|new|delete|open|close|lock|unlock)\b", code))

    return has_control_flow or has_error_handling or has_resource_ops


def process_file(input_path: Path, output_dir: Path) -> Tuple[int, int]:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    kept: Dict[str, Any] = {}
    total = 0
    kept_count = 0

    if isinstance(data, dict):
        for sample_id, sample in data.items():
            total += 1
            if isinstance(sample, dict) and has_semantic_integrity(normalize_code(sample)):
                kept[sample_id] = sample
                kept_count += 1
    elif isinstance(data, list):
        for idx, sample in enumerate(data):
            total += 1
            if isinstance(sample, dict) and has_semantic_integrity(normalize_code(sample)):
                kept[str(idx)] = sample
                kept_count += 1
    else:
        raise ValueError("Input JSON must be a dict or list")

    output_path = output_dir / input_path.name
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)

    return total, kept_count


def main() -> None:
    args = parse_args()
    input_path = args.input
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = iter_json_files(input_path)
    total = 0
    kept_total = 0

    for file_path in files:
        file_total, file_kept = process_file(file_path, output_dir)
        total += file_total
        kept_total += file_kept
        print(f"[OK] {file_path.name}: {file_total} -> {file_kept}")

    print("=" * 60)
    print("Rule 3 completed")
    print(f"Input samples: {total}")
    print(f"Retained samples: {kept_total}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
