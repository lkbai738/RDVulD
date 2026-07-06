import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rule 1: semantic filtering for BigVul-based vulnerability data")
    parser.add_argument("--input", "-i", default="./input", help="Input directory or JSON file")
    parser.add_argument("--output", "-o", default="./output/rule1_semantic_filter", help="Output directory")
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


def has_meaningful_logic(code: str) -> bool:
    if not code or not isinstance(code, str):
        return False

    text = code.lower()
    if not re.search(r"\b(if|for|while|switch|return|goto|malloc|free|new|delete|open|close|lock|unlock)\b", text):
        return False

    noise_patterns = [
        r"\bprintk\b",
        r"\bprintf\b",
        r"\blog\b",
        r"\bdebug\b",
        r"\btrace\b",
        r"\bwidget\b",
        r"\bbutton\b",
        r"\blayout\b",
        r"\bconfig\b",
        r"\bconst\b",
    ]
    if re.search(r"\b(def|enum|struct|typedef)\b", text):
        return False
    if re.search(r"\b(static|const|int|char|float|double)\b", text) and len(code.splitlines()) <= 3:
        return False
    if any(re.search(p, text) for p in noise_patterns) and len(code.splitlines()) <= 4:
        return False
    return True


def has_required_labels(sample: Dict[str, Any]) -> bool:
    cwe = sample.get("CWE ID") or sample.get("CWE_ID") or sample.get("cwe") or ""
    cve = sample.get("CVE") or sample.get("CVE ID") or sample.get("CVE_ID") or sample.get("cve_id") or ""
    return bool(str(cwe).strip()) and bool(str(cve).strip())


def keep_sample(sample: Dict[str, Any]) -> bool:
    code = normalize_code(sample)
    if not has_meaningful_logic(code):
        return False
    return has_required_labels(sample)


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
            if isinstance(sample, dict) and keep_sample(sample):
                kept[sample_id] = sample
                kept_count += 1
    elif isinstance(data, list):
        for idx, sample in enumerate(data):
            total += 1
            if isinstance(sample, dict) and keep_sample(sample):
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
    print("Rule 1 completed")
    print(f"Input samples: {total}")
    print(f"Retained samples: {kept_total}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
