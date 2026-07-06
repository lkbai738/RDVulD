import argparse
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from openai import OpenAI
from tqdm import tqdm

from vulprompt_keywords import PROMPT_VUL_LINE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Extract vulnerability keywords from code change samples using a chat model.'
    )
    parser.add_argument('--input', '-i', required=True, help='Input JSON file with code change samples')
    parser.add_argument('--output', '-o', required=True, help='Output JSON file path')
    parser.add_argument('--model', default='deepseek-chat', help='Chat model name')
    parser.add_argument('--base-url', default=None, help='Optional API base URL for the OpenAI-compatible client')
    parser.add_argument('--api-key-env', default='OPENAI_API_KEY', help='Environment variable name for the API key')
    parser.add_argument('--save-every', type=int, default=50, help='Save progress every N processed samples')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite output file instead of resuming')
    parser.add_argument('--log-path', default=None, help='Optional log file path')
    return parser.parse_args()


def create_client(api_key: str, base_url: Optional[str] = None) -> OpenAI:
    if not api_key:
        raise ValueError('API key is required. Set the environment variable specified by --api-key-env.')
    return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)


def send_prompt(client: OpenAI, messages: List[Dict[str, str]], model: str) -> str:
    response = client.chat.completions.create(model=model, messages=messages, stream=False)
    return response.choices[0].message.content.strip()


def clean_keywords(keywords: List[str]) -> List[str]:
    cleaned: List[str] = []
    for kw in keywords:
        kw = kw.replace('\n', ' ').strip()
        if kw:
            cleaned.append(kw)
    return list(dict.fromkeys(cleaned))


def parse_k0_output(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        if not text.startswith('{'):
            text = '{' + text.lstrip('{').rstrip('}') + '}'
        obj = json.loads(text)
        if isinstance(obj, dict) and 'k0' in obj and isinstance(obj['k0'], dict):
            keywords = obj['k0'].get('keywords', [])
            if isinstance(keywords, list):
                obj['k0']['keywords'] = clean_keywords(keywords)
        return obj
    except json.JSONDecodeError:
        code_match = re.search(r'"code"\s*:\s*"([\s\S]*?)"', text)
        kw_match = re.search(r'"keywords"\s*:\s*\[([\s\S]*?)\]', text)
        raw_keywords = re.findall(r'"(.*?)"', kw_match.group(1)) if kw_match else []
        return {
            'k0': {
                'code': code_match.group(1) if code_match else '',
                'keywords': clean_keywords(raw_keywords),
            }
        }


def extract_vul_line(
    client: OpenAI,
    model: str,
    func_before: str,
    func_after: str,
    lines_before: str,
    lines_after: str,
) -> Dict[str, Any]:
    messages = [
        {
            'role': 'user',
            'content': PROMPT_VUL_LINE.safe_substitute(
                func_before=func_before,
                func_after=func_after,
                lines_before=lines_before,
                lines_after=lines_after,
            ),
        }
    ]
    raw_output = send_prompt(client, messages, model)
    return parse_k0_output(raw_output)


def load_json_file(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json_file(data: Any, path: str) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def process_dataset(
    input_path: str,
    output_path: str,
    client: OpenAI,
    model: str,
    save_every: int = 50,
    log_path: Optional[str] = None,
    overwrite: bool = False,
) -> None:
    dataset = load_json_file(input_path)
    if not isinstance(dataset, dict):
        raise ValueError('Input JSON must be a dictionary keyed by sample IDs.')

    if overwrite and os.path.exists(output_path):
        os.remove(output_path)

    results: List[Dict[str, Any]] = []
    finished_ids = set()

    if os.path.exists(output_path):
        results = load_json_file(output_path)
        finished_ids = {item['id'] for item in results if isinstance(item, dict) and 'id' in item}

    total_count = len(dataset)
    processed_count = len(finished_ids)
    remaining_count = total_count - processed_count

    print(f'Input samples: {total_count}')
    print(f'Resuming completed: {processed_count}')
    print(f'Pending samples: {remaining_count}')

    log_path = log_path or output_path + '.log'
    with open(log_path, 'a', encoding='utf-8') as log:
        log.write(f'\n--- Start {datetime.now().isoformat()} ---\n')

        for sample_id, item in tqdm(dataset.items(), desc='Processing samples'):
            if sample_id in finished_ids:
                continue

            try:
                k0 = extract_vul_line(
                    client,
                    model,
                    item.get('func_before', ''),
                    item.get('func_after', ''),
                    item.get('lines_before', ''),
                    item.get('lines_after', ''),
                )

                results.append(
                    {
                        'id': sample_id,
                        'func_before': item.get('func_before', ''),
                        'func_after': item.get('func_after', ''),
                        'lines_before': item.get('lines_before', ''),
                        'lines_after': item.get('lines_after', ''),
                        'vul': item.get('vul', ''),
                        'k0': k0.get('k0', {'code': '', 'keywords': []}),
                        'answers_cot': item.get('answers_cot', ''),
                    }
                )

                processed_count += 1
                remaining_count = total_count - processed_count

                print(f'[GENERATED] id={sample_id} processed={processed_count}/{total_count} remaining={remaining_count}')
                log.write(f'[OK] id={sample_id}\n')
            except Exception as exc:
                log.write(f'[ERROR] id={sample_id} error={exc}\n')
                continue

            if processed_count % save_every == 0:
                save_json_file(results, output_path)

        save_json_file(results, output_path)
        log.write(f'--- Done {datetime.now().isoformat()} ---\n')

    print(f'Output saved to: {output_path}')
    print(f'Log saved to: {log_path}')


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    client = create_client(api_key, args.base_url)
    process_dataset(
        args.input,
        args.output,
        client,
        args.model,
        save_every=args.save_every,
        log_path=args.log_path,
        overwrite=args.overwrite,
    )


if __name__ == '__main__':
    main()
