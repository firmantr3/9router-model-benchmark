#!/usr/bin/env python3
import os
import time
import json
import fnmatch
import requests
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv('API_BASE_URL', 'http://192.168.0.203:20128/v1')
API_KEY = os.getenv('API_KEY', '')
TEST_PROMPT = os.getenv('TEST_PROMPT', 'Write a Python function to calculate fibonacci numbers')
TEST_TIMEOUT = int(os.getenv('TEST_TIMEOUT', '10'))

MODELS = os.getenv('MODELS')
if MODELS:
    MODELS = [m.strip() for m in MODELS.split(',')]
else:
    MODELS = None

EXCLUDE_MODELS = os.getenv('EXCLUDE_MODELS', '')
EXCLUDE_MODELS = [m.strip() for m in EXCLUDE_MODELS.split(',') if m.strip()]


def get_headers():
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def fetch_models():
    url = f"{API_BASE_URL}/models"
    try:
        resp = requests.get(url, headers=get_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json()
        models = [m['id'] for m in data.get('data', []) if 'id' in m]
        return models
    except Exception as e:
        print(f"Could not fetch models: {e}")
        return []


def match_patterns(model, patterns):
    for pattern in patterns:
        if fnmatch.fnmatch(model, pattern):
            return True
    return False


def resolve_models(model_patterns):
    wildcard_patterns = [p for p in model_patterns if '*' in p]
    exact_patterns = [p for p in model_patterns if '*' not in p]

    if not wildcard_patterns:
        return model_patterns

    all_models = fetch_models()
    if not all_models:
        return exact_patterns

    matched = list(exact_patterns)
    for pattern in wildcard_patterns:
        for m in all_models:
            if fnmatch.fnmatch(m, pattern) and m not in matched:
                matched.append(m)
    return matched


def test_model(model_name, prompt):
    url = f"{API_BASE_URL}/chat/completions"

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": 500
    }

    headers = get_headers()

    start_time = time.perf_counter()
    ttft = None
    total_tokens = 0
    response_text = ""

    try:
        response = requests.post(url, json=payload, headers=headers, stream=True,
                                  timeout=(3.05, TEST_TIMEOUT))
        response.raise_for_status()

        for line in response.iter_lines():
            if time.perf_counter() - start_time > TEST_TIMEOUT:
                response.close()
                return {
                    "model": model_name,
                    "success": False,
                    "error": f"Timed out after {TEST_TIMEOUT}s"
                }

            if not line:
                continue

            line_str = line.decode('utf-8')
            if line_str.startswith('data: '):
                data_str = line_str[6:]
                if data_str == '[DONE]':
                    break

                try:
                    data = json.loads(data_str)

                    if 'choices' in data and len(data['choices']) > 0:
                        delta = data['choices'][0].get('delta') or {}
                        content = delta.get('content') or delta.get('text')
                        if content is not None and content != '':
                            if ttft is None:
                                ttft = time.perf_counter() - start_time
                            response_text += str(content)
                            total_tokens += 1
                except json.JSONDecodeError:
                    continue

        response.close()
        end_time = time.perf_counter()
        total_latency = end_time - start_time

        return {
            "model": model_name,
            "success": True,
            "ttft": ttft,
            "total_latency": total_latency,
            "tokens": total_tokens,
            "response_preview": response_text[:100]
        }

    except requests.exceptions.ReadTimeout:
        return {
            "model": model_name,
            "success": False,
            "error": f"Timed out after {TEST_TIMEOUT}s"
        }
    except Exception as e:
        return {
            "model": model_name,
            "success": False,
            "error": str(e)
        }


def main():
    models = MODELS

    if models is None:
        print(f"No MODELS env var set, fetching from {API_BASE_URL}/models...")
        models = fetch_models()
        if not models:
            print("No models found. Exiting.")
            return
        print(f"Found {len(models)} models\n")
    else:
        models = resolve_models(models)
        print(f"Resolved {len(models)} models from patterns\n")

    if EXCLUDE_MODELS:
        models = [m for m in models if not match_patterns(m, EXCLUDE_MODELS)]
        print(f"Excluded some models, {len(models)} remaining\n")

    print(f"Testing {len(models)} models against {API_BASE_URL}")
    print(f"Prompt: {TEST_PROMPT}\n")

    results = []

    for model in models:
        model = model.strip()
        print(f"Testing {model}...", end=" ", flush=True)
        result = test_model(model, TEST_PROMPT)
        results.append(result)

        if result['success']:
            ttft_ms = result['ttft'] * 1000 if result['ttft'] else 0
            print(f"✓ TTFT: {ttft_ms:.0f}ms, Total: {result['total_latency']:.2f}s, Tokens: {result['tokens']}")
        else:
            print(f"✗ Error: {result['error']}")

    results.sort(key=lambda r: (
        not r.get('success', False),
        r.get('ttft') if r.get('ttft') is not None else float('inf')
    ))

    os.makedirs('reports', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = f"reports/benchmark_{timestamp}.json"

    with open(report_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "api_base_url": API_BASE_URL,
            "prompt": TEST_PROMPT,
            "results": results
        }, f, indent=2)

    print(f"\n{'='*50}")
    print(f"RANKED RESULTS")
    print(f"{'='*50}")
    for i, r in enumerate(results, 1):
        if r['success']:
            ttft_ms = r['ttft'] * 1000 if r['ttft'] else 0
            print(f"{i}. {r['model']:40s} TTFT: {ttft_ms:>6.0f}ms  Total: {r['total_latency']:>6.2f}s  Tokens: {r['tokens']}")
        else:
            print(f"{i}. {r['model']:40s} ✗ {r['error']}")
    print(f"{'='*50}")
    print(f"\nReport saved: {report_file}")


if __name__ == "__main__":
    main()
