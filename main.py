#!/usr/bin/env python3
import os
import re
import time
import json
import fnmatch
import requests
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

MODELS_API_URL = "https://models.dev/api.json"
CACHE_FILE = Path("reports/models_cache.json")
CACHE_TTL = 86400


def fetch_models_registry():
    if CACHE_FILE.exists():
        age = time.time() - CACHE_FILE.stat().st_mtime
        if age < CACHE_TTL:
            with open(CACHE_FILE) as f:
                return json.load(f)
    try:
        resp = requests.get(MODELS_API_URL, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        os.makedirs(CACHE_FILE.parent, exist_ok=True)
        with open(CACHE_FILE, 'w') as f:
            json.dump(data, f)
        return data
    except Exception as e:
        import sys
        print(f"[warn] registry fetch failed: {e}", file=sys.stderr)
        if CACHE_FILE.exists():
            with open(CACHE_FILE) as f:
                return json.load(f)
        return {}


def build_model_lookup(registry):
    lookup = {}
    for provider in registry.values():
        provider_models = provider.get("models", {})
        for model_id, meta in provider_models.items():
            ctx = meta.get("limit", {}).get("context")
            reasoning = meta.get("reasoning")
            tool_call = meta.get("tool_call")
            temperature = meta.get("temperature")
            knowledge = meta.get("knowledge")
            open_weights = meta.get("open_weights")
            modalities = meta.get("modalities", {})
            name = meta.get("name", model_id)
            if model_id not in lookup:
                lookup[model_id] = {
                    "context_window": ctx,
                    "reasoning": reasoning,
                    "tool_call": tool_call,
                    "temperature": temperature,
                    "knowledge": knowledge,
                    "open_weights": open_weights,
                    "modalities": modalities,
                    "name": name,
                }
            lowered = model_id.lower()
            lookup[lowered] = lookup[model_id]
    return lookup


def normalize_model_id(model_id):
    s = model_id.strip()
    prefixes = [
        r'^groq/',
        r'^nvidia/',
        r'^ocg/',
        r'^glm-cn/',
        r'^cf/@cf/',
        r'^cf/',
    ]
    for p in prefixes:
        s = re.sub(p, '', s, count=1)
    return s


def get_model_metadata(model_id, lookup):
    nid = normalize_model_id(model_id)
    candidates = [model_id, nid, nid.lower(), nid.replace("-", "").lower()]

    for key in candidates:
        if key in lookup:
            meta = lookup[key]
            return {
                "context_window": meta.get("context_window"),
                "reasoning": meta.get("reasoning"),
                "tool_call": meta.get("tool_call"),
                "temperature": meta.get("temperature"),
                "knowledge": meta.get("knowledge"),
                "open_weights": meta.get("open_weights"),
                "modalities": meta.get("modalities"),
                "name": meta.get("name"),
            }

    for lookup_id, meta in lookup.items():
        ln = normalize_model_id(lookup_id).lower().replace("-", "").replace("/", "")
        cn = nid.lower().replace("-", "").replace("/", "")
        if len(cn) >= 4 and (cn in ln or ln in cn):
            return {
                "context_window": meta.get("context_window"),
                "reasoning": meta.get("reasoning"),
                "tool_call": meta.get("tool_call"),
                "temperature": meta.get("temperature"),
                "knowledge": meta.get("knowledge"),
                "open_weights": meta.get("open_weights"),
                "modalities": meta.get("modalities"),
                "name": meta.get("name"),
            }

    provider_map = {
        "groq": "llama",
        "nvidia": "nebius",
        "ocg": "hpc-ai",
    }
    parts = model_id.split("/")
    if len(parts) >= 2 and parts[0] in provider_map:
        provider = provider_map[parts[0]]
        base_name = "/".join(parts[1:])
        for lookup_id, meta in lookup.items():
            if base_name.lower() in lookup_id.lower() or lookup_id.lower() in base_name.lower():
                return {
                    "context_window": meta.get("context_window"),
                    "reasoning": meta.get("reasoning"),
                    "tool_call": meta.get("tool_call"),
                    "temperature": meta.get("temperature"),
                    "knowledge": meta.get("knowledge"),
                    "open_weights": meta.get("open_weights"),
                    "modalities": meta.get("modalities"),
                    "name": meta.get("name"),
                }

    return {
        "context_window": None,
        "reasoning": None,
        "tool_call": None,
        "temperature": None,
        "knowledge": None,
        "open_weights": None,
        "modalities": None,
        "name": None,
    }

load_dotenv()

API_BASE_URL = os.getenv('API_BASE_URL', 'http://192.168.0.203:20128/v1')
API_KEY = os.getenv('API_KEY', '')
TEST_PROMPT = os.getenv('TEST_PROMPT', 'Write a Python function to calculate fibonacci numbers')
TEST_TIMEOUT = int(os.getenv('TEST_TIMEOUT', '10'))
TEST_DELAY = float(os.getenv('TEST_DELAY', '1'))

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


def test_model(model_name, prompt, lookup):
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

    def build_result(model_name, success, extra=None):
        meta = get_model_metadata(model_name, lookup)
        result = {
            "model": model_name,
            "success": success,
            "context_window": meta.get("context_window"),
            "reasoning": meta.get("reasoning"),
            "tool_call": meta.get("tool_call"),
            "temperature": meta.get("temperature"),
            "knowledge": meta.get("knowledge"),
            "open_weights": meta.get("open_weights"),
            "modalities": meta.get("modalities"),
            "name": meta.get("name"),
        }
        if extra:
            result.update(extra)
        return result

    try:
        response = requests.post(url, json=payload, headers=headers, stream=True,
                                  timeout=(3.05, TEST_TIMEOUT))
        response.raise_for_status()

        for line in response.iter_lines():
            if time.perf_counter() - start_time > TEST_TIMEOUT:
                response.close()
                return build_result(model_name, False, {
                    "error": f"Timed out after {TEST_TIMEOUT}s"
                })

            if not line:
                continue

            line_str = line.decode('utf-8').strip()
            if not line_str:
                continue

            # Check for non-SSE JSON response that might contain error
            if not line_str.startswith('data: '):
                try:
                    data = json.loads(line_str)
                    if isinstance(data, dict) and 'error' in data:
                        err_detail = data['error']
                        err_msg = err_detail.get('message') if isinstance(err_detail, dict) else str(err_detail)
                        response.close()
                        return build_result(model_name, False, {
                            "error": f"API Error: {err_msg}"
                        })
                except json.JSONDecodeError:
                    pass

            if line_str.startswith('data: '):
                data_str = line_str[6:].strip()
                if data_str == '[DONE]':
                    break

                try:
                    data = json.loads(data_str)
                    if isinstance(data, dict) and 'error' in data:
                        err_detail = data['error']
                        err_msg = err_detail.get('message') if isinstance(err_detail, dict) else str(err_detail)
                        response.close()
                        return build_result(model_name, False, {
                            "error": f"API Error: {err_msg}"
                        })

                    if isinstance(data, dict) and 'choices' in data and len(data['choices']) > 0:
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

        if not response_text.strip():
            return build_result(model_name, False, {
                "error": "Empty response received"
            })

        return build_result(model_name, True, {
            "ttft": ttft,
            "total_latency": total_latency,
            "tokens": total_tokens,
            "response_preview": response_text[:100]
        })

    except requests.exceptions.ReadTimeout:
        return build_result(model_name, False, {
            "error": f"Timed out after {TEST_TIMEOUT}s"
        })
    except Exception as e:
        return build_result(model_name, False, {
            "error": str(e)
        })


def main():
    print("Fetching model registry from models.dev...", end=" ", flush=True)
    registry = fetch_models_registry()
    lookup = build_model_lookup(registry)
    print(f"loaded {len(lookup)} model entries")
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
        result = test_model(model, TEST_PROMPT, lookup)
        results.append(result)

        if result['success']:
            ttft_ms = result['ttft'] * 1000 if result['ttft'] else 0
            ctx = result.get('context_window')
            rw = result.get('reasoning')
            rw_str = "yes" if rw is True else "no" if rw is False else "?"
            tc = result.get('tool_call')
            tc_str = "yes" if tc is True else "no" if tc is False else "?"
            ow = result.get('open_weights')
            ow_str = "open" if ow is True else "prop" if ow is False else "?"
            print(f"✓ TTFT: {ttft_ms:.0f}ms, Total: {result['total_latency']:.2f}s, Tokens: {result['tokens']}  ctx:{ctx or '?'} reasoning:{rw_str} tools:{tc_str} weights:{ow_str}")
        else:
            print(f"✗ Error: {result['error']}")
        time.sleep(TEST_DELAY)

    results.sort(key=lambda r: (
        not r.get('success', False),
        r.get('ttft') if r.get('ttft') is not None else float('inf')
    ))

    os.makedirs('reports', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = f"reports/benchmark_{timestamp}.json"

    success_results = [r for r in results if r['success']]
    failed_results = [r for r in results if not r['success']]
    
    success_reasoning = [r for r in success_results if r.get('reasoning') is True]
    success_non_reasoning = [r for r in success_results if r.get('reasoning') is not True]

    with open(report_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "api_base_url": API_BASE_URL,
            "prompt": TEST_PROMPT,
            "results": results,
            "success": {
                "reasoning": success_reasoning,
                "non_reasoning": success_non_reasoning,
                "non-reasoning": success_non_reasoning
            },
            "failed": failed_results,
            "successful_models": [r['model'] for r in success_results],
            "failed_models": [r['model'] for r in failed_results],
        }, f, indent=2)

    print(f"\n{'='*125}")
    print(f"RANKED RESULTS")
    print(f"{'='*125}")
    print(f"{'Rank':<4} {'Model':<45} {'TTFT':<8} {'Total':<8} {'Tok':<5} {'Ctx':<7} {'Reason':<7} {'Tools':<6} {'Weights':<8} {'Temp':<5} {'Know':<7} {'Name':<30}")
    print(f"{'-'*125}")
    for i, r in enumerate(results, 1):
        if r['success']:
            ttft_ms = r['ttft'] * 1000 if r['ttft'] else 0
            ctx = r.get('context_window', '?')
            rw = r.get('reasoning')
            rw_str = "yes" if rw is True else "no" if rw is False else "?"
            tc = r.get('tool_call')
            tc_str = "yes" if tc is True else "no" if tc is False else "?"
            ow = r.get('open_weights')
            ow_str = "open" if ow is True else "prop" if ow is False else "?"
            temp = r.get('temperature')
            temp_str = "yes" if temp is True else "no" if temp is False else "?"
            know = r.get('knowledge', '') or ''
            name = r.get('name', '') or ''
            print(f"{i:<4} {r['model']:<45} {ttft_ms:>6.0f}ms {r['total_latency']:>6.2f}s {r['tokens']:>5} {str(ctx):>7} {rw_str:<7} {tc_str:<6} {ow_str:<8} {temp_str:<5} {know:<7} {name:<30}")
        else:
            print(f"{i:<4} {r['model']:<45} {'✗':>8} {r['error']}")
    print(f"{'='*125}")
    print(f"\nReport saved: {report_file}")


if __name__ == "__main__":
    main()
