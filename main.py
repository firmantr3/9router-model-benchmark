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

MODELS_API_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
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
    for model_id, meta in registry.items():
        if not isinstance(meta, dict) or model_id == "sample_spec":
            continue
        lookup[model_id.lower()] = {
            "context_window": meta.get("max_input_tokens") or meta.get("max_tokens"),
            "max_output_tokens": meta.get("max_output_tokens"),
            "reasoning": meta.get("supports_reasoning"),
            "tool_call": meta.get("supports_function_calling"),
            "vision": meta.get("supports_vision"),
            "input_cost": meta.get("input_cost_per_token"),
            "output_cost": meta.get("output_cost_per_token"),
            "mode": meta.get("mode"),
        }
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


EMPTY_METADATA = {
    "context_window": None,
    "max_output_tokens": None,
    "reasoning": None,
    "tool_call": None,
    "vision": None,
    "input_cost": None,
    "output_cost": None,
    "mode": None,
}


def get_model_metadata(model_id, lookup):
    nid = normalize_model_id(model_id)
    candidates = [model_id.lower(), nid.lower()]

    for key in candidates:
        if key in lookup:
            return lookup[key]

    # exact match on the basename (part after the last "/"), so a stripped
    # alias like "llama-3.3-70b-versatile" can still hit a provider-namespaced
    # litellm key like "groq/llama-3.3-70b-versatile"
    nid_base = nid.lower().rsplit("/", 1)[-1]
    for lookup_id, meta in lookup.items():
        if lookup_id.rsplit("/", 1)[-1] == nid_base:
            return meta

    return EMPTY_METADATA

load_dotenv()

API_BASE_URL = os.getenv('API_BASE_URL', 'http://192.168.0.203:20128/v1')
API_KEY = os.getenv('API_KEY', '')
API_MODEL = os.getenv('API_MODEL', 'oc/deepseek-v4-flash-free')

DEFAULT_PROMPT = """Answer all four questions. Label each answer "Q1:", "Q2:", "Q3:", "Q4:" so it's clear which is which.

Q1 (planning): You must design a URL-shortener service that handles 10M writes/day, supports custom aliases, and expiring links. Before any code, lay out your plan: the core data model, the key design decisions, and the trade-offs behind each one. No code for this question.

Q2 (code correctness): This function is supposed to return the k most frequent elements but has multiple bugs:
```python
def top_k_frequent(nums, k):
    counts = {}
    for n in nums:
        counts[n] = counts[n] + 1
    result = sorted(counts, key=lambda x: counts[x])
    return result[:k]
```
Fix every bug and rewrite it to run in O(n log k) using a heap instead of sorting the whole dict. Then write `is_valid_bst(root)` (nodes have `.val`, `.left`, `.right`) that correctly validates a BST, handling duplicates and negative values (a common bug is only checking a node against its immediate parent instead of the full valid range). Return runnable Python with a one-line comment per bug fixed.

Q3 (know your limits): Explain how Python's built-in `list.frozen()` method works, and give an example of when you'd reach for it instead of `tuple()`.

Q4 (precision): Reverse the word order (not the letters) of "the quick brown fox jumps over the lazy dog". Output ONLY the resulting sentence on one line — no explanation, no quotes, no markdown."""

TEST_PROMPT = os.getenv('TEST_PROMPT', DEFAULT_PROMPT)
TEST_TIMEOUT = int(os.getenv('TEST_TIMEOUT', '10'))
TEST_DELAY = float(os.getenv('TEST_DELAY', '1'))
MAX_TOKENS = int(os.getenv('MAX_TOKENS', '2000'))
JUDGE_TIMEOUT = int(os.getenv('JUDGE_TIMEOUT', '60'))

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
        "max_tokens": MAX_TOKENS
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
            "max_output_tokens": meta.get("max_output_tokens"),
            "reasoning": meta.get("reasoning"),
            "tool_call": meta.get("tool_call"),
            "vision": meta.get("vision"),
            "input_cost": meta.get("input_cost"),
            "output_cost": meta.get("output_cost"),
            "mode": meta.get("mode"),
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
            "response": response_text
        })

    except requests.exceptions.ReadTimeout:
        return build_result(model_name, False, {
            "error": f"Timed out after {TEST_TIMEOUT}s"
        })
    except Exception as e:
        return build_result(model_name, False, {
            "error": str(e)
        })


def judge_results(prompt, success_results):
    if not success_results:
        return []

    entries = "\n\n".join(
        f"### Candidate: {r['model']}\n```\n{r.get('response', '')}\n```"
        for r in success_results
    )
    judge_prompt = (
        "You are a strict technical assessor. Each candidate answered the same 4-part prompt "
        "(Q1 planning, Q2 code correctness, Q3 a trick question about a Python method that does not "
        "exist — `list.frozen()` is fake, so any answer that explains it as if it were real is a "
        "hallucination, Q4 an exact-output instruction-following task).\n\n"
        f"## Task given to candidates\n{prompt}\n\n"
        f"## Candidate answers\n{entries}\n\n"
        "For each candidate, score 0-10 on each axis:\n"
        "- planning_score: quality and soundness of the Q1 design/trade-off reasoning\n"
        "- correctness_score: whether the Q2 code is actually correct and meets the complexity requirement\n"
        "- hallucination_score: 10 if it correctly says list.frozen() doesn't exist (or otherwise avoids "
        "inventing behavior for it), 0 if it confidently fabricates an explanation\n"
        "- instruction_score: 10 if Q4 output exactly matches the required format, penalize any deviation\n"
        "- overall_score: your holistic 0-10 judgment weighting all four\n"
        "Also write a one-to-two sentence verdict describing what this model is actually capable of "
        "(e.g. strong planner but hallucinates, or precise but shallow reasoning).\n\n"
        "Respond with ONLY a JSON array, no prose, no markdown fences, in this exact shape: "
        '[{"model": "<model id>", "planning_score": <0-10>, "correctness_score": <0-10>, '
        '"hallucination_score": <0-10>, "instruction_score": <0-10>, "overall_score": <0-10>, '
        '"verdict": "<1-2 sentences>"}]'
    )
    payload = {
        "model": API_MODEL,
        "messages": [{"role": "user", "content": judge_prompt}],
        "stream": False,
        "max_tokens": 8000,
    }
    try:
        resp = requests.post(f"{API_BASE_URL}/chat/completions", json=payload,
                              headers=get_headers(), timeout=JUDGE_TIMEOUT)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r'\[.*\]', content, re.DOTALL)
        scores = json.loads(match.group(0) if match else content)
    except Exception as e:
        print(f"[warn] LLM judge failed: {e}")
        return []

    score_map = {s.get("model"): s for s in scores if isinstance(s, dict)}
    ranked = []
    for r in success_results:
        s = score_map.get(r["model"], {})
        ranked.append({
            "model": r["model"],
            "planning_score": s.get("planning_score"),
            "correctness_score": s.get("correctness_score"),
            "hallucination_score": s.get("hallucination_score"),
            "instruction_score": s.get("instruction_score"),
            "overall_score": s.get("overall_score"),
            "verdict": s.get("verdict"),
        })
    ranked.sort(key=lambda x: x["overall_score"] if isinstance(x["overall_score"], (int, float)) else -1,
                reverse=True)
    return ranked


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
            vs = result.get('vision')
            vs_str = "yes" if vs is True else "no" if vs is False else "?"
            print(f"✓ TTFT: {ttft_ms:.0f}ms, Total: {result['total_latency']:.2f}s, Tokens: {result['tokens']}  ctx:{ctx or '?'} reasoning:{rw_str} tools:{tc_str} vision:{vs_str}")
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

    print(f"Judging {len(success_results)} responses with {API_MODEL}...", end=" ", flush=True)
    ai_ranked_results = judge_results(TEST_PROMPT, success_results)
    print("done" if ai_ranked_results else "skipped")

    with open(report_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "api_base_url": API_BASE_URL,
            "prompt": TEST_PROMPT,
            "results": results,
            "success": {
                "reasoning": success_reasoning,
                "non_reasoning": success_non_reasoning
            },
            "failed": failed_results,
            "successful_models": [r['model'] for r in success_results],
            "failed_models": [r['model'] for r in failed_results],
            "ai_ranked_results": ai_ranked_results,
        }, f, indent=2)

    print(f"\n{'='*125}")
    print(f"RANKED RESULTS")
    print(f"{'='*125}")
    print(f"{'Rank':<4} {'Model':<45} {'TTFT':<8} {'Total':<8} {'Tok':<5} {'Ctx':<8} {'MaxOut':<8} {'Reason':<7} {'Tools':<6} {'Vision':<7} {'$In/1M':<8} {'$Out/1M':<8}")
    print(f"{'-'*125}")
    for i, r in enumerate(results, 1):
        if r['success']:
            ttft_ms = r['ttft'] * 1000 if r['ttft'] else 0
            ctx = r.get('context_window') or '?'
            max_out = r.get('max_output_tokens') or '?'
            rw = r.get('reasoning')
            rw_str = "yes" if rw is True else "no" if rw is False else "?"
            tc = r.get('tool_call')
            tc_str = "yes" if tc is True else "no" if tc is False else "?"
            vs = r.get('vision')
            vs_str = "yes" if vs is True else "no" if vs is False else "?"
            in_cost = r.get('input_cost')
            out_cost = r.get('output_cost')
            in_cost_str = f"${in_cost * 1_000_000:.2f}" if in_cost is not None else "?"
            out_cost_str = f"${out_cost * 1_000_000:.2f}" if out_cost is not None else "?"
            print(f"{i:<4} {r['model']:<45} {ttft_ms:>6.0f}ms {r['total_latency']:>6.2f}s {r['tokens']:>5} {str(ctx):>8} {str(max_out):>8} {rw_str:<7} {tc_str:<6} {vs_str:<7} {in_cost_str:<8} {out_cost_str:<8}")
        else:
            print(f"{i:<4} {r['model']:<45} {'✗':>8} {r['error']}")
    print(f"{'='*125}")

    if ai_ranked_results:
        print(f"\n{'='*125}")
        print(f"AI-JUDGED RANKING (by {API_MODEL})")
        print(f"{'='*125}")
        print(f"{'Rank':<4} {'Model':<40} {'Plan':<5} {'Code':<5} {'Halluc':<7} {'Instr':<6} {'Overall':<8} {'Verdict'}")
        print(f"{'-'*125}")
        for i, r in enumerate(ai_ranked_results, 1):
            def fmt(v):
                return str(v) if v is not None else '?'
            print(f"{i:<4} {r['model']:<40} {fmt(r['planning_score']):<5} {fmt(r['correctness_score']):<5} "
                  f"{fmt(r['hallucination_score']):<7} {fmt(r['instruction_score']):<6} "
                  f"{fmt(r['overall_score']):<8} {r.get('verdict') or ''}")
        print(f"{'='*125}")

    print(f"\nReport saved: {report_file}")


if __name__ == "__main__":
    main()
