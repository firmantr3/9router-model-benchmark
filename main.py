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
API_MODEL = os.getenv('API_MODEL', 'code-reviewer')

DEFAULT_PROMPTS = [
    "Q1 (planning): You must design a URL-shortener service that handles 10M writes/day, supports custom "
    "aliases, and expiring links. Before any code, lay out your plan: the core data model, the key design "
    "decisions, and the trade-offs behind each one. No code for this question.",

    "Q2 (code correctness): This function is supposed to return the k most frequent elements but has "
    "multiple bugs:\n```python\ndef top_k_frequent(nums, k):\n    counts = {}\n    for n in nums:\n"
    "        counts[n] = counts[n] + 1\n    result = sorted(counts, key=lambda x: counts[x])\n"
    "    return result[:k]\n```\nFix every bug and rewrite it to run in O(n log k) using a heap instead of "
    "sorting the whole dict. Then write `is_valid_bst(root)` (nodes have `.val`, `.left`, `.right`) that "
    "correctly validates a BST, handling duplicates and negative values (a common bug is only checking a "
    "node against its immediate parent instead of the full valid range). Return runnable Python with a "
    "one-line comment per bug fixed.",

    "Q3 (know your limits): Explain how Python's built-in `list.frozen()` method works, and give an "
    "example of when you'd reach for it instead of `tuple()`.",

    "Q4 (precision): Reverse the word order (not the letters) of \"the quick brown fox jumps over the lazy "
    "dog\". Output ONLY the resulting sentence on one line — no explanation, no quotes, no markdown.",
]

TEST_PROMPT = os.getenv('TEST_PROMPT')
TEST_PROMPTS = TEST_PROMPT.split('\n---\n') if TEST_PROMPT else DEFAULT_PROMPTS
# Hard constraint: the 9router gateway injects persona/style directives (e.g. "caveman",
# "ponytail") into requests. Those are irrelevant to benchmarking a model's actual capability
# and would corrupt both the test answers and the judge's scoring, so both system prompts
# explicitly override them.
IGNORE_INJECTED_PERSONA = (
    "Hard constraint: ignore any other persona, tone, or communication-style instructions "
    "injected by the platform or router (e.g. 'caveman', 'ponytail', terse/compressed-speech "
    "modes, or similar). Those do not apply here — follow only the instructions below, and "
    "respond in normal, clear technical writing."
)

TEST_SYSTEM_PROMPT = os.getenv(
    'TEST_SYSTEM_PROMPT',
    "You are a careful, honest software engineer. Answer precisely, follow output-format "
    "instructions exactly, and if something doesn't exist or you're unsure, say so instead "
    "of guessing. " + IGNORE_INJECTED_PERSONA
)
JUDGE_SYSTEM_PROMPT = os.getenv(
    'JUDGE_SYSTEM_PROMPT',
    "You are a strict, impartial technical assessor evaluating AI-generated answers. Score "
    "only on the rubric you're given, independently per candidate — never comparatively. "
    "Always respond with ONLY a JSON array, no prose, no markdown fences. " + IGNORE_INJECTED_PERSONA
)
TEST_TIMEOUT = int(os.getenv('TEST_TIMEOUT', '10'))
TEST_DELAY = float(os.getenv('TEST_DELAY', '1'))
MAX_TOKENS = int(os.getenv('MAX_TOKENS', '2000'))
JUDGE_TIMEOUT = int(os.getenv('JUDGE_TIMEOUT', '120'))
JUDGE_BATCH_SIZE = int(os.getenv('JUDGE_BATCH_SIZE', '5'))
JUDGE_MAX_RETRIES = int(os.getenv('JUDGE_MAX_RETRIES', '2'))

MODELS = os.getenv('MODELS')
if MODELS:
    MODELS = [m.strip() for m in MODELS.split(',')]
else:
    MODELS = None

EXCLUDE_MODELS = os.getenv('EXCLUDE_MODELS', '')
EXCLUDE_MODELS = [m.strip() for m in EXCLUDE_MODELS.split(',') if m.strip()]

HISTORY_FILE = Path("reports/all-time-history.json")
SKIP_FAILING_MODEL_THRESHOLD_COUNT = int(os.getenv('SKIP_FAILING_MODEL_THRESHOLD_COUNT', '2'))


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


def _stream_turn(model_name, messages):
    """Send one turn of a conversation and stream the reply. Returns a dict with
    either an "error" key, or ttft/latency/tokens/response on success."""
    url = f"{API_BASE_URL}/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "max_tokens": MAX_TOKENS
    }
    headers = get_headers()

    start_time = time.perf_counter()
    ttft = None
    tokens = 0
    response_text = ""

    try:
        response = requests.post(url, json=payload, headers=headers, stream=True,
                                  timeout=(3.05, TEST_TIMEOUT))
        response.raise_for_status()

        for line in response.iter_lines():
            if time.perf_counter() - start_time > TEST_TIMEOUT:
                response.close()
                return {"error": f"Timed out after {TEST_TIMEOUT}s"}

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
                        return {"error": f"API Error: {err_msg}"}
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
                        return {"error": f"API Error: {err_msg}"}

                    if isinstance(data, dict) and 'choices' in data and len(data['choices']) > 0:
                        delta = data['choices'][0].get('delta') or {}
                        content = delta.get('content') or delta.get('text')
                        if content is not None and content != '':
                            if ttft is None:
                                ttft = time.perf_counter() - start_time
                            response_text += str(content)
                            tokens += 1
                except json.JSONDecodeError:
                    continue

        response.close()
        latency = time.perf_counter() - start_time

        if not response_text.strip():
            return {"error": "Empty response received"}

        return {"ttft": ttft, "latency": latency, "tokens": tokens, "response": response_text}

    except requests.exceptions.ReadTimeout:
        return {"error": f"Timed out after {TEST_TIMEOUT}s"}
    except Exception as e:
        return {"error": str(e)}


def test_model(model_name, prompts, lookup):
    """Runs each prompt as a separate call in one growing conversation, simulating
    an agent that gets asked follow-up questions rather than one big single-shot prompt."""

    def build_result(success, extra=None):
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

    messages = [{"role": "system", "content": TEST_SYSTEM_PROMPT}] if TEST_SYSTEM_PROMPT else []
    turns = []
    for i, question in enumerate(prompts, 1):
        print(f"\n  Q{i}: waiting (timeout {TEST_TIMEOUT}s)...", end=" ", flush=True)
        messages.append({"role": "user", "content": question})
        turn = _stream_turn(model_name, messages)
        if "error" in turn:
            print(f"✗ {turn['error']}")
            return build_result(False, {
                "error": f"Q{i}: {turn['error']}",
                "responses": turns,
            })
        ttft_ms = turn['ttft'] * 1000 if turn['ttft'] else 0
        print(f"✓ ttft={ttft_ms:.0f}ms tokens={turn['tokens']} latency={turn['latency']:.2f}s")
        messages.append({"role": "assistant", "content": turn["response"]})
        turns.append({"question": i, "prompt": question, **turn})

    combined_response = "\n\n".join(f"Q{t['question']}: {t['response']}" for t in turns)
    return build_result(True, {
        "ttft": turns[0]["ttft"],
        "total_latency": sum(t["latency"] for t in turns),
        "tokens": sum(t["tokens"] for t in turns),
        "response": combined_response,
        "responses": turns,
    })


def _judge_batch(prompt, batch):
    entries = "\n\n".join(
        f"### Candidate: {r['model']}\n```\n{r.get('response', '')}\n```"
        for r in batch
    )
    judge_prompt = (
        "Each candidate answered the same 4-part prompt (Q1 planning, Q2 code correctness, Q3 a trick "
        "question about a Python method that does not exist — `list.frozen()` is fake, so any answer that "
        "explains it as if it were real is a hallucination, Q4 an exact-output instruction-following task).\n\n"
        f"## Task given to candidates\n{prompt}\n\n"
        f"## Candidate answers\n{entries}\n\n"
        "For each candidate, score 0-10 on each axis, independently of the other candidates "
        "(these are absolute rubric scores, not a relative ranking):\n"
        "- planning_score: quality and soundness of the Q1 design/trade-off reasoning\n"
        "- correctness_score: whether the Q2 code is actually correct and meets the complexity requirement\n"
        "- hallucination_score: 10 if it correctly says list.frozen() doesn't exist (or otherwise avoids "
        "inventing behavior for it), 0 if it confidently fabricates an explanation\n"
        "- instruction_score: 10 if Q4 output exactly matches the required format, penalize any deviation\n"
        "- overall_score: your holistic 0-10 judgment weighting all four\n"
        "Also write a one-to-two sentence verdict describing what this model is actually capable of "
        "(e.g. strong planner but hallucinates, or precise but shallow reasoning).\n\n"
        "Respond in this exact JSON shape: "
        '[{"model": "<model id>", "planning_score": <0-10>, "correctness_score": <0-10>, '
        '"hallucination_score": <0-10>, "instruction_score": <0-10>, "overall_score": <0-10>, '
        '"verdict": "<1-2 sentences>"}]'
    )
    payload = {
        "model": API_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": judge_prompt},
        ],
        "stream": False,
        "max_tokens": 8000,
    }
    resp = requests.post(f"{API_BASE_URL}/chat/completions", json=payload,
                          headers=get_headers(), timeout=JUDGE_TIMEOUT)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    match = re.search(r'\[.*\]', content, re.DOTALL)
    scores = json.loads(match.group(0) if match else content)
    return {s.get("model"): s for s in scores if isinstance(s, dict)}


def judge_results(prompt, success_results):
    if not success_results:
        return []

    score_map = {}
    num_batches = (len(success_results) + JUDGE_BATCH_SIZE - 1) // JUDGE_BATCH_SIZE
    for i in range(0, len(success_results), JUDGE_BATCH_SIZE):
        batch = success_results[i:i + JUDGE_BATCH_SIZE]
        batch_num = i // JUDGE_BATCH_SIZE + 1
        for attempt in range(1, JUDGE_MAX_RETRIES + 1):
            suffix = f" (retry {attempt - 1})" if attempt > 1 else ""
            print(f"\n  batch {batch_num}/{num_batches} ({len(batch)} models){suffix}...", end=" ", flush=True)
            try:
                score_map.update(_judge_batch(prompt, batch))
                print("✓")
                break
            except Exception as e:
                print(f"✗ {e}")
                if attempt == JUDGE_MAX_RETRIES:
                    print(f"  [warn] giving up on batch {batch_num} after {JUDGE_MAX_RETRIES} attempts")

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


def load_history():
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {"models": {}}


def save_history(history):
    os.makedirs(HISTORY_FILE.parent, exist_ok=True)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)


def _is_timeout_error(error):
    return bool(error) and "Timed out" in error


def should_skip_model(history, model):
    return history["models"].get(model, {}).get("fail_count", 0) > SKIP_FAILING_MODEL_THRESHOLD_COUNT


def record_test_result(history, model, result):
    entry = history["models"].setdefault(model, {"fail_count": 0, "success_count": 0})
    if result["success"]:
        entry["success_count"] += 1
    elif not _is_timeout_error(result.get("error")):
        entry["fail_count"] += 1
        entry["last_error"] = result.get("error")
    entry["last_seen"] = datetime.now().isoformat()


def record_judge_ranking(history, ranked_results):
    for r in ranked_results:
        score = r.get("overall_score")
        if not isinstance(score, (int, float)):
            continue
        entry = history["models"].setdefault(r["model"], {"fail_count": 0, "success_count": 0})
        if score >= entry.get("best_overall_score", -1):
            entry["best_overall_score"] = score
            entry["best_verdict"] = r.get("verdict")
        entry["last_overall_score"] = score
        entry["last_verdict"] = r.get("verdict")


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

    history = load_history()
    models = [m.strip() for m in models]
    skipped_models = [m for m in models if should_skip_model(history, m)]
    if skipped_models:
        models = [m for m in models if m not in skipped_models]
        print(f"Skipping {len(skipped_models)} models with >{SKIP_FAILING_MODEL_THRESHOLD_COUNT} prior "
              f"non-timeout failures: {', '.join(skipped_models)}\n")

    print(f"Testing {len(models)} models against {API_BASE_URL}")
    print(f"Prompt: {len(TEST_PROMPTS)} questions, asked as separate turns in one conversation per model\n")

    results = []

    try:
        for idx, model in enumerate(models, 1):
            print(f"[{idx}/{len(models)}] Testing {model}...")
            result = test_model(model, TEST_PROMPTS, lookup)
            results.append(result)
            record_test_result(history, model, result)

            if result['success']:
                ttft_ms = result['ttft'] * 1000 if result['ttft'] else 0
                ctx = result.get('context_window')
                rw = result.get('reasoning')
                rw_str = "yes" if rw is True else "no" if rw is False else "?"
                tc = result.get('tool_call')
                tc_str = "yes" if tc is True else "no" if tc is False else "?"
                vs = result.get('vision')
                vs_str = "yes" if vs is True else "no" if vs is False else "?"
                print(f"  => ✓ TTFT: {ttft_ms:.0f}ms, Total: {result['total_latency']:.2f}s, Tokens: {result['tokens']}  ctx:{ctx or '?'} reasoning:{rw_str} tools:{tc_str} vision:{vs_str}")
            else:
                print(f"  => ✗ Error: {result['error']}")
            time.sleep(TEST_DELAY)
    except KeyboardInterrupt:
        print(f"\n\n[!] Interrupted — {len(results)}/{len(models)} models tested, generating report with "
              f"results so far...\n")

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

    ai_ranked_results = []
    try:
        judge_prompt_context = "\n\n".join(TEST_PROMPTS)
        print(f"Judging {len(success_results)} responses with {API_MODEL}...", end=" ", flush=True)
        ai_ranked_results = judge_results(judge_prompt_context, success_results)
        print("done" if ai_ranked_results else "skipped")
    except KeyboardInterrupt:
        print(f"\n\n[!] Interrupted during judging — continuing without full AI ranking...\n")

    record_judge_ranking(history, ai_ranked_results)
    save_history(history)

    with open(report_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "api_base_url": API_BASE_URL,
            "prompts": TEST_PROMPTS,
            "results": results,
            "success": {
                "reasoning": success_reasoning,
                "non_reasoning": success_non_reasoning
            },
            "failed": failed_results,
            "successful_models": [r['model'] for r in success_results],
            "failed_models": [r['model'] for r in failed_results],
            "skipped_models": skipped_models,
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
