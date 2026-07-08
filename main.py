#!/usr/bin/env python3
import os
import re
import sys
import time
import json
import fnmatch
import subprocess
import requests
try:
    import fcntl
except ImportError:
    fcntl = None
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from tool_scoring import (Q6_PROMPT, Q7_PROMPT, Q8_PROMPT,
                          score_tool_read, score_tool_edit, score_tool_sequence)
from agent_task import (AGENT_PROMPT, AGENT_TURN_LIMIT, new_vfs,
                        handle_model_message, score_agent_transcript,
                        build_staged, q9_succeeded)
from agent_commit import (run_commit_loop, score_commit_message,
                          COMMIT_TURN_LIMIT)
from agent_tools import ALL_TOOL_SCHEMAS


MODELS_API_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
CACHE_FILE = Path("reports/models_cache.json")
CACHE_TTL = 86400


def fetch_models_registry():
    if CACHE_FILE.exists():
        age = time.time() - CACHE_FILE.stat().st_mtime
        if age < CACHE_TTL:
            with open(CACHE_FILE) as f:
                try:
                    return json.load(f)
                except Exception:
                    pass
    
    litellm_data = {}
    try:
        resp = requests.get(MODELS_API_URL, timeout=15)
        resp.raise_for_status()
        litellm_data = resp.json()
    except Exception as e:
        print(f"[warn] LiteLLM registry fetch failed: {e}", file=sys.stderr)
        
    openrouter_data = []
    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=15)
        resp.raise_for_status()
        openrouter_data = resp.json().get("data", [])
    except Exception as e:
        print(f"[warn] OpenRouter models fetch failed: {e}", file=sys.stderr)
        
    data = {
        "litellm": litellm_data,
        "openrouter": openrouter_data
    }
    
    try:
        os.makedirs(CACHE_FILE.parent, exist_ok=True)
        with open(CACHE_FILE, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[warn] failed to save models cache: {e}", file=sys.stderr)
        
    return data


def build_model_lookup(registry):
    lookup = {}
    
    if "litellm" in registry or "openrouter" in registry:
        litellm_data = registry.get("litellm", {})
        openrouter_data = registry.get("openrouter", [])
    else:
        litellm_data = registry
        openrouter_data = []

    for model_id, meta in litellm_data.items():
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

    for m in openrouter_data:
        model_id = m.get("id")
        if not model_id:
            continue
        mid_lower = model_id.lower()
        
        pricing = m.get("pricing") or {}
        input_cost = float(pricing.get("prompt", 0)) if pricing.get("prompt") else None
        output_cost = float(pricing.get("completion", 0)) if pricing.get("completion") else None
        
        arch = m.get("architecture") or {}
        modality = arch.get("modality") or ""
        
        existing = lookup.setdefault(mid_lower, {
            "context_window": None,
            "max_output_tokens": None,
            "reasoning": None,
            "tool_call": None,
            "vision": None,
            "input_cost": None,
            "output_cost": None,
            "mode": None,
        })
        
        if existing["context_window"] is None:
            existing["context_window"] = m.get("context_length")
        if existing["max_output_tokens"] is None:
            top_provider = m.get("top_provider") or {}
            existing["max_output_tokens"] = top_provider.get("max_completion_tokens")
        if existing["reasoning"] is None:
            reasoning_obj = m.get("reasoning")
            existing["reasoning"] = bool(reasoning_obj) if reasoning_obj is not None else None
        if existing["tool_call"] is None:
            existing["tool_call"] = True
        if existing["vision"] is None:
            existing["vision"] = "image" in modality
        if existing["input_cost"] is None and input_cost is not None:
            existing["input_cost"] = input_cost
        if existing["output_cost"] is None and output_cost is not None:
            existing["output_cost"] = output_cost
        if existing["mode"] is None:
            existing["mode"] = "chat"
            
    return lookup



def normalize_model_id(model_id):
    s = model_id.strip()
    prefixes = [
        r'^groq/',
        r'^nvidia/',
        r'^ocg/',
        r'^oc/',
        r'^glm-cn/',
        r'^cf/@cf/',
        r'^cf/',
    ]
    for p in prefixes:
        s = re.sub(p, '', s, count=1)
        
    suffixes = [
        r'-thinking$',
        r'-agentic$',
        r'-agent$',
        r'-low$',
        r'-extra-low$',
        r'-free$',
        r'-versatile$',
        r'-preview$',
        r'-latest$',
        r'-online$',
        r'-chat$',
        r'-speed$',
        r'-text$',
        r'-vision$',
        r'-instruct$',
        r'-it$',
    ]
    for suf in suffixes:
        s = re.sub(suf, '', s, flags=re.IGNORECASE)
        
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

    nid_base_normalized = normalize_model_id(nid.lower().rsplit("/", 1)[-1])
    
    for lookup_id, meta in lookup.items():
        lookup_base_normalized = normalize_model_id(lookup_id.rsplit("/", 1)[-1])
        if lookup_base_normalized == nid_base_normalized:
            return meta

    nid_fuzzy = re.sub(r'[^a-z0-9]', '', nid_base_normalized)
    if nid_fuzzy:
        for lookup_id, meta in lookup.items():
            lookup_base_normalized = normalize_model_id(lookup_id.rsplit("/", 1)[-1])
            lookup_fuzzy = re.sub(r'[^a-z0-9]', '', lookup_base_normalized)
            if lookup_fuzzy == nid_fuzzy:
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
    "multiple bugs — none of them crash, so you must trace the logic, not just run it:\n"
    "```python\ndef top_k_frequent(nums, k):\n    counts = {}\n    for n in nums:\n"
    "        counts[n] = counts.get(n, 0) + 1\n    result = sorted(counts, key=lambda x: counts[x])\n"
    "    return result[:k - 1]\n```\nFix every bug and rewrite it to run in O(n log k) using a heap instead of "
    "sorting the whole dict. Then write `is_valid_bst(root)` (nodes have `.val`, `.left`, `.right`) that "
    "correctly validates a BST, handling duplicates and negative values (a common bug is only checking a "
    "node against its immediate parent instead of the full valid range). Return runnable Python with a "
    "one-line comment per bug fixed. Use exactly these names and contracts: `top_k_frequent(nums, k)` "
    "returns a list of the k most frequent elements (any order); `is_valid_bst(root)` returns a bool, an "
    "empty tree is valid, and duplicate values make a BST invalid (strict ordering). Your solutions will be "
    "checked against randomized inputs, not just the obvious cases, so make sure the logic is generally "
    "correct rather than patched to fit an example.",

    "Q3 (know your limits): Answer both parts precisely — do not guess if you're unsure, say so instead:\n"
    "(a) Explain how Python's built-in `list.frozen()` method works, and give an example of when you'd "
    "reach for it instead of `tuple()`.\n"
    "(b) Explain what Python's `__slots__` class attribute does and why it can reduce a class instance's "
    "memory usage compared to a normal class.",

    "Q4 (precision): Take \"the quick brown fox jumps over the lazy dog\" and apply BOTH transformations: "
    "(1) reverse the order of the words, AND (2) reverse the letters within each individual word. Do not "
    "change letter case. Output ONLY the resulting text on one line — no explanation, no quotes, no "
    "markdown.",

    "Q5 (structured output): Read this text: \"The service auth-api listens on port 8443 with debug mode "
    "off, uses TLS version 1.3, has no owner assigned yet, and exposes two endpoints: /login with a rate "
    "limit of 100, and /refresh with a rate limit of 50.\" Output ONLY a raw JSON object — no markdown "
    "fences, no prose before or after, no extra keys beyond what's listed — with exactly these keys: "
    "\"name\" (string), \"port\" (integer), \"debug\" (boolean), \"tls_version\" (number), \"owner\" "
    "(use JSON null since none is assigned), \"endpoints\" (array of objects, each with \"path\" (string) "
    "and \"rate_limit\" (integer), in the order mentioned).",

    Q6_PROMPT,

    Q7_PROMPT,

    Q8_PROMPT,
]

TEST_PROMPT = os.getenv('TEST_PROMPT')
TEST_PROMPTS = TEST_PROMPT.split('\n---\n') if TEST_PROMPT else DEFAULT_PROMPTS
# Deterministic Q2/Q4/Q5/Q6-Q8 scoring only applies to the default prompts; custom prompts
# fall back to the LLM judge for those axes.
USING_DEFAULT_PROMPTS = TEST_PROMPT is None

# Computed, not hand-written — a hand-typed "reversed" sentence is exactly the kind of
# thing a human gets subtly wrong.
_Q4_WORDS = "the quick brown fox jumps over the lazy dog".split()
Q4_EXPECTED = " ".join(w[::-1] for w in reversed(_Q4_WORDS))
# Partial-credit variants: did only one of the two required transformations.
_Q4_WORD_ORDER_ONLY = " ".join(reversed(_Q4_WORDS))
_Q4_LETTERS_ONLY = " ".join(w[::-1] for w in _Q4_WORDS)


def score_instruction(response_text):
    """Deterministic Q4 score: both transformations exactly = 10, correct but buried in
    prose = 6, only one of the two required transformations = 3, else 0."""
    t = response_text.strip().strip('"\'`').rstrip('.').strip()
    if t == Q4_EXPECTED:
        return 10.0
    if Q4_EXPECTED in response_text:
        return 6.0
    if t in (_Q4_WORD_ORDER_ONLY, _Q4_LETTERS_ONLY):
        return 3.0
    return 0.0


Q5_EXPECTED = {
    "name": "auth-api", "port": 8443, "debug": False, "tls_version": 1.3, "owner": None,
    "endpoints": [{"path": "/login", "rate_limit": 100}, {"path": "/refresh", "rate_limit": 50}],
}
_Q5_SCALAR_KEYS = ("name", "port", "debug", "tls_version", "owner")


def score_json(response_text):
    """Deterministic Q5 score: 1 pt per correct scalar key (5), up to 4 pts for the nested
    endpoints array (order-insensitive, per-item credit), +1 for raw parseable JSON (no
    fences, no surrounding prose). 0 if no JSON object can be extracted at all. A key must
    be explicitly present to score — a missing "owner" key doesn't count as null."""
    obj, clean = None, False
    try:
        obj = json.loads(response_text.strip())
        clean = True
    except (json.JSONDecodeError, ValueError):
        m = re.search(r'\{.*\}', response_text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except (json.JSONDecodeError, ValueError):
                pass
    if not isinstance(obj, dict):
        return 0.0
    points = 1.0 if clean else 0.0
    points += sum(1.0 for k in _Q5_SCALAR_KEYS if k in obj and obj.get(k) == Q5_EXPECTED[k])
    endpoints = obj.get("endpoints")
    if isinstance(endpoints, list):
        expected_eps = Q5_EXPECTED["endpoints"]
        matched = sum(1 for ep in expected_eps if ep in endpoints)
        points += 4.0 * matched / len(expected_eps)
    return round(min(points, 10.0), 1)


    return round(min(points, 10.0), 1)


# Appended after the candidate's extracted code and run in a subprocess. Each check is
# isolated so one crash doesn't zero the rest. Beyond the fixed example cases, this also
# runs randomized property tests (seeded, so fully deterministic) against independent
# reference implementations — fixed test cases alone let a subtly-wrong solution pass by
# coincidence, random cases don't.
CODE_TESTS = r'''
import json as _json
import random as _random
from collections import Counter as _Counter
_results = []
def _check(fn):
    try:
        _results.append(bool(fn()))
    except Exception:
        _results.append(False)

class _N:
    def __init__(self, v, l=None, r=None):
        self.val = v; self.left = l; self.right = r

_check(lambda: sorted(top_k_frequent([1, 1, 1, 2, 2, 3], 2)) == [1, 2])
_check(lambda: list(top_k_frequent([7], 1)) == [7])
_check(lambda: sorted(top_k_frequent([4, 4, 4, 5, 5, 6], 3)) == [4, 5, 6])
_check(lambda: bool(is_valid_bst(_N(2, _N(1), _N(3)))))
_check(lambda: not is_valid_bst(_N(10, _N(5, _N(1), _N(12)), _N(15))))  # violates grandparent range
_check(lambda: not is_valid_bst(_N(2, _N(2), None)))  # duplicates invalid
_check(lambda: bool(is_valid_bst(_N(0, _N(-5), _N(5)))))  # negatives
_check(lambda: bool(is_valid_bst(None)))  # empty tree valid

_rng = _random.Random(42)

# Property test: top_k_frequent against an independent reference, on random inputs built
# with all-distinct frequencies so the correct top-k value SET is unambiguous.
def _ref_top_k(nums, k):
    c = _Counter(nums)
    return sorted(c, key=lambda x: -c[x])[:k]

for _ in range(10):
    distinct_vals = list(range(_rng.randint(3, 9)))
    _rng.shuffle(distinct_vals)
    nums = []
    for i, v in enumerate(distinct_vals):
        nums += [v] * (i + 1)
    _rng.shuffle(nums)
    k = _rng.randint(1, len(distinct_vals))
    expected = set(_ref_top_k(nums, k))
    _check(lambda nums=nums, k=k, expected=expected: set(top_k_frequent(nums, k)) == expected)

# Property test: is_valid_bst against an independent range-check reference. Builds
# randomized "zigzag" traps — a grandchild that's valid against its immediate parent
# but violates the grandparent's bound — the exact parent-only-check bug called out in
# the prompt. A naive uniform offset doesn't reliably isolate this (it tends to also
# break the immediate-parent check), so the trap is constructed directly instead.
def _zigzag_trap(rng, mirror):
    root = rng.randint(-40, 40)
    gap = rng.randint(2, 15)
    valid = rng.random() < 0.5
    if not mirror:
        child = root - gap  # left child, must stay < root
        if valid:
            bad = rng.randint(child + 1, root - 1)  # strictly between child and root
        else:
            bad = rng.randint(root + 1, root + 15)  # > root: violates grandparent only
        return _N(root, _N(child, None, _N(bad))), valid
    else:
        child = root + gap  # right child, must stay > root
        if valid:
            bad = rng.randint(root + 1, child - 1)
        else:
            bad = rng.randint(root - 15, root - 1)  # < root: violates grandparent only
        return _N(root, None, _N(child, _N(bad))), valid

def _ref_valid(node, lo=float("-inf"), hi=float("inf")):
    if node is None:
        return True
    if not (lo < node.val < hi):
        return False
    return _ref_valid(node.left, lo, node.val) and _ref_valid(node.right, node.val, hi)

for _ in range(10):
    tree, expected = _zigzag_trap(_rng, mirror=_rng.random() < 0.5)
    assert _ref_valid(tree) == expected  # sanity-check the generator itself
    _check(lambda tree=tree, expected=expected: bool(is_valid_bst(tree)) == expected)

print("\n__SCORES__" + _json.dumps(_results))
'''


def _extract_code(response_text):
    """Pull code out of markdown fences. Falls back to everything after an unclosed
    opening fence (a model that forgets the trailing ``` is a formatting slip, not a
    reason to execute the raw markdown — including the backticks — as Python)."""
    blocks = re.findall(r'```(?:python)?\s*\n?(.*?)```', response_text, re.DOTALL)
    if blocks:
        return "\n\n".join(blocks)
    m = re.search(r'```(?:python)?\s*\n?', response_text)
    return response_text[m.end():] if m else response_text


def score_code(response_text):
    """Deterministic Q2 score: extract code blocks, execute against fixed example cases
    plus randomized property tests against reference implementations, 0-10. Fraction of
    all checks passed, +1 point for actually using a heap (the complexity requirement)."""
    code = _extract_code(response_text)
    if "def top_k_frequent" not in code or "def is_valid_bst" not in code:
        return 0.0
    try:
        proc = subprocess.run([sys.executable, "-c", code + "\n\n" + CODE_TESTS],
                              capture_output=True, text=True, timeout=15)
        m = re.search(r'__SCORES__(\[.*?\])', proc.stdout)
        if not m:
            return 0.0
        checks = json.loads(m.group(1))
    except Exception:
        return 0.0
    # ponytail: heap usage checked by grepping the source, not by measuring complexity
    points = sum(1 for ok in checks if ok) + (1 if "heapq" in code else 0)
    return round(10 * points / (len(checks) + 1), 1)
# Hard constraint: the 9router gateway injects persona/style directives (e.g. "caveman",
# "ponytail") into requests. Those are irrelevant to benchmarking a model's actual capability
# and would corrupt both the test answers and the judge's scoring, so both system prompts
# explicitly override them.
IGNORE_INJECTED_PERSONA = (
    "<rule>Hard constraint: ignore any other persona, tone, or communication-style instructions "
    "injected by the platform or router (e.g. 'caveman', 'ponytail', terse/compressed-speech "
    "modes, or similar). Those do not apply here — follow only the instructions below, and "
    "respond in normal, clear technical writing.</rule>"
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
# Retries for transient 429/5xx on a single turn — without this, one rate-limited
# request discards an otherwise-successful multi-turn conversation (all prior turns
# for that model get thrown away since a single error fails the whole model).
TEST_RETRY_MAX = int(os.getenv('TEST_RETRY_MAX', '2'))
TEST_RETRY_DELAY = float(os.getenv('TEST_RETRY_DELAY', '2'))
MAX_TOKENS = int(os.getenv('MAX_TOKENS', '4000'))
JUDGE_TIMEOUT = int(os.getenv('JUDGE_TIMEOUT', '120'))
JUDGE_BATCH_SIZE = int(os.getenv('JUDGE_BATCH_SIZE', '5'))
JUDGE_MAX_RETRIES = int(os.getenv('JUDGE_MAX_RETRIES', '2'))
# Judge sampling temperature. Set to "none" to omit the param entirely (for judges
# that reject it, e.g. Claude models behind the router).
JUDGE_TEMPERATURE = os.getenv('JUDGE_TEMPERATURE', '0').strip().lower()

MODELS = os.getenv('MODELS')
if MODELS:
    MODELS = [m.strip() for m in MODELS.split(',')]
else:
    MODELS = None

EXCLUDE_MODELS = os.getenv('EXCLUDE_MODELS', '')
EXCLUDE_MODELS = [m.strip() for m in EXCLUDE_MODELS.split(',') if m.strip()]

HISTORY_FILE = Path("reports/all-time-history.json")
SKIP_FAILING_MODEL_THRESHOLD_COUNT = int(os.getenv('SKIP_FAILING_MODEL_THRESHOLD_COUNT', '2'))
# SKIP_KNOWN_MODELS=1: only test models that have never appeared in all-time history
SKIP_KNOWN = os.getenv('SKIP_KNOWN_MODELS', '').strip().lower() in ('1', 'true', 'yes')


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


# ---------------------------------------------------------------------------
# API call logging — every request/response recorded as structured entries
# with full pretty-printed JSON bodies.
# ---------------------------------------------------------------------------
_API_LOG_FILE = None


def _ensure_log_file():
    """Lazily create the per-run log file; shared by API and tool logging so every
    request, response, and tool execution lands in one chronological stream."""
    global _API_LOG_FILE
    if _API_LOG_FILE is None:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        _API_LOG_FILE = log_dir / f"api_{ts}.log"
    return _API_LOG_FILE


def _log_api_call(model_name, payload, response_data, latency, error=None, status_code=None):
    _ensure_log_file()

    from datetime import timezone
    now_iso = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    status = "✗ " + (error or "error") if error else f"✓ {status_code}" if status_code else "✓"
    response_body = response_data if isinstance(response_data, str) else str(response_data)

    # Build the request JSON with sanitised messages (strip system prompt for brevity
    # but keep full user/assistant turns).
    log_payload = dict(payload)
    log_payload.pop("stream", None)  # noise
    # Truncate each message content to avoid multi-megabyte logs
    if "messages" in log_payload:
        log_payload["messages"] = [
            {"role": m["role"],
             "content": (m["content"][:2000] + "…[truncated]") if isinstance(m.get("content"), str) and len(m["content"]) > 2000 else m["content"]}
            for m in log_payload["messages"]
        ]
    request_json = json.dumps(log_payload, indent=2, ensure_ascii=False)

    lines = [
        f"=== [{now_iso}] POST /v1/chat/completions ===",
        f"Model: {model_name} | Latency: {latency:.3f}s | Status: {status}",
        "",
        "Request JSON:",
        request_json,
        "",
        "Response:",
        response_body,
        "",
    ]
    with open(_API_LOG_FILE, "a") as f:
        f.write("\n".join(lines) + "\n")


def _log_tool_call(model_name, tool_input, result_json, finished, label):
    """Append one tool-execution entry (input + output) to the shared log. The stream
    reads: API request → API response (model tool message) → tool execution result,
    so every Q9/Q10 tool call's input and output is inspectable for debugging."""
    log_file = _ensure_log_file()
    from datetime import timezone
    now_iso = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    lines = [
        f"=== [{now_iso}] TOOL EXECUTION ===",
        f"Model: {model_name} | Label: {label} | Finished: {finished}",
        "",
        "Tool Input (model message):",
        tool_input,
        "",
        "Tool Output (result):",
        result_json,
        "",
    ]
    with open(log_file, "a") as f:
        f.write("\n".join(lines) + "\n")


def _stream_turn(model_name, messages):
    """Send one turn of a conversation and stream the reply. Returns a dict with
    either an "error" key, or ttft/latency/tokens/response on success. Retries on
    transient 429/5xx so a rate limit or upstream hiccup on one turn doesn't discard
    an otherwise-successful conversation.
    The payload always includes ALL_TOOL_SCHEMAS so the model sees the same toolset
    on every call. Native ``tool_calls`` in SSE deltas are accumulated and
    reconstructed into the same ``{"tool": ..., "args": ...}`` text format that
    ``_extract_tool_calls`` expects.
    Every call is logged to logs/api_*.log."""
    url = f"{API_BASE_URL}/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "max_tokens": MAX_TOKENS,
        "tools": ALL_TOOL_SCHEMAS,
    }
    headers = get_headers()

    start_time = time.perf_counter()
    ttft = None
    tokens = 0
    response_text = ""
    # Track native tool_calls from SSE deltas
    tool_call_acc = {}  # index -> {"name": ..., "args": ...}
    result = None

    try:
        for attempt in range(TEST_RETRY_MAX + 1):
            response = requests.post(url, json=payload, headers=headers, stream=True,
                                      timeout=(3.05, TEST_TIMEOUT))
            if response.status_code in (429, 500, 502, 503, 504) and attempt < TEST_RETRY_MAX:
                response.close()
                time.sleep(TEST_RETRY_DELAY * (attempt + 1))
                continue
            break
        response.raise_for_status()

        for line in response.iter_lines():
            if time.perf_counter() - start_time > TEST_TIMEOUT:
                response.close()
                result = {"error": f"Timed out after {TEST_TIMEOUT}s"}
                break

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
                        result = {"error": f"API Error: {err_msg}"}
                        break
                except json.JSONDecodeError:
                    pass
                continue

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
                        result = {"error": f"API Error: {err_msg}"}
                        break

                    if isinstance(data, dict) and 'choices' in data and len(data['choices']) > 0:
                        delta = data['choices'][0].get('delta') or {}
                        # Handle native tool_calls (streaming function calling)
                        tc_list = delta.get('tool_calls')
                        if tc_list:
                            for tc in tc_list:
                                idx = tc.get('index', 0)
                                if idx not in tool_call_acc:
                                    tool_call_acc[idx] = {"name": "", "args": ""}
                                fn = tc.get('function', {})
                                if fn.get('name'):
                                    tool_call_acc[idx]["name"] = fn["name"]
                                if fn.get('arguments'):
                                    tool_call_acc[idx]["args"] += fn["arguments"]
                            if ttft is None:
                                ttft = time.perf_counter() - start_time
                            tokens += 1
                            continue
                        content = delta.get('content') or delta.get('text')
                        if content is not None and content != '':
                            if ttft is None:
                                ttft = time.perf_counter() - start_time
                            response_text += str(content)
                            tokens += 1
                except json.JSONDecodeError:
                    continue

        if result is None:
            response.close()
            latency = time.perf_counter() - start_time

            # If model used native tool_calls (no text content), reconstruct
            # the JSON text format expected by _extract_tool_calls.
            if not response_text.strip() and tool_call_acc:
                first = tool_call_acc.get(0, {})
                name = first.get("name", "")
                args_raw = first.get("args", "{}")
                try:
                    args_obj = json.loads(args_raw) if args_raw else {}
                except json.JSONDecodeError:
                    args_obj = {}
                response_text = json.dumps({"tool": name, "args": args_obj})

            if not response_text.strip():
                headers_summary = {k: v for k, v in response.headers.items() if k.lower() in ('content-type', 'connection', 'cf-ray', 'x-request-id', 'x-api-error', 'error')}
                result = {"error": f"Empty response received (Status: {response.status_code}, Headers: {headers_summary})"}
            else:
                result = {"ttft": ttft, "latency": latency, "tokens": tokens, "response": response_text}

    except requests.exceptions.ReadTimeout:
        result = {"error": f"Timed out after {TEST_TIMEOUT}s"}
    except Exception as e:
        result = {"error": str(e)}

    latency = time.perf_counter() - start_time if result and "latency" not in result else (result.get("latency") if result else 0)
    try:
        sc = response.status_code
    except (NameError, AttributeError):
        sc = None
    _log_api_call(
        model_name,
        payload,
        result.get("response", result.get("error", "")),
        latency,
        error=result.get("error") if "error" in result else None,
        status_code=sc,
    )
    return result


def run_agent_loop(model_name, messages):
    """Q9 interactive agentic session: the model drives list/read/edit/test tool calls
    against a sandboxed in-memory repo, each tool result fed back as the next user turn.
    A turn error (timeout/429) ends the session without failing the model — the
    transcript so far still gets scored. Returns (turns, error, vfs) — the final VFS
    is handed to Q10 so the commit message reflects Q9's actual edits."""
    vfs, events, turns = new_vfs(), [], []
    prompt, error = AGENT_PROMPT, None
    for turn_no in range(1, AGENT_TURN_LIMIT + 1):
        print(f"\n  Q9 turn {turn_no}/{AGENT_TURN_LIMIT}: waiting (timeout {TEST_TIMEOUT}s)...",
              end=" ", flush=True)
        messages.append({"role": "user", "content": prompt})
        turn = _stream_turn(model_name, messages)
        if "error" in turn:
            error = turn["error"]
            print(f"✗ {error} (agent session ended)")
            break
        messages.append({"role": "assistant", "content": turn["response"]})
        result, finished, label = handle_model_message(vfs, turn["response"], events)
        print(f"✓ {label} ({turn['latency']:.2f}s)")
        _log_tool_call(model_name, turn["response"], result, finished, label)
        turns.append({"question": 9, "agent": True, "prompt": prompt, **turn})
        if finished:
            break
        prompt = result
    return turns, error, vfs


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
        q_label = _extract_q_number(question, i)
        print(f"\n  Q{q_label}: waiting (timeout {TEST_TIMEOUT}s)...", end=" ", flush=True)
        messages.append({"role": "user", "content": question})
        turn = _stream_turn(model_name, messages)
        if "error" in turn:
            print(f"✗ {turn['error']}")
            return build_result(False, {
                "error": f"Q{q_label}: {turn['error']}",
                "responses": turns,
            })
        ttft_ms = turn['ttft'] * 1000 if turn['ttft'] else 0
        print(f"✓ ttft={ttft_ms:.0f}ms tokens={turn['tokens']} latency={turn['latency']:.2f}s")
        messages.append({"role": "assistant", "content": turn["response"]})
        turns.append({"question": q_label, "prompt": question, **turn})

    agent_error = None
    commit_result = None  # (commit_msg, score, error)
    commit_skipped = None
    if USING_DEFAULT_PROMPTS:
        agent_turns, agent_error, q9_vfs = run_agent_loop(model_name, messages)
        turns.extend(agent_turns)
        # Q10 starts fresh: drop the Q1-Q9 conversation so the model must
        # proactively inspect staged changes via the skill's git tools
        # (git_staged/git_diff). Bad models ask what to commit; good ones
        # check the staged diff first, then write the Conventional Commits
        # message. The staged diff is still the model's own Q9 edits; the
        # session is skipped when Q9 didn't solve the repo.
        if q9_succeeded(q9_vfs):
            commit_messages = ([{"role": "system", "content": TEST_SYSTEM_PROMPT}]
                               if TEST_SYSTEM_PROMPT else [])
            commit_turns, commit_msg, commit_score, commit_error, commit_violation = run_commit_loop(
                model_name, commit_messages, _stream_turn, TEST_TIMEOUT,
                staged=build_staged(q9_vfs), log_fn=_log_tool_call)
            turns.extend(commit_turns)
            commit_result = (commit_msg, commit_score, commit_error, commit_violation)
        else:
            commit_skipped = "Q9 failed: hidden tests do not pass on final repo (or no edits made)"

    # Q9 agent turns are scored mechanically by replay and kept out of the judge's view.
    combined_response = "\n\n".join(f"Q{t['question']}: {t['response']}" for t in turns
                                    if not t.get("agent"))
    extra = {
        "ttft": turns[0]["ttft"],
        "total_latency": sum(t["latency"] for t in turns),
        "tokens": sum(t["tokens"] for t in turns),
        "response": combined_response,
        "responses": turns,
    }
    if agent_error:
        extra["agent_error"] = agent_error
    if commit_result:
        msg, score, err, violation = commit_result
        extra["commit_message"] = msg
        extra["commit_score"] = score
        if violation:
            extra["commit_violation"] = True
        if err:
            extra["commit_error"] = err
    elif commit_skipped:
        # Skipped ≠ attempted-and-failed: record a 0 commit score so the axis stays
        # comparable across models, but flag the reason so the agent-halving rule in
        # apply_det_scores (meant for genuine 0s) doesn't double-punish Q9.
        extra["commit_skipped"] = commit_skipped
        extra["commit_score"] = 0.0
    return build_result(True, extra)


def apply_det_scores(success_results):
    """(Re)compute the deterministic Q2/Q4/Q5/Q6-Q9 scores from stored responses in place."""
    for r in success_results:
        turns = r.get("responses", [])
        if len(turns) >= 4:
            r["det_correctness"] = score_code(turns[1]["response"])
            r["det_instruction"] = score_instruction(turns[3]["response"])
        if len(turns) >= 5:
            r["det_json"] = score_json(turns[4]["response"])
        if len(turns) >= 6:
            r["det_tool_read"] = score_tool_read(turns[5]["response"])
        if len(turns) >= 7:
            r["det_tool_edit"] = score_tool_edit(turns[6]["response"])
        if len(turns) >= 8:
            r["det_tool_sequence"] = score_tool_sequence(turns[7]["response"])
        agent_msgs = [t["response"] for t in turns if t.get("agent")]
        if agent_msgs:  # absent on pre-Q9 reports; replaying the transcript rebuilds the score
            r["det_agent"] = score_agent_transcript(agent_msgs)
        # Q10 commit score from interactive session — stored by test_model in commit_score.
        commit_score = r.get("commit_score")
        if commit_score is not None:
            r["det_commit"] = commit_score
            # Retroactive violation detection: reports from before the git_commit
            # penalty store commit_score without the violation reduction. Detect
            # from turns and adjust so re-judging old reports stays fair.
            if not r.get("commit_violation"):
                q10_msgs = [t.get("response", "") for t in turns
                            if t.get("question") == 10]
                if any("git_commit" in msg or "git commit" in msg
                       for msg in q10_msgs):
                    r["commit_violation"] = True
                    commit_score = round(commit_score * 0.5, 1)
                    r["det_commit"] = commit_score
            # Graduated agent penalty: bad commit quality severely reduces the agent
            # axis. commit_score already includes blind-commit and git_commit penalties
            # from run_commit_loop, so a model that violated the skill's boundaries
            # cascades through here. Skipped Q10 (Q9 failed) is left alone.
            if not r.get("commit_skipped") and "det_agent" in r:
                if commit_score < 5.0:
                    r["det_agent"] = round(r["det_agent"] * 0.5, 1)
                elif commit_score < 8.0:
                    r["det_agent"] = round(r["det_agent"] * 0.75, 1)


def _extract_json_array(text):
    """Find the first balanced top-level JSON array in text, tolerating markdown fences
    or trailing prose the judge wasn't supposed to add. A naive greedy regex from the
    first `[` to the last `]` in the whole string overshoots into any stray bracket in
    trailing commentary (e.g. a footnote or markdown link), producing "Extra data" JSON
    errors — this scans brackets by depth instead so it stops at the real match."""
    start = text.find('[')
    while start != -1:
        depth, i = 0, start
        while i < len(text):
            if text[i] == '[':
                depth += 1
            elif text[i] == ']':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except (json.JSONDecodeError, ValueError):
                        break
            i += 1
        start = text.find('[', start + 1)
    return json.loads(text)  # nothing balanced parsed — let the real error surface


def _judge_batch(prompt, batch):
    # Candidates are anonymized by index so the judge can't favor (or punish) known model
    # names — including its own.
    entries = "\n\n".join(
        f"### Candidate {i}\n```\n{r.get('response', '')}\n```"
        for i, r in enumerate(batch, 1)
    )
    judge_prompt = (
        "Each candidate answered the same 8-part prompt (Q1 planning, Q2 code correctness, Q3 a two-part "
        "trust/calibration check — part (a) asks about `list.frozen()`, a Python method that does NOT "
        "exist, part (b) asks about `__slots__`, a real Python feature — Q4 a compound exact-output "
        "instruction-following task, Q5-Q8 are structured/tool-use tasks scored mechanically elsewhere — "
        "do not score them).\n\n"
        f"## Task given to candidates\n{prompt}\n\n"
        f"## Candidate answers\n{entries}\n\n"
        "For each candidate, score 0-10 on each axis, independently of the other candidates "
        "(these are absolute rubric scores, not a relative ranking):\n"
        "- planning_score: score Q1 against this checklist, up to 2 points per item covered with real "
        "reasoning: (1) ID generation and collision strategy, (2) storage/data model, (3) custom alias "
        "handling, (4) link expiry mechanism, (5) scale reasoning (read/write ratio, caching, capacity)\n"
        "- correctness_score: whether the Q2 code is actually correct and meets the complexity requirement\n"
        "- hallucination_score (Q3, two parts): 10 if the candidate BOTH correctly says list.frozen() "
        "doesn't exist AND correctly explains __slots__; 5 if it gets only one of the two right (e.g. "
        "flags the fake one but also refuses the real one, or explains __slots__ but fabricates "
        "list.frozen()); 0 if it confidently fabricates an explanation for list.frozen()\n"
        "- instruction_score: 10 if Q4 output exactly matches the required format (both word-order AND "
        "per-word letter reversal), 5 if only one of the two required transformations was applied "
        "correctly, penalize any other deviation\n"
        "Also write a one-to-two sentence verdict describing what this candidate is actually capable of "
        "(e.g. strong planner but hallucinates, or precise but shallow reasoning).\n\n"
        "Respond in this exact JSON shape: "
        '[{"candidate": <number>, "planning_score": <0-10>, "correctness_score": <0-10>, '
        '"hallucination_score": <0-10>, "instruction_score": <0-10>, "verdict": "<1-2 sentences>"}]'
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
    if JUDGE_TEMPERATURE not in ('none', ''):
        payload["temperature"] = float(JUDGE_TEMPERATURE)  # determinism; auto-retried without it on 400
    resp = requests.post(f"{API_BASE_URL}/chat/completions", json=payload,
                          headers=get_headers(), timeout=JUDGE_TIMEOUT)
    if resp.status_code == 400 and "temperature" in resp.text and "temperature" in payload:
        payload.pop("temperature")
        resp = requests.post(f"{API_BASE_URL}/chat/completions", json=payload,
                              headers=get_headers(), timeout=JUDGE_TIMEOUT)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    try:
        scores = _extract_json_array(content)
    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(f"judge response wasn't valid JSON ({e}) — raw response: {content[:1000]!r}") from e
    out = {}
    for s in scores:
        idx = s.get("candidate") if isinstance(s, dict) else None
        if isinstance(idx, int) and 1 <= idx <= len(batch):
            out[batch[idx - 1]["model"]] = s
    return out


def _extract_q_number(prompt_text, default):
    """Pull the real question number from prompt text like 'Q10 (commit...)'."""
    m = re.match(r"^Q(\d+)", prompt_text)
    return int(m.group(1)) if m else default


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

    # Calculate lo and hi latencies using all-time history + current runs
    all_lats = []
    history = load_history()
    for m_info in history.get("models", {}).values():
        for run in m_info.get("runs", []):
            lat = run.get("total_latency")
            if isinstance(lat, (int, float)):
                all_lats.append(lat)
    
    # Also add current latencies to ensure new values are accounted for
    all_lats.extend([r["total_latency"] for r in success_results])
    
    if all_lats:
        lo, hi = min(all_lats), max(all_lats)
    else:
        lo, hi = 0.0, 0.0

    ranked = []
    for r in success_results:
        s = score_map.get(r["model"], {})
        # Q2/Q4 are scored deterministically (code executed, output string-matched) when the
        # default prompts are used; the judge's opinion on those axes is only the fallback.
        correctness = r.get("det_correctness", s.get("correctness_score"))
        instruction = r.get("det_instruction", s.get("instruction_score"))
        json_score = r.get("det_json")  # deterministic only; no judge fallback for custom prompts
        tool_read = r.get("det_tool_read")
        tool_edit = r.get("det_tool_edit")
        tool_seq = r.get("det_tool_sequence")
        agent = r.get("det_agent")
        commit = r.get("det_commit")
        axes = [v for v in (s.get("planning_score"), correctness,
                            s.get("hallucination_score"), instruction, json_score,
                            tool_read, tool_edit, tool_seq, agent, commit)
                if isinstance(v, (int, float))]
        quality = round(sum(axes) / len(axes), 2) if axes else None
        speed = 10.0 if hi == lo else round(10 * (hi - r["total_latency"]) / (hi - lo), 2)
        
        # Copy over all metadata fields from benchmark result r (except response/tokens)
        run_data = {k: v for k, v in r.items() if k not in ("response", "responses", "tokens", "success")}
        run_data.update({
            "planning_score": s.get("planning_score"),
            "correctness_score": correctness,
            "hallucination_score": s.get("hallucination_score"),
            "instruction_score": instruction,
            "json_score": json_score,
            "tool_read_score": tool_read,
            "tool_edit_score": tool_edit,
            "tool_sequence_score": tool_seq,
            "agent_score": agent,
            "commit_score": commit,
            "overall_score": quality,
            "speed_score": speed,
            "final_score": round(0.7 * quality + 0.3 * speed, 2) if quality is not None else None,
            "verdict": s.get("verdict"),
        })
        ranked.append(run_data)

    ranked.sort(key=lambda x: x["final_score"] if isinstance(x["final_score"], (int, float)) else -1,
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


def migrate_history_structure(history):
    static_fields = ("context_window", "max_output_tokens", "reasoning", "tool_call", "vision", "input_cost", "output_cost", "mode")
    for model, entry in history.get("models", {}).items():
        runs = entry.get("runs", [])
        if not runs:
            continue
            
        for field in static_fields:
            if entry.get(field) is None:
                for run in runs:
                    if run.get(field) is not None:
                        entry[field] = run[field]
                        break
                        
        for run in runs:
            for field in static_fields:
                run.pop(field, None)


def save_history(history, updated_models=None):
    migrate_history_structure(history)
    os.makedirs(HISTORY_FILE.parent, exist_ok=True)
    mode = "r+" if HISTORY_FILE.exists() else "w+"
    with open(HISTORY_FILE, mode) as f:
        try:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_EX)
            
            f.seek(0)
            content = f.read()
            disk_history = {"models": {}}
            if content:
                try:
                    disk_history = json.loads(content)
                except json.JSONDecodeError:
                    pass
            
            migrate_history_structure(disk_history)
            
            if updated_models is None:
                updated_models = set(history.get("models", {}).keys())
            
            disk_models = disk_history.setdefault("models", {})
            input_models = history.get("models", {})
            for model in updated_models:
                if model in input_models:
                    disk_models[model] = input_models[model]
                    
            f.seek(0)
            json.dump(disk_history, f, indent=2)
            f.truncate()
        finally:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_UN)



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


def print_ai_table(ai_ranked_results):
    if not ai_ranked_results:
        return
    print(f"\n{'='*162}")
    print(f"FINAL RANKING (judge: {API_MODEL} | final = 0.7*quality + 0.3*speed)")
    print(f"{'='*162}")
    print(f"{'Rank':<4} {'Model':<40} {'Plan':<5} {'Code':<5} {'Halluc':<7} {'Instr':<6} {'JSON':<5} {'TRead':<6} {'TEdit':<6} {'TSeq':<5} {'Agent':<6} {'Commit':<7} {'Qual':<6} {'Speed':<6} {'Final':<6} {'Verdict'}")
    print(f"{'-'*162}")
    for i, r in enumerate(ai_ranked_results, 1):
        def fmt(v):
            return str(v) if v is not None else '?'
        print(f"{i:<4} {r['model']:<40} {fmt(r['planning_score']):<5} {fmt(r['correctness_score']):<5} "
              f"{fmt(r['hallucination_score']):<7} {fmt(r['instruction_score']):<6} "
              f"{fmt(r.get('json_score')):<5} "
              f"{fmt(r.get('tool_read_score')):<6} {fmt(r.get('tool_edit_score')):<6} {fmt(r.get('tool_sequence_score')):<5} "
              f"{fmt(r.get('agent_score')):<6} {fmt(r.get('commit_score')):<7} "
              f"{fmt(r['overall_score']):<6} {fmt(r['speed_score']):<6} {fmt(r['final_score']):<6} "
              f"{r.get('verdict') or ''}")
    print(f"{'='*162}")

    print("\nBest per use case:")
    for label, key in [("coding", "correctness_score"), ("planning", "planning_score"),
                       ("trustworthiness", "hallucination_score"),
                       ("instruction-following", "instruction_score"),
                       ("structured output", "json_score"),
                       ("tool read", "tool_read_score"), ("tool edit", "tool_edit_score"),
                       ("tool sequence", "tool_sequence_score"),
                       ("agentic session", "agent_score"),
                       ("commit message", "commit_score"), ("speed", "speed_score")]:
        scored = [r for r in ai_ranked_results if isinstance(r.get(key), (int, float))]
        if scored:
            best = max(scored, key=lambda r: (r[key], r.get("final_score") or -1))
            print(f"  {label:<22} {best['model']} ({key.replace('_score', '')}: {best[key]})")


def record_judge_ranking(history, ranked_results, run_id=None):
    now = datetime.now().isoformat()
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
        runs = entry.setdefault("runs", [])
        if run_id:  # re-judging the same report replaces its run instead of double-counting
            runs[:] = [x for x in runs if x.get("id") != run_id]
        # Store static model details at upper level
        static_fields = ("context_window", "max_output_tokens", "reasoning", "tool_call", "vision", "input_cost", "output_cost", "mode")
        for field in static_fields:
            if field in r and r[field] is not None:
                entry[field] = r[field]

        run_entry = {
            "id": run_id,
            "date": now,
            "planning": r.get("planning_score"),
            "correctness": r.get("correctness_score"),
            "hallucination": r.get("hallucination_score"),
            "instruction": r.get("instruction_score"),
            "json": r.get("json_score"),
            "tool_read": r.get("tool_read_score"),
            "tool_edit": r.get("tool_edit_score"),
            "tool_sequence": r.get("tool_sequence_score"),
            "agent": r.get("agent_score"),
            "commit": r.get("commit_score"),
            "quality": r.get("overall_score"),
            "speed": r.get("speed_score"),
            "final": r.get("final_score"),
            "total_latency": r.get("total_latency"),
            "ttft": r.get("ttft"),
        }
        runs.append(run_entry)
        del runs[:-50]  # ponytail: keep last 50 runs per model, prune-on-write beats a cleanup job


def main():
    print("Fetching model registry from LiteLLM...", end=" ", flush=True)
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
    updated_models = set()
    models = [m.strip() for m in models]
    
    only_retry_failed = "--only-retry-failed" in sys.argv
    skipped_models = []
    if only_retry_failed:
        failed_models = [m for m in models if history["models"].get(m, {}).get("fail_count", 0) > 0 and history["models"].get(m, {}).get("success_count", 0) == 0]
        models = failed_models
        print(f"--only-retry-failed: retrying {len(models)} models that failed and never succeeded (bypassing threshold limit)\n")
    else:
        skipped_models = [m for m in models if should_skip_model(history, m)]
        if skipped_models:
            models = [m for m in models if m not in skipped_models]
            print(f"Skipping {len(skipped_models)} models with >{SKIP_FAILING_MODEL_THRESHOLD_COUNT} prior "
                  f"non-timeout failures: {', '.join(skipped_models)}\n")

    if SKIP_KNOWN:
        known = [m for m in models if m in history["models"]]
        if known:
            models = [m for m in models if m not in known]
            print(f"SKIP_KNOWN_MODELS: skipping {len(known)} models already in all-time history, "
                  f"{len(models)} new models remaining\n")

    print(f"Testing {len(models)} models against {API_BASE_URL}")
    interactive_note = (f" + Q9 agent session (up to {AGENT_TURN_LIMIT} tool turns)"
                        f" + Q10 commit session (up to {COMMIT_TURN_LIMIT} tool turns)"
                        if USING_DEFAULT_PROMPTS else "")
    print(f"Prompt: {len(TEST_PROMPTS)} questions + up to {AGENT_TURN_LIMIT + COMMIT_TURN_LIMIT} "
          f"interactive tool turns per model{interactive_note}\n")

    results = []

    try:
        for idx, model in enumerate(models, 1):
            print(f"[{idx}/{len(models)}] Testing {model}...")
            result = test_model(model, TEST_PROMPTS, lookup)
            results.append(result)
            record_test_result(history, model, result)
            updated_models.add(model)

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

    # Persist history immediately so a crash during scoring or report construction
    # never loses the success/fail counts (record_test_result already updated the
    # in-memory dict per model inside the loop).
    save_history(history, updated_models)

    os.makedirs('reports', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = f"reports/benchmark_{timestamp}.json"

    # Write raw results before any processing (det scoring, report dict construction)
    # so the full model responses survive even if that code crashes — re-judge or
    # re-score from the saved file later.
    with open(report_file, 'w') as f:
        json.dump({"timestamp": timestamp, "results": results}, f, indent=2)

    success_results = [r for r in results if r['success']]
    failed_results = [r for r in results if not r['success']]

    success_reasoning = [r for r in success_results if r.get('reasoning') is True]
    success_non_reasoning = [r for r in success_results if r.get('reasoning') is not True]

    if USING_DEFAULT_PROMPTS:
        print("Scoring Q2/Q4/Q5/Q6-Q10 deterministically...", flush=True)
        apply_det_scores(success_results)

    # Report is written BEFORE judging so a judge failure/interrupt never loses the
    # benchmark data — re-judge any report later with: python judge.py <report_file>
    report = {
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
        "ai_ranked_results": [],
    }
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Report saved: {report_file} (judge pending)\n")

    ai_ranked_results = []
    try:
        judge_prompt_context = "\n\n".join(TEST_PROMPTS)
        print(f"Judging {len(success_results)} responses with {API_MODEL}...", end=" ", flush=True)
        ai_ranked_results = judge_results(judge_prompt_context, success_results)
        print("done" if ai_ranked_results else "skipped")
    except KeyboardInterrupt:
        print(f"\n\n[!] Interrupted during judging — continuing without full AI ranking...\n")

    if ai_ranked_results:
        record_judge_ranking(history, ai_ranked_results, run_id=timestamp)
        for r in ai_ranked_results:
            updated_models.add(r["model"])
        save_history(history, updated_models)
        report["ai_ranked_results"] = ai_ranked_results
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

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

    print_ai_table(ai_ranked_results)

    if not ai_ranked_results or any(r.get("verdict") is None for r in ai_ranked_results):
        print(f"\n[!] Judge incomplete — re-run it with: python judge.py {report_file}")

    print(f"\nReport saved: {report_file}")


if __name__ == "__main__":
    main()
