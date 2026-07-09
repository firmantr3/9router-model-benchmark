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
from tool_scoring import (Q1_PROMPT, Q2_PROMPT, Q3_PROMPT,
                          Q3_REPO, Q3_TURN_LIMIT, handle_q3_message,
                          score_tool_read, score_tool_edit, score_tool_sequence_transcript)
from agent_task import (AGENT_TURN_LIMIT, get_agent_task, pick_agent_task_variant,
                       score_agent_subaxes)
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
    Q1_PROMPT,

    Q2_PROMPT,
]

# Q3 is interactive (read→edit tool loop against a hidden VFS), run separately from
# the single-shot Q1/Q2 turns — see run_q3_loop / test_model.

TEST_PROMPT = os.getenv('TEST_PROMPT')
TEST_PROMPTS = TEST_PROMPT.split('\n---\n') if TEST_PROMPT else DEFAULT_PROMPTS
# All scoring is deterministic (Q1-Q2 tool formatting + Q3/Q4 agentic + Q5 commit).
# Q3 is now an interactive read→edit loop (formerly single-shot); Q4 is the full
# multi-bug agentic session; Q5 is the commit session.
# No LLM judge needed — custom prompts can still be scored deterministically.
USING_DEFAULT_PROMPTS = TEST_PROMPT is None

# Hard constraint: the 9router gateway injects persona/style directives (e.g. "caveman",
# "ponytail") into requests. Those are irrelevant to benchmarking a model's actual capability
# and would corrupt test answers, so the system prompt explicitly overrides them.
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
TEST_TIMEOUT = int(os.getenv('TEST_TIMEOUT', '10'))
TEST_DELAY = float(os.getenv('TEST_DELAY', '1'))
TEST_RETRY_MAX = int(os.getenv('TEST_RETRY_MAX', '2'))
TEST_RETRY_DELAY = float(os.getenv('TEST_RETRY_DELAY', '2'))
MAX_TOKENS = int(os.getenv('MAX_TOKENS', '8000'))  # increased for tool-call responses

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
    so every Q4/Q5 tool call's input and output is inspectable for debugging."""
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


def run_agent_loop(model_name, messages, agent_prompt, turn_limit, vfs_factory, msg_handler,
                   q_label=4):
    """Interactive agentic session: the model drives list/read/edit/test tool calls
    against a sandboxed in-memory repo, each tool result fed back as the next user turn.
    Used for Q3 (single-file read→edit) and Q4 (full multi-bug). q_label sets the
    question number stamped on each turn (for scoring).
    A turn error (timeout/429) ends the session without failing the model — the
    transcript so far still gets scored. Hard cap at 50 turns to prevent infinite loops.
    Returns (turns, error, vfs)."""
    vfs, events, turns = vfs_factory(), [], []
    prompt, error = agent_prompt, None
    HARD_CAP = 50
    max_turns = min(turn_limit, HARD_CAP)
    for turn_no in range(1, max_turns + 1):
        print(f"\n  Q{q_label} turn {turn_no}/{turn_limit}: waiting (timeout {TEST_TIMEOUT}s)...",
              end=" ", flush=True)
        messages.append({"role": "user", "content": prompt})
        turn = _stream_turn(model_name, messages)
        if "error" in turn:
            error = turn["error"]
            print(f"✗ {error} (agent session ended)")
            break
        messages.append({"role": "assistant", "content": turn["response"]})
        result, finished, label = msg_handler(vfs, turn["response"], events)
        print(f"✓ {label} ({turn['latency']:.2f}s)")
        _log_tool_call(model_name, turn["response"], result, finished, label)
        turns.append({"question": q_label, "agent": True, "prompt": prompt, **turn})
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
    agent_task_variant = None
    if USING_DEFAULT_PROMPTS:
        # Q3: interactive read→diagnose→edit loop against a hidden single-file repo.
        # Discriminates models that can format tool calls but can't operate a real
        # read-before-edit loop (the code is NOT shown — they must read it via tools).
        q3_turns, q3_error, _ = run_agent_loop(
            model_name, messages, Q3_PROMPT, Q3_TURN_LIMIT,
            lambda: dict(Q3_REPO), handle_q3_message, q_label=3)
        turns.extend(q3_turns)
        if q3_error and agent_error is None:
            agent_error = f"Q3: {q3_error}"

        agent_task_variant = pick_agent_task_variant(model_name)
        agent_prompt, agent_turn_limit, agent_new_vfs, agent_build_staged, \
            agent_q4_succeeded, agent_handle_msg, _agent_score_fn = get_agent_task(agent_task_variant)
        agent_turns, agent_error, q4_vfs = run_agent_loop(
            model_name, messages, agent_prompt, agent_turn_limit,
            agent_new_vfs, agent_handle_msg, q_label=4)
        turns.extend(agent_turns)
        # Q5 (commit) starts fresh: drop the Q1-Q4 conversation so the model must
        # proactively inspect staged changes via the skill's git tools
        # (git_staged/git_diff). Bad models ask what to commit; good ones
        # check the staged diff first, then write the Conventional Commits
        # message. The staged diff is still the model's own Q4 edits; the
        # session is skipped when Q4 didn't solve the repo.
        if agent_q4_succeeded(q4_vfs):
            commit_messages = ([{"role": "system", "content": TEST_SYSTEM_PROMPT}]
                               if TEST_SYSTEM_PROMPT else [])
            commit_turns, commit_msg, commit_score, commit_error, commit_violation = run_commit_loop(
                model_name, commit_messages, _stream_turn, TEST_TIMEOUT,
                staged=agent_build_staged(q4_vfs), log_fn=_log_tool_call)
            turns.extend(commit_turns)
            commit_result = (commit_msg, commit_score, commit_error, commit_violation)
        else:
            commit_skipped = "Q4 failed: hidden tests do not pass on final repo (or no edits made)"

    # Q4 agent turns are scored mechanically by replay and kept out of the judge's view.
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
    if agent_task_variant:
        extra["agent_task_variant"] = agent_task_variant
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
        # apply_det_scores (meant for genuine 0s) doesn't double-punish Q4.
        extra["commit_skipped"] = commit_skipped
        extra["commit_score"] = 0.0
    return build_result(True, extra)


def apply_det_scores(success_results):
    """Compute deterministic Q1-Q5 scores from stored responses in place."""
    for r in success_results:
        turns = r.get("responses", [])
        # Q1/Q2 (tool formatting) are the first 2 single-shot turns (indices 0, 1)
        if len(turns) >= 1:
            r["det_tool_read"] = score_tool_read(turns[0]["response"])
        if len(turns) >= 2:
            r["det_tool_edit"] = score_tool_edit(turns[1]["response"])
        # Q3 (tool sequence) is now interactive: replay the Q3 agent transcript
        q3_msgs = [t["response"] for t in turns if t.get("question") == 3 and t.get("agent")]
        if q3_msgs:
            r["det_tool_sequence"] = score_tool_sequence_transcript(q3_msgs)
        # Q4 agent session: extract sub-axes from transcript replay
        agent_msgs = [t["response"] for t in turns if t.get("question") == 4 and t.get("agent")]
        if agent_msgs:
            _variant = r.get("agent_task_variant", "1")
            _, _, _, _, _, _, agent_score_fn = get_agent_task(_variant)
            r["det_agent"] = agent_score_fn(agent_msgs)
            # Sub-axes from the same transcript: planning/correctness/hallucination/instruction/json
            sub = score_agent_subaxes(agent_msgs, _variant)
            r["det_planning"] = sub.get("planning")
            r["det_correctness"] = sub.get("correctness")
            r["det_hallucination"] = sub.get("hallucination")
            r["det_instruction"] = sub.get("instruction")
            r["det_json"] = sub.get("json")
        # Q5 commit score
        commit_score = r.get("commit_score")
        if commit_score is not None:
            r["det_commit"] = commit_score
            if not r.get("commit_violation"):
                q5_msgs = [t.get("response", "") for t in turns
                            if t.get("question") == 5]
                if any("git_commit" in msg or "git commit" in msg
                       for msg in q5_msgs):
                    r["commit_violation"] = True
                    commit_score = round(commit_score * 0.5, 1)
                    r["det_commit"] = commit_score
            if not r.get("commit_skipped") and "det_agent" in r:
                if commit_score < 5.0:
                    r["det_agent"] = round(r["det_agent"] * 0.5, 1)
                elif commit_score < 8.0:
                    r["det_agent"] = round(r["det_agent"] * 0.75, 1)


def _extract_q_number(prompt_text, default):
    """Pull the real question number from prompt text like 'Q1 (tool use...)'."""
    m = re.match(r"^Q(\d+)", prompt_text)
    return int(m.group(1)) if m else default


def rank_results(success_results):
    """Compute overall scores from deterministic axes only (no LLM judge)."""
    if not success_results:
        return []

    all_lats = []
    history = load_history()
    for m_info in history.get("models", {}).values():
        for run in m_info.get("runs", []):
            lat = run.get("total_latency")
            if isinstance(lat, (int, float)):
                all_lats.append(lat)
    all_lats.extend([r["total_latency"] for r in success_results])
    
    lo, hi = (0.0, 0.0) if not all_lats else (min(all_lats), max(all_lats))

    ranked = []
    for r in success_results:
        planning = r.get("det_planning")
        correctness = r.get("det_correctness")
        hallucination = r.get("det_hallucination")
        instruction = r.get("det_instruction")
        json_score = r.get("det_json")
        tool_read = r.get("det_tool_read")
        tool_edit = r.get("det_tool_edit")
        tool_seq = r.get("det_tool_sequence")
        agent = r.get("det_agent")
        commit = r.get("det_commit")
        axes = [v for v in (planning, correctness, hallucination, instruction, json_score,
                            tool_read, tool_edit, tool_seq, agent, commit)
                if isinstance(v, (int, float))]
        quality = round(sum(axes) / len(axes), 2) if axes else None
        speed = 10.0 if hi == lo else round(10 * (hi - r["total_latency"]) / (hi - lo), 2)
        
        run_data = {k: v for k, v in r.items() if k not in ("response", "responses", "tokens", "success")}
        run_data.update({
            "planning_score": planning,
            "correctness_score": correctness,
            "hallucination_score": hallucination,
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


def print_table(ranked_results):
    if not ranked_results:
        return
    print(f"\n{'='*160}")
    print(f"FINAL RANKING (all deterministic | final = 0.7*quality + 0.3*speed)")
    print(f"{'='*160}")
    print(f"{'Rank':<4} {'Model':<35} {'Plan':<5} {'Code':<5} {'Halluc':<7} {'Instr':<6} {'JSON':<5} {'TRead':<6} {'TEdit':<6} {'TSeq':<5} {'Agent':<6} {'Commit':<7} {'Qual':<6} {'Speed':<6} {'Final':<6}")
    print(f"{'-'*160}")
    for i, r in enumerate(ranked_results, 1):
        def fmt(v):
            return str(v) if v is not None else '?'
        print(f"{i:<4} {r['model']:<35} {fmt(r.get('planning_score')):<5} {fmt(r.get('correctness_score')):<5} "
              f"{fmt(r.get('hallucination_score')):<7} {fmt(r.get('instruction_score')):<6} "
              f"{fmt(r.get('json_score')):<5} "
              f"{fmt(r.get('tool_read_score')):<6} {fmt(r.get('tool_edit_score')):<6} {fmt(r.get('tool_sequence_score')):<5} "
              f"{fmt(r.get('agent_score')):<6} {fmt(r.get('commit_score')):<7} "
              f"{fmt(r['overall_score']):<6} {fmt(r['speed_score']):<6} {fmt(r['final_score']):<6}")
    print(f"{'='*160}")

    print("\nBest per axis:")
    for label, key in [("planning", "planning_score"), ("correctness", "correctness_score"),
                       ("hallucination", "hallucination_score"),
                       ("instruction", "instruction_score"),
                       ("structured output", "json_score"),
                       ("tool read", "tool_read_score"), ("tool edit", "tool_edit_score"),
                       ("tool sequence", "tool_sequence_score"),
                       ("agentic session", "agent_score"),
                       ("commit message", "commit_score"), ("speed", "speed_score")]:
        scored = [r for r in ranked_results if isinstance(r.get(key), (int, float))]
        if scored:
            best = max(scored, key=lambda r: (r[key], r.get("final_score") or -1))
            print(f"  {label:<22} {best['model']} ({key.replace('_score', '')}: {best[key]})")


def record_ranking(history, ranked_results, run_id=None):
    now = datetime.now().isoformat()
    for r in ranked_results:
        score = r.get("overall_score")
        if not isinstance(score, (int, float)):
            continue
        entry = history["models"].setdefault(r["model"], {"fail_count": 0, "success_count": 0})
        if score >= entry.get("best_overall_score", -1):
            entry["best_overall_score"] = score
        entry["last_overall_score"] = score
        runs = entry.setdefault("runs", [])
        if run_id:
            runs[:] = [x for x in runs if x.get("id") != run_id]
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
        del runs[:-50]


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
    print(f"Prompt: {len(TEST_PROMPTS)} tool-format questions + Q4 agent session (up to "
          f"{AGENT_TURN_LIMIT} tool turns) + Q5 commit session (up to {COMMIT_TURN_LIMIT} tool turns)\n")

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
        print("Scoring Q1-Q5 deterministically...", flush=True)
        apply_det_scores(success_results)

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
        "ranked_results": [],
    }
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Report saved: {report_file}\n")

    ranked_results = rank_results(success_results)

    if ranked_results:
        record_ranking(history, ranked_results, run_id=timestamp)
        for r in ranked_results:
            updated_models.add(r["model"])
        save_history(history, updated_models)
        report["ranked_results"] = ranked_results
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

    print_table(ranked_results)

    print(f"\nReport saved: {report_file}")


if __name__ == "__main__":
    main()
