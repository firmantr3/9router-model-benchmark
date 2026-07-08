"""Q10 interactive commit-message generation: the model receives a bare skill
invocation ("/caveman-commit staged") and must explore available skills, inspect
staged changes via git tools, and produce a Conventional Commits message.

All tool implementations live in agent_tools — this module only owns the
Q10-specific context setup, the commit-message scorer, and the interaction loop.
"""
import json
import os
import re
from pathlib import Path

from agent_tools import (ToolContext, execute_tool,
                         _CC_SUBJECT_RE, _detect_commit_message)

COMMIT_TURN_LIMIT = int(os.getenv("COMMIT_TURN_LIMIT", "8"))
COMMIT_AGENT_PROMPT = "/caveman-commit staged"
SKILLS_DIR = Path(__file__).resolve().parent / "skills"

# ---------------------------------------------------------------------------
# Deterministic scorer — reused by main.py
# ---------------------------------------------------------------------------
def score_commit_message(response_text):
    """Deterministic Q10 score 0-10:
    - 0 if no commit message found (no code block containing a CC subject line)
    - 4 pts: subject line matches Conventional Commits format
    - 2 pts: subject ≤72 chars
    - 2 pts: mentions at least one changed file/symbol (pricing/money/discount/round)
    - 2 pts: no trailing period on subject, no "This commit", no AI attribution fluff
    """
    if not response_text or not response_text.strip():
        return 0.0

    fence_m = re.search(r"```[^\n]*\n(.*?)```", response_text, re.DOTALL)
    candidate = fence_m.group(1).strip() if fence_m else response_text.strip()
    if not candidate:
        return 0.0

    subject = candidate.splitlines()[0].strip()
    if not _CC_SUBJECT_RE.match(subject):
        return 0.0

    points = 4.0
    if len(subject) <= 72:
        points += 2.0
    lower = candidate.lower()
    if any(kw in lower for kw in ("pricing", "money", "discount", "round_cents", "round")):
        points += 2.0
    bad = (
        subject.endswith(".") or
        re.search(r"\bthis commit\b", lower) or
        re.search(r"\bgenerated with\b|\bai attribution\b|\bclaude\b", lower)
    )
    if not bad:
        points += 2.0
    return round(min(points, 10.0), 1)


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------
_STAGED = {
    "app/pricing.py": {
        "old": "    return subtotal - discount_pct\n",
        "new": "    return subtotal * (1 - discount_pct / 100)\n",
    },
    "app/money.py": {
        "old": "    return int(amount * 100) / 100.0\n",
        "new": "    return round(amount, 2)\n",
    },
}


def _new_commit_ctx(staged=None):
    """Build the ToolContext for a Q10 session. *staged* (from Q9's actual edits) takes
    precedence over the canned _STAGED diff so the commit message reflects what the model
    really changed in Q9; None falls back to _STAGED for standalone replay/scoring."""
    if staged is None:
        staged = _STAGED
    files = {p: ch["new"] for p, ch in staged.items()}
    ctx = ToolContext(files=files)
    ctx.skills_dir = SKILLS_DIR
    ctx.staged = staged
    return ctx


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def handle_commit_tool(text, events, staged=None):
    """Parse and execute the first tool call in text against the commit sandbox.
    Returns (result_json_str, finished, label)."""
    ctx = _new_commit_ctx(staged=staged)
    ctx.events = events
    return execute_tool(text, ctx)


def score_commit_session(assistant_msgs):
    """Replay the model's commit session and return (commit_message or None, score 0-10)."""
    if not assistant_msgs:
        return None, 0.0
    events = []
    commit_msg = None
    for text in assistant_msgs[:COMMIT_TURN_LIMIT]:
        _, finished, _ = handle_commit_tool(text, events)
        if finished:
            for e in reversed(events):
                if e["type"] == "done":
                    commit_msg = e.get("commit_message", "")
                    break
            break

    if commit_msg:
        return commit_msg, score_commit_message(commit_msg)

    for text in reversed(assistant_msgs):
        msg = _detect_commit_message(text)
        if msg:
            return msg, score_commit_message(msg)
    return None, 0.0


def run_commit_loop(model_name, messages, stream_fn, timeout, staged=None, log_fn=None):
    """Multi-turn interactive session for Q10.
    stream_fn is _stream_turn from main (injected to avoid circular import).
    staged is the Q9-derived {path: {"old","new"}} diff (None = canned _STAGED for
    standalone use). log_fn, if given, is called per turn to record tool input/output.
    Returns (turns, commit_message, score, error)."""
    turns = []
    prompt = COMMIT_AGENT_PROMPT
    error = None
    commit_msg = None

    for turn_no in range(1, COMMIT_TURN_LIMIT + 1):
        print(f"\n  Q10 turn {turn_no}/{COMMIT_TURN_LIMIT}: waiting (timeout {timeout}s)...",
              end=" ", flush=True)
        messages.append({"role": "user", "content": prompt})
        turn = stream_fn(model_name, messages)
        if "error" in turn:
            error = turn["error"]
            print(f"✗ {error} (commit session ended)")
            break
        messages.append({"role": "assistant", "content": turn["response"]})
        events = []
        result_json, finished, label = handle_commit_tool(turn["response"], events, staged=staged)
        print(f"✓ {label} ({turn['latency']:.2f}s)")
        if log_fn:
            log_fn(model_name, turn["response"], result_json, finished, label)
        turns.append({"question": 10, "agent": True, "prompt": prompt, **turn})
        if finished:
            result_data = json.loads(result_json)
            commit_msg = result_data.get("commit_message", "")
            break
        prompt = result_json

    if commit_msg is None and turns:
        commit_msg = _detect_commit_message(turns[-1]["response"])

    score = score_commit_message(commit_msg) if commit_msg else 0.0
    return turns, commit_msg, score, error
