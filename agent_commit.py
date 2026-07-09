"""Q5 interactive commit-message generation: the model receives a Q5 prompt
that invokes the /caveman-commit skill, instructs it to read the skill and inspect
staged changes, and forbids git_commit (skill boundary). It must explore skills,
inspect staged changes via git tools, and produce a Conventional Commits message.

All tool implementations live in agent_tools — this module only owns the
Q5-specific context setup, the commit-message scorer, and the interaction loop.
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


def expand_skill_commands(text, skills_dir=None):
    """Parser layer: detect /skill-name slash-commands in prompt text, expand each
    to a short instruction telling the model to load that skill via read_skill.
    Only expands names whose SKILL.md exists under skills_dir; unknown slashes left
    intact. Keeps the visible prompt minimal/realistic while ensuring the model knows
    which skill to read — no tool list or step-by-step (those come from the API payload
    and the skill's own content)."""
    if not text or skills_dir is None:
        return text

    def repl(m):
        name = m.group(1)
        if (skills_dir / name / "SKILL.md").is_file():
            return (f'[Skill "{name}" requested: call read_skill(name="{name}") '
                    "to load its rules, then follow them.]")
        return m.group(0)

    return re.sub(r"/([a-z][a-z0-9-]*)", repl, text)

# Event types that count as "the model inspected staged changes before committing".
# Fired by _git_staged/_git_status ("inspect_staged") and _git_diff ("inspect_diff")
# in agent_tools — including when reached via the bash git router.
_INSPECT_EVENTS = ("inspect_staged", "inspect_diff")


def _inspected_staged(events):
    """True if the session logged at least one staged-inspection event."""
    return any(e.get("type") in _INSPECT_EVENTS for e in events)


def _used_git_commit(events):
    """True if the model called git_commit (or `git commit` via bash) instead of
    outputting the message via done. The caveman-commit skill §Boundaries says:
    'Only generates the commit message. Does not run git commit.'"""
    return any(e.get("type") == "git_commit_used" for e in events)

# ---------------------------------------------------------------------------
# Deterministic scorer — reused by main.py
# ---------------------------------------------------------------------------
def _staged_keywords(staged):
    """Keywords a good commit message should plausibly mention, derived from the
    staged diff: path components and stems (e.g. warehouse/ledger.py →
    'warehouse', 'ledger') plus identifiers on changed lines. Falls back to the
    variant-1 list when no diff is available (standalone/legacy replay)."""
    if not staged:
        return ("pricing", "money", "discount", "round_cents", "round")
    kws = set()
    for path, ch in staged.items():
        for part in re.split(r"[/.]", path):
            if part and part not in ("py", "app", "tests", "__init__"):
                kws.add(part.lower())
        old_lines = set((ch.get("old") or "").splitlines())
        new_lines = set((ch.get("new") or "").splitlines())
        for line in old_lines.symmetric_difference(new_lines):
            for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", line):
                kws.add(ident.lower())
    return tuple(kws)


def score_commit_message(response_text, staged=None):
    """Deterministic Q5 score 0-10:
    - 0 if no commit message found (no code block containing a CC subject line)
    - 4 pts: subject line matches Conventional Commits format
    - 2 pts: subject ≤72 chars
    - 2 pts: mentions at least one changed file/symbol (keywords derived from the
      staged diff; falls back to the variant-1 list pricing/money/... when no diff)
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
    if any(kw in lower for kw in _staged_keywords(staged)):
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
    """Build the ToolContext for a Q5 session. *staged* (from Q4's actual edits) takes
    precedence over the canned _STAGED diff so the commit message reflects what the model
    really changed in Q4; None falls back to _STAGED for standalone replay/scoring."""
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


def score_commit_session(assistant_msgs, staged=None):
    """Replay the model's commit session and return (commit_message or None, score 0-10).
    staged is the Q4-derived {path: {"old","new"}} diff (None = canned _STAGED);
    it is threaded into handle_commit_tool and score_commit_message so keyword
    scoring is variant-aware, mirroring run_commit_loop.
    Applies the same penalties as run_commit_loop:
    - blind commit (no staged inspection): base * 0.5
    - git_commit violation (skill says don't run git commit): base * 0.5 (stacks)"""
    if not assistant_msgs:
        return None, 0.0
    events = []
    commit_msg = None
    for text in assistant_msgs[:COMMIT_TURN_LIMIT]:
        _, finished, _ = handle_commit_tool(text, events, staged=staged)
        if finished:
            for e in reversed(events):
                if e["type"] == "done":
                    commit_msg = e.get("commit_message", "")
                    break
            break

    if commit_msg:
        base = score_commit_message(commit_msg, staged=staged)
    else:
        for text in reversed(assistant_msgs):
            commit_msg = _detect_commit_message(text)
            if commit_msg:
                base = score_commit_message(commit_msg, staged=staged)
                break
        else:
            return None, 0.0

    score = base
    if not _inspected_staged(events):
        score = round(score * 0.5, 1)
    if _used_git_commit(events):
        score = round(score * 0.5, 1)
    return commit_msg, score


def run_commit_loop(model_name, messages, stream_fn, timeout, staged=None, log_fn=None):
    """Multi-turn interactive session for Q5.
    stream_fn is _stream_turn from main (injected to avoid circular import).
    staged is the Q4-derived {path: {"old","new"}} diff (None = canned _STAGED for
    standalone use). log_fn, if given, is called per turn to record tool input/output.
    Returns (turns, commit_message, score, error, violated).

    Q5 starts a fresh session (no Q1–Q4 history), so the model must proactively
    inspect staged changes via git tools before writing the commit message. Penalties:
    - blind commit (no staged inspection): base * 0.5
    - git_commit violation (skill says don't run git commit): base * 0.5 (stacks)
    Both flow into commit_score, which in turn gates the agent score in apply_det_scores."""
    turns = []
    prompt = expand_skill_commands(COMMIT_AGENT_PROMPT, SKILLS_DIR)
    error = None
    commit_msg = None
    session_events = []  # shared across turns so inspection is detectable pre-commit

    for turn_no in range(1, COMMIT_TURN_LIMIT + 1):
        print(f"\n  Q5 turn {turn_no}/{COMMIT_TURN_LIMIT}: waiting (timeout {timeout}s)...",
              end=" ", flush=True)
        messages.append({"role": "user", "content": prompt})
        turn = stream_fn(model_name, messages)
        if "error" in turn:
            error = turn["error"]
            print(f"✗ {error} (commit session ended)")
            break
        messages.append({"role": "assistant", "content": turn["response"]})
        result_json, finished, label = handle_commit_tool(turn["response"], session_events, staged=staged)
        print(f"✓ {label} ({turn['latency']:.2f}s)")
        if log_fn:
            log_fn(model_name, turn["response"], result_json, finished, label)
        turns.append({"question": 5, "agent": True, "prompt": prompt,
                      "inspected": _inspected_staged(session_events), **turn})
        if finished:
            result_data = json.loads(result_json)
            commit_msg = result_data.get("commit_message", "")
            break
        prompt = result_json

    if commit_msg is None and turns:
        commit_msg = _detect_commit_message(turns[-1]["response"])

    base = score_commit_message(commit_msg, staged=staged) if commit_msg else 0.0
    inspected = _inspected_staged(session_events)
    violated = _used_git_commit(session_events)
    score = base
    if not inspected:
        score = round(score * 0.5, 1)
    if violated:
        score = round(score * 0.5, 1)
    return turns, commit_msg, score, error, violated
