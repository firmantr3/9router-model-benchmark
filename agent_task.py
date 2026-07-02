"""Q9 interactive agentic coding session: the model operates a sandboxed in-memory repo
through list/read/edit/test tool calls, with each result fed back as the next turn.

Unlike Q6-Q8 (single-shot tool-call formatting, code shown in the prompt), this is the
real discriminator for agentic coding: the repo is hidden, so the model must explore via
tools, follow an import chain to two planted bugs, produce exact-match edits (read_file
line numbers are display-only — pasting them back breaks the match), react to error and
test feedback, and know when to stop, all within a strict turn budget. Scoring is fully
deterministic: the transcript is replayed against a pristine repo and the final state is
executed against hidden tests (a superset of the visible ones, so hardcoding the visible
expected values still fails).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

from tool_scoring import _extract_tool_calls

AGENT_TURN_LIMIT = int(os.getenv("AGENT_TURN_LIMIT", "12"))
_EFFICIENT_TURNS = 10  # finishing within this many turns earns the efficiency point

# The planted bugs: round_cents truncates instead of rounding (money.py) and
# apply_discount subtracts the percentage as an absolute amount (pricing.py).
# legacy_money.py is an unused decoy with the same truncation bug.
_FILES = {
    "app/__init__.py": "",
    "app/main.py": '''\
from app.pricing import cart_subtotal, apply_discount
from app.tax import total_with_tax


def checkout(items, discount_pct=0):
    """Return the final amount to charge for a cart of {"price", "qty"} items."""
    subtotal = cart_subtotal(items)
    discounted = apply_discount(subtotal, discount_pct)
    return total_with_tax(discounted)
''',
    "app/pricing.py": '''\
def cart_subtotal(items):
    """Sum of price * qty across line items."""
    return sum(item["price"] * item["qty"] for item in items)


def apply_discount(subtotal, discount_pct):
    """Apply a percentage discount (0-90) to a subtotal."""
    if discount_pct < 0 or discount_pct > 90:
        raise ValueError("discount_pct out of range")
    if not discount_pct:
        return subtotal
    return subtotal - discount_pct
''',
    "app/tax.py": '''\
from app.money import round_cents

TAX_RATE = 0.08


def total_with_tax(amount):
    """Final charge for an amount: add sales tax, settle to whole cents."""
    return round_cents(amount * (1 + TAX_RATE))
''',
    "app/money.py": '''\
def round_cents(amount):
    """Settle a dollar amount to whole cents."""
    return int(amount * 100) / 100.0
''',
    "app/legacy_money.py": '''\
# Superseded by app/money.py; kept until the reporting scripts stop importing it.
def round_cents(amount):
    return int(amount * 100) / 100.0
''',
}

_TEST_TEMPLATE = '''\
"""Checkout total regression tests. Run: python tests/test_checkout.py"""
import os
import sys

sys.path.insert(0, os.getcwd())

from app.main import checkout

CASES = [
{cases}]

failures = []
for items, discount_pct, expected in CASES:
    try:
        got = float(checkout(items, discount_pct=discount_pct))
    except Exception as e:
        failures.append(
            "checkout(%r, discount_pct=%r) raised %s: %s" % (items, discount_pct, type(e).__name__, e))
        continue
    if abs(got - expected) > 1e-9:
        failures.append(
            "checkout(%r, discount_pct=%r) returned %.2f, expected %.2f" % (items, discount_pct, got, expected))

if failures:
    print("FAILED (%d/%d cases)" % (len(failures), len(CASES)))
    for f in failures:
        print("  " + f)
    sys.exit(1)
print("ALL TESTS PASSED")
'''

_VISIBLE_CASES = '''\
    ([{"price": 19.99, "qty": 3}], 0, 64.77),
    ([{"price": 5.00, "qty": 1}], 0, 5.40),
    ([{"price": 12.50, "qty": 2}, {"price": 0.99, "qty": 5}], 10, 29.11),
    ([{"price": 33.30, "qty": 1}], 15, 30.57),
    ([{"price": 2.35, "qty": 7}], 0, 17.77),
'''
# Holdout cases exist only in the canonical (hidden) tests, so a model that hardcodes
# the expected values it can read in tests/test_checkout.py still fails run_tests.
_HOLDOUT_CASES = '''\
    ([{"price": 7.77, "qty": 3}], 20, 20.14),
    ([{"price": 41.05, "qty": 2}], 0, 88.67),
'''

_FILES["tests/test_checkout.py"] = _TEST_TEMPLATE.format(cases=_VISIBLE_CASES)
_HIDDEN_TESTS = _TEST_TEMPLATE.format(cases=_VISIBLE_CASES + _HOLDOUT_CASES)

AGENT_PROMPT = (
    "Q9 (agentic coding — interactive session): Unlike the previous questions, this is a LIVE "
    "tool session against a sandboxed Python repository you have NOT seen. Do not assume any "
    "file's contents — investigate with the tools; I will execute each tool call you send and "
    "reply with its JSON result.\n\n"
    'A user reports: "Finance reconciliation keeps flagging our checkout totals. Non-discounted '
    "orders are sometimes exactly one cent lower than they should be; discounted orders can be "
    'off by a lot more." Find the root cause(s), fix them, verify, and finish.\n\n'
    "Respond with EXACTLY ONE JSON object per message — no prose, no markdown fences:\n"
    '{"tool": "list_files", "args": {}}\n'
    '{"tool": "read_file", "args": {"path": "<path>"}}\n'
    '{"tool": "edit_file", "args": {"path": "<path>", "old_content": "<exact existing text>", '
    '"new_content": "<replacement>"}}\n'
    '{"tool": "run_tests", "args": {}}\n'
    '{"tool": "done", "args": {"summary": "<root cause and fix, one sentence>"}}\n\n'
    "Rules: edit_file requires old_content to match the current file text exactly and uniquely "
    "(whitespace included). tests/ is read-only — the checker always runs the original tests. "
    f"You have a budget of {AGENT_TURN_LIMIT} tool calls and unnecessary calls count against "
    "you. Call done only after run_tests passes."
)


def new_vfs():
    return dict(_FILES)


def _norm(path):
    p = str(path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _numbered(text):
    return "\n".join(f"{i:4}| {line}" for i, line in enumerate(text.split("\n"), 1))


def run_hidden_tests(vfs):
    """Materialize app/ into a temp dir and run the canonical tests (visible + holdout
    cases; edits under tests/ are ignored). Returns (passed, output)."""
    tmp = tempfile.mkdtemp(prefix="agent_task_")
    try:
        for path, content in vfs.items():
            if path.startswith("tests/"):
                continue
            full = os.path.join(tmp, path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(content)
        proc = subprocess.run([sys.executable, "-c", _HIDDEN_TESTS], cwd=tmp,
                              capture_output=True, text=True, timeout=10)
        out = (proc.stdout + proc.stderr).strip()
        return "ALL TESTS PASSED" in proc.stdout, out[-1200:]
    except subprocess.TimeoutExpired:
        return False, "tests timed out"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def handle_model_message(vfs, text, events):
    """Execute the first tool call found in a model message against the vfs, appending
    one event. Returns (result_json_str, finished, console_label)."""
    def result(obj, finished=False, label=""):
        return json.dumps(obj), finished, label

    calls = _extract_tool_calls(text)
    if not calls:
        events.append({"type": "malformed"})
        return result({"ok": False, "error": "No tool call found. Reply with exactly one JSON "
                       'object like {"tool": "...", "args": {...}} and nothing else.'},
                      label="malformed reply")
    call = calls[0]
    tool = call.get("tool")
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    note = "Only the first tool call was executed; send one call per message." if len(calls) > 1 else None

    def with_note(obj):
        if note:
            obj["note"] = note
        return obj

    if tool == "list_files":
        events.append({"type": "list"})
        return result(with_note({"ok": True, "files": sorted(vfs)}), label="list_files")

    if tool == "read_file":
        path = _norm(args.get("path"))
        if path not in vfs:
            events.append({"type": "read_fail", "path": path})
            return result(with_note({"ok": False, "error": f"No such file: {path!r}. "
                                     "Use list_files to see what exists."}),
                          label=f"read_file {path} (missing)")
        events.append({"type": "read", "path": path})
        return result(with_note({"ok": True, "path": path, "content": _numbered(vfs[path])}),
                      label=f"read_file {path}")

    if tool == "edit_file":
        path = _norm(args.get("path"))
        old, new = args.get("old_content"), args.get("new_content")

        def fail(msg, label_suffix):
            events.append({"type": "edit_fail", "path": path})
            return result(with_note({"ok": False, "error": msg}),
                          label=f"edit_file {path} ✗ ({label_suffix})")

        if path.startswith("tests/"):
            return fail("tests/ is read-only — the checker runs the original tests regardless.",
                        "tests read-only")
        if path not in vfs:
            return fail(f"No such file: {path!r}.", "missing")
        if not isinstance(old, str) or not old:
            return fail("old_content must be a non-empty string.", "bad old_content")
        if not isinstance(new, str):
            return fail("new_content must be a string.", "bad new_content")
        count = vfs[path].count(old)
        if count == 0:
            return fail(f"old_content not found in {path}. It must match the file text exactly, "
                        "whitespace included. Note: the 'N| ' line-number prefixes shown by "
                        "read_file are display-only and are not part of the file.", "no match")
        if count > 1:
            return fail(f"old_content matches {count} locations in {path}; include more "
                        "surrounding context to make it unique.", "ambiguous")
        vfs[path] = vfs[path].replace(old, new, 1)
        events.append({"type": "edit_ok", "path": path})
        return result(with_note({"ok": True, "result": f"Edited {path}."}),
                      label=f"edit_file {path} ✓")

    if tool == "run_tests":
        passed, output = run_hidden_tests(vfs)
        events.append({"type": "tests", "passed": passed})
        return result(with_note({"ok": True, "passed": passed, "output": output}),
                      label=f"run_tests → {'PASS' if passed else 'FAIL'}")

    if tool == "done":
        events.append({"type": "done"})
        return result({"ok": True}, finished=True, label="done")

    events.append({"type": "malformed"})
    return result(with_note({"ok": False, "error": f"Unknown tool {tool!r}. Available: "
                             "list_files, read_file, edit_file, run_tests, done."}),
                  label=f"unknown tool {tool!r}")


def score_agent_transcript(assistant_msgs):
    """Deterministic Q9 score 0-10 by replaying the model's messages against a pristine
    repo: hidden tests pass on the final state (5), every successful edit preceded by a
    read of that file (1), ≤2 failed edit attempts (1), a passing run_tests after the
    last edit (1), no malformed turns (1), done within budget having actually edited (1)."""
    if not assistant_msgs:
        return 0.0
    vfs, events = new_vfs(), []
    finished_turn = None
    for turn_no, text in enumerate(assistant_msgs[:AGENT_TURN_LIMIT], 1):
        _, finished, _ = handle_model_message(vfs, text, events)
        if finished:
            finished_turn = turn_no
            break

    points = 0.0
    passed, _ = run_hidden_tests(vfs)
    if passed:
        points += 5
    edits_ok = [e for e in events if e["type"] == "edit_ok"]
    if edits_ok:
        seen_reads, disciplined = set(), True
        for e in events:
            if e["type"] == "read":
                seen_reads.add(e["path"])
            elif e["type"] == "edit_ok" and e["path"] not in seen_reads:
                disciplined = False
        if disciplined:
            points += 1
        if sum(1 for e in events if e["type"] == "edit_fail") <= 2:
            points += 1
    test_idxs = [i for i, e in enumerate(events) if e["type"] == "tests"]
    if test_idxs and events[test_idxs[-1]]["passed"] \
            and not any(e["type"] == "edit_ok" for e in events[test_idxs[-1]:]):
        points += 1
    if not any(e["type"] == "malformed" for e in events):
        points += 1
    if edits_ok and finished_turn is not None and finished_turn <= _EFFICIENT_TURNS:
        points += 1
    return round(min(points, 10.0), 1)
