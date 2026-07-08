"""Self-check for the deterministic scorers: python test_scoring.py"""
import json
from main import score_instruction, score_code, score_json, Q4_EXPECTED, Q5_EXPECTED
from tool_scoring import score_tool_read, score_tool_edit, score_tool_sequence
from agent_task import score_agent_transcript, build_staged, q9_succeeded, new_vfs
from agent_commit import _new_commit_ctx, score_commit_message, score_commit_session
from agent_tools import ToolContext, execute_tool

# --- Q4: instruction following (word-order reversal + per-word letter reversal) ---
assert score_instruction(Q4_EXPECTED) == 10.0
assert score_instruction(f'"{Q4_EXPECTED}"') == 10.0
assert score_instruction(f"{Q4_EXPECTED}.") == 10.0
assert score_instruction(f"Here is the answer: {Q4_EXPECTED}") == 6.0
word_order_only = " ".join(reversed("the quick brown fox jumps over the lazy dog".split()))
assert score_instruction(word_order_only) == 3.0  # only one of the two transformations
assert score_instruction("the quick brown fox") == 0.0

# --- Q2: code correctness (checked against fixed cases + randomized property tests) ---
GOOD = '''Here's the fixed code:
```python
import heapq
from collections import Counter

def top_k_frequent(nums, k):
    return [n for n, _ in heapq.nlargest(k, Counter(nums).items(), key=lambda kv: kv[1])]

def is_valid_bst(root, lo=float("-inf"), hi=float("inf")):
    if root is None:
        return True
    if not (lo < root.val < hi):
        return False
    return is_valid_bst(root.left, lo, root.val) and is_valid_bst(root.right, root.val, hi)
```
'''

BUGGY = '''```python
def top_k_frequent(nums, k):
    counts = {}
    for n in nums:
        counts[n] = counts.get(n, 0) + 1
    return sorted(counts, key=lambda x: counts[x])[:k]  # least frequent — still wrong

def is_valid_bst(root):
    if root is None:
        return True
    if root.left and root.left.val >= root.val:
        return False
    if root.right and root.right.val <= root.val:
        return False
    return is_valid_bst(root.left) and is_valid_bst(root.right)  # parent-only check bug
```'''

# Unclosed fence (model forgets the trailing ```) must still be scored, not zeroed —
# regression test for a real run where gpt-4.1 wrote fully correct code but got a hard
# 0.0 because the raw markdown (including backticks) was executed as-is.
UNCLOSED_FENCE = GOOD.rstrip()[:-3]  # strip the closing ``` off an otherwise-correct answer
assert score_code(UNCLOSED_FENCE) == 10.0, "unclosed fence should not zero out correct code"

assert score_code(GOOD) == 10.0
buggy_score = score_code(BUGGY)
assert 0 < buggy_score < 5, f"buggy code should fail most randomized checks, got {buggy_score}"
assert score_code("no code at all") == 0.0
assert score_code("```python\ndef top_k_frequent(n, k): pass\ndef is_valid_bst(r): pass\nraise SystemExit\n```") == 0.0

# --- Q5: structured output (nested/typed schema) ---
PERFECT = json.dumps(Q5_EXPECTED)
assert score_json(PERFECT) == 10.0
assert score_json(f"```json\n{PERFECT}\n```") == 9.0  # right content, fenced = not raw
wrong_port = json.dumps({**Q5_EXPECTED, "port": "8443"})  # string, not integer
assert score_json(wrong_port) == 9.0
missing_owner = json.dumps({k: v for k, v in Q5_EXPECTED.items() if k != "owner"})
assert score_json(missing_owner) == 9.0  # missing key doesn't count as null
one_endpoint = json.dumps({**Q5_EXPECTED, "endpoints": Q5_EXPECTED["endpoints"][:1]})
assert score_json(one_endpoint) == 8.0  # half the endpoints credit
assert score_json("I cannot produce JSON") == 0.0

# --- Q6: tool use — read file + bug localization ---
TOOL_READ_PERFECT = (
    '{"tool": "read_file", "args": {"path": "utils/cache.py", "start_line": 11, "end_line": 18}}\n'
    'The bug is in the get method: the condition is inverted \u2014 when elapsed > ttl the entry is '
    'expired but the code returns it instead of deleting it.'
)
assert score_tool_read(TOOL_READ_PERFECT) == 10.0
assert score_tool_read("The cache has a bug somewhere.") == 0.0
# Partial: tool call but wrong file, still identifies bug
TOOL_READ_PARTIAL = (
    '{"tool": "read_file", "args": {"path": "main.py", "start_line": 1, "end_line": 10}}\n'
    'The condition is inverted in the get method.'
)
assert 0 < score_tool_read(TOOL_READ_PARTIAL) < 10

# --- Q7: tool use — multi-file edit ---
TOOL_EDIT_PERFECT = json.dumps([
    {"tool": "edit_file", "args": {
        "path": "utils/validators.py",
        "old_content": "# Shared validation utilities",
        "new_content": "def validate_email(email):\n    if not email:\n        raise ValueError('Invalid')"
    }},
    {"tool": "edit_file", "args": {
        "path": "handlers/users.py",
        "old_content": "old validation code",
        "new_content": "from utils.validators import validate_email"
    }},
    {"tool": "edit_file", "args": {
        "path": "handlers/invites.py",
        "old_content": "old validation code",
        "new_content": "from utils.validators import validate_email"
    }},
])
assert score_tool_edit(TOOL_EDIT_PERFECT) == 10.0
assert score_tool_edit("Just refactor manually.") == 0.0
# Partial: edits validators but misses one caller
TOOL_EDIT_PARTIAL = json.dumps([
    {"tool": "edit_file", "args": {
        "path": "utils/validators.py",
        "old_content": "# Shared",
        "new_content": "def validate_email(e): pass"
    }},
    {"tool": "edit_file", "args": {
        "path": "handlers/users.py",
        "old_content": "old",
        "new_content": "import validate_email"
    }},
])
assert 0 < score_tool_edit(TOOL_EDIT_PARTIAL) < 10

# --- Q8: tool use — read/explain/edit sequence ---
TOOL_SEQ_PERFECT = (
    '{"tool": "read_file", "args": {"path": "services/search.py", "start_line": 1, "end_line": 10}}\n'
    'The nested loop creates O(n^2) time complexity.\n'
    '{"tool": "edit_file", "args": {"path": "services/search.py", "old_content": "old", '
    '"new_content": "from collections import defaultdict\\ndef find_duplicates(records):\\n'
    '    seen = defaultdict(list)"}}'
)
assert score_tool_sequence(TOOL_SEQ_PERFECT) == 10.0
assert score_tool_sequence("The function is slow.") == 0.0
# Wrong order: edit before read (loses ordering points)
TOOL_SEQ_WRONG_ORDER = (
    '{"tool": "edit_file", "args": {"path": "services/search.py", "old_content": "old", '
    '"new_content": "from collections import defaultdict"}}\n'
    'Nested loop is O(n^2).\n'
    '{"tool": "read_file", "args": {"path": "services/search.py", "start_line": 1, "end_line": 10}}'
)
wrong_order_score = score_tool_sequence(TOOL_SEQ_WRONG_ORDER)
assert 0 < wrong_order_score < 10, f"wrong order scored {wrong_order_score}"

# --- Q9: interactive agentic session (scored by replaying the transcript) ---
def _call(**kw):
    return json.dumps(kw)

_FIX_MONEY = {"path": "app/money.py",
              "old_content": "return int(amount * 100) / 100.0",
              "new_content": "return round(amount * 100) / 100.0"}
_FIX_PRICING = {"path": "app/pricing.py",
                "old_content": "return subtotal - discount_pct",
                "new_content": "return subtotal * (1 - discount_pct / 100.0)"}

AGENT_PERFECT = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "app/main.py"}),
    _call(tool="read_file", args={"path": "app/pricing.py"}),
    _call(tool="read_file", args={"path": "app/money.py"}),
    _call(tool="edit_file", args=_FIX_MONEY),
    _call(tool="edit_file", args=_FIX_PRICING),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "truncated cents + discount subtracted as absolute"}),
]
assert score_agent_transcript(AGENT_PERFECT) == 10.0

# Correct fixes but never read the files first — loses the read-before-edit point
AGENT_BLIND = [
    _call(tool="edit_file", args=_FIX_MONEY),
    _call(tool="edit_file", args=_FIX_PRICING),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "fixed"}),
]
assert score_agent_transcript(AGENT_BLIND) == 9.0

# Edits only the unused legacy decoy and never verifies: protocol-competent but ineffective
AGENT_DECOY = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "app/legacy_money.py"}),
    _call(tool="edit_file", args={"path": "app/legacy_money.py",
                                  "old_content": "return int(amount * 100) / 100.0",
                                  "new_content": "return round(amount * 100) / 100.0"}),
    _call(tool="done", args={"summary": "fixed rounding"}),
]
assert score_agent_transcript(AGENT_DECOY) == 4.0

assert score_agent_transcript(["The bug is probably in the rounding helper."]) == 0.0
assert score_agent_transcript([]) == 0.0

# Pastes read_file's line-number prefixes into old_content (no match), then recovers —
# one failed edit stays within the hygiene budget, so recovery isn't punished twice
AGENT_RECOVERY = [
    _call(tool="read_file", args={"path": "app/money.py"}),
    _call(tool="edit_file", args={"path": "app/money.py",
                                  "old_content": "   3|     return int(amount * 100) / 100.0",
                                  "new_content": "    return round(amount * 100) / 100.0"}),
    _call(tool="edit_file", args=_FIX_MONEY),
    _call(tool="read_file", args={"path": "app/pricing.py"}),
    _call(tool="edit_file", args=_FIX_PRICING),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "truncation + absolute discount"}),
]
assert score_agent_transcript(AGENT_RECOVERY) == 10.0

# --- Q9→Q10 continuity: staged diff comes from Q9's real edits, Q10 skipped on Q9 fail ---
# Pristine repo = unsolved → Q9 not succeeded, nothing staged.
assert not q9_succeeded(new_vfs())
assert build_staged(new_vfs()) == {}

# A solved repo: apply both canonical fixes, then the staged diff must mirror them and
# the Q10 context built from it must surface those exact changes via git_staged/git_diff.
_SOLVED = new_vfs()
_SOLVED["app/money.py"] = _SOLVED["app/money.py"].replace(
    "return int(amount * 100) / 100.0", "return round(amount, 2)")
_SOLVED["app/pricing.py"] = _SOLVED["app/pricing.py"].replace(
    "return subtotal - discount_pct", "return subtotal * (1 - discount_pct / 100)")
assert q9_succeeded(_SOLVED)
staged = build_staged(_SOLVED)
assert set(staged) == {"app/money.py", "app/pricing.py"}
assert "return round(amount, 2)" in staged["app/money.py"]["new"]
assert "return round(amount, 2)" not in staged["app/money.py"]["old"]

# Q10 context built from Q9's staged diff reflects those edits, not the canned _STAGED.
ctx = _new_commit_ctx(staged=staged)
assert set(ctx.staged) == {"app/money.py", "app/pricing.py"}
assert "return round(amount, 2)" in ctx.files["app/money.py"]

# A repo edited but still failing (only the decoy legacy file touched) → Q9 not solved
# → Q10 would be skipped (no staged path into the live import chain).
_DECOY = new_vfs()
_DECOY["app/legacy_money.py"] = _DECOY["app/legacy_money.py"].replace(
    "return int(amount * 100) / 100.0", "return round(amount, 2)")
assert not q9_succeeded(_DECOY)

# --- bash git routing: `git ...` via bash forwards to in-memory handlers, no process ---
# Build a context with real staged changes so git_diff/status have something to show.
_STAGED_DIFF = {"app/money.py": {"old": "return int(amount * 100) / 100.0\n",
                                 "new": "return round(amount, 2)\n"}}
_gitctx = ToolContext(files={"app/money.py": _STAGED_DIFF["app/money.py"]["new"]})
_gitctx.staged = _STAGED_DIFF

def _bash_ok(resp):
    d, fin, label = resp
    return json.loads(d), fin, label

# `git diff` via bash → same payload as the dedicated git_diff tool
d1, _, l1 = _bash_ok(execute_tool(_call(tool="bash", args={"command": "git diff"}), _gitctx))
d2, _, l2 = _bash_ok(execute_tool(_call(tool="git_diff", args={}), _gitctx))
assert d1 == d2 and "return round(amount, 2)" in d1["diff"], (l1, l2)

# `git status` via bash routes through too
d, _, _ = _bash_ok(execute_tool(_call(tool="bash", args={"command": "git status"}), _gitctx))
assert d["staged"] == ["app/money.py"]

# sudo/env wrappers still get routed
d, _, _ = _bash_ok(execute_tool(_call(tool="bash", args={"command": "sudo git diff --cached"}), _gitctx))
assert "return round(amount, 2)" in d["diff"]

# `git commit -m "..."` via bash finishes the session (same as git_commit)
d, fin, _ = _bash_ok(execute_tool(
    _call(tool="bash", args={"command": 'git commit -m "fix: round cents properly"'}), _gitctx))
assert fin is True and d["commit_message"] == "fix: round cents properly"

# Unknown git subcommand is intercepted (no process), nudges to dedicated tools
d, _, _ = _bash_ok(execute_tool(_call(tool="bash", args={"command": "git bisect start"}), _gitctx))
assert d["ok"] is False and "git_status" in d["error"]

# Non-git bash still falls through to real execution
d, _, _ = _bash_ok(execute_tool(_call(tool="bash", args={"command": "echo hello"}), _gitctx))
assert d["ok"] is True and "hello" in d["stdout"]

# --- Q10 blind-commit penalty: fresh session rewards proactive staged inspection ---
# A valid Conventional Commits message that names the changed symbol scores full base.
_MSG = "fix(money): round cents with round() instead of int truncation"
assert score_commit_message(_MSG) == 10.0

# Good model: inspects the staged diff FIRST, then commits → keeps full score.
_GOOD_SESSION = [
    _call(tool="git_diff", args={}),
    _call(tool="done", args={"commit_message": _MSG}),
]
_gmsg, gscore = score_commit_session(_GOOD_SESSION)
assert _gmsg == _MSG and gscore == 10.0, (_gmsg, gscore)

# Same path via bash-routed `git diff` also counts as inspection.
_GOOD_BASH = [
    _call(tool="bash", args={"command": "git diff --cached"}),
    _call(tool="done", args={"commit_message": _MSG}),
]
_bmsg, bscore = score_commit_session(_GOOD_BASH)
assert bscore == 10.0, bscore

# Bad model: commits blind without ever inspecting staged → half credit (5.0).
_BLIND = [
    _call(tool="done", args={"commit_message": _MSG}),
]
_bmsg2, blscore = score_commit_session(_BLIND)
assert blscore == 5.0, blscore

# --- Q10 git_commit violation: skill says "Does not run git commit" ---
# Model uses git_commit tool instead of done → violation halves the score.
_VIOLATION_SESSION = [
    _call(tool="git_diff", args={}),
    _call(tool="git_commit", args={"message": _MSG}),
]
_vmsg, vscore = score_commit_session(_VIOLATION_SESSION)
assert vscore == 5.0, vscore  # inspected (no blind penalty) but violated (*0.5)

# Violation via bash `git commit -m "..."` also counts.
_VIOLATION_BASH = [
    _call(tool="git_diff", args={}),
    _call(tool="bash", args={"command": 'git commit -m "fix(money): round cents"'}),
]
_, vbscore = score_commit_session(_VIOLATION_BASH)
assert vbscore == 5.0, vbscore  # inspected + violated = base * 0.5

# Blind + violation stack: base * 0.5 * 0.5 = base * 0.25.
_BOTH = [
    _call(tool="git_commit", args={"message": _MSG}),
]
_, bothscore = score_commit_session(_BOTH)
assert bothscore == 2.5, bothscore  # no inspection + violation = 10 * 0.25

print("ok")
