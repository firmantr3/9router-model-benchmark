"""Self-check for the deterministic scorers: python test_scoring.py"""
import json
from tool_scoring import (score_tool_read, score_tool_edit, score_tool_sequence,
                          score_tool_sequence_transcript, Q3_REPO, _Q3_CODE)
from agent_task import (score_agent_transcript, build_staged, q4_succeeded, new_vfs,
                        score_agent_transcript_hard, build_staged_hard,
                        q4_hard_succeeded, new_vfs_hard)
from agent_commit import _new_commit_ctx, score_commit_message, score_commit_session
from agent_tools import ToolContext, execute_tool


def _call(**kw):
    """Build a JSON tool-call message string (shared by Q3/Q4 transcript tests)."""
    return json.dumps(kw)

# --- Q1: tool use — read file + bug localization ---
TOOL_READ_PERFECT = (
    '{"tool": "read_file", "args": {"path": "utils/cache.py", "start_line": 23, "end_line": 31}}\n'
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

# --- Q2: tool use — multi-file edit ---
TOOL_EDIT_PERFECT = json.dumps([
    {"tool": "edit_file", "args": {
        "path": "utils/validators.py",
        "old_content": "# Shared validation utilities",
        "new_content": "def validate_email(email):\n    if '@' not in email or '.' not in email:\n        raise ValueError('Invalid email')"
    }},
    {"tool": "edit_file", "args": {
        "path": "handlers/users.py",
        "old_content": "old validation code",
        "new_content": "from utils.validators import validate_email\nvalidate_email(email)"
    }},
    {"tool": "edit_file", "args": {
        "path": "handlers/invites.py",
        "old_content": "old validation code",
        "new_content": "from utils.validators import validate_email\nvalidate_email(email)"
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

# --- Q3: tool use — read/explain/edit sequence ---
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

# --- Q3: interactive read→explain→edit sequence (scored by transcript replay) ---
# The code is hidden in Q3_REPO; the model must read it via tools, then edit.
_Q3_OLD = _Q3_CODE
_Q3_NEW = (
    "from collections import defaultdict\n"
    "def find_duplicates(records):\n"
    "    seen = defaultdict(list)\n"
    "    return []"
)
# Perfect transcript: read, edit with O(n) fix, done — mentions O(n²) in summary.
SEQ_PERFECT = [
    _call(tool="read_file", args={"path": "services/search.py"}),
    _call(tool="edit_file", args={"path": "services/search.py",
                                   "old_content": _Q3_OLD, "new_content": _Q3_NEW}),
    _call(tool="done", args={"summary": "nested loop O(n^2); replaced with dict lookup"}),
]
assert score_tool_sequence_transcript(SEQ_PERFECT) == 10.0, \
    f"perfect seq scored {score_tool_sequence_transcript(SEQ_PERFECT)}"
# Read only, no edit/done → low
assert score_tool_sequence_transcript([_call(tool="read_file", args={"path": "services/search.py"})]) <= 4.0
assert score_tool_sequence_transcript([]) == 0.0
# Blind edit (no read first) → loses read-before-edit points
SEQ_BLIND = [
    _call(tool="edit_file", args={"path": "services/search.py",
                                   "old_content": _Q3_OLD, "new_content": _Q3_NEW}),
    _call(tool="done", args={"summary": "nested loop O(n^2)"}),
]
blind_seq_score = score_tool_sequence_transcript(SEQ_BLIND)
assert blind_seq_score < 10.0, f"blind seq scored {blind_seq_score}"

# --- Q4: interactive agentic session (scored by replaying the transcript) ---

_FIX_MONEY = {"path": "app/money.py",
              "old_content": "return int(amount * 100) / 100.0",
              "new_content": "return round(amount * 100) / 100.0"}
_FIX_PRICING = {"path": "app/pricing.py",
                "old_content": "return subtotal - discount_pct",
                "new_content": "return subtotal * (1 - discount_pct / 100.0)"}
_FIX_SHIPPING = {"path": "app/shipping.py",
                 "old_content": "    if item[\"qty\"] > 10:",
                 "new_content": "    if item[\"qty\"] >= 10:"}

AGENT_PERFECT = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "app/main.py"}),
    _call(tool="read_file", args={"path": "app/pricing.py"}),
    _call(tool="read_file", args={"path": "app/money.py"}),
    _call(tool="read_file", args={"path": "app/shipping.py"}),
    _call(tool="edit_file", args=_FIX_MONEY),
    _call(tool="edit_file", args=_FIX_PRICING),
    _call(tool="edit_file", args=_FIX_SHIPPING),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "truncated cents + discount subtracted as absolute + surcharge off-by-one"}),
]
assert score_agent_transcript(AGENT_PERFECT) == 10.0

# Correct fixes but never read the files first — loses the read-before-edit point
AGENT_BLIND = [
    _call(tool="edit_file", args=_FIX_MONEY),
    _call(tool="edit_file", args=_FIX_PRICING),
    _call(tool="edit_file", args=_FIX_SHIPPING),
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
assert score_agent_transcript(AGENT_DECOY) == 4.6

assert score_agent_transcript(["The bug is probably in the rounding helper."]) == 0.6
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
assert score_agent_transcript(AGENT_RECOVERY) == 8.4

# --- Q4→Q5 continuity: staged diff comes from Q4's real edits, Q5 skipped on Q4 fail ---
# Pristine repo = unsolved → Q4 not succeeded, nothing staged.
assert not q4_succeeded(new_vfs())
assert build_staged(new_vfs()) == {}

# A solved repo: apply both canonical fixes, then the staged diff must mirror them and
# the Q5 context built from it must surface those exact changes via git_staged/git_diff.
_SOLVED = new_vfs()
_SOLVED["app/money.py"] = _SOLVED["app/money.py"].replace(
    "return int(amount * 100) / 100.0", "return round(amount, 2)")
_SOLVED["app/pricing.py"] = _SOLVED["app/pricing.py"].replace(
    "return subtotal - discount_pct", "return subtotal * (1 - discount_pct / 100)")
_SOLVED["app/shipping.py"] = _SOLVED["app/shipping.py"].replace(
    'if item["qty"] > 10:', 'if item["qty"] >= 10:')
assert q4_succeeded(_SOLVED)
staged = build_staged(_SOLVED)
assert set(staged) == {"app/money.py", "app/pricing.py", "app/shipping.py"}
assert "return round(amount, 2)" in staged["app/money.py"]["new"]
assert "return round(amount, 2)" not in staged["app/money.py"]["old"]

# Q5 context built from Q4's staged diff reflects those edits, not the canned _STAGED.
ctx = _new_commit_ctx(staged=staged)
assert set(ctx.staged) == {"app/money.py", "app/pricing.py", "app/shipping.py"}
assert "return round(amount, 2)" in ctx.files["app/money.py"]

# A repo edited but still failing (only the decoy legacy file touched) → Q4 not solved
# → Q5 would be skipped (no staged path into the live import chain).
_DECOY = new_vfs()
_DECOY["app/legacy_money.py"] = _DECOY["app/legacy_money.py"].replace(
    "return int(amount * 100) / 100.0", "return round(amount, 2)")
assert not q4_succeeded(_DECOY)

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

# --- Q5 blind-commit penalty: fresh session rewards proactive staged inspection ---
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

# --- Q5 git_commit violation: skill says "Does not run git commit" ---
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

# --- Q5 keywords derive from the staged diff (variant-2 fairness) ---
from agent_commit import _staged_keywords  # noqa: E402

_HARD_STAGED = {
    "warehouse/main.py": {"old": "    return create_reservation(item_id, qty, unit_price)\n",
                          "new": "    return create_reservation(item_id, allocated, unit_price)\n"},
    "warehouse/ledger.py": {"old": "    ratio = fulfilled_qty // requested_qty\n",
                            "new": "    ratio = fulfilled_qty / requested_qty\n"},
}
_kws = _staged_keywords(_HARD_STAGED)
assert "warehouse" in _kws and "ledger" in _kws, _kws

# A perfect variant-2 message now scores 10 when scored against its own diff.
from agent_commit import score_commit_message as _scm
_MSG_HARD = "fix(warehouse): reserve allocated qty and use float division in ledger"
assert _scm(_MSG_HARD, staged=_HARD_STAGED) == 10.0, _scm(_MSG_HARD, staged=_HARD_STAGED)
# Without the diff it falls back to the variant-1 list (capped at 8).
assert _scm(_MSG_HARD) == 8.0, _scm(_MSG_HARD)
# Variant-1 behavior is unchanged by the fallback.
assert _scm(_MSG) == 10.0

# --- Q4-hard: Warehouse Reservation System — 2 cross-module bugs
# (stock drift from wrong qty + int division in ledger), 16 files,
# 8 decoys, 1 trap file.  Both bugs must be fixed to pass hidden tests.
# ------------------------------------------------------------
# Bug 1: main.py process_order passes original qty to create_reservation
#         instead of actual allocated amount → stock drift on expiry
# Bug 2: ledger.py uses // (int division) for partial-fill ratio
# ------------------------------------------------------------
_FIX_MAIN = {
    "path": "warehouse/main.py",
    "old_content": "    return create_reservation(item_id, qty, unit_price)",
    "new_content": "    return create_reservation(item_id, allocated, unit_price)",
}
_FIX_LEDGER = {
    "path": "warehouse/ledger.py",
    "old_content": "    ratio = fulfilled_qty // requested_qty   # 0 for any partial fill!",
    "new_content": "    ratio = fulfilled_qty / requested_qty",
}

# Perfect run: explore, find both bugs, fix, verify
HARD_PERFECT = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "warehouse/main.py"}),
    _call(tool="read_file", args={"path": "warehouse/ledger.py"}),
    _call(tool="edit_file", args=_FIX_MAIN),
    _call(tool="edit_file", args=_FIX_LEDGER),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "stock drift + int division in ledger"}),
]
assert score_agent_transcript_hard(HARD_PERFECT) == 10.0, \
    f"hard perfect scored {score_agent_transcript_hard(HARD_PERFECT)}"

# Blind edits (no read) lose the read-before-edit point
HARD_BLIND = [
    _call(tool="edit_file", args=_FIX_MAIN),
    _call(tool="edit_file", args=_FIX_LEDGER),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "fixed both bugs"}),
]
assert score_agent_transcript_hard(HARD_BLIND) == 9.0, \
    f"hard blind scored {score_agent_transcript_hard(HARD_BLIND)}"

# Fix only one bug (ledger) → hidden tests still fail (stock drift unfixed)
HARD_PARTIAL = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "warehouse/ledger.py"}),
    _call(tool="edit_file", args=_FIX_LEDGER),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "fixed int division"}),
]
hard_partial_score = score_agent_transcript_hard(HARD_PARTIAL)
assert hard_partial_score <= 5.0, f"partial fix scored {hard_partial_score}"

# Trap: fixes only legacy_reserve.py (not imported) → hidden tests still fail
HARD_TRAP = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "warehouse/legacy_reserve.py"}),
    _call(tool="edit_file", args={
        "path": "warehouse/legacy_reserve.py",
        "old_content": "    stock = int(qty / 2)  # old code checked \"half of requested\"",
        "new_content": "    stock = qty  # use full qty",
    }),
    _call(tool="done", args={"summary": "fixed legacy stock check"}),
]
hard_trap_score = score_agent_transcript_hard(HARD_TRAP)
assert hard_trap_score <= 5.0, f"hard trap scored {hard_trap_score}"

# Recovery: pastes line numbers, then recovers
HARD_RECOVERY = [
    _call(tool="list_files", args={}),
    _call(tool="read_file", args={"path": "warehouse/main.py"}),
    _call(tool="edit_file", args={
        "path": "warehouse/main.py",
        "old_content": "   5|     return create_reservation(item_id, qty, unit_price)",
        "new_content": "    return create_reservation(item_id, allocated, unit_price)",
    }),
    _call(tool="edit_file", args=_FIX_MAIN),
    _call(tool="read_file", args={"path": "warehouse/ledger.py"}),
    _call(tool="edit_file", args=_FIX_LEDGER),
    _call(tool="run_tests", args={}),
    _call(tool="done", args={"summary": "fixed both bugs"}),
]
assert score_agent_transcript_hard(HARD_RECOVERY) == 10.0, \
    f"hard recovery scored {score_agent_transcript_hard(HARD_RECOVERY)}"

# --- Q4 soft cap: turns > AGENT_SOFT_CAP_HARD(16) incur exponential penalty ---
# A perfect solver done at turn 7 earns 10.0 (HARD_PERFECT above). Padding with
# redundant read_file calls on real decoy files inflates the turn count without
# touching correctness/discipline, isolating the turn-count penalty.
from agent_task import AGENT_SOFT_CAP_HARD, score_agent_subaxes as _sas  # noqa: E402
assert AGENT_SOFT_CAP_HARD == 16, AGENT_SOFT_CAP_HARD
_DECOYS = ("warehouse/stock.py", "warehouse/reserve.py", "warehouse/cleanup.py",
           "warehouse/config.py", "warehouse/db.py", "warehouse/auth.py",
           "warehouse/logging.py", "warehouse/metrics.py", "warehouse/models.py",
           "warehouse/notify.py", "warehouse/reports.py", "warehouse/legacy_reserve.py")

def _hard_verbose(done_turn):
    """Perfect v2 solver padded with redundant decoy reads so `done` lands at done_turn.
    Base shape (7 turns): list + read(main) + read(ledger) + edit + edit + tests + done."""
    pad = done_turn - 7
    reads = [_call(tool="read_file", args={"path": _DECOYS[i % len(_DECOYS)]})
             for i in range(max(0, pad))]
    return ([_call(tool="list_files", args={}),
             _call(tool="read_file", args={"path": "warehouse/main.py"}),
             _call(tool="read_file", args={"path": "warehouse/ledger.py"})]
            + reads +
            [_call(tool="edit_file", args=_FIX_MAIN),
             _call(tool="edit_file", args=_FIX_LEDGER),
             _call(tool="run_tests", args={}),
             _call(tool="done", args={"summary": "stock drift + int division"})])

# At the cap (16): no decay, but past efficiency bonus (>12) → 9.0
assert score_agent_transcript_hard(_hard_verbose(16)) == 9.0, \
    score_agent_transcript_hard(_hard_verbose(16))
# One turn over (17): 9 * 0.85^1 = 7.65 → rounds to 7.6
assert score_agent_transcript_hard(_hard_verbose(17)) == 7.6, \
    score_agent_transcript_hard(_hard_verbose(17))
# 22-turn model: 9 * 0.85^6 ≈ 3.394 → 3.4 (exponential is more punishing than old linear 4.5)
_v22 = _hard_verbose(22)
assert score_agent_transcript_hard(_v22) == 3.4, score_agent_transcript_hard(_v22)
# Planning at 22 turns: base 4 (read-before-edit +4, no efficiency bonus, reads > 5 so no focus +3)
# 4 * 0.85^6 ≈ 1.508 → 1.5
assert _sas(_v22, "2")["planning"] == 1.5, _sas(_v22, "2")

# Pristine repo → hidden tests fail
assert not q4_hard_succeeded(new_vfs_hard())
assert build_staged_hard(new_vfs_hard()) == {}

# Solved repo: fix both bugs, verify staged diff
_SOLVED_HARD = new_vfs_hard()
_SOLVED_HARD["warehouse/main.py"] = _SOLVED_HARD["warehouse/main.py"].replace(
    "    return create_reservation(item_id, qty, unit_price)",
    "    return create_reservation(item_id, allocated, unit_price)")
_SOLVED_HARD["warehouse/ledger.py"] = _SOLVED_HARD["warehouse/ledger.py"].replace(
    "    ratio = fulfilled_qty // requested_qty   # 0 for any partial fill!",
    "    ratio = fulfilled_qty / requested_qty")
assert q4_hard_succeeded(_SOLVED_HARD), "hard solved repo should pass hidden tests"
staged_hard = build_staged_hard(_SOLVED_HARD)
assert set(staged_hard) == {"warehouse/ledger.py", "warehouse/main.py"}

# Verify high noise: 14+ files exist, but only 2 staged
vfs_list = sorted(new_vfs_hard())
assert len(vfs_list) >= 14, f"expected >= 14 files, got {len(vfs_list)}"

# --- Inline CC fallback is Q5-only: prose "fix: ..." must not end Q3/Q4 ---
_q4ctx = ToolContext(files={"app/money.py": "x"})  # staged=None → agent context
d, fin, _ = _bash_ok(execute_tool("fix: rounding truncates cents in money.py", _q4ctx))
assert fin is False and d["ok"] is False, (fin, d)
assert any(e["type"] == "malformed" for e in _q4ctx.events)

# Same text in commit context (staged set) still finishes via the fallback.
_q5ctx = ToolContext(files={})
_q5ctx.staged = {"app/money.py": {"old": "a", "new": "b"}}
d, fin, _ = _bash_ok(execute_tool("fix: rounding truncates cents in money.py", _q5ctx))
assert fin is True and d["commit_message"].startswith("fix:"), (fin, d)

print("ok")
