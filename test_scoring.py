"""Self-check for the deterministic scorers: python test_scoring.py"""
import json
from main import score_instruction, score_code, score_json, Q4_EXPECTED, Q5_EXPECTED
from tool_scoring import score_tool_read, score_tool_edit, score_tool_sequence
from agent_task import score_agent_transcript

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

print("ok")
