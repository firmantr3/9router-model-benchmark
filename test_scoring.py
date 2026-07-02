"""Self-check for the deterministic scorers: python test_scoring.py"""
import json
from main import score_instruction, score_code, score_json, Q4_EXPECTED, Q5_EXPECTED

assert score_instruction(Q4_EXPECTED) == 10.0
assert score_instruction(f'"{Q4_EXPECTED}"') == 10.0
assert score_instruction(f"{Q4_EXPECTED}.") == 10.0
assert score_instruction(f"Here is the answer: {Q4_EXPECTED}") == 4.0
assert score_instruction("the quick brown fox") == 0.0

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

assert score_code(GOOD) == 10.0
assert 0 < score_code(BUGGY) < 7  # passes trivial cases, fails traps, no heap
assert score_code("no code at all") == 0.0
assert score_code("```python\ndef top_k_frequent(n, k): pass\ndef is_valid_bst(r): pass\nraise SystemExit\n```") == 0.0

PERFECT = json.dumps(Q5_EXPECTED)
assert score_json(PERFECT) == 10.0
assert score_json(f"```json\n{PERFECT}\n```") == 8.0  # right content, fenced = not raw
wrong_port = json.dumps({**Q5_EXPECTED, "port": "8443"})  # string, not integer
assert score_json(wrong_port) == 8.0
unsorted_tags = json.dumps({**Q5_EXPECTED, "tags": ["security", "backend", "internal"]})
assert score_json(unsorted_tags) == 8.0
assert score_json("I cannot produce JSON") == 0.0

print("ok")
