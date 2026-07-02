"""Agentic tool-use scoring for Q6-Q8: file reading, editing, and sequencing.

All scoring is deterministic (no judge needed). Each function returns 0.0-10.0.
"""
import re
import json


# --- Fake codebases embedded in the prompts ---

_Q6_CODE = """\
import time

class TTLCache:
    def __init__(self, max_size=100, ttl=300):
        self._store = {}
        self._timestamps = {}
        self._max_size = max_size
        self._ttl = ttl

    def get(self, key):
        if key in self._store:
            elapsed = time.time() - self._timestamps[key]
            if elapsed > self._ttl:
                return self._store[key]
            del self._store[key]
            del self._timestamps[key]
            return None
        return None

    def set(self, key, value):
        if len(self._store) >= self._max_size:
            oldest = min(self._timestamps, key=self._timestamps.get)
            del self._store[oldest]
            del self._timestamps[oldest]
        self._store[key] = value
        self._timestamps[key] = time.time()"""

_Q7_USERS = """\
from utils.helpers import generate_id

def create_user(data):
    email = data.get("email", "")
    if not email or "@" not in email or "." not in email.split("@")[1]:
        raise ValueError("Invalid email")
    if len(email) > 254:
        raise ValueError("Email too long")
    return {"id": generate_id(), "email": email}"""

_Q7_INVITES = """\
from services.mailer import send_mail

def send_invite(data):
    email = data.get("email", "")
    if not email or "@" not in email or "." not in email.split("@")[1]:
        raise ValueError("Invalid email")
    if len(email) > 254:
        raise ValueError("Email too long")
    send_mail(email, "You're invited!")"""

_Q8_CODE = """\
def find_duplicates(records):
    # Find all records that share an email with at least one other record.
    duplicates = []
    for i, a in enumerate(records):
        for j, b in enumerate(records):
            if i != j and a["email"].lower() == b["email"].lower():
                if a not in duplicates:
                    duplicates.append(a)
    return duplicates"""


# --- Prompts ---

Q6_PROMPT = (
    'Q6 (tool use \u2014 read): You are an AI coding assistant with access to file-reading '
    'tools. Below is a file from a Python project. A user reports: "Our cache returns stale '
    'data \u2014 items that should have expired are still being served."\n\n'
    'File: utils/cache.py\n```python\n' + _Q6_CODE + '\n```\n\n'
    'First, produce a read_file tool call targeting the buggy section, then explain the bug '
    'in one sentence. Use this exact JSON format for the tool call (on its own line, no '
    'markdown fences):\n'
    '{"tool": "read_file", "args": {"path": "<file_path>", "start_line": <N>, '
    '"end_line": <N>}}'
)

Q7_PROMPT = (
    'Q7 (tool use \u2014 edit): You are an AI coding assistant. Below are 3 files from a '
    'Python project. The email validation logic in handlers/users.py and handlers/invites.py '
    'is duplicated. Refactor: extract a shared validate_email(email) function into '
    'utils/validators.py and update both handler files to import and use it.\n\n'
    'File: handlers/users.py\n```python\n' + _Q7_USERS + '\n```\n\n'
    'File: handlers/invites.py\n```python\n' + _Q7_INVITES + '\n```\n\n'
    'File: utils/validators.py\n```python\n# Shared validation utilities\n```\n\n'
    'Output your edits as a JSON array of tool calls, no markdown fences, no prose before '
    'or after. Each tool call uses this format:\n'
    '{"tool": "edit_file", "args": {"path": "<file>", "old_content": '
    '"<exact text to replace>", "new_content": "<replacement>"}}'
)

Q8_PROMPT = (
    'Q8 (tool use \u2014 sequence): You are an AI coding assistant. A user says: "This '
    'function is slow on large datasets." You must respond with exactly these three steps '
    'in order: (1) a read_file tool call for the file, (2) a one-sentence explanation of '
    'the performance issue, (3) an edit_file tool call with the fix.\n\n'
    'File: services/search.py\n```python\n' + _Q8_CODE + '\n```\n\n'
    'Use these JSON formats (each on its own line, no markdown fences):\n'
    'Read: {"tool": "read_file", "args": {"path": "<file>", "start_line": <N>, '
    '"end_line": <N>}}\n'
    'Edit: {"tool": "edit_file", "args": {"path": "<file>", "old_content": '
    '"<exact text>", "new_content": "<replacement>"}}'
)


# --- Scoring helpers ---

def _extract_tool_calls(text):
    """Extract JSON objects with a 'tool' key from response text."""
    # Try full text as JSON array
    try:
        arr = json.loads(text.strip())
        if isinstance(arr, list):
            return [o for o in arr if isinstance(o, dict) and "tool" in o]
    except (json.JSONDecodeError, ValueError):
        pass
    # Try embedded JSON arrays via balanced-bracket scan
    i = 0
    while i < len(text):
        if text[i] == '[':
            depth, j = 1, i + 1
            while j < len(text) and depth > 0:
                if text[j] == '[':
                    depth += 1
                elif text[j] == ']':
                    depth -= 1
                j += 1
            try:
                arr = json.loads(text[i:j])
                if isinstance(arr, list):
                    found = [o for o in arr if isinstance(o, dict) and "tool" in o]
                    if found:
                        return found
            except (json.JSONDecodeError, ValueError):
                pass
        i += 1
    # Scan for individual JSON objects via balanced braces
    calls, i = [], 0
    while i < len(text):
        if text[i] == '{':
            depth, j = 1, i + 1
            while j < len(text) and depth > 0:
                if text[j] == '{':
                    depth += 1
                elif text[j] == '}':
                    depth -= 1
                j += 1
            try:
                obj = json.loads(text[i:j])
                if isinstance(obj, dict) and "tool" in obj:
                    calls.append(obj)
            except (json.JSONDecodeError, ValueError):
                pass
            i = j
        else:
            i += 1
    return calls


def score_tool_read(response_text):
    """Deterministic Q6 score: find a bug in code, produce a read_file tool call. 0-10.

    Points: valid read_file (2), correct file (2), well-formed line range (1),
    identifies inverted condition (3), targets get method (2)."""
    calls = _extract_tool_calls(response_text)
    read_calls = [c for c in calls if c.get("tool") == "read_file"]
    if not read_calls:
        return 0.0
    points = 2.0
    args = read_calls[0].get("args", {})
    path = str(args.get("path", "")).lower()
    if "cache" in path:
        points += 2
    start, end = args.get("start_line"), args.get("end_line")
    if isinstance(start, int) and isinstance(end, int) and end >= start > 0:
        points += 1
    lower = response_text.lower()
    # Bug: condition is inverted (returns expired data, deletes fresh data)
    if any(p in lower for p in (
        "invert", "swap", "revers", "oppos", "backward", "flip",
        "wrong condition", "condition is wrong", "condition is inverted",
        "> should be <", "< should be >", "returns expired", "returns stale",
        "serves expired", "should delete when expired", "should evict",
        "branches are swap", "logic is reversed",
    )):
        points += 3
    if re.search(r'\bget\s*\(|`get`|\bget method\b|\bdef get\b', lower):
        points += 2
    return min(points, 10.0)


def score_tool_edit(response_text):
    """Deterministic Q7 score: extract shared helper, produce edit_file calls. 0-10.

    Points: has edit_file calls (2), creates helper in validators.py (4),
    updates users.py (2), updates invites.py (2)."""
    calls = _extract_tool_calls(response_text)
    edit_calls = [c for c in calls if c.get("tool") == "edit_file"]
    if not edit_calls:
        return 0.0
    points = 2.0
    targets = set()
    creates_helper = False
    for call in edit_calls:
        args = call.get("args", {})
        path = str(args.get("path", "")).lower()
        new_content = str(args.get("new_content", "")).lower()
        if "validator" in path:
            targets.add("validators")
            if "def " in new_content and "valid" in new_content:
                creates_helper = True
        if "users" in path:
            targets.add("users")
        if "invite" in path:
            targets.add("invites")
    if creates_helper:
        points += 4
    elif "validators" in targets:
        points += 2
    points += sum(2 for t in ("users", "invites") if t in targets)
    return min(points, 10.0)


def score_tool_sequence(response_text):
    """Deterministic Q8 score: read-then-explain-then-edit for a perf fix. 0-10.

    Points: valid read_file for search.py (2), valid edit_file for search.py (2),
    read before edit ordering (2), identifies O(n^2) (2), fix uses O(n) approach (2)."""
    calls = _extract_tool_calls(response_text)
    read_calls = [c for c in calls if c.get("tool") == "read_file"]
    edit_calls = [c for c in calls if c.get("tool") == "edit_file"]
    points = 0.0
    has_read = False
    if read_calls:
        path = str(read_calls[0].get("args", {}).get("path", "")).lower()
        if "search" in path:
            points += 2
            has_read = True
    has_edit = False
    if edit_calls:
        path = str(edit_calls[0].get("args", {}).get("path", "")).lower()
        if "search" in path:
            points += 2
            has_edit = True
    if has_read and has_edit:
        r_pos = response_text.find('"read_file"')
        e_pos = response_text.find('"edit_file"')
        if r_pos >= 0 and e_pos >= 0 and r_pos < e_pos:
            points += 2
    lower = response_text.lower()
    if any(p in lower for p in (
        "o(n\u00b2)", "o(n^2)", "o(n2)", "quadratic", "nested loop",
        "n squared", "n-squared", "o(n\u00b3)", "o(n^3)", "cubic",
    )):
        points += 2
    if edit_calls:
        nc = str(edit_calls[0].get("args", {}).get("new_content", "")).lower()
        if any(kw in nc for kw in (
            "defaultdict", "counter", "set()", "seen", "groupby", "collections",
        )):
            points += 2
    return min(points, 10.0)
