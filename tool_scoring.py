"""Agentic tool-use scoring for Q1-Q3: file reading, editing, and sequencing.

All scoring is deterministic (no judge needed). Each function returns 0.0-10.0.
"""
import re
import json
# agent_tools is imported lazily inside handle_q3_message to avoid a circular import
# (agent_tools imports _extract_tool_calls from this module at its import time).


# --- Fake codebases embedded in the prompts ---

_Q1_CODE = """\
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

_Q2_USERS = """\
from utils.helpers import generate_id

def create_user(data):
    email = data.get("email", "")
    if not email or "@" not in email or "." not in email.split("@")[1]:
        raise ValueError("Invalid email")
    if len(email) > 254:
        raise ValueError("Email too long")
    return {"id": generate_id(), "email": email}"""

_Q2_INVITES = """\
from services.mailer import send_mail

def send_invite(data):
    email = data.get("email", "")
    if not email or "@" not in email or "." not in email.split("@")[1]:
        raise ValueError("Invalid email")
    if len(email) > 254:
        raise ValueError("Email too long")
    send_mail(email, "You're invited!")"""

_Q3_CODE = """\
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

Q1_PROMPT = (
    'Q1 (tool use \u2014 read): Below is a file from a Python project. A user reports: '
    '"Our cache returns stale data \u2014 items that should have expired are still being '
    'served."\n\n'
    'File: utils/cache.py\n```python\n' + _Q1_CODE + '\n```\n\n'
    'Use the read_file tool to inspect the buggy section, then explain the bug in one '
    'sentence.\n\n'
    'Respond directly with your read_file call(s) and explanation in a single message. '
    'The file path and contents are shown above \u2014 do not call list_files or explore '
    'first; this is single-shot with no tool-result feedback.'
)

Q2_PROMPT = (
    'Q2 (tool use \u2014 edit): Below are 3 files from a Python project. The email '
    'validation logic in handlers/users.py and handlers/invites.py is duplicated. '
    'Refactor: extract a shared validate_email(email) function into utils/validators.py '
    'and update both handler files to import and use it.\n\n'
    'File: handlers/users.py\n```python\n' + _Q2_USERS + '\n```\n\n'
    'File: handlers/invites.py\n```python\n' + _Q2_INVITES + '\n```\n\n'
    'File: utils/validators.py\n```python\n# Shared validation utilities\n```\n\n'
    'Respond directly with your edit_file call(s) in a single message. '
    'The file paths and contents are shown above \u2014 do not call list_files or explore '
    'first; this is single-shot with no tool-result feedback.'
)

Q3_PROMPT = (
    'Q3 (tool use \u2014 sequence, interactive): A user says: "This function is slow on large '
    "datasets.\" The code lives in services/search.py \u2014 you have NOT seen it.\n\n"
    "Investigate with the tools, then: (1) explain the performance issue in one sentence, "
    "(2) fix it with edit_file, (3) call done with your explanation as summary.\n\n"
    'Respond with EXACTLY ONE JSON object per message \u2014 I will execute each tool call '
    'you send and reply with its JSON result: {"tool": "<name>", "args": {...}}\n\n'
    "Rules: edit_file requires old_content to match the current file text exactly and "
    "uniquely (whitespace included). read_file line-number prefixes (N| ) are display-only "
    "and NOT part of the file. Aim for \u22644 tool calls (going over incurs a penalty)."
)

# Q3 is now interactive: the buggy code lives in an in-memory VFS the model must
# read via tools (not shown in the prompt). Single {path: content} repo.
Q3_REPO = {"services/search.py": _Q3_CODE}
Q3_TURN_LIMIT = 6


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
    """Deterministic Q1 score: find a bug in code, produce a read_file tool call. 0-10.

    Points: valid read_file (2), correct file (2), range overlaps get method (2),
    identifies both expiry term AND direction of inversion (3),
    identifies get method (1)."""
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
        # Range must overlap the buggy get method (lines 23-31 in _Q1_CODE)
        if start <= 31 and end >= 23:
            points += 2  # targeted read at buggy method
        else:
            points += 0.5  # valid but wrong section
    lower = response_text.lower()
    # Require BOTH expiry term AND direction/inversion term (not either-or)
    has_expiry = any(p in lower for p in ("ttl", "elapsed", "expir", "stale", "cache"))
    has_direction = any(p in lower for p in (
        "invert", "swap", "revers", "oppos", "backward", "flip",
        "wrong condition", "condition is wrong", "condition is inverted",
        "> should be <", "< should be >", "returns expired", "returns stale",
        "serves expired", "should delete when expired", "should evict",
        "branches are swap", "logic is reversed",
    ))
    if has_expiry and has_direction:
        points += 3  # full diagnosis credit
    elif has_expiry or has_direction:
        points += 1  # partial — named one side but not both
    if re.search(r'\bget\s*\(|`get`|\bget method\b|\bdef get\b', lower):
        points += 1  # narrowed from 2 (subsumed by line-overlap above)
    return min(points, 10.0)


def score_tool_edit(response_text):
    """Deterministic Q2 score: extract shared helper, produce edit_file calls. 0-10.

    Points: has edit_file calls (2), creates real helper in validators.py (4),
    handler calls validate_email (2 each), -2 if old inline validation left in place."""
    calls = _extract_tool_calls(response_text)
    edit_calls = [c for c in calls if c.get("tool") == "edit_file"]
    if not edit_calls:
        return 0.0
    points = 2.0
    targets = set()
    creates_real_helper = False
    users_calls_validate = False
    invites_calls_validate = False
    old_validation_left = False
    for call in edit_calls:
        args = call.get("args", {})
        path = str(args.get("path", "")).lower()
        new_content = str(args.get("new_content", "")).lower()
        old_content  = str(args.get("old_content", "")).lower()
        if "validator" in path:
            targets.add("validators")
            if ("def validate_email" in new_content
                    and "@" in new_content and "." in new_content):
                creates_real_helper = True
        if "users" in path:
            targets.add("users")
            if "validate_email(" in new_content:
                users_calls_validate = True
            # penalty if old inline validation (pattern: @ + len) left in place
            if "@" in old_content and "len(" in old_content and "validate_email(" not in new_content:
                old_validation_left = True
        if "invite" in path:
            targets.add("invites")
            if "validate_email(" in new_content:
                invites_calls_validate = True
            if "@" in old_content and "len(" in old_content and "validate_email(" not in new_content:
                old_validation_left = True
    if creates_real_helper:
        points += 4
    elif "validators" in targets:
        points += 2  # touched file but no real validation body
    if users_calls_validate:
        points += 2
    if invites_calls_validate:
        points += 2
    if old_validation_left:
        points = max(0, points - 2)
    return min(points, 10.0)


def handle_q3_message(vfs, text, events):
    """Execute the first tool call in a Q3 model message against the search.py VFS.
    Returns (result_json_str, finished, label). Shares the agent_tools dispatcher so
    read_file/edit_file/done behave identically to the Q4 session."""
    from agent_tools import ToolContext, execute_tool  # lazy: avoid circular import
    ctx = ToolContext(files=vfs)
    ctx.events = events
    return execute_tool(text, ctx)


def score_tool_sequence_transcript(assistant_msgs):
    """Deterministic Q3 score (interactive): replay the model's messages against the
    search.py VFS and score read-then-edit discipline + perf diagnosis + fix. 0-10.

    Points: read_file on search.py before editing (3), identifies O(n^2) in any turn (3),
    applied an O(n) fix via edit_file (3), finished with done (1)."""
    if not assistant_msgs:
        return 0.0
    vfs, events = dict(Q3_REPO), []
    finished = False
    edit_new_contents = []
    all_text = ""
    for text in assistant_msgs[:Q3_TURN_LIMIT]:
        all_text += "\n" + text
        result_json, fin, _ = handle_q3_message(vfs, text, events)
        if fin:
            finished = True
            break
    # Capture successful edit new_content for fix analysis (from event log)
    for e in events:
        if e["type"] == "edit_ok":
            pass  # edit applied to vfs; check resulting code below

    points = 0.0
    # read before edit on search.py?
    read_seen = False
    read_before_edit = False
    edited = False
    for e in events:
        if e["type"] == "read" and "search" in e.get("path", ""):
            read_seen = True
        elif e["type"] == "edit_ok" and "search" in e.get("path", ""):
            edited = True
            if read_seen:
                read_before_edit = True
    if read_before_edit:
        points += 3
    elif read_seen and edited:
        points += 1  # read + edit but wrong order (shouldn't happen here, kept for safety)

    # identifies O(n^2) / nested loop anywhere in the transcript
    lower = all_text.lower()
    if any(p in lower for p in (
        "o(n\u00b2)", "o(n^2)", "o(n2)", "quadratic", "nested loop",
        "n squared", "n-squared", "o(n\u00b3)", "o(n^3)", "cubic",
    )):
        points += 3

    # fix: check the edited search.py content uses an O(n) approach
    if edited and "services/search.py" in vfs:
        nc = vfs["services/search.py"].lower()
        if any(kw in nc for kw in (
            "defaultdict", "counter", "set()", "seen", "groupby", "collections",
        )):
            points += 3
    if finished:
        points += 1
    return round(min(points, 10.0), 1)


# Backward-compatible single-shot scorer — still used by Q1/Q2-style helpers and any
# external caller. Q3 now uses score_tool_sequence_transcript instead.
def score_tool_sequence(response_text):
    """Deterministic Q3 score (legacy single-shot): read-then-explain-then-edit for a
    perf fix. 0-10. Kept for backward compatibility; the live benchmark scores Q3 via
    score_tool_sequence_transcript (interactive replay).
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
