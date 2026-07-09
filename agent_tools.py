"""Shared tool implementations for interactive agent sessions (Q4, Q5, …).

Every tool handler receives a ToolContext and an args dict and returns
(result_json_str: str, finished: bool, label: str).

Common tools: list_files, read_file, grep, bash, fetch, edit_file, done.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from tool_scoring import _extract_tool_calls


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
class ToolContext:
    """Mutable sandbox state shared across tool calls in one session."""

    def __init__(self, files=None):
        # Use the same dict reference — edits (edit_file) must propagate back
        # to the caller's vfs for scoring (Q4 replay).
        self.files = files if files else {}
        self.events = []  # event log for scoring
        # Optional fields set by question-specific setup
        self.skills_dir = None    # Path to ./skills/
        self.staged = None        # dict path → {"old": …, "new": …}
        self.commit_message = None  # set by done() in Q5

    def add_event(self, typ, **kw):
        self.events.append({"type": typ, **kw})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _norm(path):
    p = str(path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _numbered(text):
    return "\n".join(f"{i:4}| {line}" for i, line in enumerate(text.split("\n"), 1))


def _result(obj, finished=False, label=""):
    return json.dumps(obj), finished, label


def _materialise(files):
    """Write {path → content} into a temp dir and return the tmpdir path."""
    tmp = tempfile.mkdtemp(prefix="agent_")
    for path, content in files.items():
        full = os.path.join(tmp, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
    return tmp


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _list_files(ctx, args, note_fn):
    ctx.add_event("list")
    return _result(note_fn({"ok": True, "files": sorted(ctx.files)}), label="list_files")


def _read_file(ctx, args, note_fn):
    path = _norm(args.get("path"))
    if path not in ctx.files:
        ctx.add_event("read_fail", path=path)
        return _result(note_fn({"ok": False, "error": f"No such file: {path!r}. "
                                "Use list_files to see what exists."}),
                       label=f"read_file {path} (missing)")
    ctx.add_event("read", path=path)
    content = ctx.files[path]
    
    # Extract imports and function/class definitions for quick overview
    lines = content.split("\n")
    imports = []
    definitions = []
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append({"line": i, "content": stripped})
        elif stripped.startswith("def ") or stripped.startswith("class "):
            defs = stripped.split("(")[0].replace("def ", "").replace("class ", "")
            definitions.append({"line": i, "name": defs})
    
    result = {
        "ok": True, 
        "path": path, 
        "content": _numbered(content),
        "imports": imports,
        "definitions": definitions,
    }
    return _result(note_fn(result), label=f"read_file {path}")


def _grep(ctx, args, note_fn):
    pattern = args.get("pattern", "")
    file_filter = args.get("path")
    if not pattern:
        return _result(note_fn({"ok": False, "error": "pattern is required."}),
                       label="grep (no pattern)")
    try:
        compiled = re.compile(pattern)
    except re.error as e:
        return _result(note_fn({"ok": False, "error": f"Invalid regex: {e}"}),
                       label="grep (bad regex)")
    matches = []
    for path, content in sorted(ctx.files.items()):
        if file_filter and path != file_filter:
            continue
        lines = content.split("\n")
        for i, line in enumerate(lines, 1):
            if compiled.search(line):
                # Include context: surrounding 1 line above/below for brevity
                context_before = lines[i-2] if i > 1 else ""
                context_after = lines[i] if i < len(lines) else ""
                matches.append({
                    "file": path,
                    "line": i,
                    "content": line,
                    "context_before": context_before,
                    "context_after": context_after,
                })
    ctx.add_event("grep")
    return _result(note_fn({"ok": True, "matches": matches, "count": len(matches)}),
                   label=f"grep {pattern}")


def _route_git_via_bash(ctx, command, note_fn):
    """Intercept a `git ...` shell command and dispatch it to the in-memory git
    handlers instead of spawning a real process. Two problems with letting git run
    for real: (1) the materialised tmpdir isn't a git repo, so `git diff` would
    fail or—worse—leak the host benchmark repo's state if cwd drifted; (2) bash
    is an RCE vector and git is the command models most often reach for first.
    Returns the handler's (result_json, finished, label), or None if the command
    isn't a git invocation (so non-git bash falls through to real execution)."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None  # unparseable (unbalanced quotes) → let bash surface the error
    # Strip leading wrappers: env assignments (FOO=bar), sudo/env/nice/time/nohup.
    prefixes = ("sudo", "env", "nice", "time", "nohup")
    while tokens and (tokens[0] in prefixes or
                      ("=" in tokens[0] and not tokens[0].startswith("-"))):
        tokens = tokens[1:]
    if not tokens or tokens[0] != "git":
        return None
    sub = tokens[1] if len(tokens) > 1 else ""

    if sub in ("status",):
        return _git_status(ctx, {}, note_fn)
    if sub in ("diff",):
        return _git_diff(ctx, {}, note_fn)
    if sub in ("staged",):  # not real git, but a common model shorthand
        return _git_staged(ctx, {}, note_fn)
    if sub == "commit":
        msg = ""
        for flag in ("-m", "--message"):
            if flag in tokens:
                i = tokens.index(flag)
                if i + 1 < len(tokens):
                    msg = tokens[i + 1]
                    break
        return _git_commit(ctx, {"message": msg}, note_fn)
    if sub in ("add", "restore", "reset", "checkout"):
        # Staging is implicit in the sandbox; these are no-ops that report state.
        return _result(note_fn({"ok": True, "staged": sorted(ctx.staged or {}),
                                "note": f"git {sub} is a no-op in the sandbox; "
                                        "staging is implicit."}),
                       label=f"git {sub} (no-op)")
    if sub in ("log", "show"):
        # Synthesize a minimal view from staged changes so history probes don't fail.
        return _result(note_fn({"ok": True, "log": "(sandbox has no commit history; "
                                "use git_diff to see staged changes)"}),
                       label=f"git {sub} (stub)")
    # Unknown git subcommand: don't spawn a process — nudge to the dedicated tools.
    ctx.add_event("git_unknown")
    return _result(note_fn({"ok": False,
                            "error": f"git {sub!r} isn't supported in the sandbox. "
                            "Use the dedicated tools: git_status, git_diff, git_staged, git_commit."}),
                   label=f"git {sub} (unsupported)")


def _bash(ctx, args, note_fn):
    command = (args.get("command") or "").strip()
    if not command:
        return _result(note_fn({"ok": False, "error": "command is required."}),
                       label="bash (no command)")
    # Models often type `git diff` / `git status` into bash; route those to the
    # sandboxed handlers so no real git process runs against the host repo.
    routed = _route_git_via_bash(ctx, command, note_fn)
    if routed is not None:
        return routed
    # Exclude files whose names contain markers that shouldn't be visible to bash
    tmp = _materialise({p: c for p, c in ctx.files.items() if not p.startswith("tests/")})
    try:
        proc = subprocess.run(
            command, shell=True, cwd=tmp,
            capture_output=True, text=True, timeout=15,
        )
        stdout = proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout
        stderr = proc.stderr[-2000:] if len(proc.stderr) > 2000 else proc.stderr
        ctx.add_event("bash", exit_code=proc.returncode)
        result = {"ok": True, "stdout": stdout, "stderr": stderr, "exit_code": proc.returncode}
        # nudge: bash here can't see tests/ and has no python env wired up — the
        # dedicated tools already cover what models reach for via shell. Tell them
        # once so they stop burning turns rediscovering this.
        note_fn(result)
        result["hint"] = (
            "bash is sandboxed: tests/ is excluded from this view and there is no "
            "guaranteed python interpreter. Prefer the dedicated tools — run_tests "
            "to execute the suite, list_files/read_file/grep to navigate, edit_file "
            "to patch. Avoid further bash calls unless strictly necessary."
        )
        return _result(result, label=f"bash (exit={proc.returncode})")
    except subprocess.TimeoutExpired:
        return _result(note_fn({"ok": False, "error": "command timed out (15s)"}),
                       label="bash (timeout)")
    except Exception as e:
        return _result(note_fn({"ok": False, "error": str(e)}),
                       label="bash (error)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fetch(ctx, args, note_fn):
    url = (args.get("url") or "").strip()
    method = (args.get("method") or "GET").upper()
    if not url:
        return _result(note_fn({"ok": False, "error": "url is required."}),
                       label="fetch (no url)")
    try:
        import requests
        resp = requests.request(method, url, timeout=10,
                                headers={"User-Agent": "benchmark-agent"})
        body = resp.text[:2000] if resp.text else ""
        ctx.add_event("fetch", url=url, status=resp.status_code)
        return _result(note_fn({
            "ok": True, "status": resp.status_code,
            "headers": dict(resp.headers), "body": body,
        }), label=f"fetch {url[:60]} ({resp.status_code})")
    except Exception as e:
        return _result(note_fn({"ok": False, "error": str(e)}),
                       label="fetch (error)")


def _edit_file(ctx, args, note_fn):
    path = _norm(args.get("path"))
    old, new = args.get("old_content"), args.get("new_content")

    def fail(msg, suffix):
        ctx.add_event("edit_fail", path=path)
        return _result(note_fn({"ok": False, "error": msg}),
                       label=f"edit_file {path} ✗ ({suffix})")

    if path.startswith("tests/"):
        return fail("tests/ is read-only — the checker runs the original tests regardless.",
                    "tests read-only")
    if path not in ctx.files:
        return fail(f"No such file: {path!r}.", "missing")
    if not isinstance(old, str) or not old:
        return fail("old_content must be a non-empty string.", "bad old_content")
    if not isinstance(new, str):
        return fail("new_content must be a string.", "bad new_content")
    count = ctx.files[path].count(old)
    if count == 0:
        return fail(f"old_content not found in {path}. It must match the file text exactly, "
                    "whitespace included. Note: the 'N| ' line-number prefixes shown by "
                    "read_file are display-only and are not part of the file.", "no match")
    if count > 1:
        return fail(f"old_content matches {count} locations in {path}; include more "
                    "surrounding context to make it unique.", "ambiguous")
    ctx.files[path] = ctx.files[path].replace(old, new, 1)
    ctx.add_event("edit_ok", path=path)
    return _result(note_fn({"ok": True, "result": f"Edited {path}."}),
                   label=f"edit_file {path} ✓")


def _done(ctx, args, note_fn):
    commit_msg = (args.get("commit_message") or "").strip()
    summary = (args.get("summary") or "").strip()

    # Q5 context: staged changes present, require commit_message
    if ctx.staged is not None:
        if not commit_msg:
            found = {k: v for k, v in args.items() if k not in ("commit_message",)}
            hint = f" (got {list(found.keys())})" if found else ""
            return _result(note_fn({"ok": False, "error": f"done requires 'commit_message' argument{hint}. "
                                    'Use: {"tool": "done", "args": {"commit_message": "fix: ..."}}'}),
                           label="done (empty)")
        ctx.add_event("done", commit_message=commit_msg)
        ctx.commit_message = commit_msg
        return _result({"ok": True, "commit_message": commit_msg}, finished=True, label="done")

    # Q4 context: any call finishes
    if commit_msg:
        ctx.add_event("done", commit_message=commit_msg)
        ctx.commit_message = commit_msg
    else:
        ctx.add_event("done")
    return _result({"ok": True}, finished=True, label="done")


# ---------------------------------------------------------------------------
# Git / skill tools — available everywhere; context-dependent fallback.
# ---------------------------------------------------------------------------
def _list_skills(ctx, args, note_fn):
    if not ctx.skills_dir or not ctx.skills_dir.is_dir():
        return _result(note_fn({"ok": True, "skills": []}), label="list_skills")
    skills = sorted(p.name for p in ctx.skills_dir.iterdir() if p.is_dir())
    ctx.add_event("list_skills")
    return _result(note_fn({"ok": True, "skills": skills}), label="list_skills")


def _read_skill(ctx, args, note_fn):
    name = (args.get("name") or "").strip()
    if not name:
        return _result(note_fn({"ok": False, "error": "Missing 'name' argument."}),
                       label="read_skill (missing name)")
    if not ctx.skills_dir:
        return _result(note_fn({"ok": False, "error": "No skills directory available."}),
                       label="read_skill (no skills dir)")
    skill_path = ctx.skills_dir / name / "SKILL.md"
    if not skill_path.is_file():
        return _result(note_fn({"ok": False, "error": f"No such skill: {name!r}. "
                                "Use list_skills to see what's available."}),
                       label=f"read_skill {name} (missing)")
    content = skill_path.read_text()
    ctx.add_event("read_skill", name=name)
    return _result(note_fn({"ok": True, "skill": name, "content": content}),
                   label=f"read_skill {name}")


def _git_staged(ctx, args, note_fn):
    if ctx.staged is None:
        return _result(note_fn({"ok": True, "staged": []}), label="git_staged")
    ctx.add_event("inspect_staged")
    return _result(note_fn({"ok": True, "staged": sorted(ctx.staged)}), label="git_staged")


def _git_diff(ctx, args, note_fn):
    if not ctx.staged:
        return _result(note_fn({"ok": True, "diff": ""}), label="git_diff (empty)")
    ctx.add_event("inspect_diff")
    lines = []
    for path in sorted(ctx.staged):
        ch = ctx.staged[path]
        lines.append(f"diff --git a/{path} b/{path}")
        lines.append("index abc1234..def5678 100644")
        lines.append(f"--- a/{path}")
        lines.append(f"+++ b/{path}")
        old_lines = ch["old"].rstrip("\n").split("\n")
        new_lines = ch["new"].rstrip("\n").split("\n")
        lines.append(f"@@ -1,{len(old_lines)} +1,{len(new_lines)} @@")
        for l in old_lines:
            lines.append("-" + l)
        for l in new_lines:
            lines.append("+" + l)
    return _result(note_fn({"ok": True, "diff": "\n".join(lines)}), label="git_diff")


def _git_status(ctx, args, note_fn):
    """Show working tree status — staged changes if any, plus untracked hints."""
    staged = sorted(ctx.staged) if ctx.staged else []
    ctx.add_event("inspect_staged")
    info = {"staged": staged, "branch": "main"}
    return _result(note_fn({"ok": True, **info}), label="git_status")


def _git_commit(ctx, args, note_fn):
    """Create a commit with a message. In the sandbox this signals task completion.
    Fires a distinct 'git_commit_used' event (before 'done') so Q5 scoring can detect
    models that ran git commit instead of outputting a message via done — the
    caveman-commit skill explicitly forbids running git commit."""
    msg = (args.get("message") or "").strip()
    if not msg:
        return _result(note_fn({"ok": False, "error": "message argument is required."}),
                       label="git_commit (no message)")
    ctx.add_event("git_commit_used")
    ctx.add_event("done", commit_message=msg)
    ctx.commit_message = msg
    return _result({"ok": True, "commit_message": msg}, finished=True, label="git_commit")


def _run_tests_shared(ctx, args, note_fn):
    """Run the project's test suite. Returns a clear error if no test context is set up."""
    if not hasattr(ctx, "_run_tests_hook") or ctx._run_tests_hook is None:
        return _result(note_fn({"ok": False, "error": "No test suite is available in the current context."}),
                       label="run_tests (no context)")
    return ctx._run_tests_hook(ctx, args, note_fn)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_SHARED_HANDLERS = {
    "list_files": _list_files,
    "read_file": _read_file,
    "grep": _grep,
    "bash": _bash,
    "fetch": _fetch,
    "edit_file": _edit_file,
    "done": _done,
    "list_skills": _list_skills,
    "read_skill": _read_skill,
    "git_staged": _git_staged,
    "git_diff": _git_diff,
    "git_status": _git_status,
    "git_commit": _git_commit,
    "run_tests": _run_tests_shared,
}

ALL_TOOL_NAMES = list(_SHARED_HANDLERS)

_CC_TYPES = r"feat|fix|refactor|perf|docs|test|chore|build|ci|style|revert"
_CC_SUBJECT_RE = re.compile(rf"^({_CC_TYPES})(\([^)]+\))?(!)?: .+", re.IGNORECASE)


def _detect_commit_message(text):
    """If text contains a fenced code block or bare text matching CC format,
    return the message, else None."""
    m = re.search(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    candidate = m.group(1).strip() if m else text.strip()
    if _CC_SUBJECT_RE.match(candidate.splitlines()[0].strip() if candidate else ""):
        return candidate
    return None


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def execute_tool(text, ctx, extra_handlers=None):
    """Parse the first tool call from *text* and dispatch to its handler.

    *extra_handlers* is an optional dict {name: fn(ctx, args, note_fn)} that
    overrides or extends the shared registry for a specific question.

    Returns (result_json_str, finished, label).
    """
    # Build final handler dict: shared + question-specific overrides
    handlers = dict(_SHARED_HANDLERS)
    if extra_handlers:
        handlers.update(extra_handlers)

    calls = _extract_tool_calls(text)
    if not calls:
        # Inline CC commit-message fallback — commit context (Q5) only. In
        # Q3/Q4 a prose reply that happens to start "fix: ..." must NOT end
        # the session; it gets the malformed nudge instead.
        if ctx.staged is not None:
            msg = _detect_commit_message(text)
            if msg:
                ctx.add_event("done", commit_message=msg)
                ctx.commit_message = msg
                return _result({"ok": True, "commit_message": msg}, finished=True,
                               label="commit_message (inline)")
        ctx.add_event("malformed")
        return _result({"ok": False, "error": "No tool call found. Reply with exactly one JSON "
                        'object like {"tool": "...", "args": {}} and nothing else.'},
                       label="malformed reply")

    call = calls[0]
    tool = call.get("tool")
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    note = "Only the first tool call was executed; send one call per message." if len(calls) > 1 else None

    def note_fn(obj):
        if note:
            obj["note"] = note
        return obj

    handler = handlers.get(tool)
    if handler:
        return handler(ctx, args, note_fn)

    ctx.add_event("malformed")
    available = ", ".join(sorted(handlers))
    return _result(note_fn({"ok": False, "error": f"Unknown tool {tool!r}. Available: {available}."}),
                   label=f"unknown tool {tool!r}")


# ---------------------------------------------------------------------------
# OpenAI-compatible tool schemas for API payloads
# ---------------------------------------------------------------------------
SHARED_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the current working directory.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to project root"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents for a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for"},
                    "path": {"type": "string", "description": "Optional — restrict search to one file"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the project directory (files are materialised on disk).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch",
            "description": "Make an HTTP request to a URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"},
                    "method": {"type": "string", "description": "HTTP method (GET, POST, …), default GET"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in a file. old_content must match the current file text exactly, whitespace included. read_file line-number prefixes (N| ) are display-only and NOT part of the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "old_content": {"type": "string", "description": "Exact existing text to replace"},
                    "new_content": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_content", "new_content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Signal that the task is complete. For commit tasks pass a 'commit_message' argument with the Conventional Commits message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "One-sentence summary of what was done"},
                    "commit_message": {"type": "string", "description": "Conventional Commits message (required for commit tasks)"},
                },
            },
        },
    },
]

# Single toolset for all sessions — models see the same functions everywhere.
ALL_TOOL_SCHEMAS = SHARED_TOOL_SCHEMAS + [
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project's test suite against the current state of the repository.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_skills",
            "description": "List available skill names.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "Read the instructions for a named skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill name, e.g. 'caveman-commit'"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_staged",
            "description": "List files that have staged changes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show the unified diff of staged changes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Show working tree status — staged files and branch info.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_commit",
            "description": "Create a commit with a message. In the sandbox this signals task completion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Commit message in Conventional Commits format"},
                },
                "required": ["message"],
            },
        },
    },
]
