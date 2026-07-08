# 9router Model Test

Benchmark LLM models to decide which to use for agent coding tools (planning, correctness, hallucination, structured output, and interactive multi-turn sandbox loops).

## Context Files

Load `docs/context/index.md` for full directory. Key files:
- `docs/context/model-testing-roles.md` — specialized agent roles, axes mappings, and role-specific picks
- `docs/context/agent-interaction-sessions.md` — Q9/Q10 agent loops, unified tools, API logs, and scoring details

## Commands

- **Setup dependencies**: `pip install -r requirements.txt`
- **Run benchmark against all models**: `python main.py`
- **Retry failed models**: `python main.py --only-retry-failed`
- **Run judge manually**: `python judge.py <report_file>`
- **Summarize all-time rankings**: `python summarize.py`
- **Summarize without AI call**: `python summarize.py --no-ai`
- **Summarize and export CSV**: `python summarize.py --csv`

## Architecture

- `main.py`: Test runner. Performs conversation turns Q1–Q8, streams responses, and hosts the Q9 interactive sandboxed agent loop followed by the Q10 commit-message loop. Q10 starts a fresh session (drops Q1–Q9 history) but commits Q9's actual staged edits and is skipped when Q9 fails. Persists history and results; logs every API call and tool execution.
- `judge.py`: Runs anonymized absolute rubric judging for planning (Q1) and hallucination (Q3).
- `summarize.py`: Performs historical aggregation, computes speed and quality rankings, outputs deterministic agent picks, calculates specialized role recommendations, and calls the summary model for an AI narrative.
- `tool_scoring.py`: Programmatic validators for tool-use formatting (Q6, Q7, Q8).
- `agent_tools.py`: Shared tool schemas, handlers (list_files, read_file, grep, bash, fetch, edit_file, done, list_skills, read_skill, git_staged, git_diff, git_status, git_commit, run_tests), unified dispatcher, and bash git-router (`_route_git_via_bash` intercepts `git ...` shell commands → in-memory handlers, no real process).
- `agent_task.py`: Host environment, test suites, scoring replay for Q9 agentic coding loop, plus `build_staged()`/`q9_succeeded()` that derive Q10's commit diff from Q9's final repo state.
- `agent_commit.py`: Host environment, Conventional Commits scoring, and loop for Q10 commit-message loop. `run_commit_loop` accepts a `staged` diff (from Q9's real edits) and a `log_fn` for tool-execution logging.

## Code Quality Rules

- **Deterministic first**: Keep validation logic code-based and deterministic where possible (like Q2, Q4–Q10) to avoid LLM judge variance.
- **Strict schemas**: Ensure validation on JSON structures enforces key presence (do not count missing keys as null).
- **Ignore platform personas**: Gateway/router system-prompt overrides (e.g. `IGNORE_INJECTED_PERSONA`) must remain in place to isolate tests from router formatting directives.
- **Crash safety**: Always persist raw benchmark files before entering multi-model scoring/judging phases.
- **Security surface**: Non-git `bash`, `fetch`, `run_tests` (Q9), and `score_code` (Q2) still execute real processes/code on host. Only git-via-bash is intercepted. Full sandboxing (Docker/seatbelt) not yet implemented — see `docs/context/agent-interaction-sessions.md` §7.
- **Skill violation penalties**: Q10 enforces the caveman-commit skill's boundaries programmatically. `git_commit` usage (skill says "Does not run git commit") halves commit score. Blind commits (no staged inspection) also halve. Both stack. Graduated agent penalty: commit_score < 5 → det_agent * 0.5, < 8 → * 0.75. Retroactive detection from stored turns handles old reports.
