# 9router Model Test

Benchmark LLM models to decide which to use for agent coding tools (planning, correctness, hallucination, structured output, and interactive multi-turn sandbox loops).

## Context Files

Load `docs/context/index.md` for full directory. Key files:
- `docs/context/agent-interaction-sessions.md` — Q3/Q4/Q5 interactive loops, unified tools, API logs, scoring, turn limits, VFS tool output enhancements, Q4-hard gotchas
- `docs/context/model-testing-roles.md` — specialized agent roles, axes mappings, and role-specific picks

## Commands

- **Setup dependencies**: `pip install -r requirements.txt`
- **Run benchmark against all models**: `python main.py`
- **Retry failed models**: `python main.py --only-retry-failed`
- **Run judge manually**: `python judge.py <report_file>`
- **Summarize all-time rankings**: `python summarize.py`
- **Summarize without AI call**: `python summarize.py --no-ai`
- **Summarize and export CSV**: `python summarize.py --csv`

## Architecture

- `main.py`: Test runner. Performs conversation turns Q1–Q2 (single-shot tool formatting), then hosts Q3 (interactive read→edit loop against a hidden single-file VFS), Q4 (interactive sandboxed agent loop, multi-bug), and Q5 (commit-message loop, fresh session). Q5 drops Q1–Q4 history but commits Q4's actual staged edits and is skipped when Q4 fails. Persists history and results; logs every API call and tool execution.
- `judge.py`: Stub — re-judging entrypoint. Scoring is now fully deterministic (planning/correctness/hallucination/instruction/json are sub-axes replayed from the Q4 agent transcript), so no LLM judge is needed. Note: `judge.py` currently references removed judge functions and is non-functional.
- `summarize.py`: Performs historical aggregation, computes speed and quality rankings, outputs deterministic agent picks, calculates specialized role recommendations, and calls the summary model for an AI narrative.
- `tool_scoring.py`: Programmatic validators for tool-use formatting (Q1, Q2 single-shot) + Q3 interactive transcript scorer (`score_tool_sequence_transcript`) + `handle_q3_message`/`Q3_REPO` for the Q3 read→edit loop.
- `agent_tools.py`: Shared tool schemas, handlers (list_files, read_file, grep, bash, fetch, edit_file, done, list_skills, read_skill, git_staged, git_diff, git_status, git_commit, run_tests), unified dispatcher, and bash git-router (`_route_git_via_bash` intercepts `git ...` shell commands → in-memory handlers, no real process).
- `agent_task.py`: Host environment, test suites, scoring replay for Q4 agentic coding loop, plus `build_staged()`/`q4_succeeded()` that derive Q5's commit diff from Q4's final repo state.
- `agent_commit.py`: Host environment, Conventional Commits scoring, and loop for Q5 commit-message loop. `run_commit_loop` accepts a `staged` diff (from Q4's real edits) and a `log_fn` for tool-execution logging.

## Code Quality Rules

- **Deterministic first**: Keep validation logic code-based and deterministic where possible (like Q1–Q5) to avoid LLM judge variance.
- **Strict schemas**: Ensure validation on JSON structures enforces key presence (do not count missing keys as null).
- **Ignore platform personas**: Gateway/router system-prompt overrides (e.g. `IGNORE_INJECTED_PERSONA`) must remain in place to isolate tests from router formatting directives.
- **Crash safety**: Always persist raw benchmark files before entering multi-model scoring/judging phases.
- **Security surface**: Non-git `bash`, `fetch`, and `run_tests` (Q4) still execute real processes/code on host (run_tests materializes model-edited `app/*.py`/`warehouse/*.py` and runs the hidden suite). Only git-via-bash is intercepted. Full sandboxing (Docker/seatbelt) not yet implemented — see `docs/context/agent-interaction-sessions.md` §8.
- **Skill violation penalties**: Q5 enforces the caveman-commit skill's boundaries programmatically. `git_commit` usage (skill says "Does not run git commit") halves commit score. Blind commits (no staged inspection) also halve. Both stack. Graduated agent penalty: commit_score < 5 → det_agent * 0.5, < 8 → * 0.75. Retroactive detection from stored turns handles old reports.
- **No inline tool lists in prompts**: `ALL_TOOL_SCHEMAS` is sent in every API payload — tool names, param shapes, and descriptions are already visible to the model. Prompts need only the format envelope: `{"tool": "<name>", "args": {...}}`. Do not re-list individual tools with example args.
- **Turn penalty is exponential decay**: `_score_transcript` applies `points × AGENT_TURN_DECAY^turns_over` (default 0.85/turn) when `actual_turns > soft_cap`. Do not revert to linear subtraction. Constant is `AGENT_TURN_DECAY` (env-overridable); `AGENT_TURN_PENALTY` is a backwards-compat alias pointing to the same value.
