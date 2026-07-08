# 9router Model Test

Benchmark LLM models to decide which to use for agent coding tools (planning, correctness, hallucination, structured output, and interactive multi-turn sandbox loops).

## Context Files

Load `docs/context/index.md` for full directory. Key files:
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

- `main.py`: Test runner. Performs conversation turns Q1–Q8, streams responses, and hosts the Q9 interactive sandboxed agent loop. Persists history and results.
- `judge.py`: Runs anonymized absolute rubric judging for planning (Q1) and hallucination (Q3).
- `summarize.py`: Performs historical aggregation, computes speed and quality rankings, outputs deterministic agent picks, calculates specialized role recommendations, and calls the summary model for an AI narrative.
- `tool_scoring.py`: Programmatic validators for tool-use formatting (Q6, Q7, Q8).
- `agent_task.py` / `agent_vfs.py` / `agent_sandbox.py`: Host environment and test suites for the interactive Q9 multi-turn agent test.

## Code Quality Rules

- **Deterministic first**: Keep validation logic code-based and deterministic where possible (like Q2, Q4–Q9) to avoid LLM judge variance.
- **Strict schemas**: Ensure validation on JSON structures enforces key presence (do not count missing keys as null).
- **Ignore platform personas**: Gateway/router system-prompt overrides (e.g. `IGNORE_INJECTED_PERSONA`) must remain in place to isolate tests from router formatting directives.
- **Crash safety**: Always persist raw benchmark files before entering multi-model scoring/judging phases.
