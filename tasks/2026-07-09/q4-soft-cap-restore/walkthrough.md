# Walkthrough: Restore Q4 soft-cap penalty tier (separate from hard cap)

## Problem

GPT-4.1 took 22 Q4 turns yet scored `det_agent=9.0`. The exponential turn
penalty never fired. Root cause: commit `4153e23` unified `AGENT_TURN_LIMIT`
to 50, which equals `HARD_CAP` (the loop guard). The penalty tier collapsed
into the hard cap → dead code for any run under 50 turns.

User confirms intended 3-tier design:
- efficient (10/12) → +1 bonus
- **soft cap (12/16) → exponential penalty `0.5×(turns_over)²` above this**
- hard cap (50) → loop safety only (stops runaway models)

`docs/context/agent-interaction-sessions.md:195` confirms "(was 12/16)".
Doc §5 (lines 86-104) documents the intended design; code stopped matching it.

## Findings (all verified via Read/grep this session)

- `agent_task.py:23` `AGENT_TURN_LIMIT = int(os.getenv("AGENT_TURN_LIMIT", "50"))` — used as BOTH loop-bound proxy (registry) AND penalty threshold (scorer). Conflation point.
- `agent_task.py:24` `AGENT_EFFICIENT_TURNS = 10` (v1 bonus boundary)
- `agent_task.py:240` `AGENT_EFFICIENT_TURNS_HARD = 12` (v2 bonus boundary)
- `agent_task.py:850` `HARD_CAP = 50` inside `_score_transcript`; `main.py:564` `HARD_CAP = 50` inside `run_agent_loop` (`max_turns = min(turn_limit, HARD_CAP)`).
- Penalty lives in `_score_transcript` (agent_task.py:882-889 for agent total, 918-922 for planning sub-axis). Both compare `actual_turns > turn_limit` where `turn_limit` is the fn param.
- `turn_limit` param wired from: `score_agent_transcript` (:216-217), `score_agent_subaxes` (:225-226 v2, :228-229 v1), `score_agent_transcript_hard` (:835-836). All hardcode `AGENT_TURN_LIMIT`.
- Registry `AGENT_TASK_VARIANTS` stores `"turn_limit": AGENT_TURN_LIMIT` (:952, :961) → consumed ONLY by `main.py run_agent_loop` loop bound. NOT by scorer (scorer hardcodes the global).
- Prompts: `agent_task.py:147` (v1) and `:777` (v2) both say `"Aim for ≤{AGENT_TURN_LIMIT} tool calls (going over incurs exponential penalty)."` — references wrong value (50).
- `apply_det_scores` (main.py:696-738): det_agent + det_planning/correctness/hallucination/instruction/json ALL derived from Q4 transcript (`score_agent_subaxes`). Q4 already drives all these axes. Correctness/hallucination have NO turn penalty (correct: bug-fixed=correct regardless of turns; fake-files=hallucination regardless of turns).
- `rank_results` (main.py:775-778): overall = mean of all det axes. So agent+planning drops propagate to overall.

## GPT-4.1 scenario post-fix (predicted)

22 turns, both bugs fixed, disciplined reads, no malformed:
- base points: 5(pass)+1(read-before-edit)+1(≤2 fails)+1(last-test-no-edit)+1(no malformed)+0(efficient≤12? no) = **9**
- penalty: `0.5×(22−16)² = 0.5×36 = 18` → `max(0, 9−18) = 0.0`
- `det_agent` 9.0 → **0.0**. `det_planning` 4.0 → **0.0** (own penalty copy). correctness stays 10, hallucination stays 10.
- **Severity flag**: 0.5×n² wipes a solver at 6-over. This is the documented historical design the user asked to restore. Implementing faithfully; flagging for coefficient review.

## Scope

**In scope:** `agent_task.py`, `test_scoring.py`, `docs/context/agent-interaction-sessions.md`.

**Out of scope:** `main.py` (HARD_CAP loop guard correct as-is), `CLAUDE.md` (stray uncommitted revert on test-main — not mine, leave untouched), coefficient tuning (flag only), task-content traps/obstacles (separate open-ended request — gated).

## Context Gaps

- "16" absent from code; sourced from docs:195 "(was 12/16)" + user. → owns: agent-interaction-sessions.md §5 (will fix).
- Whether user wants 16 for BOTH variants or restore historical 12/16: decided restore historical (v1=12, v2=16), both env-overridable. Active variant=2(16) matches user's stated number.

## Plan

1. **agent_task.py constants** — add near :24:
   `AGENT_SOFT_CAP = int(os.getenv("AGENT_SOFT_CAP", "12"))` (v1)
   `AGENT_SOFT_CAP_HARD = int(os.getenv("AGENT_SOFT_CAP_HARD", "16"))` (v2)
   Comment: soft penalty threshold (separate from HARD_CAP=50 loop guard).
   Keep `AGENT_TURN_LIMIT=50` (now purely the loop-bound/hard-cap proxy; rename comment).

2. **agent_task.py scorer call sites** — replace `AGENT_TURN_LIMIT` with the variant soft cap:
   - `score_agent_transcript` :217 → `AGENT_SOFT_CAP`
   - `score_agent_subaxes` :226 (v2) → `AGENT_SOFT_CAP_HARD`; :229 (v1) → `AGENT_SOFT_CAP`
   - `score_agent_transcript_hard` :836 → `AGENT_SOFT_CAP_HARD`
   - Rename `_score_transcript` param `turn_limit` → `soft_cap` + update its docstring/comments (3 internal callers only, safe).

3. **agent_task.py prompts** — :147 → `AGENT_SOFT_CAP`; :777 → `AGENT_SOFT_CAP_HARD`. Wording: keep "Aim for ≤X tool calls (going over incurs exponential penalty)."

4. **test_scoring.py** — after HARD_RECOVERY (:398), add:
   - v2 verbose 22-turn solver: both bugs fixed but padded reads → assert `score < 9.0` (penalty fired) and `> 0` boundary sanity OR exact 0.0. Verify exact via replay.
   - v2 16-turn solver (at cap, not over) → no penalty → assert == 10.0 (proves boundary is >16, not ≥16).
   - (existing short transcripts all ≤15 turns → unaffected.)

5. **docs/context/agent-interaction-sessions.md §5 + changelog** — restore 3-tier description; fix the "unified to 50" line to note soft caps restored (12/16); add changelog entry dated today.

## Verification

- `./venv/bin/python test_scoring.py` → `ok`
- `./venv/bin/python -c "import main, agent_tools, agent_task, agent_commit, tool_scoring"`
- Replay GPT-4.1's stored 22-turn transcript → det_agent must drop from 9.0 (exact value reported).
- `git status` → only in-scope files (CLAUDE.md stray change left uncommitted, not staged).

## Progress log

- [2026-07-09 18:20] walkthrough written; branching from test-main (has 001/002/003 merged).
- [2026-07-09 18:30] constants added (AGENT_SOFT_CAP=12, AGENT_SOFT_CAP_HARD=16); _score_transcript param renamed turn_limit→soft_cap; 4 scorer call sites pass variant soft cap; both prompts cite soft cap. suite ok.
- [2026-07-09 18:32] GPT-4.1 replay confirmed: det_agent 9.0→0.0, det_planning 4.0→0.0 (correctness/hallucination unchanged).
- [2026-07-09 18:34] 3 boundary regression tests added (16→9.0, 17→8.5, 22→0.0) + planning assertion; suite ok.
- [2026-07-09 18:36] §5 rewritten as 3-tier; changelog + index.md updated.
