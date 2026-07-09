# Task: rename Q6-Q10 → Q1-Q5 + fix impossible multi-turn (hard variant)

## Findings (grounded by Read/grep this session)

### Issue 1 — question numbering inconsistent
Prior refactor collapsed old 10-question layout into: Q1=tool read, Q2=tool edit,
Q3=tool seq, Q4=agentic, Q5=commit. Prompts already say Q1-Q5, but the rest still
uses old Q6-Q10. Smoking gun: console sequence prints `Q1, Q2, Q3, Q9 turn, Q5 turn`
→ out of order. `main.py:561` prints `"Q9 turn"`; commit loop already prints `"Q5 turn"`.

Q-ref locations (grep `Q([6-9]|10)|q9|q10|_Q[6-8]_`):
- `main.py`: 235 (Q6-Q8), 550/561/632/636/637/638/674/724, vars `agent_q9_succeeded`/`q9_vfs`
- `agent_task.py`: module docstring, comments, fns `q9_succeeded`/`_run_tests_q9`/
  `q9_hard_succeeded`/`_run_tests_q9_hard`, dict keys `"q9_succeeded"` (both variants),
  `get_agent_task`/`pick_agent_task_variant` docstrings
- `tool_scoring.py`: docstring "Q6-Q8", `_Q6_CODE`/`_Q7_USERS`/`_Q7_INVITES`/`_Q8_CODE`
  (+ 3 prompt refs), score fns docstrings "Q6/Q7/Q8"
- `agent_tools.py`: docstring "Q9, Q10", comments Q9/Q10
- `agent_commit.py`: docstring "Q10"/"Q9", comments
- `test_scoring.py`: imports `q9_succeeded`/`q9_hard_succeeded`, comments Q6-Q10
- `judge.py`: docstring Q2/Q4/Q5/Q6-Q9 (also broken — refs removed `m.judge_results`)
- `CLAUDE.md`, `docs/context/index.md`, `docs/context/agent-interaction-sessions.md`,
  `docs/context/model-testing-roles.md`: Q9/Q10/Q6-Q8 throughout

### Issue 2 — multi-turn impossible to finish
Log `logs/api_20260709_013628.log` = model `ag/gemini-3-flash` on HARD variant
(`AGENT_TASK_VARIANT` unset → default `"2"` hard). 49 tool turns, never `done`.

Trace of labels (grep `Label:`):
1. list_files → 2. run_tests FAIL (3/8) → 3-6 read stock/reserve/cleanup/ledger →
7. edit ledger ✓ (int-div fix, CORRECT) → 8. edit cleanup ✓ (`now`→`utcnow`, TRAP) →
9. run_tests FAIL (1/8) → ... → 13. edit main.py ✓ (`qty`→`allocated`, CORRECT) →
14. run_tests STILL FAIL "partial alloc: no stock drift after expiry" → spins 49 turns.

Root cause: prompt (`agent_task.py:AGENT_PROMPT_HARD`) hints "This started happening
after we upgraded our server's timezone configuration last week" → model "fixes" the
`reserve.py`(utcnow) vs `cleanup.py`(now) mismatch by changing cleanup now→utcnow.
On this **+0700 host** (confirmed `date +%z` = +0700), that breaks the drift hidden
test: it ages `r.created_at = datetime.now()-49h` (local) but cutoff becomes
`utcnow()-48h`; reservation never detected expired → stock stays 0 → drift check fails.
Model's main.py fix is correct but it can't realize its own cleanup edit is the culprit.

Reproduced (this session):
- correct fixes ONLY (main+ledger, no cleanup) → `run_hidden_tests_hard` PASS
- correct fixes + cleanup now→utcnow → FAIL, output identical to log line 5256

`test_scoring.py:HARD_PERFECT` (only main+ledger fixes) asserts 10.0 and currently
passes baseline → confirms clean path works; only the prompt trap blocks models.

User expectation: GPT-4.1 solves >16 turns, frontier <30. Turn budget already 50
(soft) — adequate. The task just needs to be SOLVABLE (remove trap).

## Context Gaps (docs didn't cover; learned from code)
- `judge.py` is BROKEN: calls `m.judge_results`/`m.record_judge_ranking`/`m.print_ai_table`
  which no longer exist in `main.py` (judge logic removed; scoring now fully
  deterministic). Pre-existing rot, not caused by this task. Out of scope to fix.
- `README.md` describes a REMOVED 9-question layout (Q1=planning/judge, Q2=code,
  Q3=halluc/judge, Q4=instr, Q5=json, Q6=tool-read ... Q9=agent) + LLM-judge flow.
  Current code: 3 single-shot + agent(sub-axes) + commit, fully deterministic.
  Renaming just Q6-Q9 in README would collide with README's own Q1-Q5. Needs full
  rewrite — separate task. Left untouched; flagged to user.

## Assessment
- Rename: mechanical, Q6→Q1, Q7→Q2, Q8→Q3, Q9→Q4, Q10→Q5. Touches fn names +
  dict keys (must stay in sync across agent_task/main/test_scoring).
- Hard fix: 2 changes — (1) drop timezone sentence from AGENT_PROMPT_HARD,
  (2) make `reserve.py` use `datetime.now()` (match cleanup) so no decoy mismatch
  remains. No test logic changes.
- DO NOT touch: easy variant (fair already), turn limits (adequate), test_scoring
  expectations (HARD_PERFECT validates fix path), README/judge.py (separate rot).
- Risk: fn rename desync → mitigated by running `python3 test_scoring.py` after.

## Plan (ordered)
1. agent_task.py — hard fix: remove TZ sentence; reserve.py now(); rename Q-refs +
   fns q9→q4 / dict keys.
2. tool_scoring.py — rename _Q6_/_Q7_/_Q8_ → _Q1_/_Q2_/_Q3_, docstrings.
3. main.py — rename agent_q9→agent_q4, q9_vfs→q4_vfs, "Q9 turn"→"Q4 turn",
   comments + ranges + example.
4. agent_tools.py — docstring/comments Q9→Q4, Q10→Q5.
5. agent_commit.py — docstring/comments Q10→Q5, Q9→Q4.
6. test_scoring.py — imports + comments rename.
7. judge.py — docstring Q-refs only (note broken code as gap, not fixed).
8. CLAUDE.md + docs/context/{index,agent-interaction-sessions,model-testing-roles}.md
   — Q6-Q10 → Q1-Q5.
9. Verify: `python3 test_scoring.py` (expect ok); re-run TZ repro (clean path PASS,
   no regression); grep no stray Q6-Q10 in *.py.

## Progress log

[2026-07-09] 1-8 done — hard fix (drop TZ sentence from AGENT_PROMPT_HARD; reserve.py
utcnow→now to match cleanup) + full Q6-Q10→Q1-Q5 rename across agent_task/tool_scoring/
main/agent_tools/agent_commit/test_scoring/judge + CLAUDE.md + docs/context/{index,
agent-interaction-sessions,model-testing-roles}.md. Fn renames q9_succeeded→q4_succeeded,
_run_tests_q9→_run_tests_q4 (+ _hard), agent_q9_succeeded→agent_q4_succeeded, q9_vfs→q4_vfs.
[2026-07-09] 9 verify — python3 test_scoring.py → ok; hard-fix repro: clean fixes PASS,
q4_hard_succeeded(solved)=True on +0700 host; all modules import; no stray Q6-Q10 in *.py.
NOT TOUCHED: README.md (describes removed 9-question + LLM-judge layout; needs full rewrite
— flagged as separate doc-rot). judge.py body still references removed m.judge_results etc
(non-functional stub; only docstring Q-refs updated).
