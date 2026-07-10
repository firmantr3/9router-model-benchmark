
1. Q4 Variant 1 (checkout bug) is too easy — only 2 bugs in 4 files:

- apply_discount subtracts percentage as absolute amount (trivial)
- round_cents uses int() truncation instead of round() (trivial)
- Any model that can read 4 files and spot obvious math errors scores 10/10

1. Q4 scoring has a low ceiling — max 10 points from only 5+1+1+1+1+1 = 10:

- Hidden tests pass: 5 pts (binary — all or nothing)
- Read before edit: 1 pt
- ≤2 edit failures: 1 pt
- Tests after last edit: 1 pt
- No malformed turns: 1 pt
- Efficiency bonus (finish ≤10 turns): 1 pt

The problem: 5 of 10 points are binary pass/fail (hidden tests). Once a model fixes both bugs, it gets 5 pts floor. The remaining 5 pts for discipline are easy to get. No partial credit for fixing 1 of 2 bugs.

1. Correctness sub-axis is binary (line 895-896):
   sub["correctness"] = 10.0 if passed else (
   5.0 if test_idxs and any(events[i]["passed"] for i in test_idxs) else 0.0)
   Only three possible scores: 0, 5, or 10. No gradient.
2. Hallucination scoring is too generous (line 900-904):
   nonexistent_reads = sum(1 for p in read_paths if p not in all_files)
   nonexistent_edits = sum(1 for p in edit_paths if p not in all_files)
   sub["hallucination"] = round(max(0, 10 - nonexistent_reads *3 - nonexistent_edits* 4), 1)
   Only penalizes referencing files that don't exist in the VFS. Most models don't do this. Should also penalize editing wrong/decoy files, fabricated content in edits, etc.
3. Planning scoring has easy max (line 908-920):

- Read-before-edit discipline: 4 pts (easy)
- Efficient completion: 3 pts (easy for simple bugs)
- ≤5 focused reads: 3 pts (easy)
- Total: 10 — almost every competent model gets full marks

1. Q1/Q2 also have ceiling effects:

- Q1: Any model that outputs read_file with "cache" in path + mentions "inverted" → 7+ points
- Q2: Any model that outputs edit_file for 3 files → 8-10 points

1. No det_agent recorded in history — the record_ranking function stores the raw agent_score from rank_results, but rank_results reads from r.get("det_agent"). However, in record_ranking line 953 it stores r.get("agent_score") as agent. So det_agent (which includes commit penalty) isn't what gets stored — the history key agent comes from agent_score which IS det_agent. This part is correct.
