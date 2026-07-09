#!/usr/bin/env python3
"""Deterministic re-score of an existing benchmark report:

    python judge.py reports/benchmark_YYYYMMDD_HHMMSS.json

Replays each result's stored transcript with the CURRENT deterministic scorers
(Q1-Q5, including agent-transcript replay), updates the report's ranked_results
and the all-time history run with the same run_id (idempotent — re-scoring the
same report overwrites the prior run, no duplicates). This is how scorer fixes
retroactively heal old reports.
"""
import sys
import json
import main as m


def run(path):
    try:
        with open(path) as f:
            report = json.load(f)
    except (OSError, json.JSONDecodeError):
        print(f"Not a valid report file: {path}")
        return

    success = [r for r in report.get("results", []) if r.get("success")]
    if not success:
        print("No successful results in report; nothing to re-score.")
        return

    if report.get("prompts") != m.DEFAULT_PROMPTS:
        print("Report used custom prompts; deterministic Q1-Q5 rescore does not apply.")
        return

    scoreable = [r for r in success if r.get("responses")]
    dropped = len(success) - len(scoreable)
    if dropped:
        print(f"[warn] {dropped} result(s) have no stored transcripts; skipping them.")
    success = scoreable
    if not success:
        print("No re-scoreable results (no stored transcripts).")
        return

    print(f"Re-scoring {len(success)} results deterministically...", flush=True)
    m.apply_det_scores(success)
    ranked = m.rank_results(success)

    report["ranked_results"] = ranked
    with open(path, "w") as f:
        json.dump(report, f, indent=2)

    history = m.load_history()
    m.record_ranking(history, ranked, run_id=report.get("timestamp"))
    m.save_history(history, {r["model"] for r in ranked})

    m.print_table(ranked)
    print(f"\nReport re-scored and updated: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip())
    run(sys.argv[1])
