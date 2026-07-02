#!/usr/bin/env python3
"""Re-run the LLM judge on an existing benchmark report:

    python judge.py reports/benchmark_YYYYMMDD_HHMMSS.json

Reuses the saved responses and deterministic Q2/Q4/Q5/Q6-Q9 scores from the report
(the Q9 agent transcript is replayed against a pristine sandbox repo), so only the
judge model is called. Overwrites ai_ranked_results in the report file and updates
all-time history.
"""
import sys
import json
import main as m


def run(path):
    with open(path) as f:
        report = json.load(f)

    success = [r for r in report.get("results", []) if r.get("success")]
    if not success:
        print("No successful results in report; nothing to judge.")
        return

    prompt = "\n\n".join(report.get("prompts") or m.TEST_PROMPTS)
    if report.get("prompts") == m.DEFAULT_PROMPTS:
        # re-apply deterministic scores so scorer fixes retroactively heal old reports
        m.apply_det_scores(success)
    print(f"Judging {len(success)} responses with {m.API_MODEL}...", end=" ", flush=True)
    ranked = m.judge_results(prompt, success)
    print("done" if ranked else "skipped")

    report["ai_ranked_results"] = ranked
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)

    history = m.load_history()
    m.record_judge_ranking(history, ranked, run_id=report.get("timestamp"))
    updated_models = {r["model"] for r in ranked}
    m.save_history(history, updated_models)

    m.print_ai_table(ranked)
    if any(r.get("verdict") is None for r in ranked):
        print(f"\n[!] Some batches still failed — re-run: python judge.py {path}")
    print(f"\nReport updated: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip())
    run(sys.argv[1])
