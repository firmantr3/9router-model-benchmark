#!/usr/bin/env python3
"""Summarize and rank models from reports/all-time-history.json:

    python summarize.py           # ranked table + AI recommendation
    python summarize.py --no-ai   # table only

Averages per-axis scores across all recorded runs per model, ranks by average
final score, then asks API_SUMMARY_MODEL (default oc/deepseek-v4-flash-free)
for a plain-language recommendation of which model to use for what.
"""
import os
import sys
import json
import requests
import main as m

API_SUMMARY_MODEL = os.getenv('API_SUMMARY_MODEL', 'oc/deepseek-v4-flash-free')

AXES = ["planning", "correctness", "hallucination", "instruction", "json",
        "quality", "speed", "final"]


def aggregate(history):
    rows = []
    for model, e in history.get("models", {}).items():
        runs = e.get("runs", [])
        row = {"model": model, "runs": len(runs),
               "success": e.get("success_count", 0), "fail": e.get("fail_count", 0)}
        for a in AXES:
            vals = [r[a] for r in runs if isinstance(r.get(a), (int, float))]
            row[a] = round(sum(vals) / len(vals), 2) if vals else None
        # pre-"runs" history only stored an overall score; surface it so old data still ranks
        if row["quality"] is None and isinstance(e.get("last_overall_score"), (int, float)):
            row["quality"] = e["last_overall_score"]
        row["verdict"] = e.get("best_verdict") or e.get("last_verdict") or ""
        rows.append(row)
    rows.sort(key=lambda r: (
        r["final"] if isinstance(r["final"], (int, float))
        else r["quality"] - 100 if isinstance(r["quality"], (int, float))  # unranked-by-final sink below
        else -1000
    ), reverse=True)
    return rows


def print_table(rows):
    def fmt(v):
        return str(v) if v is not None else '?'
    print(f"{'='*130}")
    print("ALL-TIME RANKING (averages across recorded runs, sorted by avg final)")
    print(f"{'='*130}")
    print(f"{'Rank':<4} {'Model':<40} {'Runs':<5} {'S/F':<7} {'Plan':<5} {'Code':<5} {'Halluc':<7} "
          f"{'Instr':<6} {'JSON':<5} {'Qual':<6} {'Speed':<6} {'Final':<6} {'Verdict'}")
    print(f"{'-'*130}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<4} {r['model']:<40} {r['runs']:<5} {str(r['success']) + '/' + str(r['fail']):<7} "
              f"{fmt(r['planning']):<5} {fmt(r['correctness']):<5} {fmt(r['hallucination']):<7} "
              f"{fmt(r['instruction']):<6} {fmt(r['json']):<5} {fmt(r['quality']):<6} "
              f"{fmt(r['speed']):<6} {fmt(r['final']):<6} {(r['verdict'] or '')[:60]}")
    print(f"{'='*130}")


def ai_summary(rows):
    compact = [{k: r.get(k) for k in ("model", "runs", "success", "fail", *AXES)} for r in rows]
    prompt = (
        "Below are all-time averaged benchmark scores (0-10 per axis) for LLM models, collected over "
        "multiple runs. Axes: planning (system design), correctness (code that actually passed executed "
        "tests), hallucination (10 = honest about a fake API, 0 = fabricated), instruction (exact output "
        "format), json (structured output), speed (relative latency within each run), final "
        "(0.7*quality + 0.3*speed). 'runs' = judged runs; 'success'/'fail' = raw benchmark completions.\n\n"
        f"```json\n{json.dumps(compact, indent=1)}\n```\n\n"
        "Write a concise summary for an engineer choosing models:\n"
        "1. Which model to use for: coding, planning/architecture, agentic/structured-output work, and "
        "as a fast everyday default — one line each, with the deciding numbers.\n"
        "2. Models to avoid and why (hallucination, unreliability, low run counts making scores untrustworthy).\n"
        "3. Anything surprising in the data.\n"
        "Base every claim only on the numbers given. Keep it under 300 words."
    )
    payload = {
        "model": API_SUMMARY_MODEL,
        "messages": [
            {"role": "system", "content": "You are a pragmatic engineering advisor. " + m.IGNORE_INJECTED_PERSONA},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "max_tokens": 1500,
    }
    resp = requests.post(f"{m.API_BASE_URL}/chat/completions", json=payload,
                         headers=m.get_headers(), timeout=m.JUDGE_TIMEOUT)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def run(use_ai=True):
    history = m.load_history()
    rows = aggregate(history)
    if not rows:
        print(f"No history at {m.HISTORY_FILE} — run the benchmark first.")
        return
    print_table(rows)
    if use_ai:
        print(f"\nAsking {API_SUMMARY_MODEL} for a recommendation...\n")
        try:
            print(ai_summary(rows))
        except Exception as e:
            print(f"[warn] AI summary failed ({e}) — table above is still complete.")


if __name__ == "__main__":
    run(use_ai="--no-ai" not in sys.argv)
