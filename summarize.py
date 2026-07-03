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
import csv
import argparse
import requests
import main as m

API_SUMMARY_MODEL = os.getenv('API_SUMMARY_MODEL', 'oc/mimo-v2.5-free')

AXES = ["planning", "correctness", "hallucination", "instruction", "json",
        "tool_read", "tool_edit", "tool_sequence", "agent", "quality", "speed", "final"]

QUALITY_AXES = ["planning", "correctness", "hallucination", "instruction", "json",
                "tool_read", "tool_edit", "tool_sequence", "agent"]


def aggregate(history):
    registry = m.fetch_models_registry()
    lookup = m.build_model_lookup(registry)
    
    rows = []
    for model, e in history.get("models", {}).items():
        runs = e.get("runs", [])
        row = {"model": model, "runs": len(runs),
               "success": e.get("success_count", 0), "fail": e.get("fail_count", 0)}
        
        # Calculate raw averages for quality axes
        for a in QUALITY_AXES:
            vals = [r[a] for r in runs if isinstance(r.get(a), (int, float))]
            avg = sum(vals) / len(vals) if vals else None
            row[a] = round(avg, 2) if avg is not None else None

        # Quality score requires ALL axes to be present to avoid inflating incomplete runs
        has_all = all(row[k] is not None for k in QUALITY_AXES)
        if has_all:
            row["quality"] = round(sum(row[k] for k in QUALITY_AXES) / len(QUALITY_AXES), 2)
        else:
            row["quality"] = None
        
        # Only fallback to manual scores if the model has zero recorded runs
        if len(runs) == 0 and isinstance(e.get("last_overall_score"), (int, float)):
            row["quality"] = e["last_overall_score"]
            
        # Average raw latency
        lats = [r["total_latency"] for r in runs if isinstance(r.get("total_latency"), (int, float))]
        row["avg_latency"] = sum(lats) / len(lats) if lats else None
        
        row["verdict"] = e.get("best_verdict") or e.get("last_verdict") or ""
        
        # Fetch model metadata (context window, max output, reasoning capability, pricing)
        meta = m.get_model_metadata(model, lookup)
        
        row["context_window"] = meta.get("context_window") or e.get("context_window")
        row["max_output_tokens"] = meta.get("max_output_tokens") or e.get("max_output_tokens")
        
        reasoning = meta.get("reasoning")
        if reasoning is None:
            reasoning = e.get("reasoning")
        row["reasoning"] = "yes" if reasoning is True else "no" if reasoning is False else "?"
        
        in_cost = meta.get("input_cost") or e.get("input_cost")
        row["input_cost_1M"] = f"${in_cost * 1_000_000:.2f}" if in_cost is not None else "?"
        
        out_cost = meta.get("output_cost") or e.get("output_cost")
        row["output_cost_1M"] = f"${out_cost * 1_000_000:.2f}" if out_cost is not None else "?"
        
        rows.append(row)
        
    # Calculate global speed and final scores
    all_lats = [r["avg_latency"] for r in rows if r["avg_latency"] is not None]
    if all_lats:
        lo, hi = min(all_lats), max(all_lats)
    else:
        lo, hi = 0.0, 0.0
        
    for r in rows:
        if r["avg_latency"] is not None:
            r["speed"] = 10.0 if hi == lo else round(10 * (hi - r["avg_latency"]) / (hi - lo), 2)
        else:
            r["speed"] = None
            
        if r["quality"] is not None and r["speed"] is not None:
            r["final"] = round(0.7 * r["quality"] + 0.3 * r["speed"], 2)
        elif r["quality"] is not None:
            r["final"] = r["quality"]
        else:
            r["final"] = None
            
    rows.sort(key=lambda r: (
        r["final"] if isinstance(r["final"], (int, float))
        else r["quality"] - 100 if isinstance(r["quality"], (int, float))
        else -1000
    ), reverse=True)
    return rows


def print_table(rows):
    def fmt(v):
        return str(v) if v is not None else '?'
    print(f"{'='*160}")
    print("ALL-TIME RANKING (averages across recorded runs, sorted by avg final)")
    print(f"{'='*160}")
    print(f"{'Rank':<4} {'Model':<40} {'Runs':<5} {'S/F':<7} {'Plan':<5} {'Code':<5} {'Halluc':<7} "
          f"{'Instr':<6} {'JSON':<5} {'TRead':<6} {'TEdit':<6} {'TSeq':<5} {'Agent':<6} {'Qual':<6} {'Speed':<6} {'Final':<6} {'Verdict'}")
    print(f"{'-'*160}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<4} {r['model']:<40} {r['runs']:<5} {str(r['success']) + '/' + str(r['fail']):<7} "
              f"{fmt(r['planning']):<5} {fmt(r['correctness']):<5} {fmt(r['hallucination']):<7} "
              f"{fmt(r['instruction']):<6} {fmt(r['json']):<5} {fmt(r['tool_read']):<6} "
              f"{fmt(r['tool_edit']):<6} {fmt(r['tool_sequence']):<5} {fmt(r['agent']):<6} {fmt(r['quality']):<6} "
              f"{fmt(r['speed']):<6} {fmt(r['final']):<6} {(r['verdict'] or '')[:60]}")
    print(f"{'='*160}")


def print_recommendations(rows):
    """Deterministic agent-coding picks for tools like Kilo Code, Claude Code, Cursor.

    Priority for agent coding:
      1. agent — the only real multi-turn agentic test (explore hidden repo via tools,
         follow import chains, make exact-match edits, run tests, react to errors)
      2. correctness == 10 — subtly wrong code ships bugs confidently
      3. hallucination == 10 — fabricated APIs waste turns and break workflows
      4. tool_edit + tool_sequence — where agent coding spends most of its time
      5. tool_read — formatting test, least important; many top agent scorers get 8 here

    tool_read/tool_edit/tool_sequence are single-shot formatting tests (Q6-Q8), not
    multi-turn agentic capability — the agent score (Q9) is the real discriminator.
    """
    def num(r, key):
        v = r.get(key)
        return v if isinstance(v, (int, float)) else -1

    # Tier 1: fully qualified — strong agentic AND correct AND honest
    tier1 = [r for r in rows
             if num(r, "agent") >= 8
             and num(r, "correctness") == 10
             and num(r, "hallucination") == 10]

    # Tier 2: strong agentic but has a correctness or hallucination gap — investigate
    tier2 = [r for r in rows
             if r not in tier1
             and num(r, "agent") >= 8
             and (num(r, "correctness") < 10 or num(r, "hallucination") < 10)]

    def _cost_num(r):
        c = r.get("input_cost_1M", "?")
        if isinstance(c, str) and c.startswith("$"):
            try:
                return float(c[1:])
            except ValueError:
                pass
        return float("inf")

    def _line(r, n):
        ctx = r.get("context_window") or "?"
        return (f"  {n}. {r['model']:<40} agent={num(r,'agent'):.0f} code={num(r,'correctness'):.0f} "
                f"halluc={num(r,'hallucination'):.0f} final={r.get('final','?')} "
                f"speed={r.get('speed','?')} ctx={ctx} in={r.get('input_cost_1M','?')}")

    print(f"\n{'='*120}")
    print("AGENT CODING PICKS (deterministic — for Kilo Code, Claude Code, Cursor, etc.)")
    print(f"{'='*120}")
    print("Priority: agent (multi-turn agentic) > correctness=10 > hallucination=10 >> tool_* (single-shot formatting only)")
    print(f"{'-'*120}")

    if tier1:
        print("\n✓ RECOMMENDED (agent≥8, correctness=10, hallucination=10):")
        for i, r in enumerate(tier1[:12], 1):
            print(_line(r, i))
        cheapest = min(tier1, key=_cost_num) if len(tier1) > 1 else None
        if cheapest and _cost_num(cheapest) < float("inf"):
            print(f"\n  💰 Best value among qualified: {cheapest['model']} "
                  f"(input ${_cost_num(cheapest):.2f}/1M tokens)")
    else:
        print("\n  No models fully qualify (agent≥8 AND correctness=10 AND hallucination=10).")

    if tier2:
        print("\n⚠ STRONG AGENT BUT HAS A GAP (investigate before trusting):")
        for i, r in enumerate(tier2[:6], 1):
            gaps = []
            if num(r, "correctness") < 10:
                gaps.append(f"correctness={num(r,'correctness'):.0f}")
            if num(r, "hallucination") < 10:
                gaps.append(f"hallucination={num(r,'hallucination'):.0f}")
            print(f"{_line(r, i)}  ← gap: {', '.join(gaps)}")

    if not tier1 and not tier2:
        print("  No models with agent≥8 found. Broaden criteria or run more benchmarks.")

    print(f"\n{'='*120}")


def ai_summary(rows):
    compact = [{k: r.get(k) for k in ("model", "runs", "success", "fail", "context_window", "max_output_tokens", "reasoning", "input_cost_1M", "output_cost_1M", *AXES)} for r in rows]
    prompt = (
        "Below are all-time averaged benchmark scores (0-10 per axis) and technical metadata for LLM models, collected over "
        "multiple runs. Axes: planning (system design), correctness (code that passed executed tests), "
        "hallucination (10 = honest about a fake API, 0 = fabricated), instruction (exact output format), "
        "json (structured output), tool_read (locating a bug via a read_file tool call), "
        "tool_edit (multi-file refactor via edit_file tool calls), "
        "tool_sequence (correct read-then-edit tool call ordering), "
        "agent (interactive multi-turn agentic session: explore an unseen repo via tool calls, "
        "find and fix two planted bugs, verify with tests — the strongest signal for agentic coding), "
        "speed (relative latency score 0-10), final (0.7*quality + 0.3*speed). "
        "Metadata: context_window, max_output_tokens, reasoning capability (yes/no/?), input_cost_1M, output_cost_1M.\n\n"
        "IMPORTANT priority for agent coding tools (Kilo Code, Claude Code, Cursor): "
        "agent score is THE key discriminator — it's the only multi-turn agentic test. "
        "correctness must be 10 (subtly wrong code ships bugs). hallucination must be 10 (fabricated APIs break workflows). "
        "tool_read/tool_edit/tool_sequence are single-shot formatting tests (Q6-Q8), NOT agentic capability — "
        "tool_read=10 is NOT required; many top agent scorers get 8 there.\n\n"
        f"```json\n{json.dumps(compact, indent=1)}\n```\n\n"
        "Write a concise summary for an engineer choosing models:\n"
        "1. Which model to use for: agentic coding (priority: agent≥8, correctness=10, hallucination=10), "
        "planning/architecture, structured output, and as a fast everyday default — one line each, with the deciding numbers/specs.\n"
        "2. Models to avoid and why (hallucination, high cost, small context window, low run counts making scores untrustworthy, "
        "or high final but correctness=0 / hallucination<10).\n"
        "3. Anything surprising in the data.\n"
        "Base every claim only on the data given. Keep it under 300 words."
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


def export_csv(rows, filename):
    if not rows:
        return
    fieldnames = [
        "model", "runs", "success", "fail",
        "planning", "correctness", "hallucination", "instruction", "json",
        "tool_read", "tool_edit", "tool_sequence", "agent",
        "quality", "speed", "final",
        "context_window", "max_output_tokens", "reasoning",
        "input_cost_1M", "output_cost_1M", "verdict"
    ]
    try:
        # Create parent directories if they don't exist
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                row_to_write = {k: r.get(k) for k in fieldnames}
                writer.writerow(row_to_write)
        print(f"\nExported benchmark summary to {filename}")
    except Exception as e:
        print(f"\nError exporting to CSV: {e}", file=sys.stderr)


def run(use_ai=True, csv_path=None):
    history = m.load_history()
    rows = aggregate(history)
    if not rows:
        print(f"No history at {m.HISTORY_FILE} — run the benchmark first.")
        return
    print_table(rows)
    print_recommendations(rows)
    if csv_path:
        export_csv(rows, csv_path)
    if use_ai:
        if not getattr(m, 'API_KEY', None):
            print("\n[warn] API_KEY is missing or empty. Skipping AI summary. Please check your .env file or environment variables.")
            return
        print(f"\nAsking {API_SUMMARY_MODEL} for a recommendation...\n")
        try:
            print(ai_summary(rows))
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 401:
                print("\n[warn] AI summary failed: API_KEY is missing, invalid, or unauthorized (401 Unauthorized).")
            else:
                print(f"\n[warn] AI summary failed ({e}) — table above is still complete.")
        except Exception as e:
            print(f"\n[warn] AI summary failed ({e}) — table above is still complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize and rank models from history.")
    parser.add_argument("--no-ai", action="store_true", help="Disable AI recommendation summary.")
    parser.add_argument("--csv", nargs="?", const="reports/all-time-summary.csv", type=str, help="Export results to CSV (default: reports/all-time-summary.csv if no path is provided).")
    args = parser.parse_args()

    run(use_ai=not args.no_ai, csv_path=args.csv)
