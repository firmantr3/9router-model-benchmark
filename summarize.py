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
        "tool_read", "tool_edit", "tool_sequence", "agent", "commit", "quality", "speed", "final"]

QUALITY_AXES = ["planning", "correctness", "hallucination", "instruction", "json",
                "tool_read", "tool_edit", "tool_sequence", "agent"]
_OPTIONAL_AXES = ["commit"]

# Role -> (axis, weight). Weights reflect which benchmark axes actually matter for that
# agent's job, not a generic "highest final". hallucination is weighted wherever a
# fabricated API/claim would actively break the workflow.
ROLE_AXES = {
    "planner":          [("planning", 3), ("hallucination", 2), ("instruction", 1)],
    "coder":            [("correctness", 3), ("agent", 2), ("tool_edit", 2), ("tool_sequence", 1)],
    "orchestrator":     [("agent", 3), ("planning", 2), ("tool_sequence", 2)],
    "explorer":         [("tool_read", 3), ("agent", 2), ("tool_sequence", 1), ("hallucination", 1)],
    "general":          [("final", 3), ("quality", 1)],
    "reviewer":         [("hallucination", 3), ("correctness", 2), ("instruction", 2), ("quality", 1)],
    "consultant":       [("planning", 3), ("hallucination", 3), ("correctness", 1)],
    "debugger":         [("agent", 2), ("tool_read", 2), ("tool_sequence", 2), ("correctness", 2), ("hallucination", 1)],
    "test-writer":      [("correctness", 3), ("json", 2), ("instruction", 2)],
    "documenter":       [("instruction", 3), ("json", 2), ("quality", 1), ("hallucination", 1)],
    "refactorer":       [("tool_edit", 3), ("tool_sequence", 2), ("correctness", 2)],
    "quick-prototyper": [("speed", 3), ("correctness", 2), ("final", 1)],
}


def aggregate(history):
    registry = m.fetch_models_registry()
    lookup = m.build_model_lookup(registry)
    
    rows = []
    for model, e in history.get("models", {}).items():
        runs = e.get("runs", [])
        row = {"model": model, "runs": len(runs),
               "success": e.get("success_count", 0), "fail": e.get("fail_count", 0)}
        
        # Calculate raw averages for quality axes (core + optional)
        all_quality_axes = QUALITY_AXES + _OPTIONAL_AXES
        for a in all_quality_axes:
            vals = [r[a] for r in runs if isinstance(r.get(a), (int, float))]
            avg = sum(vals) / len(vals) if vals else None
            row[a] = round(avg, 2) if avg is not None else None

        # Quality score requires at least core axes; optional axes boost/penalise when present
        has_all = all(row[k] is not None for k in QUALITY_AXES)
        if has_all:
            used = QUALITY_AXES + [a for a in _OPTIONAL_AXES if row.get(a) is not None]
            row["quality"] = round(sum(row[k] for k in used) / len(used), 2)
        else:
            row["quality"] = None
        
        # Only fallback to manual scores if the model has zero recorded runs
        if len(runs) == 0 and isinstance(e.get("last_overall_score"), (int, float)):
            row["quality"] = e["last_overall_score"]
            
        # Average raw latency
        lats = [r["total_latency"] for r in runs if isinstance(r.get("total_latency"), (int, float))]
        row["avg_latency"] = sum(lats) / len(lats) if lats else None
        
        row["verdict"] = ""
        # Only fallback to manual scores if the model has zero recorded runs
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
    print(f"{'='*168}")
    print("ALL-TIME RANKING (averages across recorded runs, sorted by avg final)")
    print(f"{'='*168}")
    print(f"{'Rank':<4} {'Model':<40} {'Runs':<5} {'S/F':<7} {'Plan':<5} {'Code':<5} {'Halluc':<7} "
          f"{'Instr':<6} {'JSON':<5} {'TRead':<6} {'TEdit':<6} {'TSeq':<5} {'Agent':<6} {'Commit':<7} {'Qual':<6} {'Speed':<6} {'Final':<6}")
    print(f"{'-'*168}")
    for i, r in enumerate(rows, 1):
        print(f"{i:<4} {r['model']:<40} {r['runs']:<5} {str(r['success']) + '/' + str(r['fail']):<7} "
              f"{fmt(r['planning']):<5} {fmt(r['correctness']):<5} {fmt(r['hallucination']):<7} "
              f"{fmt(r['instruction']):<6} {fmt(r['json']):<5} {fmt(r['tool_read']):<6} "
              f"{fmt(r['tool_edit']):<6} {fmt(r['tool_sequence']):<5} {fmt(r['agent']):<6} {fmt(r.get('commit')):<7} {fmt(r['quality']):<6} "
              f"{fmt(r['speed']):<6} {fmt(r['final']):<6}")
    print(f"{'='*168}")


def print_recommendations(rows):
    """Deterministic agent-coding picks. All axes now derived from the multi-turn agent test."""
    def num(r, key):
        v = r.get(key)
        return v if isinstance(v, (int, float)) else -1

    tier1 = [r for r in rows
             if num(r, "agent") >= 8
             and num(r, "correctness") == 10
             and num(r, "hallucination") == 10]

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
    print("AGENT CODING PICKS (deterministic — all axes from multi-turn agent test)")
    print(f"{'='*120}")
    print("Priority: agent > correctness=10 > hallucination=10 >> tool_*")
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
        print("\n⚠ STRONG AGENT BUT HAS A GAP:")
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


def _role_score(row, axes):
    """Weighted average of a row's scores over the role's axes. A missing axis is
    ignored (not zeroed) so a model with one untested axis isn't unfairly sunk — but
    if NO axis has data, return -1 so it's excluded from the ranking."""
    num, den = 0.0, 0.0
    for axis, w in axes:
        v = row.get(axis)
        if isinstance(v, (int, float)):
            num += v * w
            den += w
    return num / den if den else -1.0


def print_role_recommendations(rows):
    """For each specialized agent role, rank models by the weighted score of the axes
    that role actually depends on (not generic final). Deterministic — the AI summary
    below only narrates these picks."""
    print(f"\n{'='*120}")
    print("ROLE -> MODEL PICKS (deterministic; weighted over role-relevant axes)")
    print(f"{'='*120}")
    for role, axes in ROLE_AXES.items():
        scored = sorted(((_role_score(r, axes), r) for r in rows),
                        key=lambda x: x[0], reverse=True)
        scored = [(s, r) for s, r in scored if s >= 0]
        formula = "  ".join(f"{a}*{w}" for a, w in axes)
        print(f"\n{role:<18} [{formula}]")
        if not scored:
            print("  (no data)")
            continue
        for s, r in scored[:3]:
            print(f"  {r['model']:<42} score={s:.1f}  final={r.get('final','?')}  "
                  f"in={r.get('input_cost_1M','?')}  ctx={r.get('context_window') or '?'}")
    print(f"\n{'='*120}")


def ai_summary(rows):
    compact = [{k: r.get(k) for k in ("model", "runs", "success", "fail", "context_window", "max_output_tokens", "reasoning", "input_cost_1M", "output_cost_1M", *AXES)} for r in rows]
    prompt = (
        "Below are all-time averaged benchmark scores (0-10 per axis) and technical metadata for LLM models. "
        "All axes are derived from the multi-turn agentic coding test (no separate prompts). "
        "Axes: planning (strategy: read-before-edit, turn efficiency), "
        "correctness (hidden tests pass = bugs fixed), "
        "hallucination (no fabricated file references), "
        "instruction (follows protocol: uses done(), recovers from errors), "
        "json (tool call formatting: valid JSON, no malformed turns), "
        "tool_read/Edit/sequence (single-shot formatting), "
        "agent (overall agentic score), commit (commit message quality), "
        "speed (relative latency 0-10), final (0.7*quality + 0.3*speed). "
        "Metadata: context_window, max_output_tokens, reasoning capability (yes/no/?), input_cost_1M, output_cost_1M.\n\n"
        "IMPORTANT: agent score is the key discriminator. correctness=10 means bugs were actually fixed. "
        "hallucination=10 means no fabricated references. "
        "All axes are extracted from the same interactive agent session transcript.\n\n"
        f"```json\n{json.dumps(compact, indent=1)}\n```\n\n"
        "Write a concise summary for an engineer assigning specialized agents. For EACH "
        "role below, name the single best model and the ONE number/spec that decided it. Roles and what each needs most:\n"
        "- planner (strategy): planning, hallucination=10\n"
        "- coder (writes/runs/edits): correctness=10, agent, tool_edit\n"
        "- orchestrator (multi-turn coordination): agent, planning, tool_sequence\n"
        "- explorer (read/search unseen repo): tool_read, agent, tool_sequence\n"
        "- general (everyday default): high final, balanced\n"
        "- reviewer (catches bugs): hallucination=10, correctness=10\n"
        "- consultant (advisory, no edits): planning, hallucination=10\n"
        "- debugger (trace→locate→fix): tool_read, tool_sequence, agent, correctness\n"
        "- test-writer (correct + structured): correctness=10, json=10, instruction\n"
        "- documenter (exact format): instruction=10, json=10\n"
        "- refactorer (multi-file edits): tool_edit, tool_sequence, correctness\n"
        "- quick-prototyper (fast iteration): speed, correctness, low cost\n"
        "One line per role. Then:\n"
        "1. Models to AVOID and why (hallucination<10, correctness=0, high cost, small context).\n"
        "2. Anything surprising (e.g. cheap model beating expensive one on agent score).\n"
        "Base every claim only on the data given. Keep it under 400 words."
    )
    payload = {
        "model": API_SUMMARY_MODEL,
        "messages": [
            {"role": "system", "content": "You are a pragmatic engineering advisor."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "max_tokens": 1800,
    }
    resp = requests.post(f"{m.API_BASE_URL}/chat/completions", json=payload,
                         headers=m.get_headers(), timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def export_csv(rows, filename):
    if not rows:
        return
    fieldnames = [
        "model", "runs", "success", "fail",
        "planning", "correctness", "hallucination", "instruction", "json",
        "tool_read", "tool_edit", "tool_sequence", "agent", "commit",
        "quality", "speed", "final",
        "context_window", "max_output_tokens", "reasoning",
        "input_cost_1M", "output_cost_1M"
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
    print_role_recommendations(rows)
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
