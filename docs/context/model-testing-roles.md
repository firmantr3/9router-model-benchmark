# Model Testing Roles — Reference

Quick-start map for specialized agent roles and model recommendations in 9router Model Test.

---

## Table of Contents

1. [Role Definitions](#1-role-definitions)
    - 1a. [Planner](#1a-planner)
    - 1b. [Coder](#1b-coder)
    - 1c. [Orchestrator](#1c-orchestrator)
    - 1d. [Explorer](#1d-explorer)
    - 1e. [General Purpose](#1e-general-purpose)
    - 1f. [Reviewer](#1f-reviewer)
    - 1g. [Consultant](#1g-consultant)
    - 1h. [Debugger](#1h-debugger)
    - 1i. [Test-Writer](#1i-test-writer)
    - 1j. [Documenter](#1j-documenter)
    - 1k. [Refactorer](#1k-refactorer)
    - 1l. [Quick-Prototyper](#1l-quick-prototyper)
2. [Deterministic Scoring Formula](#2-deterministic-scoring-formula)
3. [Running Summary and Generating Picks](#3-running-summary-and-generating-picks)
4. [Key Files](#4-key-files)
5. [Common Gotchas](#5-common-gotchas)

---

## 1. Role Definitions

### 1a. Planner
- **Role**: High-level system architecture and strategy design.
- **Axes Needed**: `planning` (3), `hallucination` (2), `instruction` (1)
- **Focus**: Design reasoning, structured strategy, and honesty about unknown API limits.

### 1b. Coder
- **Role**: Hands-on code generation and implementation of specific modules.
- **Axes Needed**: `correctness` (3), `agent` (2), `tool_edit` (2), `tool_sequence` (1)
- **Focus**: Syntactically and logically correct code, multi-turn tool recovery, precise single-file edits.

### 1c. Orchestrator
- **Role**: Coordinates multiple subagents, decomposes tasks, and monitors execution loops.
- **Axes Needed**: `agent` (3), `planning` (2), `tool_sequence` (2)
- **Focus**: Multi-turn conversation length tolerance, sequence dependency handling, high-level planning.

### 1d. Explorer
- **Role**: Navigates codebase, finds relevant file targets, maps import chains.
- **Axes Needed**: `tool_read` (3), `agent` (2), `tool_sequence` (1), `hallucination` (1)
- **Focus**: Precise read commands, zero hallucinations of non-existent paths, sequence coherence.

### 1e. General Purpose
- **Role**: Standard default agent for generic, non-specialized tasks.
- **Axes Needed**: `final` (3), `quality` (1)
- **Focus**: Balanced performance (70% quality + 30% speed).

### 1f. Reviewer
- **Role**: Audits diffs, checks correctness, reviews PR conventions.
- **Axes Needed**: `hallucination` (3), `correctness` (2), `instruction` (2), `quality` (1)
- **Focus**: Catching subtle logic bugs without generating false positives (no hallucinations).

### 1g. Consultant
- **Role**: Adversarial advisory reasoning, architectural consults, no tool edits.
- **Axes Needed**: `planning` (3), `hallucination` (3), `correctness` (1)
- **Focus**: Honest, detailed design choices, safety constraints, limit detection.

### 1h. Debugger
- **Role**: Root-cause analysis, tracing test failures, and applying targeted code fixes.
- **Axes Needed**: `agent` (2), `tool_read` (2), `tool_sequence` (2), `correctness` (2), `hallucination` (1)
- **Focus**: Investigative read loops, sequence ordering (read -> explain -> edit), bug identification.

### 1i. Test-Writer
- **Role**: Writes unit, integration, and property tests for functions/routes.
- **Axes Needed**: `correctness` (3), `json` (2), `instruction` (2)
- **Focus**: Accurate assertion logic, matching spec criteria, clean output format.

### 1j. Documenter
- **Role**: Updates markdown logs, generates PR descriptions, maps APIs.
- **Axes Needed**: `instruction` (3), `json` (2), `quality` (1), `hallucination` (1)
- **Focus**: Precise format constraints, structure parsing, zero fabrication.

### 1k. Refactorer (Suggested)
- **Role**: Multi-file structural edits, helper extractions, dead-code pruning.
- **Axes Needed**: `tool_edit` (3), `tool_sequence` (2), `correctness` (2)
- **Focus**: Multi-file tool output format compliance, correct dependency ordering.

### 1l. Quick-Prototyper (Suggested)
- **Role**: Fast, cheap iteration cycles, rapid verification tests.
- **Axes Needed**: `speed` (3), `correctness` (2), `final` (1)
- **Focus**: Extreme speed, low cost per token, but still generally correct.

---

## 2. Deterministic Scoring Formula

For each role, candidate models are evaluated using a weighted average score over the role's required axes:

$$\text{Score} = \frac{\sum (\text{axis\_score} \times \text{weight})}{\sum \text{weight}}$$

- Missing axis scores are ignored (not penalized as zero) to prevent un-run axes from artificially tanking the model.
- If a model has zero score data across all targeted axes, it is excluded from that role's ranking.

---

## 3. Running Summary and Generating Picks

To run the summary script, print the ranked tables, deterministic coding picks, role picks, and get the AI narrative recommendations:

```bash
# Print ranking tables, deterministic picks, role picks, and ask AI for summary
python summarize.py

# Skip the AI summary (only output deterministic tables and picks)
python summarize.py --no-ai

# Export summary data to reports/all-time-summary.csv
python summarize.py --csv
```

---

## 4. Key Files

| File Path | Role |
|---|---|
| `summarize.py` | Aggregates all-time runs and prints deterministic/AI role recommendations. |
| `main.py` | Main test runner driving the 5-part benchmark (Q1–Q3 single-shot tool formatting + Q4 agent loop + Q5 commit loop) and local tool sandbox. |
| `tool_scoring.py` | Holds deterministic validation logic for Q1, Q2, and Q3 tool formatting. |

---

## 5. Common Gotchas

- **No runs fallback**: If a model has 0 runs, `summarize.py` falls back to `last_overall_score` as the quality anchor.
- **Missing API_KEY**: Running `summarize.py` without a set `API_KEY` env var skips the AI-summary stage entirely, but still prints all deterministic tables.

---

## Last updated
2026-07-03 — Created role mapping document following specialize.py role addition.
