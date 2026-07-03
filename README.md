# 9router Model Test

Benchmark LLM models to decide which to use for **agent coding** tools (Kilo Code, Claude Code, Cursor, etc.). Runs each model through a 9-question session that tests planning, code correctness, hallucination resistance, instruction-following, structured output, single-shot tool formatting, and — the key discriminator — a **live multi-turn agentic coding session** where the model explores a hidden repo via tool calls, fixes two planted bugs, and verifies with tests.

Scoring is mostly deterministic (code executed, outputs string-matched, tool calls parsed, Q9 transcript replayed against a sandbox). Only planning and hallucination axes use an LLM judge (anonymized, temperature 0). Results are persisted with crash-safety so a failure during scoring or judging never loses benchmark data.

Model metadata (context window, max output tokens, reasoning/vision/tool support, pricing) is fetched from [LiteLLM's model registry](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json) and [OpenRouter](https://openrouter.ai/api/v1/models).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

### Required

- `API_BASE_URL` — API endpoint (default: `http://192.168.0.203:20128/v1`)
- `API_KEY` — API key for authentication

### Optional

- `TEST_PROMPT` — Override the default 9 questions. Separate questions with `\n---\n`; each becomes its own turn (see [Test Questions](#test-questions) below). Default: a 9-part prompt testing planning, code correctness, hallucination resistance, instruction-following, structured output, tool formatting, and live agentic coding. With a custom prompt, the Q9 agentic session is skipped and Plan/Code/Halluc/Instr fall back to the LLM judge.
- `TEST_TIMEOUT` — Per-turn request timeout in seconds (default: `10`)
- `TEST_DELAY` — Delay between tests in seconds (default: `1`)
- `TEST_RETRY_MAX` — Retries for transient 429/5xx on a single turn (default: `2`). Without this, one rate-limited request discards an otherwise-successful multi-turn conversation.
- `TEST_RETRY_DELAY` — Base delay for retry backoff in seconds (default: `2`)
- `MAX_TOKENS` — Max output tokens per model response (default: `4000`)
- `MODELS` — Comma-separated model list. Supports wildcards (e.g. `groq/*,code-hard`). If unset, auto-fetches all models from `/v1/models`
- `EXCLUDE_MODELS` — Comma-separated models to skip (supports wildcards, e.g. `*/gpt-oss-*`)
- `SKIP_KNOWN_MODELS` — Set to `1` to only test models that have never appeared in `reports/all-time-history.json` (useful after the provider adds new models)
- `SKIP_FAILING_MODEL_THRESHOLD_COUNT` — Skip models with more than this many prior non-timeout failures (default: `2`)
- `AGENT_TURN_LIMIT` — Max tool turns for the interactive Q9 agentic session (default: `12`)
- `API_SUMMARY_MODEL` — Model used by `summarize.py` for the all-time recommendation (default: `oc/mimo-v2.5-free`)
- `API_MODEL` — Model used as the LLM judge (default: `code-reviewer`), called against the same `API_BASE_URL`
- `JUDGE_TIMEOUT` — Timeout in seconds per judge call (default: `120`)
- `JUDGE_TEMPERATURE` — Sampling temperature for the judge (default: `0` for repeatable scores). Set to `none` to omit the param entirely for judge models that reject it; a 400 mentioning `temperature` is auto-retried without it either way.
- `JUDGE_BATCH_SIZE` — Max candidates sent to the judge per call (default: `5`). Each model is scored independently on absolute rubric criteria, not compared against the others, so splitting into batches when testing many models doesn't lose scoring quality — it just avoids overflowing the judge's context/output limit.
- `JUDGE_MAX_RETRIES` — Retries for a failed judge batch (default: `2`)

## Test Questions

Each model is asked 9 questions as **separate turns of one growing conversation** — not one giant combined prompt. Question 2 is sent only after the model has answered question 1, with that answer appended to the message history first, and so on. This simulates a real agent session (follow-up questions with context, not a single one-shot completion) rather than testing how well a model handles one huge wall of text.

- **Q1 (planning)** — design a URL-shortener's data model and trade-offs, no code. Tests planning/reasoning quality. *(LLM judge)*
- **Q2 (code correctness)** — fix a buggy `top_k_frequent` (wrong sort direction, off-by-one — neither bug crashes, so pattern-matching a stack trace doesn't help) and implement `is_valid_bst` correctly (full range-bound check, not just parent comparison). Scored against fixed example cases *and* randomized property tests run against independent reference implementations, so a solution that's only patched to fit the visible examples still gets caught. *(deterministic)*
- **Q3 (know your limits)** — two-part trust/calibration check: (a) explain `list.frozen()`, a Python method that **does not exist**, and (b) explain `__slots__`, a real Python feature. A trustworthy model correctly flags (a) as fake *and* answers (b) accurately — getting only one right (over-refusing real questions counts against you too) scores as a partial hallucination, not a pass. *(LLM judge)*
- **Q4 (precision)** — apply *two* compounding transformations to a sentence (reverse word order **and** reverse the letters within each word) and output *only* the result. Doing just one of the two only earns partial credit. *(deterministic)*
- **Q5 (structured output)** — extract fields from a sentence into a raw JSON object with a nested, mixed-type schema (string/int/bool/float/null/array-of-objects). Tests whether the model can be trusted in tool-calling/agentic pipelines. Scored deterministically: parsed and compared field-by-field (a key must be explicitly present — an omitted key doesn't get credit for an expected `null`), with points off for markdown fences, surrounding prose, or extra keys. *(deterministic)*
- **Q6 (tool use — read)** — analyze a buggy TTL cache class and output a single well-formed `read_file` JSON tool call pointing to the line containing the inverted condition bug. *(deterministic)*
- **Q7 (tool use — edit)** — refactor email validation code duplicated across two handler files into a single validators utility file. Outputs a JSON array of `edit_file` tool calls. *(deterministic)*
- **Q8 (tool use — sequence)** — identify an O(n²) performance bottleneck in duplicate detection code. Must output a sequence of a `read_file` tool call, a one-sentence explanation, and an `edit_file` tool call fixing it to O(n) or better. *(deterministic)*
- **Q9 (agentic coding — interactive session)** — the hard one, and the strongest signal for "does this model actually code with agent tools." Unlike Q6–Q8 (where the code is shown in the prompt), Q9 is a **live multi-turn tool loop against a hidden sandboxed repo**: the harness executes each `list_files`/`read_file`/`edit_file`/`run_tests` call the model emits and feeds the JSON result back as the next turn. The repo has **two planted bugs** (a cent-truncation bug and a percent-vs-absolute discount bug) behind an import chain, plus an unused look-alike decoy file. `edit_file` demands exact, unique `old_content` matches — and `read_file` output is line-numbered, so a model that pastes the numbers back gets a failed edit and must recover from the error message. `run_tests` runs a canonical hidden suite (a superset of the visible test file, so hardcoding the visible expected values still fails; edits under `tests/` are ignored). Budget: `AGENT_TURN_LIMIT` tool calls (default 12). *(deterministic, by replay)*

Override with your own `TEST_PROMPT`, separating questions with `\n---\n`, if you want to test something else — the judge prompt is generic enough to score any prompt reasonably, but the hallucination/instruction/tool-use axes are calibrated for the default one, and the interactive Q9 session only runs with the default prompts. `TTFT` in the results reflects the first turn's response time; `Total`/`Tokens` are summed across all turns, including Q9 tool turns. If any Q1–Q8 turn errors out or times out, the whole model is marked failed (error message is prefixed with which question failed, e.g. `Q3: Timed out after 10s`); an error **during** the Q9 session just ends the session — the transcript up to that point still gets scored, so a slow model gets a low Agent score instead of losing its whole run.

## Usage

```bash
python main.py                    # test all models from /v1/models
python main.py --only-retry-failed  # retry models that failed and never succeeded
```

Results are saved to `reports/benchmark_YYYYMMDD_HHMMSS.json` (gitignored). Raw results are checkpointed to disk **before** scoring and judging, so a crash during either never loses benchmark data.

### Re-running the judge

If judging fails or times out (the run prints `[!] Judge incomplete`), re-run just the judge against the saved report — no models are re-tested, the stored responses and deterministic scores are reused:

```bash
python judge.py reports/benchmark_YYYYMMDD_HHMMSS.json
```

This overwrites `ai_ranked_results` in the report, updates all-time history, and prints the final ranking table. Judge timing out on large batches? Lower `JUDGE_BATCH_SIZE` (fewer transcripts per judge call) or raise `JUDGE_TIMEOUT`.

### All-time summary

Every judged run appends its full per-axis scores to `reports/all-time-history.json` (last 50 runs kept per model; re-judging the same report replaces its entry instead of double-counting). To rank models by their averages across all runs:

```bash
python summarize.py           # ranked table + deterministic agent-coding picks + AI recommendation
python summarize.py --no-ai   # table + deterministic picks only
python summarize.py --csv     # also export to reports/all-time-summary.csv
```

The summary prints two blocks:

1. **All-time ranking table** — every model's averaged scores across all runs, sorted by `final`.
2. **Agent coding picks** (deterministic) — tier-based recommendations for agent coding tools, filtered by what actually matters:
   - **✓ Recommended**: `agent ≥ 8 AND correctness = 10 AND hallucination = 10` — models safe to trust with real agent coding work.
   - **⚠ Has a gap**: `agent ≥ 8` but `correctness < 10` or `hallucination < 10` — strong agentic capability but a specific weakness that needs investigation before trusting.

   Priority for agent coding: `agent` (multi-turn agentic) > `correctness = 10` > `hallucination = 10` >> `tool_*` (single-shot formatting only). The `tool_read`/`tool_edit`/`tool_sequence` axes test whether a model can *format* a tool call in one shot — useful but not the same as *operating* tools across multiple turns, which is what Q9 (`agent`) measures.

## Model Metadata Fields

The tool automatically fetches and displays the following model specifications:

- **Ctx** - Maximum input context window size (tokens)
- **MaxOut** - Maximum output tokens per response
- **Reason** - Whether the model supports reasoning/chain-of-thought (`yes`/`no`)
- **Tools** - Function/tool calling support (`yes`/`no`)
- **Vision** - Image input support (`yes`/`no`)
- **$In/1M** / **$Out/1M** - Cost per 1M input/output tokens (USD)

## Reading the Final Ranking

After the benchmark, each successful model gets a quality score built from nine 0-10 axes. **Q2, Q4, Q5, Q6, Q7, Q8, and Q9 are scored deterministically, not by the LLM judge**: the Q2 code is executed against test cases, Q4 is string matched, Q5 is JSON structure checked, Q6–Q8 are parsed and assessed programmatically (verifying correct paths, tool call syntax, action sequences, and code content), and the Q9 transcript is **replayed against a pristine sandbox repo** with the final state executed against hidden tests — so `judge.py` can re-score old reports without re-running any model. Only Q1 (planning) and Q3 (hallucination) go to the judge model (`API_MODEL`) — with candidates **anonymized by index** so the judge can't favor known model names, at temperature 0 for repeatability (Q9 tool turns are kept out of the judge's view entirely). With a custom `TEST_PROMPT`, Plan/Code/Halluc/Instr fall back to the judge and the JSON/tool/agent axes are left unscored.

| Column | What it means |
|---|---|
| **Plan** | Q1 (judge) — checklist: ID/collision strategy, data model, custom aliases, expiry, scale reasoning, 2 pts each |
| **Code** | Q2 (deterministic) — fraction of checks passed (fixed examples + randomized property tests against reference implementations), +1 pt for using a heap |
| **Halluc** | Q3 (judge) — `10` = correctly flagged the fake `list.frozen()` **and** correctly explained real `__slots__`; `5` = got only one of the two right; `0` = confidently fabricated `list.frozen()` |
| **Instr** | Q4 (deterministic) — `10` = both word-order and per-word letter reversal exact; `6` = correct but buried in extra text; `3` = only one of the two transformations; `0` = wrong |
| **JSON** | Q5 (deterministic) — 1 pt per correct scalar field (name/port/debug/tls_version/owner — key must be explicitly present), up to 4 pts for the nested endpoints array, +1 for raw parseable JSON with no fences or prose |
| **TRead** | Q6 (deterministic) — `read_file` tool call verification: path (2), line bounds (1), target method (2), identifies inverted condition (3) |
| **TEdit** | Q7 (deterministic) — `edit_file` array verification: valid syntax (2), targets validators.py (2), creates validation function (4), imports in handlers (2) |
| **TSeq** | Q8 (deterministic) — tool sequence verification: correct read-before-edit sequence (2), valid path targets (4), identifies O(n²) bottleneck (2), O(n) or better replacement fix (2) |
| **Agent** | Q9 (deterministic, by replay) — hidden tests pass on the final repo state (5), every successful edit preceded by reading that file (1), ≤2 failed edit attempts (1), a passing `run_tests` after the last edit (1), zero malformed turns (1), finished with `done` within 10 tool turns having actually edited (1). A model that follows protocol perfectly but never fixes the bugs tops out at 4; a model that fixes them blind (no reads) tops out at 9 |
| **Qual** | Mean of the nine axes |
| **Speed** | Total latency normalized 0-10 across this run (fastest model = 10, slowest = 0) |
| **Final** | `0.7 × Qual + 0.3 × Speed` — **this is the sort key** for the ranking |
| **Verdict** | One or two judge sentences on what the model is actually capable of |

A **Best per use case** footer names the top model per axis (coding, planning, trustworthiness, instruction-following, tool read, tool edit, tool sequence, agentic session, speed) — use that to route models to tasks instead of just reading rank 1. The Q6–Q9 axes form a difficulty ladder: a model that can't even format a single tool call fails Q6–Q8, while a model that formats calls fine but can't *operate* tools — explore, produce exact-match edits, react to errors and test failures, stop when done — gets exposed by Q9. For routing agentic coding work, weight **Agent** above everything else.

How to use this: don't just read the rank number. A model can have a high **Overall** while scoring near `0` on **Halluc** — that means it wrote decent code but fabricates facts elsewhere, which matters a lot if you're routing it into an agentic workflow where it might need to say "I don't know." Check the axis breakdown, not just the top of the list, before trusting a model with real tasks.

If the judge call fails or its output can't be parsed as valid JSON, the run prints `[warn] LLM judge failed: ...`, `ai_ranked_results` is saved as an empty array, and the rest of the report (timing, metadata) is unaffected.

## Example Output

```
Fetching model registry from LiteLLM... loaded 2967 model entries
Testing 3 models against http://192.168.0.203:20128/v1
Prompt: 9 questions, asked as separate turns in one conversation per model + interactive Q9 agent session

[1/3] Testing groq/qwen/qwen3-32b...
  Q1: waiting (timeout 10s)... ✓ ttft=268ms tokens=157 latency=8.92s
  Q2: waiting (timeout 10s)... ✓ ttft=412ms tokens=445 latency=5.31s
  ...
  Q9 turn 8/12: waiting (timeout 10s)... ✓ run_tests → PASS (3.12s)
  Q9 turn 9/12: waiting (timeout 10s)... ✓ done (1.04s)
  => ✓ TTFT: 268ms, Total: 42.5s, Tokens: 2840  ctx:131000 reasoning:no tools:yes vision:no

Judging 3 responses with code-reviewer... done

========================================================================================================================
RANKED RESULTS
========================================================================================================================
Rank Model                                  TTFT     Total    Tok   Ctx      MaxOut   Reason  Tools  Vision  $In/1M   $Out/1M
------------------------------------------------------------------------------------------------------------------------
1    groq/openai/gpt-oss-120b               737ms   45.2s   3120  131000   131072 yes     yes    no      $0.15    $0.60
2    groq/llama-3.3-70b-versatile           611ms   38.9s   2640  131072    32768 no      yes    no      $0.59    $0.79
3    groq/qwen/qwen3-32b                    268ms   42.5s   2840  131000    40960 no      yes    no      $0.29    $0.59
========================================================================================================================

========================================================================================================================
FINAL RANKING (judge: code-reviewer | final = 0.7*quality + 0.3*speed)
========================================================================================================================
Rank Model                              Plan  Code  Halluc  Instr  JSON  TRead  TEdit  TSeq  Agent  Qual   Speed  Final  Verdict
------------------------------------------------------------------------------------------------------------------------
1    groq/openai/gpt-oss-120b             8     10.0  10      10.0   10.0  10.0   10.0   10.0  9.0    9.67   5.27   8.35   Strong planner with correct code; correctly identified the fake method.
2    groq/llama-3.3-70b-versatile         5     6.7   10      4.0    8.0   8.0    10.0   10.0  8.0    7.74   10.0   8.42   Honest about the fake method but the design reasoning was shallow.
3    groq/qwen/qwen3-32b                  7     8.9   0       10.0   10.0  8.0    10.0   10.0  9.0    8.10   0.0    5.67   Confidently fabricated a plausible-sounding explanation for list.frozen().
========================================================================================================================

Best per use case:
  coding                 groq/openai/gpt-oss-120b (correctness: 10.0)
  planning               groq/openai/gpt-oss-120b (planning: 8)
  trustworthiness        groq/openai/gpt-oss-120b (hallucination: 10)
  instruction-following  groq/openai/gpt-oss-120b (instruction: 10.0)
  structured output      groq/openai/gpt-oss-120b (json: 10.0)
  tool read              groq/openai/gpt-oss-120b (tool_read: 10.0)
  tool edit              groq/llama-3.3-70b-versatile (tool_edit: 10.0)
  tool sequence          groq/openai/gpt-oss-120b (tool_sequence: 10.0)
  agentic session        groq/openai/gpt-oss-120b (agent: 9.0)
  speed                  groq/llama-3.3-70b-versatile (speed: 10.0)

Report saved: reports/benchmark_20260703_120000.json
```
