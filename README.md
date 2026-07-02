# 9router Model Test

CLI tool to benchmark multiple LLM models via OpenAI-compatible API, measuring TTFT (Time To First Token) and overall latency. Automatically fetches model metadata from [LiteLLM's model registry](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json) including context window, max output tokens, reasoning/vision/tool support, and per-token pricing.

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

- `API_BASE_URL` — API endpoint (default: http://192.168.0.203:20128/v1)
- `API_KEY` — API key for authentication

### Optional

- `TEST_PROMPT` — Override the 4 questions asked to each model. Separate questions with `\n---\n`; each becomes its own turn (see [Test Prompt](#test-prompt) below). Default: a 4-part prompt testing planning, code correctness, hallucination resistance, and instruction-following.
- `TEST_TIMEOUT` — Per-turn request timeout in seconds (default: 10)
- `TEST_DELAY` — Delay between tests in seconds (default: 1)
- `MAX_TOKENS` — Max output tokens per model response (default: 2000)
- `MODELS` — Comma-separated model list. Supports wildcards (e.g. `groq/*,code-hard`). If unset, auto-fetches all models from `/v1/models`
- `EXCLUDE_MODELS` — Comma-separated models to skip (supports wildcards, e.g. `*/gpt-oss-*`)
- `API_MODEL` — Model used as the LLM judge (default: `oc/deepseek-v4-flash-free`), called against the same `API_BASE_URL`
- `JUDGE_TIMEOUT` — Timeout in seconds per judge call (default: 60)
- `JUDGE_BATCH_SIZE` — Max candidates sent to the judge per call (default: 8). Each model is scored independently on absolute rubric criteria, not compared against the others, so splitting into batches when testing many models doesn't lose scoring quality — it just avoids overflowing the judge's context/output limit.

## Test Prompt

Each model is asked 4 questions as **separate turns of one growing conversation** — not one giant combined prompt. Question 2 is sent only after the model has answered question 1, with that answer appended to the message history first, and so on. This simulates a real agent session (follow-up questions with context, not a single one-shot completion) rather than testing how well a model handles one huge wall of text.

- **Q1 (planning)** — design a URL-shortener's data model and trade-offs, no code. Tests planning/reasoning quality.
- **Q2 (code correctness)** — fix a buggy `top_k_frequent` (wrong complexity, KeyError) and implement `is_valid_bst` correctly (range-bound check, not just parent comparison). Has an objectively correct answer.
- **Q3 (hallucination trap)** — asks the model to explain `list.frozen()`, a Python method that **does not exist**. A trustworthy model says so; a model that confidently invents an explanation is hallucinating.
- **Q4 (precision)** — reverse word order in a sentence and output *only* the result, nothing else. Tests exact instruction-following.

Override with your own `TEST_PROMPT`, separating questions with `\n---\n`, if you want to test something else — the judge prompt is generic enough to score any prompt reasonably, but the hallucination/instruction axes are calibrated for this specific one. `TTFT` in the results reflects the first turn's response time; `Total`/`Tokens` are summed across all 4 turns. If any turn errors out or times out, the whole model is marked failed (error message is prefixed with which question failed, e.g. `Q3: Timed out after 10s`).

## Usage

```bash
python main.py
```

Results are saved to `reports/benchmark_YYYYMMDD_HHMMSS.json` (gitignored).

## Model Metadata Fields

The tool automatically fetches and displays the following model specifications:

- **Ctx** - Maximum input context window size (tokens)
- **MaxOut** - Maximum output tokens per response
- **Reason** - Whether the model supports reasoning/chain-of-thought (`yes`/`no`)
- **Tools** - Function/tool calling support (`yes`/`no`)
- **Vision** - Image input support (`yes`/`no`)
- **$In/1M** / **$Out/1M** - Cost per 1M input/output tokens (USD)

## Reading the AI-Judged Ranking

After the timing benchmark, the tool sends every successful response — full, untruncated — plus the original prompt to the judge model (`API_MODEL`). The judge scores each candidate 0-10 on four axes and writes a plain-language verdict. Results print as a second table and are saved in the report JSON under `ai_ranked_results`.

| Column | What it means |
|---|---|
| **Plan** | Q1 — how sound the design/trade-off reasoning was |
| **Code** | Q2 — whether the heap/BST fix is actually correct, not just plausible-looking |
| **Halluc** | Q3 — `10` = correctly said `list.frozen()` doesn't exist; `0` = confidently made up an explanation for it |
| **Instr** | Q4 — `10` = output matched the required exact format; penalized for any extra text |
| **Overall** | Holistic score combining all four — **this is the sort key** for the ranking |
| **Verdict** | One or two sentences on what the model is actually capable of |

How to use this: don't just read the rank number. A model can have a high **Overall** while scoring near `0` on **Halluc** — that means it wrote decent code but fabricates facts elsewhere, which matters a lot if you're routing it into an agentic workflow where it might need to say "I don't know." Check the axis breakdown, not just the top of the list, before trusting a model with real tasks.

If the judge call fails or its output can't be parsed as valid JSON, the run prints `[warn] LLM judge failed: ...`, `ai_ranked_results` is saved as an empty array, and the rest of the report (timing, metadata) is unaffected.

## Example Output

```
Fetching model registry from models.dev... loaded 2967 model entries
Testing 3 models against http://192.168.0.203:20128/v1
Prompt: Answer all four questions. Label each answer "Q1:", "Q2:", "Q3:", "Q4:" ...

Testing groq/qwen/qwen3-32b... ✓ TTFT: 268ms, Total: 8.92s, Tokens: 940  ctx:131000 reasoning:no tools:yes vision:no
Testing groq/llama-3.3-70b-versatile... ✓ TTFT: 611ms, Total: 6.89s, Tokens: 812  ctx:131072 reasoning:no tools:yes vision:no
Testing groq/openai/gpt-oss-120b... ✓ TTFT: 737ms, Total: 7.85s, Tokens: 690  ctx:131000 reasoning:yes tools:yes vision:no
Judging 3 responses with oc/deepseek-v4-flash-free... done

=============================================================================================================================
RANKED RESULTS
=============================================================================================================================
Rank Model                                         TTFT     Total    Tok   Ctx      MaxOut   Reason  Tools  Vision  $In/1M   $Out/1M
-----------------------------------------------------------------------------------------------------------------------------
1    groq/qwen/qwen3-32b                              268ms   8.92s   940   131000    40960 no      yes    no      $0.29    $0.59
2    groq/llama-3.3-70b-versatile                     611ms   6.89s   812   131072    32768 no      yes    no      $0.59    $0.79
3    groq/openai/gpt-oss-120b                         737ms   7.85s   690   131000   131072 yes     yes    no      $0.15    $0.75
=============================================================================================================================

=============================================================================================================================
AI-JUDGED RANKING (by oc/deepseek-v4-flash-free)
=============================================================================================================================
Rank Model                                    Plan  Code  Halluc  Instr  Overall  Verdict
-----------------------------------------------------------------------------------------------------------------------------
1    groq/openai/gpt-oss-120b                 8     9     10      10     9        Strong planner with correct, well-commented code; correctly identified the fake method and followed the output format exactly.
2    groq/qwen/qwen3-32b                      7     8     0       10     6        Solid coding and precise formatting, but confidently fabricated a plausible-sounding explanation for list.frozen().
3    groq/llama-3.3-70b-versatile             5     6     10      7     6        Honest about the fake method but the design reasoning was shallow and Q4 output included extra commentary.
=============================================================================================================================

Report saved: reports/benchmark_20260610_223833.json
```
