# 9router Model Test

CLI tool to benchmark multiple LLM models via OpenAI-compatible API, measuring TTFT (Time To First Token) and overall latency.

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

- `TEST_PROMPT` — Prompt to send to each model (default: "Write a Python function to calculate fibonacci numbers")
- `TEST_TIMEOUT` — Request timeout in seconds (default: 10)
- `MODELS` — Comma-separated model list. Supports wildcards (e.g. `groq/*,code-hard`). If unset, auto-fetches all models from `/v1/models`
- `EXCLUDE_MODELS` — Comma-separated models to skip (supports wildcards, e.g. `*/gpt-oss-*`)

## Usage

```bash
python main.py
```

Results are saved to `reports/benchmark_YYYYMMDD_HHMMSS.json` (gitignored).

## Example Output

```
Resolved 5 models from patterns

Testing 5 models against http://192.168.0.203:20128/v1
Prompt: Write a Python function to calculate fibonacci numbers

Testing groq/llama-3.3-70b-versatile... ✓ TTFT: 285ms, Total: 0.58s, Tokens: 126
Testing groq/meta-llama/...               ✗ 404 Not Found
Testing groq/qwen/qwen3-32b...            ✓ TTFT: 299ms, Total: 1.85s, Tokens: 500
Testing groq/openai/gpt-oss-120b...       ✓ TTFT: 837ms, Total: 0.85s, Tokens: 90
Testing code-hard...                      ✓ TTFT: 0ms,   Total: 15.15s, Tokens: 0

==================================================
RANKED RESULTS (fastest first)
==================================================
1. groq/llama-3.3-70b-versatile    TTFT: 285ms  Total: 0.58s  Tokens: 126
2. groq/qwen/qwen3-32b             TTFT: 299ms  Total: 1.85s  Tokens: 500
3. groq/openai/gpt-oss-120b        TTFT: 837ms  Total: 0.85s  Tokens: 90
4. code-hard                       TTFT:   0ms  Total: 15.15s Tokens: 0
5. groq/meta-llama/...             ✗ 404 Not Found
==================================================

Report saved: reports/benchmark_20260610_122754.json
```
