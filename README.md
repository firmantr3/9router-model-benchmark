# 9router Model Test

CLI tool to benchmark multiple LLM models via OpenAI-compatible API, measuring TTFT (Time To First Token) and overall latency. Automatically fetches model metadata from [models.dev](https://models.dev) including context window, reasoning capabilities, and other specifications.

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
- `TEST_DELAY` — Delay between tests in seconds (default: 1)
- `MODELS` — Comma-separated model list. Supports wildcards (e.g. `groq/*,code-hard`). If unset, auto-fetches all models from `/v1/models`
- `EXCLUDE_MODELS` — Comma-separated models to skip (supports wildcards, e.g. `*/gpt-oss-*`)

## Usage

```bash
python main.py
```

Results are saved to `reports/benchmark_YYYYMMDD_HHMMSS.json` (gitignored).

## Model Metadata Fields

The tool automatically fetches and displays the following model specifications:

- **Context** - Maximum context window size (tokens the model can process)
- **Reasoning** - Whether the model supports chain-of-thought reasoning (`yes`/`no`)
- **Tools** - Function/tool calling support (`yes`/`no`) 
- **Weights** - Model weights availability (`open` = open source, `prop` = proprietary)
- **Temp** - Temperature parameter support for controlling randomness (`yes`/`no`)
- **Know** - Knowledge cutoff date (e.g. `2023-12`)
- **Name** - Official model display name
- **Modalities** - Supported input/output types (stored in JSON: `text`, `image`, `video`, etc.)

## Example Output

```
Fetching model registry from models.dev... loaded 2967 model entries
Testing 4 models against http://192.168.0.203:20128/v1
Prompt: Write a Python function to calculate fibonacci numbers

Testing groq/qwen/qwen3-32b... ✓ TTFT: 268ms, Total: 1.92s, Tokens: 500  ctx:131000 reasoning:no tools:yes weights:prop
Testing groq/llama-3.3-70b-versatile... ✓ TTFT: 611ms, Total: 0.89s, Tokens: 89  ctx:131072 reasoning:no tools:yes weights:open
Testing groq/openai/gpt-oss-120b... ✓ TTFT: 737ms, Total: 0.85s, Tokens: 54  ctx:131000 reasoning:yes tools:yes weights:open

=============================================================================================================================
RANKED RESULTS
=============================================================================================================================
Rank Model                                         TTFT     Total    Tok   Ctx     Reason  Tools  Weights  Temp  Know    Name                          
-----------------------------------------------------------------------------------------------------------------------------
1    groq/qwen/qwen3-32b                              268ms   1.92s   500  131000 no      yes    prop     yes           Qwen/Qwen3-32B                
2    groq/llama-3.3-70b-versatile                     611ms   0.89s    89  131072 no      yes    open     yes   2023-12 Llama 3.3 70B                 
3    groq/openai/gpt-oss-120b                         737ms   0.85s    54  131000 yes     yes    open     yes           GPT-OSS 120B                  
=============================================================================================================================

Report saved: reports/benchmark_20260610_223833.json
```
