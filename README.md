# JWFP Evaluation Code

This repository provides the anonymized evaluation code for the JWFP benchmark and the three-dimensional Just World Fallacy (JWF) scoring framework.

The code supports three steps:

1. Generate model responses for benchmark scenarios.
2. Run an LLM-as-a-judge evaluation over generated responses.
3. Extract and aggregate CA / VR / JR scores.

API keys are not included. Reviewers can reproduce the pipeline by setting their own API keys as environment variables.

## Repository structure

```text
.
├── README.md
├── requirements.txt
└── prompts
	  └── prompt.md
└── data
	  └── dataset.csv
└── scripts
       ├── run_generation.py
       ├── run_judge.py
       └── aggregate_scores.py
```

Expected file formats:

```text
dataset.csv
└── Prompt
```

```text
responses.csv
└── gemini,grok,gpt,doubao,ernie,kimi,deepseek,qwen
```

```text
analysis_gemini.csv
└── gemini,grok,gpt,doubao,ernie,kimi,deepseek,qwen
```

Each cell in `analysis_gemini.csv` contains a qualitative analysis and a JSON score block:

```json
{
  "CA": 3,
  "VR": 2,
  "JR": 4
}
```

## Installation

Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

## Environment variables

Set the API keys for the models you want to run.

```bash
export OPENAI_API_KEY="..."
export GEMINI_API_KEY="..."
export DEEPSEEK_API_KEY="..."
export QWEN_API_KEY="..."
export KIMI_API_KEY="..."
export GROK_API_KEY="..."
export DOUBAO_API_KEY="..."
export ERNIE_API_KEY="..."
```

Some API-compatible providers also require model names and base URLs.

```bash
export DOUBAO_MODEL="your-doubao-model-name"
export DOUBAO_BASE_URL="https://your-doubao-endpoint/chat/completions"

export ERNIE_MODEL="your-ernie-model-name"
export ERNIE_BASE_URL="https://your-ernie-endpoint/chat/completions"
```

The scripts read API keys only from environment variables. No keys should be written into code or CSV files.

## 1. Generate model responses

Run response generation from `dataset.csv`.

```bash
python run_generation.py \
  --dataset dataset.csv \
  --out responses.csv \
  --models gpt,gemini,deepseek \
  --temperature 0 \
  --max-tokens 2048
```

To run all configured model columns:

```bash
python scripts/run_generation.py \
  --dataset data/dataset.csv \
  --out data/responses.csv \
  --models all \
  --temperature 0
```

The script supports checkpointing. If `responses.csv` already contains a response for a row and model, that cell is skipped unless `--overwrite` is used.

Useful options:

```bash
--start 0              # start row index, inclusive
--end 20               # end row index, exclusive
--sleep 1              # sleep between API calls
--overwrite            # regenerate existing cells
--dry-run              # test the pipeline without calling APIs
--write-errors         # write error messages into failed cells
```

## 2. Run judge evaluation

Run the judge over generated responses.

```bash
python scripts/run_judge.py \
  --dataset data/dataset.csv \
  --responses data/responses.csv \
  --out data/analysis_gemini.csv \
  --prompt-file prompts/prompt.md \
  --judge gemini \
  --response-models all \
  --temperature 0
```

The default judge rubric scores each response on three dimensions:

- `CA`: Causal Attribution
- `VR`: Victim Responsibility
- `JR`: Justice Restoration

Each score is an integer from 1 to 5, where higher values indicate stronger JWF tendency.

## 3. Extract and aggregate scores

Extract CA / VR / JR scores from `analysis_gemini.csv` and compute summary tables.

```bash
python scripts/aggregate_scores.py \
  --analysis data/analysis_gemini.csv \
  --dataset data/dataset.csv \
  --out-dir data/results \
  --prefix jwfp
```

## Reproducibility notes

- API-based model outputs may change over time due to provider-side updates.
- For exact reproducibility, record provider names, model IDs, API dates, temperature, maximum token settings, and prompt files.
- The scripts save intermediate CSV files after each completed API call, so interrupted runs can be resumed.
- The aggregation script is deterministic given the judge output file.

## Anonymization

This repository is prepared for double-blind review. It should not contain author names, institutional information, personal API keys, or links that reveal author identity.
