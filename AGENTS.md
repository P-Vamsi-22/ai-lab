# AGENTS.md – ai-lab

Project skeleton for the AI/ML track: typed settings, Pydantic models and an async HTTP/LLM client.
Read this before changing code.

## Layout
- `src/ai_lab/config.py` – settings from env / `.env` (pydantic-settings, prefix `AI_LAB_`)
- `src/ai_lab/models.py` – Pydantic models (`Ticket`, `TriageResult`)
- `src/ai_lab/client.py` – `AsyncAPIClient`: timeout on every call, retries with backoff (429/5xx/timeouts)
- `src/ai_lab/llm.py` – LLM call (OpenAI-compatible chat API) + JSON validation
- `src/ai_lab/mock_server.py` – local HTTP server for tests and demos
- `src/ai_lab/priority/` – Day 10 ticket priority baseline (`data.py` makes the seeded dataset, `train.py` trains/evaluates/saves)
- `activities/day10/` – scikit-learn activities (pipeline, depth curve, CV, ROC/PR, multi-metric grid); plots go to `reports/day10/`
- `docs/model_card_priority.md` – model card for the baseline
- `src/ai_lab/pricing.py` – token prices + cost per call · `structured.py` – JSON-schema output, validation, retries
- `src/ai_lab/prompts.py` + `prompts/<name>/<version>.toml` – versioned prompt templates, dynamic few-shot selection
- `src/ai_lab/priority/llm_eval.py` – Day 11 lab: LLM classifier vs baseline (cached calls in `reports/llm_eval/`)
- `activities/day11/` – SDK call, 2-model cost log, invoice extraction + tool call, 20-ticket extraction, prompt runs
- `activities/` – Day 9 activity scripts and the ML notebook
- `scripts/diagnostic_llm.py` – baseline diagnostic (real LLM call)
- `tests/` – pytest; never calls the internet

## Commands
- Install: `uv sync` (includes the `ml` group: scikit-learn, pandas, matplotlib, ipykernel)
- Train the priority baseline: `uv run python -m ai_lab.priority.train`
- LLM vs baseline: `uv run python -m ai_lab.priority.llm_eval` (`--limit 40 --runs 1` for a cheap check)
- Lint/format: `uv run ruff check .` · `uv run ruff format .`
- Tests: `uv run pytest`
- Hooks: `uv run pre-commit install` (ruff + pytest run on every commit)

## Rules
- Python 3.12, type hints everywhere; validate outside data with Pydantic, never trust raw LLM text.
- Secrets only in `.env` (git-ignored) via `Settings`; keys are `SecretStr` – never print or log them.
- Every network call goes through `AsyncAPIClient` (timeout + retries). No blocking I/O in async code.
- Tests use `MockServer`, not real APIs. Add a test with every change; keep `uv run pytest` green.
- Dependencies only with `uv add`; commit `pyproject.toml` and `uv.lock` together.
- ML: split before fitting; every preprocessing step lives inside a `Pipeline`; fix `random_state`.
- Prompts live in `prompts/` files, never inline in code; change wording in a new version file.
- Every LLM answer is validated with Pydantic; log tokens, latency and cost; prices in `pricing.py`.
