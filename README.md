# ai-lab

AI/ML track project skeleton (Python 3.12, uv): typed settings, Pydantic models, an async HTTP
client with timeouts and retries, and an LLM call whose JSON is validated with Pydantic.

```powershell
uv sync
copy .env.example .env          # add AI_LAB_LLM_API_KEY
uv run pytest                   # tests use a local mock server, no key needed
uv run python scripts/diagnostic_llm.py
```

Day 9 activities: `activities/ticket_model.py`, `activities/async_fake_llm.py`,
`activities/concurrent_http.py`, `activities/overfitting.ipynb`.
Day 10: `activities/day10/*.py` and the ticket priority baseline
(`uv run python -m ai_lab.priority.train`, model card in `docs/model_card_priority.md`).

Day 11: `activities/day11/*.py`, prompt templates in `prompts/`, and the LLM vs baseline
lab (`uv run python -m ai_lab.priority.llm_eval`).

Day 12: embeddings (`ai_lab.embeddings`, batched and cached in `.cache/`), Chroma vector
store in `.chroma/`, and the Policy Q&A RAG over the synthetic HR/IT policies in
`data/policies/` (`uv run python -m ai_lab.rag "question"`; 15-question smoke test:
`uv run python -m ai_lab.rag.smoke`). Activities: `activities/day12/*.py`.

See `AGENTS.md` for layout and rules.
