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
`activities/concurrent_http.py`, `activities/overfitting.ipynb` (`uv sync --group ml`).
See `AGENTS.md` for layout and rules.
