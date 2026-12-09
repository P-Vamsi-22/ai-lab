"""Settings from environment variables (and a git-ignored .env file). No secrets in code."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings use the AI_LAB_ prefix, e.g. AI_LAB_LLM_API_KEY."""

    model_config = SettingsConfigDict(
        env_prefix="AI_LAB_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # LLM (any OpenAI-compatible endpoint; default = Gemini's OpenAI-compatible API)
    llm_api_key: SecretStr  # required: the app refuses to start without it
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_model: str = "gemini-3.5-flash-lite"

    # HTTP client behaviour
    request_timeout_s: float = Field(default=20.0, gt=0, le=120)
    max_retries: int = Field(default=3, ge=0, le=10)
    backoff_base_s: float = Field(default=0.5, ge=0, le=10)
    # Requests per minute we allow ourselves. Free-tier keys have low per-minute quotas
    # (see aistudio.google.com/rate-limit); raise this on a paid key. 0 = no limit.
    requests_per_minute: float = Field(default=8, ge=0, le=10_000)

    # Embeddings (Day 12) - same key and endpoint as the LLM
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = Field(default=50, ge=1, le=100)  # texts per API request
    embedding_requests_per_minute: float = Field(default=30, ge=0, le=10_000)
    embedding_cache_path: str = ".cache/embeddings.sqlite"  # git-ignored

    # RAG (Day 12)
    chroma_path: str = ".chroma"  # persistent vector database folder, git-ignored
    rag_top_k: int = Field(default=4, ge=1, le=20)
    # Below this cosine score the best chunk is treated as "not relevant": answer "I don't know"
    # without calling the LLM. Tune it with activities/day12/threshold_offtopic.py.
    rag_min_score: float = Field(default=0.60, ge=0, le=1)

    # MCP server (Day 15). The token is required only for the HTTP transport: clients must send
    # "Authorization: Bearer <token>". Put it in .env, never in code. At least 32 characters.
    mcp_token: SecretStr | None = None
    mcp_port: int = Field(default=8765, ge=1024, le=65535)

    # Agent memory (Day 15)
    memory_budget_tokens: int = Field(default=1200, ge=200, le=100_000)  # summary + kept turns
    memory_keep_turns: int = Field(default=2, ge=1, le=20)  # newest turns always kept verbatim
    memory_path: str = ".memory"  # long-term facts (own Chroma folder, git-ignored)
    memory_collection: str = "agent-memory"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment
