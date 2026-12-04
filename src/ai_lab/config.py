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


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment
