import pytest
from pydantic import ValidationError

from ai_lab.config import Settings, get_settings


def test_settings_come_from_env_and_hide_the_key(monkeypatch):
    monkeypatch.setenv("AI_LAB_LLM_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("AI_LAB_MAX_RETRIES", "5")
    s = get_settings()
    assert s.max_retries == 5
    assert s.llm_api_key.get_secret_value() == "sk-test-not-real"
    assert "sk-test-not-real" not in repr(s) and "sk-test-not-real" not in str(s.model_dump())


def test_missing_key_fails_fast():
    with pytest.raises(ValidationError, match="llm_api_key"):
        Settings()


def test_out_of_range_setting_is_rejected(monkeypatch):
    monkeypatch.setenv("AI_LAB_LLM_API_KEY", "k")
    monkeypatch.setenv("AI_LAB_MAX_RETRIES", "50")
    with pytest.raises(ValidationError, match="max_retries"):
        Settings()
