import pytest

from ai_lab.config import get_settings
from ai_lab.mock_server import MockServer


@pytest.fixture
def server():
    """A real local HTTP server on a free port (see ai_lab.mock_server)."""
    with MockServer() as s:
        yield s


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    """Tests never read the developer's real .env or key."""
    for name in ("AI_LAB_LLM_API_KEY", "AI_LAB_LLM_MODEL", "AI_LAB_MAX_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(__import__("pathlib").Path(__file__).parent)  # no .env here
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
