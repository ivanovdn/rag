"""Gate for tests that call a real LLM (tests/live/): opt-in, then reachable.

With .env's USE_REMOTE_OLLAMA=true the configured LLM is the shared Spark host
(172.20.0.22), which no test may touch unless explicitly asked to."""
import os

import httpx
import pytest

from config import settings

LIVE_LLM_ENV = "LIVE_LLM"


def llm_reachable() -> bool:
    url = settings.active_ollama_url if settings.llm_backend == "ollama" else settings.openai_api_base
    try:
        httpx.get(url, timeout=2.0)  # any HTTP response (even 404) means it's up
        return True
    except Exception:
        return False


def require_live_llm() -> None:
    """Skip unless live LLM tests were asked for (LIVE_LLM=1) and the LLM answers.

    Call it from a fixture, never at import: pytest imports every test module while
    collecting, so an import-time probe reached the LLM host on every run, even with
    the live tests deselected. The opt-in is checked first, so a plain run makes no
    network call at all. Any `-m` on the command line replaces pytest.ini's, which is
    why the gate is an environment variable and not a marker filter.
    """
    if os.environ.get(LIVE_LLM_ENV) != "1":
        pytest.skip(f"live LLM tests are opt-in: {LIVE_LLM_ENV}=1 pytest -m live_llm")
    if not llm_reachable():
        pytest.skip("no reachable LLM")
