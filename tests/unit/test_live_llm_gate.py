"""tests/live/ calls a real LLM. With .env's USE_REMOTE_OLLAMA=true that is the
shared Spark host (172.20.0.22), which no test may touch unless asked to. These
pin both halves of the gate: nothing is probed at import (pytest imports every
test module while collecting, even deselected ones), and the probe only happens
after an explicit opt-in."""

import importlib
import sys

import httpx
import pytest

import tests._llm as llm_mod

_LIVE_MODULE = "tests.live.test_router_classification"


@pytest.fixture
def probes(monkeypatch):
    """Record every httpx.get and fail it — no test here may reach a network."""
    calls = []

    def _get(url, *a, **k):
        calls.append(url)
        raise httpx.ConnectError("network is forbidden in this test")

    monkeypatch.setattr(httpx, "get", _get)
    return calls


def test_importing_the_live_tests_makes_no_network_call(monkeypatch, probes):
    monkeypatch.delitem(sys.modules, _LIVE_MODULE, raising=False)
    importlib.import_module(_LIVE_MODULE)
    assert probes == []


def test_live_tests_skip_without_opt_in_and_never_probe(monkeypatch, probes):
    monkeypatch.delenv("LIVE_LLM", raising=False)
    with pytest.raises(pytest.skip.Exception, match="opt-in"):
        llm_mod.require_live_llm()
    assert probes == []


def test_opted_in_live_tests_probe_then_skip_when_unreachable(monkeypatch, probes):
    monkeypatch.setenv("LIVE_LLM", "1")
    with pytest.raises(pytest.skip.Exception, match="no reachable LLM"):
        llm_mod.require_live_llm()
    assert len(probes) == 1
