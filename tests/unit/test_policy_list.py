import logging

import httpx
import pytest

import config

from rag.policy_list import (
    LIST_CHECK_PROMPT,
    LIST_CHECK_TIMEOUT_S,
    ListCheck,
    ListKind,
    _parse_check,
    check_list,
    resolve_list,
)


class _FakeMsg:
    def __init__(self, content):
        self.content = content


class _FakeResp:
    def __init__(self, content):
        self.message = _FakeMsg(content)


class _FakeLLM:
    def __init__(self, content=None, exc=None):
        self._content, self._exc = content, exc
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        if self._exc is not None:
            raise self._exc
        return _FakeResp(self._content)


# --- resolve_list: the floor and the fallback --------------------------------------


@pytest.mark.parametrize("kind", list(ListKind))
def test_below_the_floor_is_none(kind):
    assert resolve_list(ListCheck(kind=kind, topic="x", confidence=0.79), 0.8) == ListKind.NONE


def test_a_fallback_is_none_whatever_its_confidence():
    assert resolve_list(ListCheck(kind=ListKind.ALL, confidence=0.99, fallback=True), 0.8) == ListKind.NONE


def test_a_topic_without_a_subject_is_none(monkeypatch):
    monkeypatch.setattr(config, "POLICY_LIST_TOPICS", True)  # off already makes every topic none
    assert resolve_list(ListCheck(kind=ListKind.TOPIC, topic="  ", confidence=0.95), 0.8) == ListKind.NONE


def test_at_or_above_the_floor_the_kind_passes_through():
    assert resolve_list(ListCheck(kind=ListKind.WHERE, confidence=0.8), 0.8) == ListKind.WHERE
    assert resolve_list(ListCheck(kind=ListKind.ALL, confidence=0.9), 0.8) == ListKind.ALL


def test_a_confident_topic_is_none_while_topic_lists_are_off():
    """They ship off (config.POLICY_LIST_TOPICS): a topic verdict gets the normal answer."""
    assert resolve_list(ListCheck(kind=ListKind.TOPIC, topic="backups", confidence=0.95), 0.8) == ListKind.NONE


def test_with_topic_lists_on_a_topic_with_a_subject_passes_through(monkeypatch):
    monkeypatch.setattr(config, "POLICY_LIST_TOPICS", True)
    assert resolve_list(ListCheck(kind=ListKind.TOPIC, topic="backups", confidence=0.9), 0.8) == ListKind.TOPIC


# --- _parse_check --------------------------------------------------------------------


def test_parse_plain_and_fenced_json():
    assert _parse_check('{"kind": "all", "topic": "", "confidence": 0.9}') == ListCheck(kind=ListKind.ALL, confidence=0.9)
    assert _parse_check('```json\n{"kind": "topic", "topic": "backups", "confidence": 0.85}\n```').topic == "backups"


def test_a_null_or_missing_topic_parses_to_empty():
    assert _parse_check('{"kind": "topic", "topic": null, "confidence": 0.9}').topic == ""
    assert _parse_check('{"kind": "where", "confidence": 0.9}').topic == ""


@pytest.mark.parametrize("raw", [
    '{"kind": "list", "topic": "", "confidence": 0.9}',   # unknown kind
    '{"kind": "all", "topic": ""}',                       # no confidence
    '{"kind": "topic", "topic": 5, "confidence": 0.9}',   # topic not a string
    '{"kind": "all", "topic": "", "confidence": "high"}',
    # A confidence outside 0..1 is not one the floor can judge: a percentage, NaN
    # and Infinity (json.loads accepts both) would all pass a 0.8 floor.
    '{"kind": "all", "topic": "", "confidence": 95}',
    '{"kind": "all", "topic": "", "confidence": NaN}',
    '{"kind": "all", "topic": "", "confidence": Infinity}',
    '{"kind": "all", "topic": "", "confidence": "1.5"}',
    '{"kind": "all", "topic": "", "confidence": -0.1}',
    '{"kind": "all", "topic": "", "confidence": true}',   # float(True) is 1.0
    '{"kind": "all", "topic": "", "confidence": ' + "9" * 400 + '}',  # float() overflows
    "I think they want the list",
    '["all"]',
])
def test_anything_else_does_not_parse(raw):
    assert _parse_check(raw) is None


def test_a_confidence_of_exactly_0_or_1_parses():
    assert _parse_check('{"kind": "all", "topic": "", "confidence": 1}').confidence == 1.0
    assert _parse_check('{"kind": "none", "topic": "", "confidence": 0}').confidence == 0.0


# --- check_list: one plain chat call, never raises -----------------------------------


def test_check_sends_the_prompt_and_the_message_and_returns_the_parse(monkeypatch):
    llm = _FakeLLM(content='{"kind": "where", "topic": "", "confidence": 0.93}')
    monkeypatch.setattr("rag.policy_list.get_llm", lambda model=None, timeout=None: llm)
    check = check_list("where are the policy files")
    assert check == ListCheck(kind=ListKind.WHERE, confidence=0.93)
    system, user = llm.messages
    assert system.content == LIST_CHECK_PROMPT and user.content == "where are the policy files"


def test_unparseable_output_falls_back_to_none_and_says_what_it_was(monkeypatch):
    monkeypatch.setattr("rag.policy_list.get_llm", lambda model=None, timeout=None: _FakeLLM(content="sure!"))
    assert check_list("x") == ListCheck(kind=ListKind.NONE, confidence=0.0, fallback=True,
                                        error="unparseable output: 'sure!'")


def test_an_llm_failure_falls_back_to_none_warns_and_says_why(monkeypatch, caplog):
    monkeypatch.setattr("rag.policy_list.get_llm", lambda model=None, timeout=None: _FakeLLM(exc=httpx.ConnectError("down")))
    with caplog.at_level(logging.WARNING, logger="rag.policy_list"):
        check = check_list("x")
    assert (check.fallback, check.error) == (True, "ConnectError: down")
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_the_check_is_one_attempt_under_its_own_short_timeout(monkeypatch):
    """A hung LLM host costs a question at most LIST_CHECK_TIMEOUT_S before the
    normal answer -- not the 300s request timeout four times over, on the one worker."""
    timeouts, attempts = [], []

    class _HungLLM:
        def chat(self, messages):
            attempts.append(messages)
            raise TimeoutError("timed out")

    def _get_llm(model=None, timeout=None):
        timeouts.append(timeout)
        return _HungLLM()

    monkeypatch.setattr("rag.policy_list.get_llm", _get_llm)
    assert check_list("x").error == "TimeoutError: timed out"
    assert (timeouts, len(attempts)) == ([LIST_CHECK_TIMEOUT_S], 1)
