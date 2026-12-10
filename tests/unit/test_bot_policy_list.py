import pytest

import channels.teams.bot as bot
import config
import rag.observability as obs
import rag.policy_list as policy_list
import rag.router as router
import rag.vector_store as vector_store
from channels.teams.renderer import render_unavailable
from rag.policy_list import ListCheck, ListKind, TopicList
from rag.router import Category, RouterDecision


@pytest.fixture
def teams_bot(monkeypatch, tmp_path):
    """Router says in_scope; RAG is a stub that records the call; sends, list checks and span closes are recorded."""
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    monkeypatch.setattr(bot.settings, "router_enabled", True)
    monkeypatch.setattr(bot.settings, "policy_list_confidence_floor", 0.8)
    monkeypatch.setattr(bot.settings, "policies_page_url", "https://example.test/policies")
    monkeypatch.setattr(router, "classify_message", lambda text: RouterDecision(category=Category.IN_SCOPE, confidence=0.95))
    b = bot.TeamsBot(token_refresher=object())
    b.sent, b.rag_calls, b.list_checks, b.finished = [], [], [], []
    monkeypatch.setattr(b, "_send_message", lambda chat_id, text, content_type="html", retry=False: b.sent.append((text, retry)) or True)
    monkeypatch.setattr(bot, "_run_rag", lambda q: b.rag_calls.append(q) or {"status": "unavailable"})
    monkeypatch.setattr(obs, "record_list_check", lambda **kw: b.list_checks.append(kw))
    monkeypatch.setattr(bot, "_finish_request_span", lambda span, meta, outcome, html, delivered: b.finished.append((dict(meta), outcome)))
    return b


def _mode(monkeypatch, mode):
    monkeypatch.setattr(bot.settings, "policy_list_mode", mode)


def _check(monkeypatch, kind, topic="", confidence=0.95):
    monkeypatch.setattr(policy_list, "check_list", lambda text: ListCheck(kind=kind, topic=topic, confidence=confidence))


def _topics_on(monkeypatch):
    """Topic lists ship off; these tests exercise the path that serves them."""
    monkeypatch.setattr(config, "POLICY_LIST_TOPICS", True)


def _no_check(monkeypatch):
    monkeypatch.setattr(policy_list, "check_list", lambda text: pytest.fail("the list check must not run"))


def test_off_never_runs_the_list_check(monkeypatch, teams_bot):
    _mode(monkeypatch, "off"); _no_check(monkeypatch)
    teams_bot._answer("chat1", "Got a list of the policies for me?")
    assert teams_bot.rag_calls == ["Got a list of the policies for me?"]
    assert "list_kind" not in teams_bot.finished[0][0]


def test_the_router_kill_switch_also_skips_the_list_check(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _no_check(monkeypatch)
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    teams_bot._answer("chat1", "Got a list of the policies for me?")
    assert teams_bot.rag_calls


@pytest.mark.parametrize("category", [Category.GREETING, Category.OUT_OF_SCOPE, Category.UNINTELLIGIBLE])
def test_messages_the_router_answers_never_reach_the_list_check(monkeypatch, teams_bot, category):
    _mode(monkeypatch, "on"); _no_check(monkeypatch)
    monkeypatch.setattr(router, "classify_message", lambda text: RouterDecision(category=category, confidence=0.95))
    teams_bot._answer("chat1", "hello")
    assert teams_bot.list_checks == []


def test_where_sends_the_link_without_searching(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.WHERE)
    teams_bot._answer("chat1", "where are the policy files")
    html, retry = teams_bot.sent[0]
    assert 'href="https://example.test/policies"' in html and retry is False
    assert teams_bot.rag_calls == [] and teams_bot.finished[0][1] == "policy_list"
    assert teams_bot.list_checks[0]["served"] is True


def test_where_without_a_page_url_answers_normally(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.WHERE)
    monkeypatch.setattr(bot.settings, "policies_page_url", "")
    teams_bot._answer("chat1", "where are the policy files")
    assert teams_bot.rag_calls and teams_bot.list_checks[0]["served"] is False


def test_all_sends_the_grouped_overview(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.ALL)
    monkeypatch.setattr(vector_store, "policy_titles", lambda: pytest.fail("the overview must not read cached titles"))
    monkeypatch.setattr(vector_store, "read_policy_titles", lambda: ["Password Policy [Internal]", "Backup Policy [Internal]"])
    teams_bot._answer("chat1", "what policies exist")
    html, _ = teams_bot.sent[0]
    assert "Company policies (2)" in html and "Backup Policy, Password Policy" in html
    meta, outcome = teams_bot.finished[0]
    assert outcome == "policy_list" and meta["policies_listed"] == 2 and meta["list_kind"] == "all"
    assert teams_bot.rag_calls == []


def test_topic_lists_what_the_search_found(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _topics_on(monkeypatch); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("ok", ("Backup Policy",)))
    teams_bot._answer("chat1", "which policies cover backups")
    html, _ = teams_bot.sent[0]
    assert "<li>Backup Policy</li>" in html and "backups" in html and teams_bot.rag_calls == []


def test_topic_with_no_match_says_so(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _topics_on(monkeypatch); _check(monkeypatch, ListKind.TOPIC, topic="penguins")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("no_match"))
    teams_bot._answer("chat1", "which policies cover penguins")
    assert "couldn't find policies on" in teams_bot.sent[0][0] and teams_bot.finished[0][1] == "policy_list"
    assert teams_bot.rag_calls == []


def test_topic_with_search_down_sends_the_unavailable_notice_with_retry(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _topics_on(monkeypatch); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("unavailable"))
    teams_bot._answer("chat1", "which policies cover backups")
    assert teams_bot.sent == [(render_unavailable(), True)] and teams_bot.finished[0][1] == "unavailable"
    assert teams_bot.rag_calls == []


@pytest.mark.parametrize("mode", ["watch", "on"])
def test_a_topic_catch_answers_normally_while_topic_lists_are_off(monkeypatch, teams_bot, mode):
    """They ship off: no topic search, the normal answer, and the span keeps the model's verdict."""
    _mode(monkeypatch, mode); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: pytest.fail("no topic search while topic lists are off"))
    teams_bot._answer("chat1", "which policies cover backups")
    assert teams_bot.rag_calls == ["which policies cover backups"]
    rec = teams_bot.list_checks[0]
    assert (rec["kind"], rec["model_kind"], rec["topic"], rec["fallback"], rec["served"]) == (
        "none", "topic", "backups", True, False)
    assert teams_bot.finished[0][0]["list_kind"] == "none"


@pytest.mark.parametrize("mode", ["watch", "on"])
def test_a_failed_build_answers_normally_and_records_the_error(monkeypatch, teams_bot, mode):
    _mode(monkeypatch, mode); _check(monkeypatch, ListKind.ALL)
    def _down():
        raise RuntimeError("qdrant down")
    monkeypatch.setattr(vector_store, "read_policy_titles", _down)
    teams_bot._answer("chat1", "what policies exist")
    assert teams_bot.rag_calls
    assert "RuntimeError" in teams_bot.list_checks[0]["error"] and teams_bot.list_checks[0]["served"] is False


def test_watch_builds_and_records_the_reply_but_answers_normally(monkeypatch, teams_bot):
    _mode(monkeypatch, "watch"); _topics_on(monkeypatch); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("ok", ("Backup Policy",)))
    teams_bot._answer("chat1", "which policies cover backups")
    assert teams_bot.rag_calls
    rec = teams_bot.list_checks[0]
    assert (rec["policies"], rec["outcome"], rec["served"], rec["mode"]) == (["Backup Policy"], "policy_list", False, "watch")
    assert teams_bot.finished[0][0]["list_kind"] == "topic"


def test_a_check_below_the_floor_answers_normally(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.ALL, confidence=0.5)
    teams_bot._answer("chat1", "policies?")
    assert teams_bot.rag_calls and teams_bot.list_checks[0]["kind"] == "none"


def test_the_record_keeps_the_models_own_kind_when_the_floor_overrides_it(monkeypatch, teams_bot):
    _mode(monkeypatch, "watch"); _check(monkeypatch, ListKind.ALL, confidence=0.7)
    teams_bot._answer("chat1", "policies?")
    rec = teams_bot.list_checks[0]
    assert (rec["kind"], rec["model_kind"], rec["fallback"]) == ("none", "all", True)


def test_an_unexpected_topic_search_status_is_a_build_failure(monkeypatch):
    """Raised, not guessed at: _policy_list records it and the user gets the normal answer."""
    monkeypatch.setattr(policy_list, "topic_policies", lambda question: TopicList("rate_limited"))
    with pytest.raises(ValueError, match="rate_limited"):
        bot._build_list_reply(ListKind.TOPIC, "backups", "which policies cover backups?")


def test_a_kind_with_no_list_reply_is_a_build_failure():
    with pytest.raises(ValueError, match="none"):
        bot._build_list_reply(ListKind.NONE, "", "hello")


def test_the_record_carries_the_message(monkeypatch, teams_bot):
    _mode(monkeypatch, "watch"); _check(monkeypatch, ListKind.NONE)
    teams_bot._answer("chat1", "Can I take my laptop abroad?")
    assert teams_bot.list_checks[0]["message"] == "Can I take my laptop abroad?"


def test_a_failed_check_answers_normally_and_records_why(monkeypatch, teams_bot):
    """How often the check times out on the shared host is the evidence for its 20s bound."""
    _mode(monkeypatch, "watch")
    monkeypatch.setattr(policy_list, "check_list", lambda text: ListCheck(
        kind=ListKind.NONE, confidence=0.0, fallback=True, error="TimeoutError: timed out"))
    teams_bot._answer("chat1", "Got a list of the policies for me?")
    assert teams_bot.rag_calls and teams_bot.list_checks[0]["error"] == "TimeoutError: timed out"
