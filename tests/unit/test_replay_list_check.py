import json
import sys

import pytest

import config
import scripts.replay_list_check as replay
from rag.policy_list import LIST_CHECK_PROMPT, ListCheck, ListKind, TopicList
from scripts.replay_list_check import (
    SYNTHETIC_LIST_ASKS, SYNTHETIC_RULE_QUESTIONS, Verdict, fetch_classifications, find_catches, find_failed,
    find_near_misses, in_scope_messages, synthetic_report,
)

ROWS = [
    {"start_time": "2026-12-08T10:00:00", "message": "which policies exist", "category": "in_scope"},
    {"start_time": "2026-12-01T10:00:00", "message": "which policies exist", "category": "in_scope"},
    {"start_time": "2026-12-05T10:00:00", "message": "hello", "category": "greeting"},
    {"start_time": "2026-12-07T10:00:00", "message": "can I install games", "category": "out_of_scope"},
    {"start_time": "2026-11-01T10:00:00", "message": "can I install games", "category": "in_scope"},
    {"start_time": "2026-11-02T10:00:00", "message": "", "category": "in_scope"},
    {"start_time": "2026-12-06T10:00:00", "message": "is vpn required", "category": "in_scope"},
]


def test_in_scope_messages_are_distinct_newest_first_and_judged_by_their_newest_category():
    assert in_scope_messages(ROWS) == ["which policies exist", "is vpn required"]


def test_find_catches_checks_each_message_once_and_keeps_only_list_kinds():
    calls = []
    def check(m):
        calls.append(m)
        return {"a": Verdict("all", 0.9, "", "all"), "b": Verdict("none", 0.95, "", "none")}[m]
    assert find_catches(["a", "b", "a"], check) == [("a", "all", 0.9, "")]
    assert calls == ["a", "b"]


def test_synthetic_report_counts_right_kinds_and_flags_caught_rule_questions():
    kinds = {"w": "where", "t": "all", "r1": "none", "r2": "topic"}
    report = synthetic_report((("w", "where"), ("t", "topic")), ("r1", "r2"), lambda m: Verdict(kinds[m], 0.9, "", kinds[m]))
    assert report == (1, 2, ["t"], ["r2"])


def test_no_synthetic_phrasing_appears_in_the_prompt():
    """Rule 4 of the gate measures generalisation; a phrasing the prompt quotes would measure recall."""
    prompt = LIST_CHECK_PROMPT.casefold()
    for message in [m for m, _ in SYNTHETIC_LIST_ASKS] + list(SYNTHETIC_RULE_QUESTIONS):
        assert message.casefold() not in prompt, message


def test_the_synthetic_asks_cover_the_three_kinds():
    assert {kind for _, kind in SYNTHETIC_LIST_ASKS} == {"where", "all", "topic"}


def test_the_synthetic_rule_questions_include_ones_that_never_mention_policies():
    """The first replay's five false catches were all questions about a subject that never said
    "policy". Rule 4 must keep that class, or it passes a prompt that fails rules 1 and 2."""
    plain = [q for q in SYNTHETIC_RULE_QUESTIONS if "polic" not in q.casefold() and "document" not in q.casefold()]
    assert len(plain) >= 16, plain  # the 15 added after that replay, and one older question


def test_find_near_misses_lists_what_the_model_called_a_list_but_resolved_to_none():
    """Under the floor, topic lists off, or a topic with no subject -- never a failed check. A list ask here
    is no prompt problem; a rule question here is how close rules 1 and 2 came to failing."""
    verdicts = {"a": Verdict("none", 0.7, "", "all"), "b": Verdict("none", 0.95, "", "none"),
                "c": Verdict("all", 0.9, "", "all"), "d": Verdict("none", 0.0, "", "none", "TimeoutError: x")}
    assert find_near_misses(["a", "b", "c", "d", "a"], lambda m: verdicts[m]) == [("a", "all", 0.7, "")]


def test_find_failed_lists_the_messages_that_got_no_verdict():
    """A failed check is not a "none": it would pass rules 1 and 2 without being judged."""
    verdicts = {"a": Verdict("none", 0.0, "", "none", "TimeoutError: timed out"), "b": Verdict("none", 0.95, "", "none")}
    assert find_failed(["a", "b", "a"], lambda m: verdicts[m]) == [("a", "TimeoutError: timed out")]


# --- fetch_classifications: every page of the history ------------------------------


def _edge(start_time, message):
    attributes = json.dumps({"router_message": message, "router_category": "in_scope"})
    return {"node": {"startTime": start_time, "attributes": attributes}}


def _phoenix(monkeypatch, pages):
    """_graphql stubbed: one project, then the given span pages in order. Returns the queries sent."""
    queries = []

    def _graphql(url, query):
        queries.append(query)
        if query.startswith("{ projects"):
            return {"projects": {"edges": [{"node": {"id": "UHJvamVjdDoy", "name": "compliance-bot"}}]}}
        return {"node": {"spans": pages.pop(0)}}

    monkeypatch.setattr(replay, "_graphql", _graphql)
    return queries


def test_fetch_classifications_reads_every_page(monkeypatch):
    queries = _phoenix(monkeypatch, [
        {"pageInfo": {"hasNextPage": True, "endCursor": "c1"}, "edges": [_edge("2026-12-09", "a"), _edge("2026-12-08", "b")]},
        {"pageInfo": {"hasNextPage": False, "endCursor": None}, "edges": [_edge("2026-12-07", "c")]},
    ])
    rows, more = fetch_classifications("http://phoenix.test", "compliance-bot")
    assert ([r["message"] for r in rows], more) == (["a", "b", "c"], False)
    assert 'after: "c1"' in queries[2]


def test_fetch_classifications_stops_at_the_limit_and_says_older_spans_remain(monkeypatch):
    queries = _phoenix(monkeypatch, [
        {"pageInfo": {"hasNextPage": True, "endCursor": "c1"}, "edges": [_edge("2026-12-09", "a"), _edge("2026-12-08", "b")]},
    ])
    rows, more = fetch_classifications("http://phoenix.test", "compliance-bot", limit=2)
    assert (len(rows), more, len(queries)) == (2, True, 2)
    assert "first: 2" in queries[1]


def test_fetch_classifications_at_exactly_the_limit_with_nothing_older_says_so(monkeypatch):
    """Phoenix's hasNextPage decides, not the count: no false alarm when the history is exactly --limit."""
    _phoenix(monkeypatch, [
        {"pageInfo": {"hasNextPage": False, "endCursor": None}, "edges": [_edge("2026-12-09", "a"), _edge("2026-12-08", "b")]},
    ])
    rows, more = fetch_classifications("http://phoenix.test", "compliance-bot", limit=2)
    assert (len(rows), more) == (2, False)


# --- main(): every section, end to end ------------------------------------------------

REAL = [  # newest first, as Phoenix returns them
    {"start_time": "2026-12-09T10:00:00", "message": "which policies exist", "category": "in_scope"},
    {"start_time": "2026-12-09T09:00:00", "message": "which policies cover backups", "category": "in_scope"},
    {"start_time": "2026-12-09T08:30:00", "message": "which policies cover penguins", "category": "in_scope"},
    {"start_time": "2026-12-09T08:00:00", "message": "policies?", "category": "in_scope"},
    {"start_time": "2026-12-09T07:00:00", "message": "policy subjects", "category": "in_scope"},
    {"start_time": "2026-12-09T06:00:00", "message": "a flaky question", "category": "in_scope"},
    {"start_time": "2026-12-09T05:00:00", "message": "is vpn required", "category": "in_scope"},
]
SYNTHETIC_TOPIC_ASK = next(message for message, kind in SYNTHETIC_LIST_ASKS if kind == "topic")
SYNTHETIC_FLAKY_ASK = SYNTHETIC_LIST_ASKS[0][0]
VERDICTS = {  # what the model says; every other message gets a confident none
    "which policies exist": ListCheck(kind=ListKind.ALL, confidence=0.95),
    "which policies cover backups": ListCheck(kind=ListKind.TOPIC, topic="backups", confidence=0.9),
    "which policies cover penguins": ListCheck(kind=ListKind.TOPIC, topic="penguins", confidence=0.9),
    "policies?": ListCheck(kind=ListKind.ALL, confidence=0.7),                      # under the floor
    "policy subjects": ListCheck(kind=ListKind.TOPIC, topic=" ", confidence=0.95),  # blank topic
    "is vpn required": ListCheck(kind=ListKind.TOPIC, topic="vpn", confidence=0.7),  # a topic under the floor
    SYNTHETIC_RULE_QUESTIONS[0]: ListCheck(kind=ListKind.ALL, confidence=0.9),      # a caught rule question
    SYNTHETIC_TOPIC_ASK: ListCheck(kind=ListKind.TOPIC, topic="security", confidence=0.9),
}
FLAKY = ("a flaky question", "a flaky eval question", SYNTHETIC_FLAKY_ASK)  # fail on every attempt
FAILED = ListCheck(kind=ListKind.NONE, confidence=0.0, fallback=True, error="TimeoutError: timed out")
PREVIEWS = {  # what each topic search finds
    "which policies cover backups": TopicList("ok", ("Backup Policy",), (0.912,)),
    "which policies cover penguins": TopicList("no_match"),
    SYNTHETIC_TOPIC_ASK: TopicList("ok", ("Acceptable Use Policy",), (None,)),  # the reranker's fallback: unscored
}


def _model(asked):
    def check_list(message):
        asked.append(message)
        if message in FLAKY:
            return FAILED
        return VERDICTS.get(message, ListCheck(kind=ListKind.NONE, confidence=0.95))
    return check_list


def _stub_main(monkeypatch, *argv, more=False, check_list=None, titles=lambda: ["Backup Policy [Internal]"], topics=True):
    """Every input and the LLM stubbed for main(). Returns the messages the check was asked about.

    topics: whether topic lists are served. They ship off; on exercises the replay's topic
    path (previews, rule 5) for the change that turns them on."""
    asked = []
    monkeypatch.setattr(config, "POLICY_LIST_TOPICS", topics)
    monkeypatch.setattr(replay, "fetch_classifications", lambda url, project, limit: (REAL, more))
    monkeypatch.setattr(replay, "fetch_dataset_questions",
                        lambda url, name: ["Can I install software?", "a flaky eval question"])
    monkeypatch.setattr(replay, "check_list", check_list or _model(asked))
    monkeypatch.setattr(replay, "topic_policies", (lambda message: PREVIEWS[message]) if topics else
                        (lambda message: pytest.fail("no topic search while topic lists are off")))
    monkeypatch.setattr(replay, "read_policy_titles", titles)
    monkeypatch.setattr(sys, "argv", ["replay_list_check.py", "--floor", "0.8", "--datasets", "chatbot-test-v2", *argv])
    return asked


def _run_main(monkeypatch, capsys, *argv, **stubs):
    """main() end to end -- nothing else executes it. Returns its output and the messages checked."""
    asked = _stub_main(monkeypatch, *argv, **stubs)
    replay.main()
    return capsys.readouterr().out, asked


def _section(out, header):
    """The output from the '== <header>' line up to the next '== ' line."""
    return next(part for part in out.split("\n== ") if part.startswith(header))


def test_the_replay_runs_every_section_end_to_end(monkeypatch, capsys):
    out, _ = _run_main(monkeypatch, capsys)
    assert "topic lists: on" in out.splitlines()[0] and "rule 5 (before on)" in out
    real = _section(out, "real in_scope messages")
    assert real.startswith("real in_scope messages: 7 unique, 3 caught")
    assert "- Backup Policy (0.912)" in real and "-> no_match" in real  # topic previews: found, and none
    assert "(under the floor)" in real and "(blank topic)" in real
    assert "== dataset chatbot-test-v2: 2 questions" in out and "== overview: 1 policies" in out
    synthetic = _section(out, "synthetic")
    assert "synthetic rule questions caught: 1" in synthetic and "caught: all" in synthetic
    assert "- Acceptable Use Policy (–)" in synthetic  # a synthetic topic preview, unscored
    assert "older classification spans" not in out


def test_with_topic_lists_off_a_topic_verdict_is_a_near_miss_and_nothing_is_searched(monkeypatch, capsys):
    """They ship off: a topic verdict gets the normal answer -- no catch, no preview, no search."""
    out, _ = _run_main(monkeypatch, capsys, topics=False)
    assert "topic lists: off" in out.splitlines()[0]
    real = _section(out, "real in_scope messages")
    assert real.startswith("real in_scope messages: 7 unique, 1 caught")
    assert "'which policies cover backups'  (topic lists off)" in real
    assert "'policies?'  (under the floor)" in real
    assert "'is vpn required'  (under the floor)" in real  # a topic under the floor: the floor is named first
    assert "'policy subjects'  (topic lists off)" in real  # a blank topic while off: the switch is named
    assert "topic floor" not in out.splitlines()[0]
    assert "synthetic topic previews" not in out and "- Backup Policy" not in out


def test_with_topic_lists_off_rule_4_counts_the_served_kinds_and_rule_5_waits(monkeypatch, capsys):
    out, _ = _run_main(monkeypatch, capsys, topics=False)
    synthetic = _section(out, "synthetic")
    served = sum(1 for _, kind in SYNTHETIC_LIST_ASKS if kind != "topic")
    assert f"synthetic list asks caught with the right kind: 0/{served}" in synthetic
    assert "topic asks are not counted while topic lists are off" in synthetic
    assert f"{SYNTHETIC_TOPIC_ASK!r}  (topic lists off)" in synthetic
    assert "rule 5: topic lists are off" in out and "rule 5 (before on)" not in out


def test_every_source_lists_its_failed_checks_and_the_total_counts_each_once(monkeypatch, capsys):
    out, asked = _run_main(monkeypatch, capsys)
    assert [asked.count(message) for message in FLAKY] == [2, 2, 2]  # one retry each
    assert "'a flaky question': TimeoutError: timed out" in _section(out, "real in_scope messages")
    assert "'a flaky eval question': TimeoutError: timed out" in _section(out, "dataset chatbot-test-v2")
    synthetic = _section(out, "synthetic")
    assert f"{SYNTHETIC_FLAKY_ASK!r}: TimeoutError: timed out" in synthetic
    assert "check failed: TimeoutError: timed out" in synthetic  # its miss line says why
    assert "failed checks in all: 3" in out


def test_a_check_that_fails_once_is_judged_by_its_retry(monkeypatch, capsys):
    """A blip must not hide a catch: the retry's verdict replaces the failure."""
    asked = []
    model = _model(asked)

    def check_list(message):
        if message == "a flaky question" and asked.count(message) >= 1:
            return ListCheck(kind=ListKind.ALL, confidence=0.95)
        return model(message)

    out, _ = _run_main(monkeypatch, capsys, check_list=check_list)
    assert _section(out, "real in_scope messages").startswith("real in_scope messages: 7 unique, 4 caught")
    assert "failed checks in all: 2" in out


def test_the_limit_note_names_the_cap_that_left_older_spans_unread(monkeypatch, capsys):
    """Rules 2 and 3 judge every real message."""
    out, _ = _run_main(monkeypatch, capsys, "--limit", "7", more=True)
    assert "note: --limit 7 stopped the read; older classification spans were not read" in out


def test_a_limit_below_one_is_refused_before_anything_is_read(monkeypatch):
    """Phoenix reads `first: 0` as no limit at all: the cap would silently become a full read."""
    monkeypatch.setattr(replay, "fetch_classifications", lambda *args: pytest.fail("read before refusing"))
    monkeypatch.setattr(sys, "argv", ["replay_list_check.py", "--limit", "0"])
    with pytest.raises(SystemExit):
        replay.main()


def test_the_failed_total_is_printed_before_the_overview_can_fail(monkeypatch, capsys):
    """The overview reads Qdrant last; an error there must not take the gate's total with it."""
    def _down():
        raise RuntimeError("qdrant down")

    _stub_main(monkeypatch, titles=_down)
    with pytest.raises(RuntimeError):
        replay.main()
    assert "failed checks in all: 3" in capsys.readouterr().out
