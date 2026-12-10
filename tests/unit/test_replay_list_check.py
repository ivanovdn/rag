import json
import sys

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


def test_find_near_misses_lists_what_the_model_called_a_list_but_resolved_to_none():
    """Under the floor, or a topic with no subject -- never a failed check. A list ask here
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


# --- main(): every section, end to end ------------------------------------------------

REAL = [  # newest first, as Phoenix returns them
    {"start_time": "2026-12-09T10:00:00", "message": "which policies exist", "category": "in_scope"},
    {"start_time": "2026-12-09T09:00:00", "message": "which policies cover backups", "category": "in_scope"},
    {"start_time": "2026-12-09T08:00:00", "message": "policies?", "category": "in_scope"},
    {"start_time": "2026-12-09T07:00:00", "message": "policy subjects", "category": "in_scope"},
    {"start_time": "2026-12-09T06:00:00", "message": "a flaky question", "category": "in_scope"},
    {"start_time": "2026-12-09T05:00:00", "message": "is vpn required", "category": "in_scope"},
]
VERDICTS = {  # what the model says; every other message gets a confident none
    "which policies exist": ListCheck(kind=ListKind.ALL, confidence=0.95),
    "which policies cover backups": ListCheck(kind=ListKind.TOPIC, topic="backups", confidence=0.9),
    "policies?": ListCheck(kind=ListKind.ALL, confidence=0.7),                      # under the floor
    "policy subjects": ListCheck(kind=ListKind.TOPIC, topic=" ", confidence=0.95),  # blank topic
    SYNTHETIC_RULE_QUESTIONS[0]: ListCheck(kind=ListKind.ALL, confidence=0.9),      # a caught rule question
}
FAILED = ListCheck(kind=ListKind.NONE, confidence=0.0, fallback=True, error="TimeoutError: timed out")


def _run_main(monkeypatch, capsys, more=False):
    """main() end to end, every input and the LLM stubbed: nothing else executes it."""
    asked = []

    def _check_list(message):
        asked.append(message)
        if message == "a flaky question":
            return FAILED
        return VERDICTS.get(message, ListCheck(kind=ListKind.NONE, confidence=0.95))

    monkeypatch.setattr(replay, "fetch_classifications", lambda url, project, limit: (REAL, more))
    monkeypatch.setattr(replay, "fetch_dataset_questions", lambda url, name: ["Can I install software?"])
    monkeypatch.setattr(replay, "check_list", _check_list)
    monkeypatch.setattr(replay, "topic_policies", lambda message: TopicList("ok", ("Backup Policy",), (0.912,)))
    monkeypatch.setattr(replay, "read_policy_titles", lambda: ["Backup Policy [Internal]"])
    monkeypatch.setattr(sys, "argv", ["replay_list_check.py", "--floor", "0.8", "--datasets", "chatbot-test-v2"])
    replay.main()
    return capsys.readouterr().out, asked


def test_the_replay_runs_every_section_end_to_end(monkeypatch, capsys):
    out, _ = _run_main(monkeypatch, capsys)
    assert "== real in_scope messages: 6 unique, 2 caught" in out
    assert "- Backup Policy (0.912)" in out  # the real topic catch's preview
    assert "(under the floor)" in out and "(blank topic)" in out
    assert "== dataset chatbot-test-v2: 1 questions" in out and "== overview: 1 policies" in out
    assert "synthetic rule questions caught: 1" in out and "caught: all" in out
    assert "older classification spans" not in out


def test_a_failed_check_is_retried_once_then_reported_never_counted_as_none(monkeypatch, capsys):
    out, asked = _run_main(monkeypatch, capsys)
    assert asked.count("a flaky question") == 2
    assert "failed checks (no verdict, after one retry): 1" in out and "TimeoutError: timed out" in out
    assert "failed checks in all: 1" in out


def test_the_replay_says_when_the_limit_left_older_spans_unread(monkeypatch, capsys):
    """Rules 2 and 3 judge every real message."""
    out, _ = _run_main(monkeypatch, capsys, more=True)
    assert "older classification spans were not read" in out
