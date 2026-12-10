import sys

import scripts.replay_list_check as replay
from rag.policy_list import LIST_CHECK_PROMPT, ListCheck, ListKind, TopicList
from scripts.replay_list_check import (
    SYNTHETIC_LIST_ASKS, SYNTHETIC_RULE_QUESTIONS, find_below_floor, find_catches, in_scope_messages,
    synthetic_report,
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
        return {"a": ("all", 0.9, "", "all"), "b": ("none", 0.95, "", "none")}[m]
    assert find_catches(["a", "b", "a"], check) == [("a", "all", 0.9, "")]
    assert calls == ["a", "b"]


def test_synthetic_report_counts_right_kinds_and_flags_caught_rule_questions():
    kinds = {"w": "where", "t": "all", "r1": "none", "r2": "topic"}
    report = synthetic_report((("w", "where"), ("t", "topic")), ("r1", "r2"), lambda m: (kinds[m], 0.9, "", kinds[m]))
    assert report == (1, 2, ["t"], ["r2"])


def test_no_synthetic_phrasing_appears_in_the_prompt():
    """Rule 4 of the gate measures generalisation; a phrasing the prompt quotes would measure recall."""
    prompt = LIST_CHECK_PROMPT.casefold()
    for message in [m for m, _ in SYNTHETIC_LIST_ASKS] + list(SYNTHETIC_RULE_QUESTIONS):
        assert message.casefold() not in prompt, message


def test_the_synthetic_asks_cover_the_three_kinds():
    assert {kind for _, kind in SYNTHETIC_LIST_ASKS} == {"where", "all", "topic"}


def test_find_below_floor_lists_what_the_model_called_a_list_but_resolved_to_none():
    """A list ask here is a floor problem, not a prompt problem; a rule question here
    is a near miss on rules 1 and 2."""
    verdicts = {"a": ("none", 0.7, "", "all"), "b": ("none", 0.95, "", "none"), "c": ("all", 0.9, "", "all")}
    assert find_below_floor(["a", "b", "c", "a"], lambda m: verdicts[m]) == [("a", "all", 0.7, "")]


def _run_main(monkeypatch, capsys, rows, limit):
    """main() end to end, every input and the LLM stubbed: nothing else executes it."""
    monkeypatch.setattr(replay, "fetch_classifications", lambda url, project, limit: rows)
    monkeypatch.setattr(replay, "fetch_dataset_questions", lambda url, name: ["Can I install software?"])
    monkeypatch.setattr(replay, "check_list", lambda message: ListCheck(kind=ListKind.NONE, confidence=0.95))
    monkeypatch.setattr(replay, "topic_policies", lambda message: TopicList("no_match"))
    monkeypatch.setattr(replay, "read_policy_titles", lambda: ["Backup Policy [Internal]"])
    monkeypatch.setattr(sys, "argv", ["replay_list_check.py", "--limit", str(limit), "--datasets", "chatbot-test-v2"])
    replay.main()
    return capsys.readouterr().out


def test_the_replay_runs_end_to_end(monkeypatch, capsys):
    out = _run_main(monkeypatch, capsys, ROWS, limit=1000)
    for header in ("== real in_scope messages: 2 unique, 0 caught", "== dataset chatbot-test-v2: 1 questions",
                   "== synthetic", "== overview: 1 policies"):
        assert header in out
    assert "raise --limit" not in out


def test_the_replay_says_when_it_read_only_the_newest_spans(monkeypatch, capsys):
    """Rules 2 and 3 judge every real message; at --limit the oldest were never read."""
    out = _run_main(monkeypatch, capsys, ROWS, limit=len(ROWS))
    assert f"read only the newest {len(ROWS)} classification spans" in out and "raise --limit" in out
