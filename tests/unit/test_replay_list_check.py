from rag.policy_list import LIST_CHECK_PROMPT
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
