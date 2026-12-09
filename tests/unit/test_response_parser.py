import json

import pytest

from rag.response import answer_from_citations, parse_agent_response, _extract_json


_AUP = {"source_number": 1, "doc_title": "Acceptable Use Policy", "section": "Software",
        "clause": "Installation", "clause_number": "4.7", "quote": "Only IT may install software."}


def test_parses_clean_json_object():
    raw = '{"citations": [{"doc_title": "AUP"}], "escalation": {"needed": false, "reason": ""}}'
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [{"doc_title": "AUP"}]
    assert result["escalation"] == {"needed": False, "reason": ""}


def test_parses_json_in_code_fence():
    raw = '```json\n{"citations": [{"doc_title": "Fenced"}]}\n```'
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [{"doc_title": "Fenced"}]


def test_extracts_json_embedded_in_prose():
    raw = 'Here is the result: {"citations": [{"doc_title": "Embedded"}]} hope that helps'
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [{"doc_title": "Embedded"}]


def test_answer_is_built_from_the_citations():
    assert answer_from_citations([_AUP]) == (
        "According to Acceptable Use Policy, Section: Software, Clause 4.7 (Installation): "
        "'Only IT may install software.'"
    )


def test_answer_names_each_citation_in_order():
    second = {"doc_title": "Mobile Device Policy", "section": "Handling", "clause": "",
              "clause_number": "5.5", "quote": "Report a lost device within 12 hours."}
    assert answer_from_citations([_AUP, second]) == (
        "According to Acceptable Use Policy, Section: Software, Clause 4.7 (Installation): "
        "'Only IT may install software.' "
        "According to Mobile Device Policy, Section: Handling, Clause 5.5: "
        "'Report a lost device within 12 hours.'"
    )


def test_answer_shows_a_clause_name_without_a_number():
    c = {"doc_title": "Policy", "section": "", "clause": "Scope", "clause_number": "", "quote": "q"}
    assert answer_from_citations([c]) == "According to Policy, Clause: Scope: 'q'"


def test_a_model_answer_is_ignored():
    """The answer is never model prose: grounding is the citations, and the
    renderer shows only them."""
    raw = '{"answer": "You should ask IT.", "citations": [], "escalation": {"needed": false, "reason": ""}}'
    assert parse_agent_response(raw)["answer"] == ""


def test_answer_building_skips_malformed_citations():
    raw = '{"citations": null, "escalation": {"needed": false, "reason": ""}}'
    result = parse_agent_response(raw)
    assert result["citations"] == [] and result["answer"] == ""
    assert answer_from_citations(["not an object", _AUP]) == answer_from_citations([_AUP])


@pytest.mark.parametrize("citations", ["5", "true", '"AUP 4.7"', '{"doc_title": "AUP"}', '["x"]', "[{}]", '[{"section": "S"}]'])
def test_citations_that_cite_nothing_parse_to_an_empty_list(citations):
    """The citations are the whole grounding gate (bot._answer) and what
    render_answer iterates: a non-list, a string entry or an empty object must
    reach neither. `5` used to raise inside the parse itself."""
    raw = '{"citations": %s, "escalation": {"needed": false, "reason": ""}}' % citations
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [] and result["answer"] == ""


def test_junk_entries_are_dropped_and_real_citations_kept():
    raw = '{"citations": ["x", {}, %s], "escalation": {"needed": false, "reason": ""}}' % json.dumps(_AUP)
    assert parse_agent_response(raw)["citations"] == [_AUP]


@pytest.mark.parametrize("escalation", ["null", '"yes"', "[]", "5"])
def test_an_escalation_that_is_not_an_object_parses_to_not_needed(escalation):
    """bot._answer calls escalation.get("needed"): a null escalation crashed the
    worker ("Something went wrong") whatever the reply cited."""
    raw = '{"citations": [], "escalation": %s}' % escalation
    assert parse_agent_response(raw)["escalation"] == {"needed": False, "reason": ""}


def test_a_boolean_escalation_keeps_its_meaning():
    raw = '{"citations": [], "escalation": true}'
    assert parse_agent_response(raw)["escalation"] == {"needed": True, "reason": ""}


def test_citation_text_fields_are_always_strings():
    """render_answer calls .strip() on clause and clause_number: a JSON number
    there crashed the worker. source_number is not text and stays as sent."""
    raw = json.dumps({"citations": [{"source_number": 1, "doc_title": "AUP", "section": None,
                                     "clause": "Installation", "clause_number": 4.7, "quote": "q"}]})
    c = parse_agent_response(raw)["citations"][0]
    assert c == {"source_number": 1, "doc_title": "AUP", "section": "",
                 "clause": "Installation", "clause_number": "4.7", "quote": "q"}


def test_malformed_json_falls_back_to_raw():
    raw = '{"answer": "broken"'  # missing closing brace -> invalid JSON
    result = parse_agent_response(raw)
    assert result["parse_success"] is False
    assert result["answer"] == raw
    assert result["citations"] == []
    assert result["escalation"] == {"needed": False, "reason": ""}


def test_plain_text_falls_back():
    raw = "I could not find a relevant policy."
    result = parse_agent_response(raw)
    assert result["parse_success"] is False
    assert result["answer"] == raw


def test_extract_json_none_when_no_brace():
    assert _extract_json("no json here at all") is None
