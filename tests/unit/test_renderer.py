import pytest

from channels.teams.renderer import render_answer, render_escalation, render_error


def test_render_answer_no_citations_raises():
    """Superseded the old prose fallback: CLAUDE.md's grounding constraint means
    an uncited answer must never render. See test_render_answer_refuses_an_uncited_answer
    for the fuller pin of this contract."""
    with pytest.raises(ValueError):
        render_answer({"answer": "Just prose.", "citations": []})


def test_render_answer_single_citation_structure():
    result = {"answer": "A", "citations": [
        {"doc_title": "AUP", "section": "Use", "clause": "Email", "clause_number": "4.7", "quote": "No spam."},
    ]}
    html = render_answer(result)
    assert "📄 AUP" in html
    assert "<b>Section:</b> Use" in html
    assert "<b>Clause 4.7:</b> Email" in html
    assert '<i>"No spam."</i>' in html
    assert "<div" not in html  # only Teams-safe tags


def test_render_answer_puts_the_lead_in_inside_the_quote():
    result = {"answer": "", "citations": [
        {"doc_title": "P", "clause_number": "4.5", "clause": "Staff",
         "lead_in": "Staff are required to: …", "quote": "be aware;"},
    ]}
    assert '<i>"Staff are required to: … be aware;"</i>' in render_answer(result)


def test_render_answer_multi_citation_does_not_repeat_answer_text():
    result = {"answer": "DUPLICATE_ME", "citations": [
        {"doc_title": "A", "quote": "q1"},
        {"doc_title": "B", "quote": "q2"},
    ]}
    html = render_answer(result)
    assert "This is addressed in 2 policies" in html
    assert html.count("<hr>") == 1
    assert "DUPLICATE_ME" not in html  # the prose answer is NOT duplicated when citations exist


def test_render_answer_clause_equal_to_number_shows_number_only():
    result = {"answer": "", "citations": [
        {"doc_title": "A", "clause": "4.7", "clause_number": "4.7", "quote": "q"},
    ]}
    html = render_answer(result)
    assert "<b>Clause 4.7</b>" in html
    assert "Clause 4.7:" not in html  # not rendered as the name form


def test_render_escalation_includes_question_and_reason():
    html = render_escalation("Can I install software?", {"escalation": {"reason": "No policy found."}})
    assert "Escalated to Compliance Team" in html
    assert "Can I install software?" in html
    assert "No policy found." in html


def test_render_error_includes_error_text():
    html = render_error("Q?", "boom")
    assert "Compliance lookup failed" in html
    assert "boom" in html


def test_render_unavailable_is_safe_html():
    from channels.teams.renderer import render_unavailable
    html = render_unavailable()
    assert "temporarily unavailable" in html.lower()
    assert "<div" not in html  # Teams-safe tags only
    assert "Errno" not in html and "Exception" not in html  # no raw error leakage


def test_welcome_html_sets_expectations_and_is_safe():
    from channels.teams.renderer import WELCOME_HTML
    assert "Trinetix Compliance" in WELCOME_HTML  # bot identity
    assert "quote policy rather than interpret" in WELCOME_HTML  # pointer-not-advisor expectation
    assert "one message" in WELCOME_HTML  # statelessness hint
    assert "<div" not in WELCOME_HTML  # Teams-safe tags only


def test_render_out_of_scope_is_safe_html():
    from channels.teams.renderer import render_out_of_scope
    html = render_out_of_scope()
    assert "compan" in html.lower()  # mentions company policies
    assert "<div" not in html  # Teams-safe tags only


def test_render_unintelligible_is_safe_html():
    from channels.teams.renderer import render_unintelligible
    html = render_unintelligible()
    assert "retype" in html.lower() or "keyboard" in html.lower()
    assert "<div" not in html  # Teams-safe tags only


def test_render_answer_refuses_an_uncited_answer():
    """The old fallback returned the bare prose, violating CLAUDE.md's grounding
    constraint. Nothing should reach here now — the bot escalates first — so this
    pins the second line of defence."""
    from channels.teams.renderer import render_answer

    with pytest.raises(ValueError):
        render_answer({"answer": "some ungrounded prose", "citations": []})
