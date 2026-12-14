import re

import pytest

from channels.teams.renderer import (
    ASK_SPECIFIC_HTML,
    render_answer,
    render_error,
    render_escalation,
    render_policy_location,
    render_policy_overview,
    render_policy_topic,
    render_policy_topic_empty,
)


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


def test_render_escalation_says_no_policy_and_claims_no_forwarding():
    """Nothing is forwarded — email escalation is not built (owner, 2026-12-09), so
    the reply must not say it was. No 'Reason' either: the model's reasons are
    internal notes ('The user is asking…', 'Source 1 mentions…'), and one path
    passed a raw exception string. The reason stays in the trace."""
    html = render_escalation("Can I install software?")
    assert "<b>I couldn't find a policy that answers this.</b>" in html
    assert "Can I install software?" in html
    for claim in ("Escalated", "forwarded", "follow up", "Reason"):
        assert claim not in html
    assert "<div" not in html  # Teams-safe tags only


def test_render_escalation_points_to_the_appropriate_team_not_compliance():
    """Questions reach the bot on IT, HR and office matters too, so the reply
    names no single team (owner, 2026-12-14)."""
    html = render_escalation("Can I install software?")
    assert "<p>Try rephrasing your question, or contact the appropriate team directly.</p>" in html
    assert "Compliance" not in html


def test_render_error_includes_error_text():
    html = render_error("Q?", "boom")
    assert "Compliance lookup failed" in html
    # Same as the no-policy reply: no single team (owner, 2026-12-14).
    assert "<p>Please try again or contact the appropriate team directly.</p>" in html
    assert "Compliance team" not in html
    assert "boom" in html


def test_render_unavailable_is_safe_html():
    from channels.teams.renderer import render_unavailable
    html = render_unavailable()
    assert "temporarily unavailable" in html.lower()
    assert "<div" not in html  # Teams-safe tags only
    assert "Errno" not in html and "Exception" not in html  # no raw error leakage


def test_welcome_html_is_the_intro_only_and_safe():
    """The how-to moved to the ack (owner, 2026-12-08): a greeting already got an
    ack carrying it, so repeating it in the welcome would show it twice."""
    from channels.teams.renderer import WELCOME_HTML
    assert "Trinetix Compliance" in WELCOME_HTML  # bot identity
    assert "quote policy rather than interpret" in WELCOME_HTML  # pointer-not-advisor expectation
    assert "How to use" not in WELCOME_HTML
    assert "<div" not in WELCOME_HTML  # Teams-safe tags only


def test_help_html_is_the_intro_then_the_how_to():
    """start/help gets no ack, so its reply must carry the how-to itself — else
    the how-to's own 'Type start anytime to see this again' would be false."""
    from channels.teams.renderer import HELP_HTML, HOW_TO_HTML, WELCOME_HTML
    assert HELP_HTML.startswith(WELCOME_HTML)
    assert HELP_HTML.endswith(HOW_TO_HTML)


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


def test_ack_carries_the_how_to():
    """Every question gets the ack, greeting or not, so the how-to rides on it
    (owner, 2026-12-08: instead of a not_english router category, which refused a
    real English question in the replay). Wait time measured from Phoenix: answered
    questions 11-28s since the 2026-12-04 cut-off fix, plus up to 5s poll delay."""
    from channels.teams.renderer import ACK_HTML, HOW_TO_HTML
    assert ACK_HTML.startswith("<p><b>Got your message.</b><br><i>Looking into it…</i></p>")
    assert "minute" not in ACK_HTML  # one wait estimate only: the how-to's (owner, 2026-12-08)
    assert ACK_HTML.endswith(HOW_TO_HTML)
    assert "Ask your question in plain English." in HOW_TO_HTML
    assert "one message" in HOW_TO_HTML  # statelessness hint
    assert "Lookups take ~10–30 seconds." in HOW_TO_HTML
    # Second to last: the start hint stays the list's closing line (owner, 2026-12-14).
    assert ("<li>AI responses may be inaccurate. Please check the quoted policy.</li>\n"
            "<li>Type <code>start</code> anytime to see this again.</li>\n</ul>") in HOW_TO_HTML
    assert "30–60" not in ACK_HTML
    assert "<div" not in ACK_HTML  # Teams-safe tags only


# --- policy-list replies (spec 2026-12-09) -------------------------------------------

URL = "https://example.test/policies?a=1&b=2"


def test_the_link_line_escapes_the_url_and_is_left_out_without_one():
    assert '<a href="https://example.test/policies?a=1&amp;b=2">policies page</a>' in render_policy_location(URL)
    assert "<a " not in render_policy_topic("backups", ["Backup Policy"], "")


def test_every_list_reply_ends_with_the_ask_line_and_uses_only_teams_tags():
    for reply in (render_policy_location(URL),
                  render_policy_overview([("IT and security", ["Backup Policy"])], URL),
                  render_policy_topic("backups", ["Backup Policy"], URL),
                  render_policy_topic_empty("backups", URL)):
        assert reply.endswith(ASK_SPECIFIC_HTML)
        assert set(re.findall(r"</?([a-z]+)", reply)) <= {"p", "b", "i", "ul", "li", "br", "a"}


def test_the_overview_counts_and_escapes_the_names():
    reply = render_policy_overview([("Ethics", ["Code of Ethics & Conduct"]),
                                    ("IT and security", ["Backup Policy", "Password Policy"])], "")
    assert "<p><b>📚 Company policies (3)</b></p>" in reply
    assert "<p><b>Ethics</b><br>Code of Ethics &amp; Conduct</p>" in reply
    assert "<p><b>IT and security</b><br>Backup Policy, Password Policy</p>" in reply


def test_the_topic_reply_escapes_and_shortens_the_topic():
    reply = render_policy_topic("<script>" + "x" * 80, ["A & B Policy"], "")
    assert "<script>" not in reply and "&lt;script&gt;" + "x" * 51 + "…" in reply
    assert "x" * 52 not in reply
    assert "<li>A &amp; B Policy</li>" in reply


def test_the_empty_topic_reply_names_the_topic():
    assert "<p><b>I couldn't find policies on “backups”.</b></p>" in render_policy_topic_empty("backups", "")
