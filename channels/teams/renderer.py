"""HTML rendering for Teams bot responses.

Takes ComplianceAnswer dicts from the RAG pipeline and renders
Teams-compatible HTML.
"""

import html
from collections.abc import Sequence


# The greeting reply. The how-to is not here: a greeting already got an ack
# carrying it (see ACK_HTML).
WELCOME_HTML = """<p><b>Trinetix Compliance Q&amp;A bot</b></p>

<p>Hi! I quote policy rather than interpret it, so I won't give you a
personal ruling — I point you to the exact <b>policy</b>, <b>section</b>,
and <b>clause</b>.</p>"""

# Lives on every ack (owner, 2026-12-08: not everyone greets the bot, so in the
# welcome alone it reached too few users). Wait time measured from Phoenix:
# answered questions took 11-28s after the 2026-12-04 cut-off fix, plus up to 5s
# before the poll sees the message — re-measure when the pipeline changes.
HOW_TO_HTML = """<p><b>How to use</b></p>
<ul>
<li>Ask your question in plain English.</li>
<li>I don't remember earlier messages yet — put your whole question in one message.</li>
<li>Lookups take ~10–30 seconds.</li>
<li>AI responses may be inaccurate. Please check the quoted policy.</li>
<li>Type <code>start</code> anytime to see this again.</li>
</ul>"""

# The start/help reply. A command gets no ack, so it carries the how-to itself —
# the same text the welcome showed before the how-to moved to the ack.
HELP_HTML = f"{WELCOME_HTML}\n\n<hr>\n\n{HOW_TO_HTML}"

# Sent by the poll thread the moment a message is seen — before routing, so it
# must read correctly whether the reply turns out to be an answer, a greeting,
# or an out-of-scope redirect.
ACK_HTML = (
    "<p><b>Got your message.</b><br>"
    "<i>Looking into it…</i></p>\n"
    + HOW_TO_HTML
)

# Shown when a backend (policy DB / models) is transiently unreachable.
# Editable: reword freely; it must stay valid Teams-limited HTML.
UNAVAILABLE_HTML = (
    "<p><b>⚠️ Policy service temporarily unavailable</b></p>"
    "<p>I can't reach the policy database right now. "
    "Please try again in a moment.</p>"
)


def render_unavailable() -> str:
    """Render the transient-infra-unavailable message."""
    return UNAVAILABLE_HTML


# Shown when the router classifies a message as off-topic (ROUTER-3). Editable: reword
# freely; must stay valid Teams-limited HTML.
OUT_OF_SCOPE_HTML = (
    "<p><b>I can only answer questions about company policies.</b></p>"
    "<p>Ask me about a policy and I'll find the relevant section and clause.</p>"
)

# Shown when the router can't read the message (gibberish / wrong keyboard layout). Editable.
UNINTELLIGIBLE_HTML = (
    "<p><b>I couldn't read that.</b></p>"
    "<p>It may have been typed with a different keyboard layout. "
    "Please retype your question.</p>"
)


def render_out_of_scope() -> str:
    """Render the out-of-scope redirect message."""
    return OUT_OF_SCOPE_HTML


def render_unintelligible() -> str:
    """Render the unintelligible-input retype prompt."""
    return UNINTELLIGIBLE_HTML


def render_answer(result: dict) -> str:
    """Render a successful ComplianceAnswer as Teams HTML.
    Each citation is rendered as a separate block: bold location + verbatim quote.
    Multiple citations are separated with <hr>.
    """
    citations = result.get("citations", [])

    if not citations:
        # Second line of defence. The bot escalates an uncited answer before it
        # gets here (grounding backstop in bot.py), so reaching this point means
        # that guard was bypassed. Returning the prose would violate CLAUDE.md's
        # "never answer without citing a retrieved chunk".
        raise ValueError("render_answer called with no citations")

    parts = []
    if len(citations) > 1:
        parts.append(f"<p>This is addressed in {len(citations)} policies:</p>")

    for i, c in enumerate(citations):
        if i > 0:
            parts.append("<hr>")

        doc = c.get("doc_title", "")
        section = c.get("section", "")
        clause = c.get("clause", "")
        clause_num = c.get("clause_number", "")
        quote = c.get("quote", "")

        # Location line: bold labels for Document / Section / Clause
        location_lines = []
        if doc:
            location_lines.append(f"<b>📄 {doc}</b>")
        if section:
            location_lines.append(f"<b>Section:</b> {section}")
        # If LLM mistakenly copied the number into the clause name, just show the number
        clause_is_just_number = clause and clause_num and clause.strip() == clause_num.strip()
        if clause_is_just_number:
            location_lines.append(f"<b>Clause {clause_num}</b>")
        elif clause and clause_num:
            location_lines.append(f"<b>Clause {clause_num}:</b> {clause}")
        elif clause:
            location_lines.append(f"<b>Clause:</b> {clause}")
        elif clause_num:
            location_lines.append(f"<b>Clause {clause_num}</b>")

        parts.append(f"<p>{'<br>'.join(location_lines)}</p>")

        if quote:
            # lead_in (rag/quotes.py): the line introducing the list this quote is an
            # item of, verbatim from the same source, so a fragment reads as a sentence.
            lead_in = c.get("lead_in")
            shown = f"{lead_in} {quote}" if lead_in else quote
            parts.append(f"<p><i>\"{shown}\"</i></p>")

    return "\n".join(parts)


def render_escalation(question: str) -> str:
    """Render the no-policy reply for every escalation outcome.

    Claims no forwarding: email escalation is not built (owner, 2026-12-09). Shows
    no reason: the model's escalation.reason is an internal note ("The user is
    asking…", "Source 1 mentions…"); it stays in the trace, not in the reply.
    """
    return (
        "<p><b>I couldn't find a policy that answers this.</b></p>"
        f"<p><b>Question:</b> {question}</p>"
        "<p>Try rephrasing your question, or contact the appropriate team directly.</p>"
    )


def render_error(question: str, error: str) -> str:
    """Render an error response."""
    return (
        "<p><b>Compliance lookup failed</b></p>"
        f"<p><b>Question:</b> {question}</p>"
        f"<p>{error}</p>"
        "<p>Please try again or contact the appropriate team directly.</p>"
    )


# --- Policy-list replies (docs/superpowers/specs/2026-12-09-policy-list-design.md) ---
# Built in code from the collection's titles: the model never writes a list.
# Editable: reword freely; it must stay valid Teams-limited HTML. Every inserted
# value is escaped -- titles contain "&", the topic comes from the model, and the
# URL goes inside an attribute.

# Last in every list reply.
ASK_SPECIFIC_HTML = "<p>Ask me a specific question and I'll quote the exact clause.</p>"

# The topic is the model's words; a long one is cut so the header stays one line.
_TOPIC_MAX_CHARS = 60


def _text(value: str) -> str:
    return html.escape(value, quote=False)


def _link_html(url: str) -> str:
    """The policies-page line, or nothing while POLICIES_PAGE_URL is blank."""
    if not url:
        return ""
    return (
        "<p>All company policies are published on the "
        f'<a href="{html.escape(url, quote=True)}">policies page</a>.</p>'
    )


def _topic_html(topic: str) -> str:
    topic = " ".join(topic.split())
    if len(topic) > _TOPIC_MAX_CHARS:
        topic = topic[: _TOPIC_MAX_CHARS - 1] + "…"
    return _text(topic)


def render_policy_location(url: str) -> str:
    """Where the policies are published."""
    return "<p><b>📚 Company policies</b></p>" + _link_html(url) + ASK_SPECIFIC_HTML


def render_policy_overview(groups: list[tuple[str, list[str]]], url: str) -> str:
    """Every policy, grouped by topic; the count is the number of names listed."""
    count = sum(len(names) for _, names in groups)
    parts = [f"<p><b>📚 Company policies ({count})</b></p>", _link_html(url)]
    for group, names in groups:
        parts.append(f"<p><b>{_text(group)}</b><br>{', '.join(_text(n) for n in names)}</p>")
    parts.append(ASK_SPECIFIC_HTML)
    return "".join(parts)


def render_policy_topic(topic: str, names: Sequence[str], url: str) -> str:
    """The policies most related to a topic, best first."""
    items = "".join(f"<li>{_text(name)}</li>" for name in names)
    return (
        f"<p><b>Policies most related to “{_topic_html(topic)}”:</b></p>"
        f"<ul>{items}</ul>" + _link_html(url) + ASK_SPECIFIC_HTML
    )


def render_policy_topic_empty(topic: str, url: str) -> str:
    """No policy cleared the search for a topic."""
    return (
        f"<p><b>I couldn't find policies on “{_topic_html(topic)}”.</b></p>"
        "<p>Ask me <i>which policies do you have?</i> to see them all.</p>"
        + _link_html(url) + ASK_SPECIFIC_HTML
    )
