"""Show a list-item quote after the line that introduces its list.

The model often quotes one item of a list clause — "be aware, note, and report
potential risks in their respective domains;" — which reads as a fragment with
no subject once it is cut out of "Team Members are required to: ...". The fix is
computed here, in code, from the exact sources text the agent was given, rather
than asked of the model: a prompt rule would cost output tokens, would apply only
some of the time, and would change the system prompt (and so need an A/B run).

The lead-in is verbatim text from the same source as the quote; the only text
added is the " …" joiner when list lines are skipped. Anything that does not
match exactly gets no lead-in and renders as before.

Stdlib only on purpose: channels/teams/bot.py imports this at module top, and
init_observability() must run before anything loads llama-index.
"""

import re
from typing import NamedTuple


class SourceText(NamedTuple):
    doc_title: str
    clause_number: str
    clause: str
    text: str


# "[Source N] " at the start of the string or after a blank line — the separator
# rag.tools.search_policies.format_sources writes between sources.
_SOURCE_HEADER = re.compile(r"(?:^|\n\n)\[Source (\d+)\] ")
_CURLY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_MIN_QUOTE_CHARS = 15


def parse_sources(sources: str) -> dict[int, SourceText]:
    """Inverse of format_sources: {N: SourceText} for every "[Source N]" block.

    Pinned to format_sources by test_parse_sources_inverts_format_sources — change
    the two together.
    """
    if not isinstance(sources, str) or not sources:
        return {}
    parts = _SOURCE_HEADER.split(sources)
    parsed: dict[int, SourceText] = {}
    # parts = [preamble, "1", body1, "2", body2, ...]
    for number, body in zip(parts[1::2], parts[2::2]):
        head, sep, text = body.partition("\n---\n")
        if not sep:
            continue
        head_lines = head.split("\n")
        fields = {"Clause Number": "", "Clause Name": ""}
        for line in head_lines[1:]:
            key, _, value = line.partition(": ")
            if key in fields:
                fields[key] = value
        parsed[int(number)] = SourceText(
            doc_title=head_lines[0],
            clause_number=fields["Clause Number"],
            clause=fields["Clause Name"],
            text=text,
        )
    return parsed


def _normalise(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.translate(_CURLY))


def quote_lead_in(source: SourceText, quote: str) -> str:
    """The line introducing the list `quote` was taken from, or "" for none."""
    lines = [line.strip() for line in _normalise(source.text).splitlines() if line.strip()]
    quote_norm = _normalise(quote)
    quote_lines = [line for line in quote_norm.splitlines() if line.strip()]
    if not quote_lines:
        return ""
    q = quote_lines[0].strip().strip("'\"").strip()
    q = re.sub(r"^(?:…|\.\.\.)", "", q).strip()
    if len(q) < _MIN_QUOTE_CHARS:
        return ""

    # The quote's first line must start a source line (or, when the model joined
    # two list lines with a space, contain a whole one). A line that is not found
    # means the model trimmed or reworded it: no lead-in, rather than a guess. A
    # line found twice (the same item under two lists) could belong to either.
    matches = [
        k
        for k, line in enumerate(lines)
        if line.startswith(q) or (q.startswith(line) and len(line) >= _MIN_QUOTE_CHARS)
    ]
    if len(matches) != 1 or matches[0] == 0:  # not found, ambiguous, or the clause's first line
        return ""
    i = matches[0]

    j = next((k for k in range(i - 1, -1, -1) if lines[k].endswith(":")), None)
    if j is None:
        return ""
    # The parser keeps no bullet levels, so a chunk cannot say where a list nests or
    # ends. When lines sit between the stem and the quote, trust only a flat list that
    # is still open: an earlier ":" line means the stem may be a nested sublist (a
    # parent item would read as its exception), and a "." line means the list closed
    # (a following paragraph would read as one of its items).
    if i > j + 1 and (
        any(lines[k].endswith(":") for k in range(j))
        or any(lines[k].endswith(".") for k in range(j + 1, i))
    ):
        return ""

    stem = lines[j]
    if " | " in stem:  # a table row (ingest's _table_to_text), not a list introduction
        return ""
    if j == 0:
        # The renderer already shows "Clause 4.5: Team Members" above the quote. Strip
        # only that number and that name, and only whole: "72 hours" and "Staffing"
        # are policy words.
        if source.clause_number:
            stem = re.sub(rf"^{re.escape(source.clause_number)}\.?(?=\s)\s*", "", stem)
        clause = _normalise(source.clause).strip()
        if clause and stem.startswith(clause) and not stem[len(clause):len(clause) + 1].isalnum():
            stem = stem[len(clause):].lstrip(" :.")
    stem = re.split(r"(?<=[.;!?])\s+", stem)[-1].strip()
    if not stem or stem in quote_norm:
        return ""
    return stem if i == j + 1 else f"{stem} …"


def _key(value) -> str:
    return " ".join(str(value).split()).casefold()


def _names_this_source(citation: dict, source: SourceText) -> bool:
    """False when the citation's own doc_title or clause_number names a different
    source than its source_number does — a mislabelled number would otherwise borrow
    a lead-in from the wrong clause when both share an item's text."""
    for field, expected in (("doc_title", source.doc_title), ("clause_number", source.clause_number)):
        given = citation.get(field)
        if given not in (None, "") and _key(given) != _key(expected):
            return False
    return True


def add_lead_ins(result: dict, sources: str) -> dict:
    """Set citation["lead_in"] where quote_lead_in finds one. Mutates and returns `result`.

    Only the source the citation names is searched: a quote that is not in that
    source's text gets nothing, never another clause's lead-in.
    """
    citations = result.get("citations") if isinstance(result, dict) else None
    if not isinstance(citations, list):
        return result
    parsed: dict[int, SourceText] | None = None
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        # Only this function sets lead_in: one the model wrote would be rendered
        # inside the quote marks as if it were policy text.
        citation.pop("lead_in", None)
        quote = citation.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            continue
        # A non-bool int or an ASCII digit string names a source; anything else
        # (None, True, 1.0, inf, "١") does not — int(inf) would raise.
        number = citation.get("source_number")
        if isinstance(number, str) and re.fullmatch(r"[0-9]+", number):
            number = int(number)
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        if parsed is None:
            parsed = parse_sources(sources)
        source = parsed.get(number)
        if source is None or not _names_this_source(citation, source):
            continue
        lead_in = quote_lead_in(source, quote)
        if lead_in:
            citation["lead_in"] = lead_in
    return result
