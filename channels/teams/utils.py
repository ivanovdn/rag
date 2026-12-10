"""Utility functions for Teams bot."""

import html
import re


def safe_get_nested(data: dict, *keys, default=""):
    """Safely navigate nested dictionaries."""
    current = data
    for key in keys:
        if isinstance(current, dict):
            current = current.get(key)
        else:
            return default
        if current is None:
            return default
    return current


def strip_html(text: str) -> str:
    """Remove HTML tags and decode HTML entities."""
    if not text:
        return ""
    clean = re.sub(r"<[^>]+>", "", text)
    clean = html.unescape(clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


# A link the renderer wrote: <a href="...">text</a>, the address attribute-escaped.
_LINK = re.compile(r'<a\b[^>]*?\bhref\s*=\s*"([^"]*)"[^>]*>(.*?)</a\s*>', re.IGNORECASE | re.DOTALL)


def html_to_text(text: str) -> str:
    """Teams HTML as plain text that keeps its line structure.

    For the Phoenix output column: strip_html flattens everything onto one line,
    which suits matching a command but makes a five-citation answer unreadable.
    A link keeps its address, as "text (address)": in a policy-list reply the
    address is what the user was sent.
    """
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>|</p>|<hr\s*/?>|</li>", "\n", text, flags=re.IGNORECASE)
    text = _LINK.sub(r"\2 (\1)", text)
    # Real tags only (a letter after `<` or `</`): the renderer does not escape
    # policy text, and a bare `< 5` in a quote is text in Teams, not a tag.
    text = html.unescape(re.sub(r"</?[A-Za-z][^>]*>", "", text))
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)
