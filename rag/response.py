"""Parse the agent's JSON output into the result dict the bot and eval read.

Handles code fences, embedded JSON, and falls back gracefully when
the agent returns plain text.
"""

import json
import re


def parse_agent_response(raw_response: str) -> dict:
    """Parse agent's JSON response. Handles code fences, embedded JSON, fallback."""
    raw = raw_response.strip()
    json_str = _extract_json(raw)

    if json_str:
        try:
            parsed = json.loads(json_str)
            citations = parsed.get("citations") or []
            return {
                "answer": answer_from_citations(citations),
                "citations": citations,
                "escalation": parsed.get("escalation", {"needed": False, "reason": ""}),
                "parse_success": True,
                "raw_response": raw,
            }
        except json.JSONDecodeError:
            pass

    return {
        "answer": raw,
        "citations": [],
        "escalation": {"needed": False, "reason": ""},
        "parse_success": False,
        "raw_response": raw,
    }


def answer_from_citations(citations: list) -> str:
    """The answer as text, built from what the model cited.

    Users see only the citations (channels/teams/renderer.py render_answer), so
    asking the model for a separate answer field doubled every quote and cut off
    the longest replies (plan 2026-12-04). Eval's answer_coverage still reads
    `answer`; this gives it the same sentences the old prompt asked for, from the
    citations alone. Entries that are not objects are skipped, never raised on:
    a parse that raises becomes a worker exception.
    """
    sentences = []
    for c in citations:
        if not isinstance(c, dict):
            continue
        number = str(c.get("clause_number") or "").strip()
        name = str(c.get("clause") or "").strip()
        if number and name and name != number:
            clause = f"Clause {number} ({name})"
        elif number:
            clause = f"Clause {number}"
        elif name:
            clause = f"Clause: {name}"
        else:
            clause = ""
        section = str(c.get("section") or "").strip()
        parts = [str(c.get("doc_title") or "").strip(), f"Section: {section}" if section else "", clause]
        location = ", ".join(p for p in parts if p)
        quote = str(c.get("quote") or "").strip()
        if location and quote:
            sentences.append(f"According to {location}: '{quote}'")
        elif location or quote:
            sentences.append(f"According to {location}." if location else f"'{quote}'")
    return " ".join(sentences)


def _extract_json(text: str) -> str | None:
    """Extract JSON object from text."""
    stripped = text.strip()
    if stripped.startswith("{"):
        return stripped

    fence_match = re.search(r"```(?:json)?\s*\n?(\{.*?\})\s*\n?```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)

    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
