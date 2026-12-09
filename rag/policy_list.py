"""Policy-list questions: "where are the policies?", "which policies do you have?",
"which policies cover X?" (docs/superpowers/specs/2026-12-09-policy-list-design.md).

A single temperature-0 LLM call, made after the router and only on in_scope
messages, decides whether a message asks for the policy documents themselves
rather than for what a policy says. The bot then builds the reply in code from
the collection's titles; the model never writes a list.

The check can only take a message away from the normal search when it is
confident: a fallback, a confidence under POLICY_LIST_CONFIDENCE_FLOOR, or a
topic with no subject all resolve to NONE (resolve_list), and any failure
answers normally. It uses exactly rag/router.py's shape -- one plain chat()
call, no JSON mode, structured output or tools -- because constrained decoding
is one of the five conditions of the Ollama crash on the shared host (CLAUDE.md
gotchas).
"""

import json
import logging
from enum import Enum

from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import BaseModel, ConfigDict, ValidationError

from config import settings
from rag.agent import get_llm
from rag.resilience import retry_transient
from rag.response import _extract_json  # the router's tolerant JSON extractor

logger = logging.getLogger(__name__)


class ListKind(str, Enum):
    NONE = "none"
    WHERE = "where"
    ALL = "all"
    TOPIC = "topic"


class ListCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ListKind
    topic: str = ""
    confidence: float
    fallback: bool = False  # True when set by the failure path, not the model


# Synthetic examples only: no real message and no eval question may appear here,
# or the replay gate (scripts/replay_list_check.py) would measure memorisation.
LIST_CHECK_PROMPT = """\
You read one message sent to a company's internal policy assistant. Decide whether it asks for the policy documents themselves (where they are, or which ones exist) rather than for what a policy says.

Kinds:
- "where": asks where or how to find, open, download or get policy documents: all of them, or one named policy.
  Examples: "Where are the policy documents kept?", "Is there a link to the policy library?", "How do I open the Travel Policy document?"
- "all": asks which policies exist, or for a list or overview of the policies, with no subject.
  Examples: "What policies does the company have?", "Give me an overview of our policies"
- "topic": asks which policies (plural) exist on a subject. Put that subject in "topic", in a few words.
  Examples: "Which policies are about remote work?" (topic "remote work"), "List the policies that cover vendors" (topic "vendors")
- "none": anything else. That includes: what a policy says, requires or allows; how to do something; a policy title on its own; "which policy covers ...?" about one policy; "do we have a policy on ...?"; how policies are reviewed, approved or enforced; lists of things that are not policies.
  Examples: "What does the travel policy say about upgrades?", "Can I use my own laptop for client work?", "Expense Policy", "Which policy covers working abroad?", "Do we have a policy on gifts?", "Who approves policy changes?", "Send me the list of approved vendors"

When unsure, choose "none".

Output EXACTLY one JSON object and nothing else:
{"kind": "none|where|all|topic", "topic": "<subject, or empty>", "confidence": <number 0..1>}
confidence is your certainty in the chosen kind; use a low value when the message is ambiguous."""

_FALLBACK = ListCheck(kind=ListKind.NONE, confidence=0.0, fallback=True)


def _parse_check(raw: str) -> ListCheck | None:
    """Parse the check's JSON output; None if unparseable or invalid.

    A null or missing topic is "" (only TOPIC needs one, and resolve_list turns a
    blank one into NONE). A topic that is not a string is invalid: it would be
    shown in the reply.
    """
    json_str = _extract_json(raw)
    if not json_str:
        return None
    try:
        data = json.loads(json_str)
        topic = data.get("topic")
        if topic is None:
            topic = ""
        if not isinstance(topic, str):
            return None
        return ListCheck(kind=data["kind"], topic=topic, confidence=float(data["confidence"]))
    except (json.JSONDecodeError, AttributeError, KeyError, ValueError, TypeError, ValidationError):
        return None


def check_list(text: str) -> ListCheck:
    """Check one message. Never raises; any failure or unparseable output -> NONE fallback."""
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=LIST_CHECK_PROMPT),
        ChatMessage(role=MessageRole.USER, content=text),
    ]
    try:
        llm = get_llm(settings.router_llm_model or None)
        response = retry_transient(lambda: llm.chat(messages))
        check = _parse_check(str(response.message.content))
        if check is None:
            logger.warning("list check output unparseable, answering normally")
            return _FALLBACK
        return check
    except Exception as exc:
        # A list-check problem must never cost the user the normal answer.
        logger.warning("list check failed, answering normally: %s", exc)
        return _FALLBACK


def resolve_list(check: ListCheck, floor: float) -> ListKind:
    """NONE unless the check is confident: a fallback, a confidence under `floor`,
    or a TOPIC with a blank subject all resolve to NONE (the normal answer)."""
    if check.fallback or check.confidence < floor:
        return ListKind.NONE
    if check.kind == ListKind.TOPIC and not check.topic.strip():
        return ListKind.NONE
    return check.kind
