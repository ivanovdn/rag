"""Policy-list questions: "where are the policies?", "which policies do you have?",
"which policies cover X?" (docs/superpowers/specs/2026-12-09-policy-list-design.md).

A single temperature-0 LLM call, made after the router and only on in_scope
messages, decides whether a message asks for the policy documents themselves
rather than for what a policy says. The bot then builds the reply in code from
the collection's titles; the model never writes a list.

Topic lists ship off (config.POLICY_LIST_TOPICS): "which policies cover X?" gets
the normal answer, and the topic search below runs only once they are turned on.

The check can only take a message away from the normal search when it is
confident: a fallback, a confidence under POLICY_LIST_CONFIDENCE_FLOOR, a topic
while topic lists are off, or a topic with no subject all resolve to NONE
(resolve_list), and any failure answers normally. It uses rag/router.py's
shape -- one plain chat() call, no JSON mode, structured output or tools --
because constrained decoding is one of the five conditions of the Ollama crash
on the shared host (CLAUDE.md gotchas).
Unlike the router, it makes one attempt under its own short timeout, as the
query rewrite does: it runs on every in_scope message, and its failure costs
nothing but the list reply.
"""

import json
import logging
from dataclasses import dataclass
from enum import Enum

from llama_index.core.llms import ChatMessage, MessageRole
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from pydantic import BaseModel, ConfigDict, ValidationError

import rag.tools.search_policies as sp  # module globals: never from-import them
from config import settings
from rag.agent import get_llm
from rag.observability import get_tracer
from rag.policy_catalog import display_name
from rag.response import _extract_json  # the router's tolerant JSON extractor
from rag.search_first import prefetch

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
    error: str = ""         # why the check failed (fallbacks only): a timeout, or what the output was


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


def _failed(error: str) -> ListCheck:
    """The failure path's result: NONE, the normal answer, with the reason kept."""
    return ListCheck(kind=ListKind.NONE, confidence=0.0, fallback=True, error=error)


# The check's own bound, like QUERY_REWRITE_TIMEOUT's: the main LLM timeout (300s
# remote) is sized for a full answer, and this output is ~25 tokens whose failure
# costs nothing -- the message is answered normally.
LIST_CHECK_TIMEOUT_S = 20


def _parse_check(raw: str) -> ListCheck | None:
    """Parse the check's JSON output; None if unparseable or invalid.

    A null or missing topic is "" (only TOPIC needs one, and resolve_list turns a
    blank one into NONE). A topic that is not a string is invalid: it would be
    shown in the reply. So is a confidence outside 0..1, or a boolean: the floor
    is the only guard between the model and a reply nobody asked for, and a
    percentage, NaN or Infinity would pass it (NaN compares False with anything).
    A numeric string such as "0.9" is read as its number, as the router reads it.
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
        if isinstance(data["confidence"], bool):
            return None
        confidence = float(data["confidence"])
        if not 0.0 <= confidence <= 1.0:
            return None
        return ListCheck(kind=data["kind"], topic=topic, confidence=confidence)
    except (json.JSONDecodeError, AttributeError, KeyError, ValueError, TypeError, OverflowError, ValidationError):
        return None


def check_list(text: str) -> ListCheck:
    """Check one message. Never raises; any failure or unparseable output -> NONE fallback."""
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=LIST_CHECK_PROMPT),
        ChatMessage(role=MessageRole.USER, content=text),
    ]
    try:
        # One bounded attempt, not retry_transient: retries would multiply the
        # bound, and a failed check only means the normal answer.
        llm = get_llm(settings.router_llm_model or None, timeout=LIST_CHECK_TIMEOUT_S)
        response = llm.chat(messages)
        raw = str(response.message.content)
        check = _parse_check(raw)
        if check is None:
            logger.warning("list check output unparseable, answering normally")
            return _failed(f"unparseable output: {raw[:80]!r}")
        return check
    except Exception as exc:
        # A list-check problem must never cost the user the normal answer.
        logger.warning("list check failed, answering normally: %s", exc)
        return _failed(f"{type(exc).__name__}: {exc}"[:200])


def resolve_list(check: ListCheck, floor: float) -> ListKind:
    """NONE unless the check is confident and its kind is served: a fallback, a
    confidence under `floor`, a TOPIC while topic lists are off (they ship off:
    config.POLICY_LIST_TOPICS), or a TOPIC with a blank subject all resolve to NONE
    (the normal answer)."""
    if check.fallback or check.confidence < floor:
        return ListKind.NONE
    if check.kind == ListKind.TOPIC and (not settings.policy_list_topics or not check.topic.strip()):
        return ListKind.NONE
    return check.kind


# --- "which policies cover X?": the topic search ------------------------------------

MAX_TOPIC_POLICIES = 8


@dataclass(frozen=True)
class TopicList:
    """What a topic reply lists.

    status is PrefetchResult's: "ok" | "no_match" | "unavailable". names are
    display names, best first. scores[i] is the best rerank score behind
    names[i], or None when the reranker did not score it (its fallback path);
    the replay prints them so POLICY_LIST_TOPIC_MIN_SCORE can be tuned.
    """

    status: str
    names: tuple[str, ...] = ()
    scores: tuple[float | None, ...] = ()


def topic_policies(question: str) -> TopicList:
    """The distinct policies among every reranked candidate for `question`.

    The user's message is searched verbatim, not the extracted topic: prefetch
    records that rewriting a question into keywords measurably hurts this
    retrieval stack. Every reranked candidate is kept (RERANKER_CANDIDATES), not
    the answer path's top RERANKER_TOP_N, and the policies come out best first,
    at most MAX_TOPIC_POLICIES -- the most related ones, not a complete list.

    POLICY_LIST_TOPIC_MIN_SCORE is the topic list's own floor, never
    RERANKER_MIN_SCORE, which the search has already applied to the top result.
    It applies only to candidates the reranker scored: the fallback path carries
    no score, and reading a missing one as 0 would turn a reranker outage into
    "no policies on that topic" (CLAUDE.md, "A relevance setting that never
    fires").

    Reads sp._last_search_results right after its own prefetch: the single-worker
    reset-then-read contract the answer path relies on.

    Runs inside a `topic_policies` span: in watch mode a caught topic question is
    searched twice, and this search's embed/search/rerank spans (the rerank span
    carries the scores POLICY_LIST_TOPIC_MIN_SCORE is tuned from) must not read
    as the answer's.
    """
    with get_tracer().start_as_current_span(
        "topic_policies",
        attributes={
            SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN.value,
            SpanAttributes.INPUT_VALUE: question,
        },
    ) as span:
        result = _search_topic(question)
        span.set_attribute("topic_policies.status", result.status)
        span.set_attribute("topic_policies.policy_count", len(result.names))
        return result


def _search_topic(question: str) -> TopicList:
    found = prefetch(question, rerank_top_n=settings.reranker_candidates)
    if found.status != "ok":
        return TopicList(found.status)

    names: list[str] = []
    scores: list[float | None] = []
    seen: set[str] = set()
    for entry in sp._last_search_results:
        scored = entry["reranked"]
        if scored and entry["rerank_score"] < settings.policy_list_topic_min_score:
            continue
        name = display_name(entry["doc_title"])
        if name.casefold() in seen:
            continue
        seen.add(name.casefold())
        names.append(name)
        scores.append(entry["rerank_score"] if scored else None)
        if len(names) == MAX_TOPIC_POLICIES:
            break

    if not names:
        return TopicList("no_match")
    return TopicList("ok", tuple(names), tuple(scores))
