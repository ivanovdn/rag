"""
Phoenix observability integration.

Initializes OpenTelemetry tracing to Phoenix for the entire application.
Must be called once at startup before any LlamaIndex or Ollama calls.

What gets traced automatically (via LlamaIndex instrumentor):
- The agent's one LLM call (FunctionAgent, tool-free — no tool-call loop)
- The pre-agent retrieval call (search_policies, via rag/search_first.py)
- Every LLM generation (prompt, response, tokens, latency)
- Every embedding call

What we trace manually (via custom spans):
- Hybrid search breakdown (vector score, BM25 score, RRF fusion)
- Retrieval confidence gate decisions
- Escalation events
- Citation validation results
"""

import logging
from collections.abc import Sequence

from config import settings

logger = logging.getLogger(__name__)

_initialized = False


def init_observability(endpoint: str | None = None) -> None:
    """
    Initialize Phoenix tracing. Safe to call multiple times (idempotent).

    `endpoint` defaults to the configured one. It exists so eval/run_experiment.py
    can keep traces on the same Phoenix its --phoenix-url writes the experiment to;
    without it, an experiment could land on one server and its spans on another
    with nothing reporting the split.

    There is deliberately no project override. Phoenix's run_experiment files task
    spans under its own per-experiment project and overrides whatever was
    registered here, so one would be inert where it was wanted — measured
    2026-10-02. PHOENIX_ENABLED=false still wins, so the kill switch keeps meaning
    what it says even when a caller passes an argument.

    Idempotent via a module-level flag, which means a SECOND call with a DIFFERENT
    endpoint is silently ignored — the first call wins. No entry point calls this
    twice today.

    Call this at the top of:
    - scripts/test_query.py
    - scripts/run_eval.py
    """
    global _initialized
    if _initialized:
        return

    if not settings.phoenix_enabled:
        logger.info("Phoenix observability disabled (PHOENIX_ENABLED=false)")
        _initialized = True
        return

    project = settings.phoenix_project_name
    target = endpoint or settings.phoenix_endpoint

    try:
        from phoenix.otel import register

        # Connect to Phoenix server and auto-instrument all OpenInference libraries
        register(endpoint=target, project_name=project, auto_instrument=True)

        logger.info(
            f"Phoenix observability initialized: endpoint={target}, project={project}"
        )
        _initialized = True

    except ImportError:
        logger.warning(
            "Phoenix packages not installed. Run: "
            "pip install arize-phoenix openinference-instrumentation-llama-index"
        )
        _initialized = True  # don't retry
    except Exception as e:
        logger.warning(f"Failed to initialize Phoenix: {e}. Continuing without observability.")
        _initialized = True


def get_tracer():
    """
    Get an OpenTelemetry tracer for manual span creation.

    Usage:
        tracer = get_tracer()
        with tracer.start_as_current_span("search_vectors") as span:
            span.set_attribute("query", query)
            span.set_attribute("vector_top_score", 0.87)
            # ... do work ...
    """
    from opentelemetry import trace

    if not settings.phoenix_enabled:
        return trace.get_tracer("noop")

    return trace.get_tracer("compliance-bot")


def record_infra_unavailable(failed_component: str, error_type: str, retries_attempted: int) -> None:
    """Emit a Phoenix span marking a transient backend-unavailable event.

    failed_component: "embeddings" | "qdrant" | "llm"
    Makes infra-down events filterable in Phoenix, distinct from content escalations.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("infra_unavailable") as span:
        span.set_attribute("infra_unavailable", True)
        span.set_attribute("failed_component", failed_component)
        span.set_attribute("error_type", error_type)
        span.set_attribute("retries_attempted", retries_attempted)


def record_classification(category: str, confidence: float, fallback: bool, message: str) -> None:
    """Emit a Phoenix span for a pre-retrieval classification decision.

    category: the resolved Category value acted on
              ("in_scope" | "greeting" | "out_of_scope" | "unintelligible").
    fallback: True when the safe default (IN_SCOPE) overrode the model or the classifier failed.
    message: the user's message text, recorded in full for audit (this is a compliance bot —
             every classification must be auditable against the message that produced it).
    Makes the classification distribution and safe-default fallback rate queryable in Phoenix.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("classification") as span:
        span.set_attribute("router_category", category)
        span.set_attribute("router_confidence", confidence)
        span.set_attribute("router_fallback", fallback)
        span.set_attribute("router_message", message)


def record_list_check(
    *,
    kind: str,
    model_kind: str,
    confidence: float,
    fallback: bool,
    topic: str,
    mode: str,
    policies: Sequence[str],
    outcome: str,
    served: bool,
    message: str,
    error: str = "",
) -> None:
    """Emit a Phoenix span for the policy-list check (spec 2026-12-09).

    kind: the resolved ListKind value acted on ("none" | "where" | "all" | "topic").
    model_kind: the kind the model gave. It differs from `kind` when a confidence under
                the floor, a topic while topic lists are off (they ship off:
                config.POLICY_LIST_TOPICS), or a blank topic turned it into none. Under
                the floor is a floor problem; a topic verdict on an ordinary question is
                a prompt problem, the one that kept topic lists off.
    fallback: True when the safe default (NONE) overrode the model, or the check failed.
    policies: the names the reply listed -- or, in watch mode, would have listed.
    outcome: the reply's outcome, "" when nothing would be sent; served says whether
             it was. error: why the check failed (a timeout, unparseable output) or
             why building the reply failed; "" when neither did.
    message: the user's message in full, as record_classification records it (audit).
    The watch week reads these spans: every message caught, and what it would have got.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("list_check") as span:
        span.set_attribute("list_check.kind", kind)
        span.set_attribute("list_check.model_kind", model_kind)
        span.set_attribute("list_check.confidence", confidence)
        span.set_attribute("list_check.fallback", fallback)
        span.set_attribute("list_check.topic", topic)
        span.set_attribute("list_check.mode", mode)
        span.set_attribute("list_check.policies", list(policies))
        span.set_attribute("list_check.policy_count", len(policies))
        span.set_attribute("list_check.outcome", outcome)
        span.set_attribute("list_check.served", served)
        span.set_attribute("list_check.error", error)
        span.set_attribute("list_check.message", message)


def record_floor_rejection(top_score: float, threshold: float) -> None:
    """Emit a Phoenix span for a search rejected by the relevance floor.

    Makes the rejection rate countable in production, which is how the threshold
    gets tuned and how a too-high floor is caught before users feel it.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("retrieval_floor_rejected") as span:
        span.set_attribute("retrieval.floor_rejected", True)
        span.set_attribute("retrieval.top_score", top_score)
        span.set_attribute("retrieval.floor_threshold", threshold)
