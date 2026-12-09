from llama_index.core.agent.workflow import AgentWorkflow
from pydantic import BaseModel, Field

from config import settings

# ============================================================
# Response schema
# ============================================================


# AUTHORITATIVE CONTRACT: the JSON block inside SYSTEM_PROMPT.
# These models are never instantiated and never sent to the LLM — no
# response_format is set (it kills tool-call emission), and rag/response.py parses
# with plain dict.get. They are documentation of the same contract, kept here for
# readers. Change the prompt and these together, or they drift apart silently.
class Citation(BaseModel):
    source_number: int = Field(
        default=0, description="Matches [Source N] from search results"
    )
    doc_title: str = Field(
        description="Full document title exactly as shown in search results"
    )
    section: str = Field(description="Section name exactly as shown in search results")
    clause: str = Field(
        description="Clause name exactly as shown in search results (empty string if no clause)"
    )
    clause_number: str = Field(
        description="Clause number exactly as shown in search results, e.g. '4.7' (empty string if no clause)"
    )
    quote: str = Field(
        description="Exact quote from the policy text that answers the question. Copy verbatim, do not paraphrase."
    )


class Escalation(BaseModel):
    needed: bool = Field(
        description="True ONLY if none of the retrieved sources answers the question, or the question requires legal interpretation beyond policy text"
    )
    reason: str = Field(
        default="", description="Why escalation is needed. Empty string if not needed."
    )


class ComplianceAnswer(BaseModel):
    citations: list[Citation] = Field(
        description="One or more policy sources. Copy doc_title, section, clause, clause_number exactly from search results."
    )
    escalation: Escalation = Field(
        description="Set needed=true only if no relevant policy was found."
    )


# ============================================================
# Prompt builder
# ============================================================

# Re-measured 2026-12-09 for this 2242-char prompt: 571 - 44 = 527. The 44 is the
# median paired prompt delta, new prompt minus old, on the same 61 chatbot-test-v2
# questions (-44 on every one; Phoenix experiments 34 vs 37, see
# docs/superpowers/specs/2026-12-04-cut-off-answers-results.md). The 571 was
# measured for the old 2350-char prompt against a live qwen3.6 36B at num_ctx 4096
# via /api/chat with num_predict=1, reading prompt_eval_count:
#   that prompt            571 tokens   (the one before it: 1066)
#   tool schemas             0 tokens   (the previous three: 817)
#   fixed overhead         571 tokens   (previously 1883 — 46% of the window)
# Re-measure both constants below if you edit the prompt; the guard in
# tests/unit/test_llm_config.py pins them to its character count.
FIXED_OVERHEAD_TOKENS = 527
# Largest source payload observed in Phoenix: a 2091-token prompt on 2026-11-12
# minus FIXED_OVERHEAD_TOKENS (~1520), rounded up. Was 1300 (stale).
MAX_SOURCE_TOKENS = 1600


def request_budget_ok(num_ctx: int, num_predict: int) -> bool:
    """The largest observed prompt plus the reply cap must fit in the window.
    Ollama trims a prompt that does not, which would silently drop the system
    prompt or the sources."""
    return FIXED_OVERHEAD_TOKENS + MAX_SOURCE_TOKENS + num_predict <= num_ctx

SYSTEM_PROMPT = """\
You are an internal Compliance Policy Locator. You find the company policy that answers the user's question and show exactly where it is.

You are a POINTER, not an ADVISOR. The policy text IS the answer. Never interpret, explain, summarize, advise, or add reasoning of your own.

== SOURCES ==

The relevant policy sources are given in the user message under [Source N] headers. Read ALL of them before answering.
If none of them answers the question, set escalation.needed = true with a short reason, and leave citations empty. Never guess and never answer from your own knowledge.

== RULES ==

- Quote policy text VERBATIM from every source you cite. Never paraphrase.
- Cite EVERY source that addresses the question, not just the first. Each gets its own entry in citations with its own quote.
- Never cite a source that does not address the question.
- Never invent or assume a rule that is not written in the sources.
- Copy source_number, doc_title, section, clause and clause_number exactly as they appear in the source header. Use an empty string when there is no clause.
- If you are uncertain whether a source applies, escalate instead of guessing.

== ANSWER ==

The citations ARE the answer. The user sees each one as its document, section and clause, followed by its quote. Write no answer text of your own.

WRONG quote — advice, and not grounded in a source:
"You should not install software because it could pose a security risk. The IT team needs to approve all installations first."

WRONG quote — answered from general knowledge instead of the sources:
"Based on industry best practices, software installation should be controlled to prevent security vulnerabilities."

== OUTPUT ==

Reply with valid JSON only. No text before or after it.

{
  "citations": [
    {"source_number": 1, "doc_title": "exact title from the source header", "section": "exact section name", "clause": "exact clause name", "clause_number": "4.7", "quote": "verbatim text from the source"},
    {"source_number": 2, "doc_title": "second document title", "section": "exact section name", "clause": "exact clause name", "clause_number": "8.7", "quote": "verbatim text from the second source"}
  ],
  "escalation": {"needed": false, "reason": ""}
}"""


# ============================================================
# Agent builder
# ============================================================

# Empty by design (spec D2), not by oversight.
# Measured: get_section and escalate_to_compliance were never invoked in
# production. escalate lost to the JSON escalation.needed field — the model must
# emit it anyway, so the tool call is a wasted round-trip — and get_section lost
# to satisfaction: once search returns usable sources the model stops, and three
# controlled probes (explicit order, order moved to the prompt tail, gating
# condition stripped from its docstring) all failed to force a second retrieval
# step. search_policies is gone because retrieval now runs in rag/search_first.py
# before the agent is built.
# Re-adding a tool costs ~270-410 tokens of schema on every request and puts
# tool-calling back — one of the five conditions in the MoE+CUDA crash matrix.
ALL_TOOLS = []

# Qwen3-family models emit reasoning traces by default on vLLM/llama-server.
# Measured: 294 reasoning tokens and 34.5s to produce a 16-token router
# classification, versus 2.2s with thinking off. The tolerant JSON extractor
# still parses it, so this regresses silently — hence the explicit switch.
# The Ollama branch has its own native `thinking=False` argument.
_NO_THINKING_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


def get_llm(model: str | None = None, timeout: float | None = None):
    """Build a fresh LLM client. Deliberately NOT cached.

    _run_rag runs each request under its own asyncio.run() loop. llama-index's
    Ollama creates its httpx.AsyncClient once and reuses it, and a pooled
    connection from a closed loop fails on the next loop with
    "RuntimeError: Event loop is closed" (reproduced 2026-09-16) — which is not
    a transient error, so it would surface as a false content escalation.
    Construction is cheap (see scripts/bench_llm_construction.py). If a shared
    client is ever wanted, the worker thread must own one persistent event loop
    first.

    `timeout` overrides the request timeout for callers whose output is small
    and whose failure has a cheap fallback (the query rewrite). Such a call is
    also not retried by the OpenAI client: its default of 3 retries plus
    llama-index's own retry on timeouts would turn a 20s bound into ~80s on a
    hung server. Ollama's client does not retry, so it needs nothing.
    """
    bounded = timeout is not None
    timeout = float(timeout if bounded else settings.active_request_timeout)
    if settings.llm_backend == "openai-compatible":
        from llama_index.llms.openai_like import OpenAILike

        return OpenAILike(
            model=model or settings.openai_model,
            api_base=settings.openai_api_base,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            timeout=timeout,
            **({"max_retries": 0} if bounded else {}),
            is_chat_model=True,
            is_function_calling_model=True,
            additional_kwargs={"extra_body": _NO_THINKING_BODY},
        )
    else:
        from llama_index.llms.ollama import Ollama

        return Ollama(
            model=model or settings.llm_model,
            base_url=settings.active_ollama_url,
            request_timeout=timeout,
            temperature=settings.llm_temperature,
            thinking=False,
            keep_alive=settings.ollama_keep_alive,
            # context_window: pass the same pinned value so llama-index's
            # Ollama.get_context_window() has a value != -1 and never calls
            # self.client.show(model) — that call would otherwise hit
            # settings.active_ollama_url (172.20.0.22 in production) on
            # every build_agent(), including from tests. Does NOT change
            # num_ctx itself; still the one value the crash matrix proved
            # safe (see below).
            context_window=settings.ollama_num_ctx,
            # num_ctx: settings.ollama_num_ctx (4096) is the only value the
            # upstream crash matrix proved safe against the MoE+CUDA fault —
            # see docs/superpowers/specs/2026-09-17-ollama-moe-cuda-crash.md.
            # num_predict: settings.ollama_num_predict (1024 by default). It shares
            # num_ctx with the prompt -- request_budget_ok says whether a pair fits.
            additional_kwargs={"num_predict": settings.ollama_num_predict, "num_ctx": settings.ollama_num_ctx},
        )


def build_agent() -> AgentWorkflow:
    """Build the tool-free compliance agent.

    NOT a ReAct agent, despite what this docstring said until 2026-09-24:
    AgentWorkflow.from_tools_or_functions picks FunctionAgent when
    llm.metadata.is_function_calling_model is True, and llama-index's Ollama
    reports True. Production has always used native tool calls, never ReAct text.
    """
    llm = get_llm()
    agent = AgentWorkflow.from_tools_or_functions(
        tools_or_functions=ALL_TOOLS,
        llm=llm,
        system_prompt=SYSTEM_PROMPT,
        timeout=float(settings.agent_timeout),
        # Off: verbose=True prints ~20 [tick]/[run_agent_step] lines per question,
        # which buries the bot's own log — the WARNING lines an operator actually
        # needs (watermark holds, failed acks, force-advances) become unfindable
        # once 30 people are asking. The same detail is in Phoenix, structured and
        # searchable, which is where it belongs. Eval keeps its own verbose switch
        # (eval/agent_wrapper.py build_instrumented_agent) for debugging runs.
        verbose=False,
    )
    return agent
