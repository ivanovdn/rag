from config import settings
from rag.agent import SYSTEM_PROMPT, get_llm


def test_ollama_llm_gets_keep_alive_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    monkeypatch.setattr(settings, "ollama_keep_alive", "7m")
    llm = get_llm()
    assert llm.keep_alive == "7m"


def test_ollama_keep_alive_default_is_longer_than_ollama_default():
    # Ollama's own default is '5m'; ours must outlast a working-day gap.
    value = settings.ollama_keep_alive
    number = float(value[:-1])
    unit = value[-1]
    minutes = number * 60 if unit == "h" else number
    assert minutes >= 30


def test_ollama_llm_gets_num_ctx_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    # Distinctive value: neither the old hardcoded 8192 nor the 4096
    # default, so this can only pass if num_ctx truly flows from settings.
    monkeypatch.setattr(settings, "ollama_num_ctx", 12345)
    llm = get_llm()
    assert llm.additional_kwargs["num_ctx"] == 12345


def test_ollama_num_ctx_default_is_below_crash_threshold():
    # num_ctx >= 8192 is one of five conditions for the reproducible
    # MoE+CUDA crash documented in
    # docs/superpowers/specs/2026-09-17-ollama-moe-cuda-crash.md. The
    # upstream crash matrix proved only 4096 safe; this guard fails the
    # suite if the default is ever raised back past that boundary.
    # Bind to a local first (not `assert settings.ollama_num_ctx < 8192`
    # directly) so a failure's pytest introspection never reprs the whole
    # Settings object. Its three credentials are SecretStr and mask themselves
    # now (tests/unit/test_secrets_are_masked.py); this stays as the habit that
    # covers the next sensitive field someone adds as a plain str.
    value = settings.ollama_num_ctx
    assert value < 8192


def test_openai_like_disables_thinking(monkeypatch):
    # Qwen3 models think by default on vLLM. Measured cost: 294 reasoning
    # tokens and 34.5s for one 16-token router classification.
    monkeypatch.setattr(settings, "llm_backend", "openai-compatible")
    llm = get_llm()
    body = llm.additional_kwargs["extra_body"]
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    # Without is_function_calling_model=True the agent emits ReAct text
    # instead of tool calls — a silent, expensive failure (CLAUDE.md
    # gotchas table).
    assert llm.is_chat_model is True
    assert llm.is_function_calling_model is True
    # Proves the timeout fix landed: OpenAILike has no `request_timeout`
    # field and silently drops it, leaving the SDK's 60s default.
    # Bind first: `settings` is never a bare name inside an assert line in
    # this file. See tests/unit/test_secrets_are_masked.py for why, and for
    # what enforces it at the type level.
    request_timeout = float(settings.active_request_timeout)
    assert llm.timeout == request_timeout


def test_get_llm_builds_a_fresh_client_per_call(monkeypatch):
    # _run_rag runs each request in a new asyncio.run() loop. llama-index's Ollama
    # caches its httpx.AsyncClient on first use, and a pooled connection from a
    # closed loop raises "RuntimeError: Event loop is closed" on the next one
    # (reproduced 2026-09-16). A fresh client per call is what keeps that safe.
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    first = get_llm()
    # `_async_client` is a PrivateAttr populated lazily on first use, not at
    # construction -- two never-used clients both read `_async_client is
    # None` regardless of caching, which would make the check below a
    # no-op. Warming `first` here reproduces the real request sequence
    # (request 1 uses its client, then request 2 asks for one), which is
    # what makes that check meaningful. Do not delete this line as dead code.
    _ = first.async_client
    second = get_llm()
    assert second is not first
    # `is not` alone would still pass for `return _CACHED.model_copy()`: the
    # copy is a distinct object but carries `first`'s now-warm
    # `_async_client` over by reference, reintroducing the exact
    # dead-client-from-a-closed-loop bug. A genuinely fresh client has never
    # made a call, so this must be None.
    assert second._async_client is None


def test_the_request_budget_fits_in_the_context_window():
    """num_ctx is pinned at 4096 by the MoE+CUDA crash matrix, so the budget is
    fixed and has to be checked, not hoped for.

    Before this work the fixed overhead was 1883 tokens (1066 prompt + 817 of tool
    schemas) — 46% of the window — and num_predict 1024 exceeded the 956 tokens
    actually left at the largest observed prompt. The cap was nominal.

    FIXED_OVERHEAD_TOKENS is measured, not derived, so the char assertion below
    pins it to the prompt it was measured against: editing the prompt without
    re-measuring fails here instead of silently rotting the constant.
    """
    from rag.agent import FIXED_OVERHEAD_TOKENS, MAX_SOURCE_TOKENS, SYSTEM_PROMPT

    num_ctx = settings.ollama_num_ctx
    num_predict = settings.ollama_num_predict

    assert len(SYSTEM_PROMPT) == 2242, (
        "SYSTEM_PROMPT changed; re-measure FIXED_OVERHEAD_TOKENS with "
        "/api/chat num_predict=1 and update both numbers together"
    )
    assert FIXED_OVERHEAD_TOKENS + MAX_SOURCE_TOKENS + num_predict <= num_ctx


def test_the_system_prompt_names_no_tools():
    """The agent is tool-free (spec D2). A prompt that still orders a tool call
    would make the model attempt one that does not exist."""
    from rag.agent import SYSTEM_PROMPT

    for tool in ("search_policies", "get_section", "escalate_to_compliance"):
        assert tool not in SYSTEM_PROMPT


def test_the_agent_is_tool_free():
    """Spec D2. Measured: get_section and escalate_to_compliance were never
    invoked in production, and three controlled probes could not force a second
    retrieval step — once search returns usable sources the model stops.
    search_policies goes too because retrieval now runs before the agent.

    A re-added tool costs ~270-410 tokens of schema on EVERY request, so this
    guard is about the budget as much as the design.
    """
    from rag.agent import ALL_TOOLS

    assert ALL_TOOLS == []


def test_the_agent_run_is_bounded_by_agent_timeout():
    """Nothing bounded an agent run before: agent_timeout was declared, documented
    in .env.example, and consumed by nothing, so the only limit was the per-call
    Ollama request_timeout (300s remote) — under a 12s shutdown drain."""
    from rag.agent import build_agent

    wf = build_agent()
    # Bind first, same reason as elsewhere in this file: `settings` must
    # never appear bare inside an assert line (pytest would repr the whole
    # Settings object, including live secrets, on failure).
    agent_timeout = float(settings.agent_timeout)
    assert wf._timeout == agent_timeout


def test_the_dead_agent_settings_are_gone():
    """agent_max_iterations could never be wired: neither FunctionAgent nor
    ReActAgent has such a field. escalation_ticket_prefix had exactly one
    consumer, the deleted escalate tool."""
    # Bind first: `settings` as a bare hasattr() argument gets reprd by
    # pytest's assertion introspection on failure. See
    # tests/unit/test_secrets_are_masked.py.
    has_iterations = hasattr(settings, "agent_max_iterations")
    has_prefix = hasattr(settings, "escalation_ticket_prefix")
    assert not has_iterations
    assert not has_prefix


def test_ollama_llm_gets_num_predict_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    monkeypatch.setattr(settings, "ollama_num_predict", 1777)
    assert get_llm().additional_kwargs["num_predict"] == 1777


def test_the_num_predict_default_is_unchanged():
    """Production changes through .env only (plan 2026-12-04, Task 3). Reads the
    field's default, not the loaded settings: a checkout whose .env mirrors
    production (OLLAMA_NUM_PREDICT=1900) must not turn this red."""
    from config import Settings

    assert Settings.model_fields["ollama_num_predict"].default == 1024


def test_no_constrained_decoding_is_sent(monkeypatch):
    """Condition 2 of the MoE+CUDA crash (spec 2026-09-17 §2) is constrained
    decoding: tools, `format` or a JSON schema. The agent is tool-free; this pins
    that get_llm() adds no format either."""
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    llm = get_llm()
    assert "format" not in llm.additional_kwargs
    assert not getattr(llm, "json_mode", False)


def test_budget_check_rejects_a_reply_cap_that_does_not_fit():
    from rag.agent import FIXED_OVERHEAD_TOKENS, MAX_SOURCE_TOKENS, request_budget_ok

    room = 4096 - FIXED_OVERHEAD_TOKENS - MAX_SOURCE_TOKENS
    assert request_budget_ok(4096, room)
    assert not request_budget_ok(4096, room + 1)


def test_option_a_fits_the_budget():
    """Task 3 ships OLLAMA_NUM_PREDICT=1900 at 4096."""
    from rag.agent import request_budget_ok

    assert request_budget_ok(4096, 1900)


def test_identity_records_the_ollama_sizes(monkeypatch):
    from rag.run_identity import llm_options_identity

    monkeypatch.setattr(settings, "ollama_num_ctx", 4096)
    monkeypatch.setattr(settings, "ollama_num_predict", 1900)
    assert llm_options_identity() == {"ollama_num_ctx": "4096", "ollama_num_predict": "1900"}


def test_the_prompt_does_not_ask_for_an_answer_field():
    """Users see only the citations; the answer field doubled every quote and
    cut off the longest replies (plan 2026-12-04). rag.response builds it."""
    assert '"answer"' not in SYSTEM_PROMPT
    assert '"citations"' in SYSTEM_PROMPT and '"escalation"' in SYSTEM_PROMPT
