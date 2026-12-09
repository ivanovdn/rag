# Cut-off Answers and Request Tracing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** No answer is cut off by the reply cap, and every question's root trace in Phoenix shows its status, input, output and metadata.

**Architecture:** Two parts on branch `fix/cut-off-and-tracing`.

- **Part 1 (Tasks 1–3) — merged and deployed first:**
  - Task 1 turns the hard-coded reply cap into the `OLLAMA_NUM_PREDICT` setting and stamps it on traces.
  - Task 2 fills the root `compliance_request` span's Phoenix columns: status, input, output, metadata, session and user.
  - Task 3 deploys both and raises the cap to 1900 through `.env` ("option A"). That stays inside the 4096 window the crash spec proved safe.
- **Part 2 (Tasks 4–7) — option C, evaluated before it ships:**
  - The model stops writing the `answer` field. Users never see it, and it is the biggest part of every reply.
  - Code builds `answer` from the citations instead, because the bot, eval and feedback still read it.
  - Task 6 runs an A/B eval of the old prompt against the new one. C ships only if its pre-registered rule passes.
- **Option B is dropped.** It was raising `num_ctx` to 8192. It comes back only if A and C together still leave cut-offs.

**Tech Stack:** pydantic-settings (`config.py`), llama-index `Ollama` (`rag/agent.py`), OpenTelemetry + OpenInference semantic conventions (`channels/teams/bot.py`), Phoenix (traces, experiments, GraphQL at `http://172.20.1.10:6006/graphql`), the VM eval container (SETUP.md Step 11).

**Spec:** No separate spec; the evidence is below. The authority on the crash is `docs/superpowers/specs/2026-09-17-ollama-moe-cuda-crash.md` (§2 conditions, §9 the failed re-raise to 8192). This plan supersedes the draft `2026-11-12-cut-off-answers.md`, which was never committed. Its option B soak is dropped.

## Evidence (measured 2026-11-12, updated 2026-12-04)

- **4 of 50 questions since 2026-11-01 were cut off at exactly 1024 completion tokens.** They are traces `f8a42c9d`, `a58fc5d8` and `7f32ed2b` (11-12) and the 11-13 question "як перевірити нового постачальника". All four stopped mid-JSON and became `escalated_parse_failure`.
  - A fifth reply, "what company policies mention communication" (11-25), finished at **1012**.
- **Token use, 62 agent calls since 2026-10-14:**
  - completion: median 212, p95 796, max 1024;
  - prompt: median 1508, max 2091.
- **`MAX_SOURCE_TOKENS = 1300` is stale.** Sources run to about 1520: a 2091-token prompt minus the 571-token fixed overhead.
- **Budget at `num_ctx` 4096:**
  - 571 + 1600 (sources) + 1900 (reply) = 4071, which fits;
  - 1024 is the cap today.
- **The `answer` field is never shown.**
  - `render_answer` (`channels/teams/renderer.py:70`) renders only the citations, each with its location and quote. The `SYSTEM_PROMPT` asks for the same quotes twice: once in `answer`, once in each citation.
  - Across 32 cited replies, `answer` was a median **39%** of the output characters (range 29–47%).
  - In the four cut-offs it took **42–55%** of what was written before the cap.
- **The 4096 window stays.** The crash spec's §9 re-raise to 8192 crashed intermittently in production after 8 clean probe passes. Nothing in this plan raises `num_ctx`.
- **Phoenix, 2026-12-04:** every `compliance_request` root span shows status UNSET and empty input, output and metadata. The question is in a custom attribute, `compliance_request.question`, which Phoenix doesn't display as input.

## Global Constraints

- **Defaults don't change.** `config.py` keeps `ollama_num_ctx = 4096`, and the new `ollama_num_predict` defaults to `1024`. Production changes only through `.env`.
- **`num_ctx` stays 4096 everywhere.** No step in this plan sets `OLLAMA_NUM_CTX`.
- **Standing rules:**
  - `temperature` 0.0;
  - exactly one worker thread;
  - never cache the LLM client;
  - no new dependencies.
- **Imports at the top of the module.** The one exception is `channels/teams/bot.py`'s existing, commented, function-local "observability-first" imports; new code there follows the same pattern.
- **Tests never touch the network or 172.20.0.22.** Use the in-memory span exporter and mocked sends that `tests/unit/test_request_span.py` already uses.
- **VM commands are run by the user, one at a time, never in loops.** Merges and pushes are the user's.
- **No tester names in docs, commits or output.** Exception, by the owner's decision of 2026-12-04: the root span's `user.id` carries the sender's Teams display name. The same names are already in `feedback.jsonl`, and Phoenix is on the company network.
- **Measurement runs never write to the production Phoenix project:**
  - eval experiments get their own project automatically;
  - `test_query.py` runs pass `-e PHOENIX_PROJECT_NAME=compliance-bot-measure`.
- **No hand-rolled `curl /api/chat` probes** (crash spec §9). Measurements use the real agent path.
- **Don't commit** `eval/datasets/*.json` or `policies/`; both are gitignored.
- **`answer` stays in the result dict.** `_run_rag`, eval's `e2e_task` and `feedback.jsonl` all read it. After Task 4 it is built in code and is never model text, except on a failed parse, where it is still the raw reply, as today.

## Review Focus

1. **Policy text with `&`, quotes or `<`.** The Phoenix output column must show the text as the user read it in Teams, not `&amp;` or `&quot;`. Test: `test_html_to_text_unescapes_entities_and_keeps_line_breaks` (Task 2).
2. **`ROUTER_ENABLED=false`, the kill switch.** The metadata must still be valid JSON, without router keys, and the span must still get a status. Test: `test_metadata_without_the_router_has_no_router_keys` (Task 2).
3. **An exception inside `_answer`**, for example from the renderer or the Graph client. Its status must be ERROR, not UNSET or OK. Test: `test_an_exception_marks_the_root_span_as_an_error` (Task 2). It passes from the start, because `start_as_current_span` already records exceptions; it is a guard against a later explicit `set_status(OK)` running first.
4. **A model reply whose `citations` is `null`, or contains a string instead of an object.** Building `answer` must not raise inside the parse, because that would turn every such reply into a worker exception. Test: `test_answer_building_skips_malformed_citations` (Task 4).
5. **A `.env` cap that doesn't fit the window.** For example, `OLLAMA_NUM_PREDICT=4000` at 4096. That would trade a cut-off for silent prompt truncation. Test: `test_the_banner_warns_when_the_reply_cap_does_not_fit_the_window` (Task 1).

---

## Part 1 — reply cap and request tracing

### Task 1: `OLLAMA_NUM_PREDICT` setting, a budget that tracks it, identity stamps

**Files:**
- Modify: `config.py:58` (after `ollama_num_ctx`)
- Modify: `rag/agent.py:67-69` (`MAX_SOURCE_TOKENS`) and `rag/agent.py:192-198` (the Ollama branch's comment and `additional_kwargs`)
- Modify: `rag/run_identity.py` (new `llm_options_identity()` after `rewrite_identity`)
- Modify: `channels/teams/bot.py`:
  - `_startup_identity`, ~line 213: the budget warning;
  - `_identity_attributes`, ~line 762: the identity spread.
- Modify: `eval/run_experiment.py`, ~line 498 and ~510: the identity spread
- Modify: `.env.example`, after line 17 (`OLLAMA_NUM_CTX=4096`)
- Test: `tests/unit/test_llm_config.py`, `tests/unit/test_build_identity.py`

**Interfaces:**
- Produces:
  - `settings.ollama_num_predict: int`;
  - `rag.agent.request_budget_ok(num_ctx: int, num_predict: int) -> bool`;
  - `rag.run_identity.llm_options_identity() -> dict[str, str]`, with keys `ollama_num_ctx` and `ollama_num_predict`;
  - span attributes `identity.ollama_num_ctx` and `identity.ollama_num_predict`.

- [ ] **Step 1: Write the failing tests.** Append to `tests/unit/test_llm_config.py`:

```python
def test_ollama_llm_gets_num_predict_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    monkeypatch.setattr(settings, "ollama_num_predict", 1777)
    assert get_llm().additional_kwargs["num_predict"] == 1777


def test_the_num_predict_default_is_unchanged():
    """Production changes through .env only (plan 2026-12-04, Task 3)."""
    assert settings.ollama_num_predict == 1024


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
```

In `test_the_request_budget_fits_in_the_context_window` (line 105), replace `num_predict = 1024` with `num_predict = settings.ollama_num_predict`.

Append to `tests/unit/test_build_identity.py`:

```python
def test_the_banner_warns_when_the_reply_cap_does_not_fit_the_window(ollama, tags, monkeypatch):
    monkeypatch.setattr(bot.settings, "ollama_num_ctx", 4096)
    monkeypatch.setattr(bot.settings, "ollama_num_predict", 4000)

    lines = bot._identity_lines()

    assert any(line.startswith("WARNING: OLLAMA_NUM_PREDICT=4000") for line in lines), lines


def test_the_banner_is_quiet_about_a_budget_that_fits(ollama, tags, monkeypatch):
    monkeypatch.setattr(bot.settings, "ollama_num_ctx", 4096)
    monkeypatch.setattr(bot.settings, "ollama_num_predict", 1900)

    assert not any("OLLAMA_NUM_PREDICT" in line for line in bot._identity_lines())
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_llm_config.py tests/unit/test_build_identity.py -q`

Expected:
- **Fail with `AttributeError`** (`ollama_num_predict`, `request_budget_ok` or `llm_options_identity` is missing):
  - `test_ollama_llm_gets_num_predict_from_settings`, `test_the_num_predict_default_is_unchanged`, `test_budget_check_rejects…`, `test_option_a_fits_the_budget`, `test_identity_records…` and `test_the_request_budget_fits…`;
  - both banner tests, because their `monkeypatch.setattr` of a missing attribute raises.
- **Pass already:** `test_no_constrained_decoding_is_sent`. It guards the current state.

- [ ] **Step 3: Implement**

**`config.py`**, after `ollama_num_ctx: int = 4096`:

```python
    # Cap on reply tokens (Ollama num_predict). The prompt and the reply share
    # num_ctx, so the largest prompt plus this must fit inside it --
    # rag.agent.request_budget_ok, checked in the startup banner. 1024 cut off 4
    # broad answers in November (plan docs/superpowers/plans/2026-12-04-cut-off-and-tracing.md).
    ollama_num_predict: int = 1024
```

**`rag/agent.py`:**

- Replace the two `MAX_SOURCE_TOKENS` lines:

  ```python
  # Largest source payload observed in Phoenix: a 2091-token prompt on 2026-11-12
  # minus FIXED_OVERHEAD_TOKENS (~1520), rounded up. Was 1300 (stale).
  MAX_SOURCE_TOKENS = 1600


  def request_budget_ok(num_ctx: int, num_predict: int) -> bool:
      """The largest observed prompt plus the reply cap must fit in the window.
      Ollama trims a prompt that does not, which would silently drop the system
      prompt or the sources."""
      return FIXED_OVERHEAD_TOKENS + MAX_SOURCE_TOKENS + num_predict <= num_ctx
  ```

- In `get_llm()`'s Ollama branch, replace the three `num_predict=1024 …` comment lines and the `additional_kwargs` line:

  ```python
              # num_predict: settings.ollama_num_predict (1024 by default). It shares
              # num_ctx with the prompt -- request_budget_ok says whether a pair fits.
              additional_kwargs={"num_predict": settings.ollama_num_predict, "num_ctx": settings.ollama_num_ctx},
  ```

**`rag/run_identity.py`**, after `rewrite_identity`. `settings` is already imported.

```python
def llm_options_identity() -> dict[str, str]:
    """The Ollama window and reply cap that served a request, so a trace or an
    experiment says which configuration it ran under (plan 2026-12-04)."""
    return {
        "ollama_num_ctx": str(settings.ollama_num_ctx),
        "ollama_num_predict": str(settings.ollama_num_predict),
    }
```

**`channels/teams/bot.py` `_startup_identity`:**
- Place this immediately before `url = settings.active_ollama_url`, that is, after the openai-compatible early return. The cap is an Ollama option.
- It must come before the digest read, whose failure path returns early.

```python
    from rag.agent import request_budget_ok  # deferred: observability-first, like _answer's

    if not request_budget_ok(settings.ollama_num_ctx, settings.ollama_num_predict):
        lines.append(
            f"WARNING: OLLAMA_NUM_PREDICT={settings.ollama_num_predict} does not fit beside the "
            f"largest observed prompt in OLLAMA_NUM_CTX={settings.ollama_num_ctx}; long prompts "
            "will be trimmed by Ollama"
        )
```

**`channels/teams/bot.py` `_identity_attributes`:**
- Add `llm_options_identity,` as the first name in the deferred `from rag.run_identity import (...)` list, which is alphabetical.
- Add after the `rewrite_identity()` spread:

```python
            **{f"identity.{k}": v for k, v in llm_options_identity().items()},
```

**`eval/run_experiment.py`:**
- Change `from rag.run_identity import reranker_identity, rewrite_identity` to `from rag.run_identity import llm_options_identity, reranker_identity, rewrite_identity`.
- In `infra_meta`, add `**llm_options_identity(),` on the line after `**rewrite_identity(),`.

**`.env.example`**, after `OLLAMA_NUM_CTX=4096`:

```bash
# Reply cap (tokens). Must fit beside the prompt in OLLAMA_NUM_CTX; the startup banner warns if not.
OLLAMA_NUM_PREDICT=1024
```

- [ ] **Step 4: Run the tests to verify they pass, then the whole suite**

Run: `.venv/bin/python -m pytest tests/unit/test_llm_config.py tests/unit/test_build_identity.py -q && .venv/bin/python -m pytest -q -p no:warnings`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add config.py rag/agent.py rag/run_identity.py channels/teams/bot.py eval/run_experiment.py .env.example tests/unit/test_llm_config.py tests/unit/test_build_identity.py
git commit -m "feat(llm): OLLAMA_NUM_PREDICT setting, budget warning at startup, ollama sizes on identity"
```

---

### Task 2: The root span fills Phoenix's columns

Phoenix's trace list reads these from the OpenInference conventions on the root span:
- status from the OTel span status;
- `input.value` / `input.mime_type`;
- `output.value` / `output.mime_type`;
- `metadata`, a JSON string;
- `session.id` and `user.id`, which the Sessions view groups by.

**Files:**
- Modify: `channels/teams/utils.py` (new `html_to_text`)
- Modify: `channels/teams/bot.py`:
  - imports from utils (line 18);
  - a new module-level `_FAILED_OUTCOMES` and `_finish_request_span`;
  - a new `TeamsBot._reply` method;
  - `_answer` (lines 781–924).
- Modify: `tests/unit/test_bot_search_first.py:150-155`: the fake `_Span` gains `set_status`.
- Test: `tests/unit/test_teams_utils.py`, `tests/unit/test_request_span.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces:
  - `channels.teams.utils.html_to_text(text: str) -> str`;
  - `channels.teams.bot._FAILED_OUTCOMES: frozenset[str]`, which Task 4 edits;
  - `channels.teams.bot._finish_request_span(span, meta: dict, outcome: str, html: str, delivered: bool) -> None`;
  - `TeamsBot._reply(self, span, meta, chat_id, outcome, html, log, retry=False) -> bool`.
- Root span attributes:
  - `input.value` = the question;
  - `input.mime_type` = `text/plain`;
  - `session.id` = the chat id;
  - `user.id` = the sender's display name;
  - `output.value` = the reply as text, without the rating prompt;
  - `output.mime_type` = `text/plain`;
  - `metadata` = JSON with keys:
    - `outcome`, `delivered`, `queue_wait_ms` and `build` (always);
    - `router_category` and `router_confidence` (when the router ran);
    - `citations` (on the RAG reply path).
  - Status:
    - **ERROR**, with the outcome as its description, for outcomes in `_FAILED_OUTCOMES`;
    - **ERROR** "reply not delivered" when the send failed;
    - **OK** otherwise.
- Kept unchanged: `compliance_request.question`, `compliance_request.outcome`, `compliance_request.queue_wait_ms` and the `identity.*` attributes, because existing Phoenix filters use them.

- [ ] **Step 1: Write the failing tests.**

Append to `tests/unit/test_teams_utils.py`, and add `html_to_text` to its import line:

```python
def test_html_to_text_unescapes_entities_and_keeps_line_breaks():
    html = (
        '<p><b>📄 Acceptable Use Policy</b><br><b>Section:</b> Software &amp; Licences</p>\n'
        '<p><i>"Only IT may install &quot;approved&quot; software."</i></p><hr>'
        "<p>Second</p>"
    )
    assert html_to_text(html) == (
        "📄 Acceptable Use Policy\n"
        "Section: Software & Licences\n"
        '"Only IT may install "approved" software."\n'
        "Second"
    )


def test_html_to_text_of_nothing_is_empty():
    assert html_to_text("") == ""
```

In `tests/unit/test_request_span.py`:
- Add `import json` to the imports, and `from opentelemetry.trace import StatusCode`.
- Replace the last three lines of `test_outcome_attribute_set_on_greeting_path`, the comment and the two `not in` asserts, with nothing. The new session test below supersedes them.
- Append:

```python
# --- Phoenix columns: input, output, metadata, session, status ------------------


def _root(exporter):
    return next(s for s in exporter.get_finished_spans() if s.name == "compliance_request")


def _greet(monkeypatch):
    monkeypatch.setattr(bot_mod.settings, "router_enabled", True)
    monkeypatch.setattr(
        router_mod, "classify_message",
        lambda text: RouterDecision(category=Category.GREETING, confidence=0.95),
    )


def _rag_returns(monkeypatch, result):
    monkeypatch.setattr(bot_mod.settings, "router_enabled", False)
    monkeypatch.setattr(bot_mod, "_run_rag", lambda q: result)


_CITED = {
    "answer": "According to AUP: 'Only IT installs software.'",
    "citations": [{"doc_title": "AUP", "section": "Software", "clause": "", "clause_number": "4.7",
                   "quote": "Only IT installs software."}],
    "escalation": {"needed": False},
}


def test_root_span_records_the_question_as_its_input(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    _greet(monkeypatch)

    teams_bot._answer("chat1", "hello", "Ann")

    attrs = _root(exporter).attributes
    assert attrs["input.value"] == "hello"
    assert attrs["input.mime_type"] == "text/plain"


def test_root_span_groups_by_chat_and_names_the_sender(monkeypatch, request_span_tracer, teams_bot):
    """Owner's decision 2026-12-04: names are already in feedback.jsonl and Phoenix
    is internal, so a person's questions are grouped in the Sessions view."""
    _tracer, exporter = request_span_tracer
    _greet(monkeypatch)

    teams_bot._answer("chat1", "hello", "Ann")

    attrs = _root(exporter).attributes
    assert attrs["session.id"] == "chat1"
    assert attrs["user.id"] == "Ann"


def test_root_span_output_is_the_reply_without_the_rating_prompt(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    _rag_returns(monkeypatch, _CITED)

    teams_bot._answer("chat1", "Can I install software?", "Ann")

    output = _root(exporter).attributes["output.value"]
    assert "📄 AUP" in output
    assert '"Only IT installs software."' in output
    assert "Was this helpful" in teams_bot._sent[0]  # the user did get the prompt...
    assert "Was this helpful" not in output           # ...but the output column does not show it


def test_root_span_status_is_ok_for_an_answer(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    _rag_returns(monkeypatch, _CITED)

    teams_bot._answer("chat1", "Can I install software?", "Ann")

    assert _root(exporter).status.status_code == StatusCode.OK


@pytest.mark.parametrize(
    "result, status, description",
    [
        ({"status": "unavailable"}, StatusCode.ERROR, "unavailable"),
        ({"answer": "{trunc", "citations": [], "escalation": {"needed": False}, "parse_success": False},
         StatusCode.ERROR, "escalated_parse_failure"),
        ({"answer": "prose", "citations": [], "escalation": {"needed": False}, "parse_success": True},
         StatusCode.ERROR, "escalated_ungrounded"),
        ({"answer": "", "citations": [], "escalation": {"needed": True, "reason": "No policy."}},
         StatusCode.OK, None),
    ],
    ids=["unavailable", "parse_failure", "ungrounded", "escalated_by_model"],
)
def test_root_span_status_follows_the_outcome(monkeypatch, request_span_tracer, teams_bot,
                                              result, status, description):
    """A model's own escalation is the bot working as designed (OK). The other three
    mean the user did not get what the bot is for."""
    _tracer, exporter = request_span_tracer
    _rag_returns(monkeypatch, result)

    teams_bot._answer("chat1", "Can I install software?", "Ann")

    span = _root(exporter)
    assert span.status.status_code == status
    assert span.status.description == description


def test_root_span_status_is_error_when_the_reply_is_not_delivered(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    _rag_returns(monkeypatch, _CITED)
    monkeypatch.setattr(teams_bot, "_send_message", lambda chat_id, text, content_type="html", retry=False: False)

    assert teams_bot._answer("chat1", "Can I install software?", "Ann") is False

    span = _root(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "reply not delivered"
    assert json.loads(span.attributes["metadata"])["delivered"] is False
    assert "📄 AUP" in span.attributes["output.value"]  # what we tried to say is still visible


def test_root_span_metadata_carries_outcome_router_and_citations(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    monkeypatch.setattr(bot_mod.settings, "router_enabled", True)
    monkeypatch.setattr(
        router_mod, "classify_message",
        lambda text: RouterDecision(category=Category.IN_SCOPE, confidence=0.91),
    )
    monkeypatch.setattr(bot_mod, "_run_rag", lambda q: _CITED)
    monkeypatch.setattr(bot_mod.settings, "git_commit", "abc1234")

    teams_bot._answer("chat1", "Can I install software?", "Ann")

    meta = json.loads(_root(exporter).attributes["metadata"])
    assert meta == {
        "queue_wait_ms": 0,
        "build": "abc1234",
        "router_category": "in_scope",
        "router_confidence": 0.91,
        "citations": 1,
        "outcome": "answered",
        "delivered": True,
    }


def test_metadata_without_the_router_has_no_router_keys(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    _rag_returns(monkeypatch, _CITED)

    teams_bot._answer("chat1", "Can I install software?", "Ann")

    meta = json.loads(_root(exporter).attributes["metadata"])
    assert "router_category" not in meta and "router_confidence" not in meta
    assert meta["outcome"] == "answered"


def test_an_exception_marks_the_root_span_as_an_error(monkeypatch, request_span_tracer, teams_bot):
    """Passes before this task: start_as_current_span records the exception. It guards
    against a set_status(OK) that would run first and make the ERROR a no-op."""
    _tracer, exporter = request_span_tracer
    monkeypatch.setattr(bot_mod.settings, "router_enabled", False)

    def boom(q):
        raise RuntimeError("renderer blew up")

    monkeypatch.setattr(bot_mod, "_run_rag", boom)

    with pytest.raises(RuntimeError):
        teams_bot._answer("chat1", "Can I install software?", "Ann")

    assert _root(exporter).status.status_code == StatusCode.ERROR
```

In `tests/unit/test_bot_search_first.py`, give the fake `_Span` (line 150) a `set_status`, so it keeps working once `_answer` sets a status:

```python
        def set_status(self, status):
            self.status = status
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_teams_utils.py tests/unit/test_request_span.py -q`
Expected:
- **Fail:** the two `html_to_text` tests (`ImportError`), and every new root-span test (`KeyError: 'input.value'`, `'session.id'`, `'output.value'`, `'metadata'`, or the status is `UNSET`).
- **Fail:** all four parametrized status cases, `escalated_by_model` included. The status is UNSET today, which is neither OK nor ERROR.
- **Pass already:** `test_an_exception_marks_the_root_span_as_an_error`.
- **Unaffected:** the existing nesting, queue-wait and outcome tests stay green.

- [ ] **Step 3: Implement**

**`channels/teams/utils.py`**, after `strip_html`:

```python
def html_to_text(text: str) -> str:
    """Teams HTML as plain text that keeps its line structure.

    For the Phoenix output column: strip_html flattens everything onto one line,
    which suits matching a rating but makes a five-citation answer unreadable.
    """
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>|</p>|<hr\s*/?>|</li>", "\n", text, flags=re.IGNORECASE)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)
```

**`channels/teams/bot.py`:**

- Line 18 becomes `from channels.teams.utils import html_to_text, safe_get_nested, strip_html`.
- Add, after `_identity_lines()` (module level):

```python
# Outcomes where the user did not get what the bot is for: an outage, an answer
# that could not be read, or one that cited nothing. A model's own escalation is
# not here -- that is the bot working as designed.
_FAILED_OUTCOMES = frozenset({"unavailable", "escalated_parse_failure", "escalated_ungrounded", "error"})


def _finish_request_span(span, meta: dict, outcome: str, html: str, delivered: bool) -> None:
    """Fill the root span's Phoenix columns: output, metadata, status.

    output is the reply as the user read it, without the rating prompt appended
    to it. Called after the send, so `delivered` is known. Never called on an
    exception: start_as_current_span marks those ERROR itself, and an OK set
    here first would make that ERROR a no-op (OTel treats OK as final).
    """
    from openinference.semconv.trace import OpenInferenceMimeTypeValues, SpanAttributes  # deferred: observability-first, like _answer's
    from opentelemetry.trace import Status, StatusCode

    span.set_attribute(SpanAttributes.OUTPUT_VALUE, html_to_text(html))
    span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, OpenInferenceMimeTypeValues.TEXT.value)
    span.set_attribute(SpanAttributes.METADATA, json.dumps({**meta, "outcome": outcome, "delivered": delivered}))
    if not delivered:
        span.set_status(Status(StatusCode.ERROR, "reply not delivered"))
    elif outcome in _FAILED_OUTCOMES:
        span.set_status(Status(StatusCode.ERROR, outcome))
    else:
        span.set_status(Status(StatusCode.OK))
```

- Add the method to `TeamsBot`, just before `_answer`:

```python
    def _reply(self, span, meta, chat_id, outcome, html, log, retry=False):
        """Send one of _answer's fixed replies (no rating prompt) and close the
        root span with it. `log` is the "[worker] ..." success line."""
        span.set_attribute("compliance_request.outcome", outcome)
        sent = bool(self._send_message(chat_id, html, retry=retry))
        _finish_request_span(span, meta, outcome, html, sent)
        if sent:
            print(f"[worker] {log}")
        return sent
```

- **In `_answer`:**
  1. Change the deferred import to `from openinference.semconv.trace import OpenInferenceMimeTypeValues, OpenInferenceSpanKindValues, SpanAttributes`.
  2. After `queue_wait_ms = …`, add:

     ```python
             meta = {"queue_wait_ms": queue_wait_ms, "build": settings.git_commit}
     ```
  3. In the `start_as_current_span` attributes:
     - replace the three comment lines above `"compliance_request.question": text,`;
     - add the four OpenInference keys.

     ```python
                 # Full message text recorded deliberately, matching record_classification's
                 # audit convention for this compliance bot. input.value is the same text
                 # under the name Phoenix shows as the trace's input.
                 "compliance_request.question": text,
                 SpanAttributes.INPUT_VALUE: text,
                 SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.TEXT.value,
                 # Who asked, by the owner's decision of 2026-12-04: the same display
                 # names are already in feedback.jsonl, and Phoenix runs on the company
                 # network. session.id groups one chat's questions in the Sessions view.
                 SpanAttributes.SESSION_ID: chat_id,
                 SpanAttributes.USER_ID: sender_name,
     ```
  4. After `record_classification(...)`, add:

     ```python
                 meta["router_category"] = category.value
                 meta["router_confidence"] = decision.confidence
     ```
  5. Replace the three router branches with:

     ```python
                 if category == Category.GREETING:
                     return self._reply(span, meta, chat_id, "greeting", WELCOME_HTML, "Greeting reply sent")
                 if category == Category.OUT_OF_SCOPE:
                     return self._reply(span, meta, chat_id, "out_of_scope", render_out_of_scope(), "Out-of-scope reply sent")
                 if category == Category.UNINTELLIGIBLE:
                     return self._reply(span, meta, chat_id, "unintelligible", render_unintelligible(), "Unintelligible reply sent")
     ```

     Keep the comment block above them ("These three report their send…"), because it still describes them.
  6. Replace the unavailable branch body with:

     ```python
                 return self._reply(span, meta, chat_id, "unavailable", render_unavailable(),
                                    "Unavailable notice sent", retry=True)
     ```
  7. **The final branch.** Each arm names its outcome once, in `outcome`. Replace the `if not result.get("parse_success", True):` … `else:` chain with the following, keeping the comment block above it ("Grounding backstop…") and the comment inside the parse-failure arm:

     ```python
                 escalation = result.get("escalation", {})
                 if not result.get("parse_success", True):
                     outcome = "escalated_parse_failure"
                     # A FIXED reason, never result["answer"] or raw_response: the
                     # renderer does not HTML-escape, so model output must not be
                     # interpolated into a message.
                     html = render_escalation(
                         text,
                         {"escalation": {"reason": "The answer could not be read in the expected format."}},
                     )
                 elif escalation.get("needed"):
                     outcome = "escalated"
                     html = render_escalation(text, result)
                 elif result.get("answer") and result.get("citations"):
                     outcome = "answered"
                     html = render_answer(result)
                 elif result.get("answer"):
                     outcome = "escalated_ungrounded"
                     html = render_escalation(
                         text,
                         {"escalation": {"reason": "No policy source could be cited for this question."}},
                     )
                 else:
                     outcome = "error"
                     html = render_error(text, "No answer returned from the pipeline.")
                 span.set_attribute("compliance_request.outcome", outcome)
                 meta["citations"] = len(result.get("citations") or [])
     ```

     Then, directly after the existing `sent = self._send_message(chat_id, html + "<hr>" + RATING_PROMPT_HTML, retry=True)` line, add:

     ```python
                 _finish_request_span(span, meta, outcome, html, bool(sent))
     ```

     `html` here is without the rating prompt. The rest (the log line, `_pending_ratings`, `return bool(sent)`) is unchanged.

     > The outcome attribute is now set after rendering, not before. The difference is visible only if a renderer raises, and then the span is ERROR from the exception either way.

- [ ] **Step 4: Run the tests to verify they pass, then the whole suite**

Run: `.venv/bin/python -m pytest tests/unit/test_teams_utils.py tests/unit/test_request_span.py tests/unit/test_bot_search_first.py tests/unit/test_bot_routing.py -q && .venv/bin/python -m pytest -q -p no:warnings`
Expected: all pass. The `[worker] … sent` log lines are unchanged; `test_bot_routing.py` asserts some of them.

- [ ] **Step 5: Commit**

```bash
git add channels/teams/utils.py channels/teams/bot.py tests/unit/test_teams_utils.py tests/unit/test_request_span.py tests/unit/test_bot_search_first.py
git commit -m "feat(tracing): root span carries status, input, output, metadata, session and user for Phoenix"
```

---

### Task 3: Ship Part 1 and switch the cap to 1900 (VM, user-run)

No repo files change, except CLAUDE.md in Step 6. Before starting:
- Part 1 is reviewed (final review per the execution skill).
- The user has merged it to `main` and pushed it.

- [ ] **Step 1: Check out the merge in the eval tree, and confirm what the container runs:**

  ```bash
  cd ~/rag-eval && git fetch && git checkout main && git pull --ff-only && cd ~/rag
  ```

  ```bash
  EVAL="-v /home/sa.ivanov/rag-eval/config.py:/app/config.py -v /home/sa.ivanov/rag-eval/rag:/app/rag -v /home/sa.ivanov/rag-eval/eval:/app/eval -v /home/sa.ivanov/rag-eval/scripts:/app/scripts"
  ```

  ```bash
  docker compose -f docker-compose-remote.yml run --rm $EVAL --entrypoint python bot -c "from config import settings; from rag.agent import ALL_TOOLS, request_budget_ok; print(ALL_TOOLS, settings.ollama_num_ctx, settings.ollama_num_predict, request_budget_ok(4096, 1900))"
  ```

  Expected: `[] 4096 1024 True`.
- [ ] **Step 2: Measure the five long questions at cap 1900,** one command each, in a measurement project:

  ```bash
  docker compose -f docker-compose-remote.yml run --rm $EVAL -e OLLAMA_NUM_PREDICT=1900 -e PHOENIX_PROJECT_NAME=compliance-bot-measure --entrypoint python bot scripts/test_query.py -q "Are employees required to complete any compliance training?"
  ```

  Then run the same command with each of these questions:
  - `"How does the company protect employee data?"`
  - `"How should I report potential risks? How should I report it?"` (the 11-12 follow-up, merged with its parent question)
  - `"як перевірити нового постачальника"`
  - `"what company policies mention communication"`

  Each prints the raw JSON. Expected: it ends in `}`.
- [ ] **Step 3: Read the token counts** (laptop; Claude can query this). In Phoenix project `compliance-bot-measure`, the five `Ollama.astream_chat` spans give `llm.token_count.completion` and `llm.token_count.prompt`. Record them in the ledger.

  | Each reply | Then |
  |---|---|
  | finished under 1900 | A fixes today's cases. Go to Step 4. |
  | any reply hit 1900 | Deploy A anyway (it's still better than 1024), then do Part 2 next. If C also fails to bring it under the cap, the dropped option B comes back as its own plan. |

- [ ] **Step 4: Deploy the merged code with defaults:**

  ```bash
  cd ~/rag && git pull && GIT_COMMIT=$(git describe --always --dirty) docker compose -f docker-compose-remote.yml up -d --build
  ```

  Then `docker compose -f docker-compose-remote.yml logs bot | head -20`. Expected: the banner shows no `OLLAMA_NUM_PREDICT` warning.
- [ ] **Step 5: Switch the cap.**
  - Add `OLLAMA_NUM_PREDICT=1900` to `~/rag/.env`.
  - Run `docker compose -f docker-compose-remote.yml up -d`. Use `up -d`, not `restart`: restart keeps the old environment.
  - Ask the bot one question in Teams.
  - In Phoenix, project `compliance-bot`, the newest `compliance_request` must show:
    - status OK, and input, output and metadata filled;
    - session = the chat id, and user = the sender;
    - `identity.ollama_num_predict` = `1900` and `identity.ollama_num_ctx` = `4096`.
- [ ] **Step 6: Record it.** In CLAUDE.md's "Current production profile", on the LLM line, add `OLLAMA_NUM_PREDICT=1900` (since 2026-12-xx) with the build. Commit on the branch, which continues into Part 2:

  ```bash
  git add CLAUDE.md
  git commit -m "docs: production reply cap 1900 (plan 2026-12-04, Task 3)"
  ```

- **Rollback:** remove the line from `.env`, then `up -d`. At 1024 the behaviour is exactly today's.
- **Watch:** once a day for a week, in Phoenix (`compliance-bot`):
  - filter roots on status ERROR;
  - check agent spans where `llm.token_count.completion` ≥ 1900.

---

## Part 2 — option C: the model stops writing `answer`

### Task 4: `answer` is built from the citations; the bot grounds on citations alone

This is safe to ship with today's prompt: any `answer` the model still writes is ignored.

**Files:**
- Modify: `rag/response.py` (new `answer_from_citations`; `parse_agent_response` uses it)
- Modify: `channels/teams/bot.py`:
  - the final branch of `_answer`: answered means cited, otherwise ungrounded, and the `error` branch is gone;
  - `_FAILED_OUTCOMES` loses `"error"`.
- Test: `tests/unit/test_response_parser.py`, `tests/unit/test_bot_search_first.py`, `tests/unit/test_bot_routing.py`, `tests/unit/test_request_span.py`

**Interfaces:**
- Consumes: Task 2's `_FAILED_OUTCOMES` and `_finish_request_span`.
- Produces:
  - `rag.response.answer_from_citations(citations) -> str`;
  - `parse_agent_response(raw)["answer"]`:
    - on a successful parse, it is always `answer_from_citations(citations)`;
    - on a failed parse, the raw text, unchanged;
    - `citations` is always a list.

- [ ] **Step 1: Write the failing tests.**

In `tests/unit/test_response_parser.py`:
- Change the import to `from rag.response import answer_from_citations, parse_agent_response, _extract_json`.
- Replace the first three tests, whose `answer` assertions pinned the model's text, with:

```python
_AUP = {"source_number": 1, "doc_title": "Acceptable Use Policy", "section": "Software",
        "clause": "Installation", "clause_number": "4.7", "quote": "Only IT may install software."}


def test_parses_clean_json_object():
    raw = '{"citations": [{"doc_title": "AUP"}], "escalation": {"needed": false, "reason": ""}}'
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [{"doc_title": "AUP"}]
    assert result["escalation"] == {"needed": False, "reason": ""}


def test_parses_json_in_code_fence():
    raw = '```json\n{"citations": [{"doc_title": "Fenced"}]}\n```'
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [{"doc_title": "Fenced"}]


def test_extracts_json_embedded_in_prose():
    raw = 'Here is the result: {"citations": [{"doc_title": "Embedded"}]} hope that helps'
    result = parse_agent_response(raw)
    assert result["parse_success"] is True
    assert result["citations"] == [{"doc_title": "Embedded"}]


def test_answer_is_built_from_the_citations():
    assert answer_from_citations([_AUP]) == (
        "According to Acceptable Use Policy, Section: Software, Clause 4.7 (Installation): "
        "'Only IT may install software.'"
    )


def test_answer_names_each_citation_in_order():
    second = {"doc_title": "Mobile Device Policy", "section": "Handling", "clause": "",
              "clause_number": "5.5", "quote": "Report a lost device within 12 hours."}
    assert answer_from_citations([_AUP, second]) == (
        "According to Acceptable Use Policy, Section: Software, Clause 4.7 (Installation): "
        "'Only IT may install software.' "
        "According to Mobile Device Policy, Section: Handling, Clause 5.5: "
        "'Report a lost device within 12 hours.'"
    )


def test_answer_shows_a_clause_name_without_a_number():
    c = {"doc_title": "Policy", "section": "", "clause": "Scope", "clause_number": "", "quote": "q"}
    assert answer_from_citations([c]) == "According to Policy, Clause: Scope: 'q'"


def test_a_model_answer_is_ignored():
    """The answer is never model prose: grounding is the citations, and the
    renderer shows only them."""
    raw = '{"answer": "You should ask IT.", "citations": [], "escalation": {"needed": false, "reason": ""}}'
    assert parse_agent_response(raw)["answer"] == ""


def test_answer_building_skips_malformed_citations():
    raw = '{"citations": null, "escalation": {"needed": false, "reason": ""}}'
    result = parse_agent_response(raw)
    assert result["citations"] == [] and result["answer"] == ""
    assert answer_from_citations(["not an object", _AUP]) == answer_from_citations([_AUP])
```

Keep `test_malformed_json_falls_back_to_raw`, `test_plain_text_falls_back` and `test_extract_json_none_when_no_brace` unchanged.

Append to `tests/unit/test_bot_search_first.py`:

```python
def test_a_cited_reply_is_answered_whatever_its_answer_text(monkeypatch, tmp_path):
    """Grounding is the citations. A reply is answered because it cites, not
    because some text field is non-empty."""
    _, outcome = _sent(monkeypatch, tmp_path, {
        "answer": "",
        "citations": [{"doc_title": "AUP", "section": "Use", "clause": "", "clause_number": "4.7", "quote": "q"}],
        "escalation": {"needed": False, "reason": ""},
        "parse_success": True,
    })

    assert outcome == "answered"


def test_a_parsed_reply_citing_nothing_is_escalated_as_ungrounded(monkeypatch, tmp_path):
    html, outcome = _sent(monkeypatch, tmp_path, {
        "answer": "",
        "citations": [],
        "escalation": {"needed": False, "reason": ""},
        "parse_success": True,
    })

    assert outcome == "escalated_ungrounded"
    assert "Escalated to Compliance Team" in html
```

In `tests/unit/test_bot_routing.py`, rename `test_error_path_still_carries_rating_prompt_in_one_send` to `test_an_uncited_reply_still_carries_rating_prompt_in_one_send`, and change its first content assertion to `assert "Escalated to Compliance Team" in teams_bot._sent[0]`.

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_response_parser.py tests/unit/test_bot_search_first.py tests/unit/test_bot_routing.py -q`
Expected:
- **Fail:** `test_response_parser` with `ImportError: answer_from_citations`.
- **Fail:** the two new bot tests, which get outcome `error` instead of `answered` / `escalated_ungrounded`.
- **Fail:** the renamed routing test, which finds "Compliance lookup failed".

- [ ] **Step 3: Implement**

**`rag/response.py`:**
- Update the module docstring's first line to `"""Parse the agent's JSON output into the result dict the bot and eval read.`
- In `parse_agent_response`, replace the successful-parse return:

```python
            citations = parsed.get("citations") or []
            return {
                "answer": answer_from_citations(citations),
                "citations": citations,
                "escalation": parsed.get("escalation", {"needed": False, "reason": ""}),
                "parse_success": True,
                "raw_response": raw,
            }
```

Add, after `parse_agent_response`:

```python
def answer_from_citations(citations: list) -> str:
    """The answer as text, built from what the model cited.

    Users see only the citations (channels/teams/renderer.py render_answer), so
    asking the model for a separate answer field doubled every quote and cut off
    the longest replies (plan 2026-12-04). The bot's feedback log and eval's
    answer_coverage still read `answer`; this gives them the same sentences the
    old prompt asked for, from the citations alone. Entries that are not objects
    are skipped, never raised on: a parse that raises becomes a worker exception.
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
```

Sentences end at the closing quote, with no trailing period, and are joined by one space. A citation with a location but no quote ends `….` instead. One with neither is skipped.

**`channels/teams/bot.py` `_answer`**, final branch. Replace the `elif result.get("answer") and result.get("citations"):` / `elif result.get("answer"):` / `else: … "error"` arms with:

```python
            elif result.get("citations"):
                outcome = "answered"
                html = render_answer(result)
            else:
                # Parsed, not escalated, nothing cited. Before 2026-12-04 the model
                # also wrote prose in `answer` and this was told apart from an empty
                # reply ("error"); `answer` is now built from the citations, so an
                # uncited reply is ungrounded whatever else it said.
                outcome = "escalated_ungrounded"
                html = render_escalation(
                    text,
                    {"escalation": {"reason": "No policy source could be cited for this question."}},
                )
```

The `span.set_attribute("compliance_request.outcome", outcome)` line after the chain (from Task 2) stays as it is.

Remove `"error"` from `_FAILED_OUTCOMES`. `render_error` stays imported, because `_worker_loop` uses it (~line 729).

- [ ] **Step 4: Run the tests to verify they pass, then the whole suite**

Run: `.venv/bin/python -m pytest tests/unit/test_response_parser.py tests/unit/test_bot_search_first.py tests/unit/test_bot_routing.py tests/unit/test_request_span.py -q && .venv/bin/python -m pytest -q -p no:warnings`
Expected: all pass. Checked 2026-12-04: `test_response_parser.py` is the only test that asserts on a parsed `answer` value. Every other test that mentions `answer` stubs `_run_rag` or the parser directly.

- [ ] **Step 5: Commit**

```bash
git add rag/response.py channels/teams/bot.py tests/unit/test_response_parser.py tests/unit/test_bot_search_first.py tests/unit/test_bot_routing.py
git commit -m "refactor(response): build answer from citations; a reply is answered only when it cites"
```

---

### Task 5: The prompt stops asking for `answer`

**Files:**
- Modify: `rag/agent.py`:
  - `SYSTEM_PROMPT`: one RULES line, the ANSWER section, the OUTPUT example;
  - the `ComplianceAnswer` docs model loses `answer`;
  - the `FIXED_OVERHEAD_TOKENS` comment.
- Modify: `tests/unit/test_llm_config.py`: the char pin 2350 → **2242**, plus a new test.
- Test: `tests/unit/test_llm_config.py`

**Interfaces:**
- Consumes: Task 4. Without it, the bot would see an empty `answer` from the model.
- Produces:
  - `SYSTEM_PROMPT` of exactly **2242** characters;
  - `system_prompt_sha12` **`208966f53c3b`** (it was `42d2fec870f6`). Task 6 uses it to tell the two eval runs apart, and Task 7 uses it to recognise the deployed build.

- [ ] **Step 1: Write the failing test.** Append to `tests/unit/test_llm_config.py`:

```python
def test_the_prompt_does_not_ask_for_an_answer_field():
    """Users see only the citations; the answer field doubled every quote and
    cut off the longest replies (plan 2026-12-04). rag.response builds it."""
    from rag.agent import SYSTEM_PROMPT

    assert '"answer"' not in SYSTEM_PROMPT
    assert '"citations"' in SYSTEM_PROMPT and '"escalation"' in SYSTEM_PROMPT
```

In `test_the_request_budget_fits_in_the_context_window`, change `== 2350` to `== 2242`.

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_llm_config.py -q`
Expected: both fail. One assertion finds `"answer"`, and the pin finds `2350 != 2242`.

- [ ] **Step 3: Edit `SYSTEM_PROMPT`.** Make exactly these four replacements, character for character, and nothing else.

1. RULES:

   ```
   - Never cite a source you did not use in the answer.
   ```
   becomes
   ```
   - Never cite a source that does not address the question.
   ```

2. ANSWER section, the first three lines after `== ANSWER ==` and its blank line:

   ```
   Name the document and location, then quote it:
   "According to [Policy Name], Section: [Section Name], Clause [Number] ([Clause Name]): '[verbatim quote].'"

   WRONG — advice, and not grounded in a source:
   ```
   becomes
   ```
   The citations ARE the answer. The user sees each one as its document, section and clause, followed by its quote. Write no answer text of your own.

   WRONG quote — advice, and not grounded in a source:
   ```

3. `WRONG — answered from general knowledge` becomes `WRONG quote — answered from general knowledge`.

4. OUTPUT: delete the whole line beginning `  "answer": "[Document A]`, including its newline. The JSON example then opens with `{` followed by `  "citations": [`.

Then:
- Delete the `answer: str = Field(...)` attribute from `ComplianceAnswer`, so the docs model matches the contract.
- Replace the first line of the measurement comment above `FIXED_OVERHEAD_TOKENS` with:

  ```python
  # 571 was measured for the 2350-char prompt; this 2242-char one is shorter, so
  # 571 over-counts (safe for the budget) until Task 6 of plan 2026-12-04
  # re-measures it from paired eval runs. Originally measured against a live
  # qwen3.6 36B at num_ctx 4096 via /api/chat with num_predict=1, reading prompt_eval_count:
  ```

Verify:

```bash
.venv/bin/python -c "import rag.agent as a, rag.run_identity as r; print(len(a.SYSTEM_PROMPT), r.sha12(a.SYSTEM_PROMPT))"
```

Expected: `2242 208966f53c3b`. If the hash differs but the length matches, a character was changed by mistake. Diff against the four replacements above; don't change the expected value.

- [ ] **Step 4: Run the tests to verify they pass, then the whole suite**

Run: `.venv/bin/python -m pytest tests/unit/test_llm_config.py tests/unit/test_eval_metadata.py tests/unit/test_run_identity.py -q && .venv/bin/python -m pytest -q -p no:warnings`
Expected: all pass. `test_eval_metadata` and `test_run_identity` compute the length and hash from the live prompt.

- [ ] **Step 5: Commit**

```bash
git add rag/agent.py tests/unit/test_llm_config.py
git commit -m "feat(prompt): the model writes citations only; answer text is built in code"
```

---

### Task 6: A/B eval — old prompt vs new (VM, user-run; then laptop)

Both arms run the same code (Task 4), on the same day, at cap 1900. Only the prompt differs. That way the drift between days (§10 of the results spec: a rank-5/6 swap flipped one answer) can't masquerade as an effect.

**The rule, written down before the run.** C ships only if all of these hold, candidate against baseline:
1. `json_parse_success` is 1.0 on every row of all three candidate experiments.
2. `chatbot-test-v2` cited is ≥ baseline − 1.
3. `role-mismatch-v2`: RM-004 and both controls are cited as in the baseline.
4. `e2e-test-v1`: mean `citation_section_accuracy` is ≥ baseline − 0.04 (one question in 25).
   *Replaced 2026-12-09, before any run:* this line first scored `answer_coverage`, which no evaluator
   list runs. It was dropped on purpose on 2026-09-25 as a word-overlap heuristic that penalises
   verbatim quoting (`eval/evaluators.py`), and tier2 already scores the `citation_*` evaluators.
5. `chatbot-test-v2` escalations are ≤ baseline + 1.
6. Median agent completion tokens on `chatbot-test-v2` are lower than the baseline's.

Read every gained or lost citation side by side, whatever the totals.

- [ ] **Step 1: Baseline checkout,** the Task 4 commit (old prompt, new code):

  ```bash
  cd ~/rag-eval && git fetch && git checkout <task-4-sha> && cd ~/rag
  ```

  If this is a new shell, define `$EVAL` again as in Task 3 Step 1. Then:

  ```bash
  docker compose -f docker-compose-remote.yml run --rm $EVAL --entrypoint python bot -c "import rag.agent as a; print(len(a.SYSTEM_PROMPT))"
  ```

  Expected: `2350`.
- [ ] **Step 2: Baseline, three runs,** one at a time:

  ```bash
  docker compose -f docker-compose-remote.yml run --rm $EVAL -e OLLAMA_NUM_PREDICT=1900 -e GIT_COMMIT=$(git -C /home/sa.ivanov/rag-eval describe --always --dirty) --entrypoint python bot eval/run_experiment.py --tier chatbot --dataset chatbot-test-v2 --name answer-in-prompt-v2 --phoenix-url http://phoenix:6006
  ```

  Then run it again:
  - with `--dataset role-mismatch-v2 --name answer-in-prompt-rm`;
  - with `--tier tier2 --dataset e2e-test-v1 --name answer-in-prompt-e2e`.

  Record each experiment id in the ledger.
- [ ] **Step 3: Candidate checkout,** the Task 5 commit. Expected length: `2242`.
- [ ] **Step 4: Candidate, the same three runs,** named `answer-in-code-v2`, `answer-in-code-rm` and `answer-in-code-e2e`.
- [ ] **Step 5: Read the runs** (laptop):
  - **Metadata:**
    - `system_prompt_sha12` is `42d2fec870f6` against `208966f53c3b`;
    - `ollama_num_predict` is `1900` in all six;
    - `reranker_prompt_sha12`, `query_rewrite` and `agent_input_sha12` are equal;
    - `git_commit` differs by design: Task 4's sha against Task 5's.
  - **Citations:** `PYTHONPATH=. python eval/compare_runs.py <baseline> <candidate> --phoenix-url http://172.20.1.10:6006` for each pair.
  - **Tokens:** for each experiment, the agent `Ollama.astream_chat` spans (Phoenix GraphQL, the experiment's own project), `llm.token_count.completion` and `llm.token_count.prompt`. Pair them by question and record:
    - the median and max completion, per arm;
    - the median paired prompt delta (candidate − baseline). It should be negative, around −25.
  - Apply the rule line by line.
- [ ] **Step 6: Re-measure the overhead.**
  - Set `FIXED_OVERHEAD_TOKENS = 571 + <median paired prompt delta>`.
  - Rewrite the first comment line from Task 5 to say what was measured: "re-measured 2026-12-xx as the median paired prompt delta, <N> questions, experiments <ids>".
  - Run `.venv/bin/python -m pytest -q -p no:warnings`. Expected: all pass.
- [ ] **Step 7: Record the results** in a new `docs/superpowers/specs/2026-12-04-cut-off-answers-results.md`:
  - the six experiment ids and prompt hashes;
  - the rule, each line marked met or not met;
  - the token table;
  - every gained or lost citation, with one line each;
  - the verdict, **ship** or **not adopted**.

  ```bash
  git add rag/agent.py docs/superpowers/specs/2026-12-04-cut-off-answers-results.md
  git commit -m "docs: answer-in-code A/B measured; FIXED_OVERHEAD_TOKENS re-measured"
  ```

- [ ] **Step 8: If the rule failed: STOP.**
  - Report to the user with the read answers.
  - Revert Task 5's commit on the branch: `git revert <task-5-sha>`, and restore the Step 6 constant to 571.
  - Task 4 can still ship, since it's harmless with the old prompt; that's the user's call.
  - A different wording is a new decision, not a retry inside this plan.

---

### Task 7: Ship C (user-run, only if Task 6 passed and on the user's go)

**Files:**
- Modify: `CLAUDE.md`:
  - the production profile gains `system_prompt_sha12 208966f53c3b`;
  - a gotchas row on the answer field.

- [ ] **Step 1: Docs.**
  - In CLAUDE.md's production profile LLM line, add `prompt sha12 208966f53c3b (answer built in code since 2026-12-xx)`.
  - Add one gotchas-table row:

    | Pitfall | Fix |
    |---|---|
    | Reading `result["answer"]` as what the model said | Since plan 2026-12-04 it is built from the citations by `rag/response.py::answer_from_citations`, except on a failed parse, where it is the raw reply. The model writes only `citations` + `escalation`: users never saw `answer`, and it was 39% of every reply and the cause of the 1024-token cut-offs. A reply is answered only when it cites. Don't add an `answer` field back to the prompt. |

  ```bash
  git add CLAUDE.md
  git commit -m "docs: CLAUDE.md — answer built in code, production prompt hash"
  ```
- [ ] **Step 2:** The user merges to `main` and pushes.
- [ ] **Step 3: Deploy:**

  ```bash
  cd ~/rag && git pull && GIT_COMMIT=$(git describe --always --dirty) docker compose -f docker-compose-remote.yml up -d --build
  ```

  Then ask one question in Teams. On the newest trace, expected: `identity.system_prompt_sha12` = `208966f53c3b`, and the output column shows the citations.
- [ ] **Step 4: Watch for a week.** Once a day in Phoenix (`compliance-bot`):
  - roots with status ERROR, by description: `escalated_ungrounded` must not rise above its old rate;
  - agent `llm.token_count.completion`: the max should stay well under 1900.
- **Rollback:**
  - `git revert` the Task 5 commit on `main`, then redeploy as in Step 3;
  - `OLLAMA_NUM_PREDICT=1900` stays;
  - record the revert in the results doc.
