# Compliance Q&A Bot — Claude Code Instructions

Internal Compliance Q&A bot using **RAG** (LlamaIndex `AgentWorkflow`, tool-free — retrieval is unconditional, run in code by `rag/search_first.py::prefetch()` before the agent ever runs). Answers employee questions **strictly from approved internal policy DOCX files**; if an answer can't be grounded in policy, it replies that no policy answers it and points to the appropriate team (nothing is forwarded — email escalation is not built).

**Channels:** Microsoft Teams only (one `$expand=lastMessagePreview` call lists the chats; a chat is fetched only when its newest message is unseen — polls every 5s around the clock (a slower nights/weekends interval is configurable) — via `TEAMS_POLL_INTERVAL`/`TEAMS_IDLE_POLL_INTERVAL`/`TEAMS_BUSINESS_HOURS_START_UTC`/`_END_UTC`, UTC Mon-Fri window; imports RAG directly — no HTTP). The bot is the sole entry point; there is no HTTP API.
**Deployment:** runs in Docker on a remote **Linux** host (`docker-compose-remote.yml`). All models + Qdrant live on an **NVIDIA Spark** box (`172.20.0.22`); the bot connects out to them. Local dev (everything on localhost) is still supported via env toggles.

## Commands

```bash
# Ingest policies (parse → embed → upsert to Qdrant)
PYTHONPATH=. python scripts/ingest_all.py --folder ./policies
PYTHONPATH=. python scripts/ingest_all.py 'policies/Backup Policy [Internal].docx'  # selected files only
# Test a query
PYTHONPATH=. python scripts/test_query.py
# Eval (upload dataset first, then run)
python scripts/make_dataset.py eval/datasets/<file>.json
python eval/run_experiment.py --tier chatbot --name baseline-v1
# Serve
PYTHONPATH=. python scripts/start_teams_bot.py    # Teams bot
docker compose up -d                              # local dev: Qdrant :6333 + Phoenix :6006
GIT_COMMIT=$(git describe --always --dirty) docker compose -f docker-compose-remote.yml up -d --build   # PRODUCTION: code is baked at build, so `git pull` alone deploys nothing
```

## Architecture

```
config.py            # pydantic-settings — ALL toggles & URLs (defaults are lighter dev fallbacks; see Config)
ingest/
  numbering.py       # NumberingResolver — simulates Word numbering.xml counters
  docx_parser.py     # structure-aware chunker (headings + ilvl), NOT token-count splitting
  chunk_models.py    # PolicyChunk: section/clause hold NAMES only; numbers + section_display separate
  pipeline.py        # parse → embed → upsert
rag/
  embeddings.py      # HuggingFace OR Ollama (EMBEDDING_SOURCE)
  vector_store.py    # Qdrant client + native BM25 sparse vectors (bm25_document, search_chunks, preflight_sparse_config)
  reranker.py        # /v1/rerank (llama-server OR vllm)
  agent.py           # AgentWorkflow + system prompt + ComplianceAnswer schema + get_llm()
  response.py        # parse_agent_response() — JSON parser for agent output
  quotes.py          # add_lead_ins(): a list-item quote is shown after the line introducing its list (computed from the sources the agent saw)
  router.py          # pre-retrieval classify_message() + resolve() (greeting/in_scope/out_of_scope/unintelligible)
  policy_list.py     # list check (POLICY_LIST_MODE, in_scope only) + topic_policies() (topic lists ship off); policy_catalog.py groups the titles
  resilience.py      # is_transient() + retry_transient() — classify/retry transient backend failures
  observability.py   # Phoenix init + get_tracer() + record_infra_unavailable() + record_classification()
                     #   one trace per question: compliance_request (root, question+outcome) wraps the
                     #   router, the agent, and EMBEDDING/RETRIEVER/RERANKER spans on the retrieval leaves
  tools/             # search_policies (run BEFORE the agent, by rag/search_first.py); clarify.py is NOT imported/used
  search_first.py    # prefetch() + compose_agent_input() — retrieval front-end
  query_rewrite.py   # QUERY_REWRITE: LLM rephrasings for retrieval only — off by default; never blocks
  run_identity.py    # content hashes of prompt + agent-input layout, LLM digest — shared by eval metadata and prod spans
channels/teams/      # bot.py (poll→queue→1 worker; router+RAG+reply), auth.py, renderer.py, utils.py
eval/                # evaluators.py, agent_wrapper.py, run_experiment.py
scripts/             # ingest_all, test_query, run_eval, make_dataset, start_*.sh, watchdog (VM cron + laptop --outside → Teams webhook)
tests/               # unit/ (pure-logic) + load/ (offline 30-chat poll-loop soak) + docs/ (corpus parsing) + live/ (live-LLM accuracy, opt-in only: `LIVE_LLM=1` — never runs or probes the LLM host otherwise); docs auto-skip; see SETUP.md Testing
# stubs / not implemented: notification/ db/ frontend/ (empty React scaffold), notebooks/ (gitignored)
```

**Search flow:** `prefetch()` (rag/search_first.py) runs `search_policies` BEFORE the agent — `[rewrite_query → +2 rephrasings searched beside the original, QUERY_REWRITE, off by default] → embed_query → search_chunks (one Qdrant Query API call: dense, or dense+sparse `bm25` fused server-side by RRF, `k=60` pinned in `rag/vector_store.py`; `RERANKER_CANDIDATES` sizes both prefetches AND the fused limit — one knob, never per-branch) → [rerank → top RERANKER_TOP_N] → relevance floor (RERANKER_MIN_SCORE, 0.0 = off) → format_sources()` with `[Source N]` headers — and its sources are appended to the agent's user message. The agent is **tool-free**: retrieval is no longer something it can skip. `POLICY_SEARCH_UNAVAILABLE` and `NO_RELEVANT_POLICY_FOUND` short-circuit before any LLM call.

**Message flow (Teams):** the poll thread runs `_handle_inbound` (commands, an immediate `ACK_HTML`) and enqueues onto `_work_q`; **exactly one** worker thread runs `_answer` (router + RAG + reply), so detection never blocks on the ~16s pipeline. `_ensure_worker()` restarts the worker if it dies. The persisted `last_check` is held behind in-flight messages so a restart re-delivers unanswered questions — at-least-once, bounded by the `TEAMS_MAX_STATE_AGE_MINUTES` clamp. On SIGTERM the bot drains the in-flight answer (`TEAMS_SHUTDOWN_GRACE_SECONDS`), saves state and exits 0 instead of being SIGKILLed — see the gotcha row for the two graces that must stay ordered. Escalation is decided in three layers: retrieval returning no match escalates in code with no LLM call; the model sets `escalation.needed` when sources do not answer the question; and a grounding backstop refuses to render an answer whose parse failed or whose citations are empty (outcomes `escalated_parse_failure` / `escalated_ungrounded`).

**Input classification (router):** before retrieval, `_answer` (when `ROUTER_ENABLED`) runs one temperature-0 LLM call (`rag/router.py` `classify_message`) tagging the message `greeting | in_scope | out_of_scope | unintelligible`. Only `in_scope` reaches the RAG pipeline; greeting→`WELCOME_HTML`, out_of_scope→`render_out_of_scope()`, unintelligible→`render_unintelligible()` (no search). **Safe-default invariant:** confidence `< ROUTER_CONFIDENCE_FLOOR`, or ANY classifier failure/unparseable output → `in_scope` (it can never refuse a real question). Logged to Phoenix via `record_classification` (`router_category/confidence/fallback/message` — full message recorded for audit). Editable tuning surface: `ROUTER_SYSTEM_PROMPT` (prompt+categories) in `rag/router.py`, the two messages in `renderer.py`. **Policy-list questions** (spec 2026-12-09): with `POLICY_LIST_MODE` watch/on, an `in_scope` message gets a second temp-0 check (`rag/policy_list.py`); where/all get a reply built in code from the collection's titles (the model names no policy), and `watch` only records it; topic lists ship off (`config.POLICY_LIST_TOPICS`, a code switch): a topic verdict gets the normal answer. Off by default; gate any change to its prompt with `scripts/replay_list_check.py` (SETUP.md Step 11).

**Infra resilience:** transient backend failures (conn errors, timeouts, 5xx from embeddings/Qdrant/LLM) are retried (`retry_transient`, backoffs `(0.5,1,2)s` → up to 4 attempts) and, if still failing, become a clean **"service temporarily unavailable"** reply — never a content escalation, never a leaked raw error. Two interception points: retrieval (inside `search_policies` → sets `sp._retrieval_unavailable`, returns sentinel `POLICY_SEARCH_UNAVAILABLE`) and the LLM/agent boundary (in `_run_rag`, returns `{"status":"unavailable"}`). Each records a distinct `infra_unavailable` Phoenix span (`failed_component`, `error_type`, `retries_attempted`). Non-transient errors still propagate to escalation as before.

**Eval tiers:** tier1 `retrieval-test-v1` (retrieval hit), tier2 `e2e-test-v1` (Q&A), chatbot `chatbot-test-v2` (realistic; v1 kept for history) + `role-mismatch-v1` (#10), scored on what the model cited too (`citation_*`; `eval/compare_runs.py` lists selection vs retrieval misses). Metadata captures infra (local/remote, urls, reranker backend) and the run's identity from `rag/run_identity.py` — `git_commit`, LLM digest, `system_prompt_sha12`, `agent_input_sha12` (the question+sources layout), `reranker_prompt_sha12` (instruction + backend wrapper as sent) — which production also stamps on every `compliance_request` span as `identity.*`. Match an experiment to a trace by those values; on the VM pass `-e GIT_COMMIT` (SETUP.md Step 11).

## Config — `.env` (full list in `.env.example`)

**Current production profile (remote Spark):**
- **LLM:** `qwen3.6:latest` @ `07d35212591f` via **Ollama** (`LLM_BACKEND=ollama`, `USE_REMOTE_OLLAMA=true`, keep_alive 30m, reply cap `OLLAMA_NUM_PREDICT=1900` at `num_ctx` 4096 since 2026-12-08) — the only tag on a host you don't own, so it can move under you; `LLM_MODEL_DIGEST` makes the startup banner warn when it has (verified 2026-10-08; `qwen3.6:35b`, documented here before, does not exist on the host)
- **Embedding:** `embeddinggemma` 768-dim via **Ollama** (`EMBEDDING_SOURCE=ollama`, `QDRANT_VECTOR_DIM=768`)
- **Reranker:** Qwen3-Reranker-4B (`qwen3-rerank-4b`) via **vLLM** `/score`, enabled (`RERANKER_BACKEND=vllm-score`), candidates 25 → top 6, `RERANKER_MIN_SCORE=0.2`, `RERANKER_DOC_HEADER=true`, `use_header` instruction (prompt sha12 `69990c1bedf7`)
- **Qdrant:** remote, collection `compliance_policies_v2`  •  **BM25:** on (hybrid RRF, `avg_len` 50)  •  **Rewrite:** `QUERY_REWRITE=multi` (since 2026-10-14, `22f9cf9`)
- Verified from trace `d57ec465…` 2026-10-08 — the `search_vectors`/`rerank` span attributes are the ground truth for this profile; re-read them rather than trusting this list.
- `config.py` defaults are lighter dev fallbacks — the deployed `.env` is the source of truth.

```bash
LLM_BACKEND=ollama|openai-compatible      USE_REMOTE_OLLAMA / USE_REMOTE_QDRANT
LLM_MODEL=... (ollama) / OPENAI_MODEL=... (openai-compat)   LLM_MODEL_DIGEST (banner warns if the tag moved)
EMBEDDING_SOURCE=huggingface|ollama       EMBEDDING_MODEL / QDRANT_VECTOR_DIM must match (768 gemma / 2048 nemotron / 4096 qwen3)
EMBEDDING_QUERY_PREFIX / EMBEDDING_PASSAGE_PREFIX   RERANKER_BACKEND=llama-server|vllm
RERANKER_MIN_SCORE (0.0 = off; measure from Phoenix reranker.top_score before setting)   RERANKER_DOC_HEADER (false; reranker scores Document|Section|Clause + text, agent sees bare text)
BM25_ENABLED (off)                        PHOENIX_ENDPOINT (Docker: http://phoenix:6006/v1/traces)
TEAMS_TENANT_ID / CLIENT_ID / CLIENT_SECRET / REFRESH_TOKEN
TEAMS_IDLE_POLL_INTERVAL (5s = no slowdown since 2026-12-15) / TEAMS_BUSINESS_HOURS_START_UTC / _END_UTC (07-19 UTC Mon-Fri, used only if idle is raised) / TEAMS_MESSAGES_PAGE_SIZE (5, $top per chat)
TEAMS_SHUTDOWN_GRACE_SECONDS (12, SIGTERM drain; must stay under the bot service's stop_grace_period — 30s in docker-compose-remote.yml)
ROUTER_ENABLED (kill switch) / ROUTER_LLM_MODEL (blank=main LLM) / ROUTER_CONFIDENCE_FLOOR (0.6) / POLICY_LIST_MODE=off|watch|on (off) / POLICIES_PAGE_URL (blank = no link)
QUERY_REWRITE=off|multi|multi_titles|hyde (off)  QUERY_REWRITE_TIMEOUT (20s) — reranker + agent always see the original question
```

## Critical Constraints — never violate

- `temperature=0.0` always (deterministic compliance answers).
- Agent must never answer without citing a retrieved chunk; citations come ONLY from retrieved chunk metadata (no hallucination).
- If `search_policies` returns `NO_RELEVANT_POLICY_FOUND` → escalate.
- `init_observability()` must run FIRST in every entry point (before any LlamaIndex/Ollama import).
- Never cache the LLM client across requests (no `lru_cache` on `get_llm`, no module-level client) — `_run_rag` uses a fresh `asyncio.run()` loop per request. See the gotchas table.
- **Exactly one worker thread** consumes `_work_q` — `search_policies`' module globals (`_retrieval_unavailable`, `_last_search_results`) are reset-then-read across one full retrieval call inside `prefetch()` — tens of ms warm, up to ~1.6s cold (see the keep_alive gotcha row), plus unmeasured reranker latency — before the agent even exists. Narrower than the old ~16s agent-run window, not safer: a second worker can still interleave a reset with another's read and silently turn a transient infra failure into a false content escalation.

## Code Style

- Follow best coding practices; match the conventions of the surrounding code.
- **Imports always at the top of the module** — never inside functions.

## Gotchas / Lessons Learned

| Pitfall | Fix |
|---|---|
| `OpenAILike` agent emits ReAct text instead of tool calls | Set `is_function_calling_model=True`. Do NOT set `response_format=json_object` (kills tool-call emission). |
| Word numbering jumps between sections | `NumberingResolver` continues the level-0 counter across multiple `numId`s. |
| `from rag.tools.search_policies import _last_search_results` returns stale data | Use `import rag.tools.search_policies as sp; sp._last_search_results`. |
| Eval matches the wrong field | Eval matches `section`/`clause` (names), NOT `section_display`. |
| `\n` in `.env` sent literally to reranker/embedding | Code converts `\\n`→`\n` in `RERANKER_QUERY_TEMPLATE` and `EMBEDDING_QUERY_PREFIX`. |
| Reranker scores compressed / model rejected | vLLM needs full Qwen3 chat template + model name == `--served-model-name`; llama-server uses simple template, any non-empty name. Falls back to original order on error — never blocks. |
| Embedding dim mismatch on re-ingest | Delete the Qdrant collection before re-ingesting with a different embedding model. |
| Teams rendering broken / duplicated | Limited HTML only: `<p> <b> <i> <ul>/<li> <hr>` — no `<div style>`. Don't repeat answer text in citations. |
| Teams refresh token not loading | Bot prefers `channels/teams/data/refresh_token.json` (rotated) over `.env` (seed). |
| Multi-citation eval flags valid answers | Add alt `expected_citations` + `"match_mode":"any"` at the TOP level of the test-case JSON. |
| A NameError ships in an entry-point script | Nothing executes `main()` in `eval/run_experiment.py` or `scripts/*` — the unit tests inspect their AST, which is not the same as running them. A local renamed in main() on 2026-10-06 kept one stale use and raised `NameError` after the banner printed, on a 61-question GPU eval, past the version assertion. `tests/unit/test_no_undefined_names.py` is the dependency-free net: every name a top-level function reads must be bound in its own subtree, at module level, or in builtins. |
| Eval task fails under Phoenix | Experiment task fns must be sync `def`, not `async` — Phoenix `run_experiment` is synchronous. |
| Bot can't reach Phoenix in Docker | Override `PHOENIX_ENDPOINT=http://phoenix:6006/v1/traces` in compose. |
| Tool raises an exception (e.g. Qdrant down) but `_run_rag`'s try/except never sees it | **Historical — applied only while `search_policies` was an agent tool; kept for the next tool.** `AgentWorkflow` **swallows tool exceptions** and feeds them to the LLM as an observation, so the failure was visible only via a flag (`sp._retrieval_unavailable`) checked in a post-run block. The agent is tool-free now (search-first branch): there is no tool call left for `AgentWorkflow` to swallow, and that post-run check was deleted in Task 5 as unreachable, not moved. The lesson still stands for whenever a tool is added back: detect infra failure *inside* the tool itself, not by catching at `agent.run()`. |
| LLM-down not classified as transient | A dead Ollama LLM raises **builtins `ConnectionError`/`TimeoutError`** (the `ollama` client re-wraps httpx), NOT an httpx type. `is_transient` must catch these + `ollama.ResponseError`/`openai` 5xx — see `_TRANSIENT_TYPES`. Verify infra changes against the LLM path, not just retrieval. |
| Bot log empty / "not starting" when output redirected to a file | Python block-buffers stdout when not a TTY. Start with `python -u` (unbuffered) — the bot was alive and polling, just not flushing. |
| Stale `bot_state.json` floods the channel with backlog | `_load_state` clamps `last_check` on startup: if older than `TEAMS_MAX_STATE_AGE_MINUTES` (default 60) it resets to `now − lookback` and warns. Normal restarts (downtime < that) still resume; long downtime can't flood. |
| Router live test imports `rag.router` inside the test fn (not at top) | Deliberate exception to imports-at-top: a module-top import pulls llama-index at pytest **collection** on every offline run, but `tests/live/` runs only on opt-in (`LIVE_LLM=1`). Keep it function-local. |
| Qwen3 on `openai-compatible` silently thinks | `get_llm()`'s Ollama branch sets `thinking=False`; the `OpenAILike` branch needs `additional_kwargs={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}`. Measured 34.5s vs 2.2s for one router call — and it still parses, so it degrades quietly. |
| Caching the LLM client (`lru_cache(get_llm)`, module-level `Ollama`) breaks every other question with `RuntimeError: Event loop is closed` | `_run_rag` uses `asyncio.run()` per request; llama-index's `Ollama` reuses one `httpx.AsyncClient` across loops. Not transient → false content escalation. Build a fresh client per call (guarded by `test_get_llm_builds_a_fresh_client_per_call`), or give the worker a persistent loop first. |
| `⚠️ Policy service temporarily unavailable` reaches users; log shows repeated `AgentWorkflowStartEvent` cycles ending in `[worker] Unavailable notice sent` | Not a bot bug — retry-then-notice is the resilience layer working as designed. Root cause: a 5-condition Ollama crash — MoE model + constrained decoding (incl. tool-calling) + `think:false` + `num_ctx`≥4352 measured on our box, allocated not tokens used (upstream reports ≥8192) + host flash attention, all five required. Specific to tool-calling requests, not a poisoned runner — plain requests keep working; the apparent self-heal was likely our own diagnostic `curl` resetting `keep_alive`. Confirm with `curl http://172.20.0.22:11434/api/ps`. Upstream: ollama/ollama#17434 (open). Mechanism/matrix/options considered: `docs/superpowers/specs/2026-09-17-ollama-moe-cuda-crash.md`. |
| Removing the `answer` field from the prompt to save tokens | Tried and reverted 2026-12-09 (`docs/superpowers/specs/2026-12-04-cut-off-answers-results.md`). Users never see `answer` — the renderer shows only citations, and `rag/response.py::answer_from_citations` rebuilds it for eval — yet writing it is what keeps the model selective: without it the prompt passed the labelled A/B, but on 58 real questions it declined 14→8 and answered "Can I bring penguin into office" with a keyword-matched clause. The labelled sets hold only answerable questions: any prompt change must also run Phoenix dataset `real-questions-2026-12-09`. |
| Embedding takes ~1.6s per query and Qdrant is 13ms | `/api/embed` was sent without `keep_alive`, so the embedding model fell back to Ollama's **5-minute** default while the chat model held 30m — evicted between questions, so every query paid a reload. Measured 1,589ms vs **27ms** warm. Questions arrive sporadically, so the slow path was the common path. Pass `keep_alive` on every Ollama call, not just the chat one. |
| Manual OTel spans come out as their own disconnected root traces | OpenInference's llama-index instrumentor uses `start_span`, never `start_as_current_span`, and never `attach`es — it threads parentage through its own handler chain, so the ambient context inside a tool is **empty**. Fix is to open one span in `_answer` and attach it (`compliance_request`); everything then nests under it. `run_in_executor` also drops `contextvars` — `search_policies_tool` passes an `async_fn` using `asyncio.to_thread` for that. Both are needed; neither alone works. |
| A deploy re-delivers a question that was already answered | Two graces must stay ordered: `TEAMS_SHUTDOWN_GRACE_SECONDS` (12) **under** the bot service's `stop_grace_period` (30s). Python resumes an interrupted syscall after running a signal handler (PEP 475), so a SIGTERM inside a Graph call waits up to `TEAMS_API_TIMEOUT` before the loop notices — budget for that too. A cold answer (~16s) still exceeds the drain and times out safely: the message stays in flight and is re-delivered. |
| Changing `last_check` logic | It fails in **two opposite directions** — advancing too eagerly loses questions permanently (`_should_process_message` also `_mark_processed`es them), holding too long duplicates answers to everyone. Fixing one is how you create the other, and the persistence path (`_save_state`) is part of any in-memory guard. Five defects so far; `tests/load/` exists to catch the sixth. Mutation-test guards here rather than reading them. |
| Wondering why the agent "ignores" a tool | It is a **FunctionAgent**, not a ReActAgent — `from_tools_or_functions` picks on `is_function_calling_model`, which Ollama reports True. Native tool calls, no ReAct text (that gotcha is `OpenAILike`-only). The model is capable of chaining (measured), but **stops once retrieval returns usable sources**: three probes (explicit order, order at the prompt tail, gating condition stripped) all failed to force a second tool call. Do not add a tool expecting the model to reach for it. |
| A relevance setting that never fires | `MIN_CONFIDENCE_SCORE` applies **only when the reranker is OFF**, and production runs it ON — so it never ran. `RERANKER_MIN_SCORE` is the live floor, on the reranker's 0.0-1.0 score, and it is guarded on that key being *present*: the reranker's fallback path carries no score, and reading a missing one as 0.0 would turn a reranker outage into "no policy exists" for every question. A `.env` key whose field was deleted is the related trap — `extra="ignore"` is required (else a stale key crashes startup) but makes the key invisible, so `config.unknown_env_keys()` names orphans once at startup — **host-side only**: `.env` is dockerignored and injected via `env_file:`, so the deployed bot's silence means the file is absent, not clean. |
| `BM25_ENABLED=true` and the bot refuses to start | Correct behaviour. Sparse vectors live in the collection now; a collection without a `bm25` sparse vector cannot answer a sparse query (Qdrant: `Not existing vector name error`), and that error is NOT transient, so without the preflight every question would become a content escalation. Build one with `scripts/migrate_collection.py --target <name>`. |
| BM25 `k`/`b`/`avg_len` have no effect | A collection-level `Bm25Config` is **accepted and silently discarded** by Qdrant 1.17.1 — the `PUT` returns `ok` and the collection reads back with only `{"modifier": "idf"}`. They work ONLY in per-document `options`, so they must be passed on every upsert and every query (`rag/vector_store.py::bm25_document`). |
| Editing `BM25_AVG_LEN` in `.env` changes nothing | It is a **write-time** setting, unlike `BM25_ENABLED` and the candidate counts beside it: `avg_len` is baked into every stored sparse vector and is inert at query time (measured — the same text stored at 50 vs 256 gives 1.504788 vs 1.652097; changing it query-side alone changes nothing). Re-encode to apply it: `migrate_collection.py` into a fresh collection, or a full re-ingest. Re-ingesting ONE policy after changing it leaves that document normalised differently from the other 1601 and **nothing can detect it** — Qdrant discards collection-level BM25 config, so a stored vector carries no record of what encoded it. Third member of the "a setting that never fires" family, with `MIN_CONFIDENCE_SCORE` and `RERANKER_QUERY_TEMPLATE` — `RETRIEVAL_TOP_K` was the fourth and was deleted 2026-10-02. |
| Sizing a prefetch branch independently of the fused limit | The fused result is drawn from the **union** of the prefetch branches, so a branch smaller than the limit caps the pool — and the shortfall grows as the branches agree, which is what a working hybrid does. Production ran 20/20 against a fused 25 and under-returned silently. `RERANKER_CANDIDATES` now sizes all three, making the union >= the limit by construction. Do not reintroduce a per-branch count. `qdrant.prefetch_limit` on the `search_vectors` span is how you read a deployed build's sizing from a trace — it should always equal `qdrant.limit`. |
| Installing `fastembed` changes retrieval with no error | `cloud_inference=False` is the qdrant-client default and means "encode `models.Document` locally via fastembed". Server-side BM25 works here only because fastembed is absent. `get_qdrant_client()` sets `cloud_inference=True` explicitly — do not remove it, and do not add fastembed. |
| Adding a vector to an existing Qdrant collection | Not possible: `Not existing vector name error`. Any vector-schema change means a new collection plus a migration (`scripts/migrate_collection.py` copies points, keeping dense vectors byte-identical so an A/B isolates the change). **Local and remote Qdrant are separate stores — build on the host that will use it:** the script resolves its URL from `USE_REMOTE_QDRANT` like everything else, so from a laptop it will happily build v2 locally and then `--verify` it locally, fully green, for a collection production cannot see. It prints the URL it used on the first line of every run; read it. Self-hosted inference also works only for built-in models — `qdrant/bm25` resolves, anything else fails with `InferenceService URL not configured`. |
| Eval traces are nowhere in Phoenix's Projects page | They are not supposed to be. `eval/run_experiment.py` calls `init_observability()` (without it there are no `embed_query`/`search_vectors`/`rerank`/LLM spans at all — that call is the whole point), but Phoenix's `run_experiment` files task spans under its OWN per-experiment project and overrides any project registered here. Find them via **Datasets & Experiments → the dataset → the experiment → a row's trace link**, never via Projects. Measured 2026-10-02: a deliberately registered `compliance-bot-eval` was never created (404) while 36 each of `embed_query`/`search_vectors`/`rerank` sat in `Experiment-<hash>`. Corollary: experiments cannot pollute the bot's project, so nothing needs to keep them apart. |
| Eval in a container runs main's pipeline | The image bakes `config.py`/`rag/` at build time; mounting only `eval/` gives you the new harness on old code. Mount `config.py`, `rag/`, `eval/`, `scripts/` together, and assert something version-specific (`ALL_TOOLS == []`, prompt char count) before spending GPU. Full VM runbook: SETUP.md Step 11. |
| Bot 401s on every Graph call and `AADSTS7000222` is buried in the wall | The app registration's **client secret expired** — terminal, not a transient AAD blip, and no restart or retry recovers it. Azure's "New client secret" dialog defaults to 6 months; the watchdog warns 7 days ahead from the `# Expires: YYYY-MM-DD` line in the deployed `~/rag/.env`. `auth.py` now says so once per occurrence, with the opposite fixes for `invalid_client` (rotate the secret) and `invalid_grant` (device-code sign-in) — pointing at the wrong one costs a live token. After rotating, `up -d`, **not** `restart`: restart reuses the environment the container was created with. Then replace that `# Expires:` line (SETUP.md "Watchdog alert" step 5); the portal is otherwise the only place the date exists. SETUP.md Step 10. |
| A chat-list skip, dedup or watermark check that compares a bare Graph message id | `processed_messages` is keyed by `_message_key(chat_id, id)`, never the raw id — Graph documents `chatMessage.id` as unique only *within* its chat and they are millisecond epochs, so two chats collide routinely. A bare comparison fails both ways: it never matches a stored key (the check silently does nothing and looks implemented), and where it does match it skips a chat because a *different* chat handled that millisecond. The 2026-09-16 plan's own Task 5 snippet had this; `_message_key` postdates the plan. Treat every code block in a plan older than a few weeks as needing a re-read against current signatures, not a paste. |
| Tuning `RERANKER_QUERY_TEMPLATE` changes nothing | It is only read on the `llama-server` backend. On `vllm`/`vllm-score` the query is wrapped in a hardcoded Qwen3 chat template; `RERANKER_INSTRUCTION` is the knob that applies there. `config.inert_env_keys()` now warns at startup for this class — a key that is set, and read, but only on a branch you do not run — and unlike `unknown_env_keys()` it fires **inside the container**, because it asks after named keys instead of enumerating the environment. The two predicates live on `Settings` (`reranker_uses_chat_template`, `cosine_floor_applies`); do not re-derive either inline. |

**Not yet implemented:** email escalation. (Tier-A pytest suite exists under `tests/`; Tier-B/C and CI still pending.)
