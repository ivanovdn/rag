"""Teams bot — polls Microsoft Graph API for new messages, runs RAG pipeline directly."""

import base64
import json
import os
import queue
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

import requests

from config import settings
from rag.model_digest import ollama_model_digest
from rag.quotes import add_lead_ins
from channels.teams.utils import html_to_text, safe_get_nested, strip_html
from channels.teams.renderer import (
    ACK_HTML,
    HELP_HTML,
    WELCOME_HTML,
    render_answer,
    render_escalation,
    render_error,
    render_out_of_scope,
    render_policy_location,
    render_policy_overview,
    render_policy_topic,
    render_policy_topic_empty,
    render_unavailable,
    render_unintelligible,
)

GRAPH_API = "https://graph.microsoft.com/v1.0"
STATE_FILE = Path("channels/teams/data/bot_state.json")
PID_FILE = Path("channels/teams/data/bot.pid")

# Graph pages /me/chats at 20 per page by default; 50 is the documented maximum.
# Fewer pages per cycle — and _get_all_pages follows @odata.nextLink for the rest.
_CHATS_PAGE_SIZE = 50
# Hard caps on backward/forward pagination. Both guard against the same class of
# failure: a page fetch that never terminates (a cyclic or self-referential
# @odata.nextLink) would spin the poll thread forever without ever raising, so
# consecutive_errors never trips and the bot goes silently dead while still
# "running". Bounding every pagination loop means the worst case is a loud log
# line and an incomplete cycle, never a hang.
_CHATS_MAX_PAGES = 20      # /me/chats: bounds a cyclic/self-referential nextLink
_MESSAGES_MAX_PAGES = 10   # per-chat messages: bounds how far back a burst pages
# A chat is skipped on its preview's time only when that time is this far before
# last_check. The chats that need the skip are dormant -- hours or days old -- so the
# margin costs nothing, and it absorbs any rounding or skew between the preview's
# createdDateTime and the message's own, which has not been checked against live
# Graph (the 2026-10-07 probe confirmed the field is present, not its precision).
_PREVIEW_SKIP_MARGIN = timedelta(seconds=60)

# Branch review Fix D: this reach constant sets a ceiling on outage recovery,
# not just burst handling. Once an outage runs longer than roughly
# _MESSAGES_MAX_PAGES x teams_messages_page_size messages of traffic in a
# chat, that chat can no longer page back far enough to reach the frozen
# last_check once it recovers — so it stays "incomplete" AFTER the underlying
# failure has cleared, and the hold runs all the way to Ruling G's
# force-advance (teams_max_state_age_minutes) regardless. That makes a
# full-length hold the NORMAL outcome of a long outage, not a worst case —
# which is what makes the resident-size growth in Fix B/C's comments
# (measured: 1723 ids / 136 KB for one full hold at 30 users) an expected
# operating point, not an anomaly to chase.

# Branch review Fix C: _load_state logs (never truncates) above this multiple
# of teams_max_processed_messages — see _load_state for why truncation itself
# would be the bug.
_ABNORMAL_PROCESSED_MESSAGES_MULTIPLIER = 10

# Shutdown sentinel for _work_q. A unique object rather than None so a malformed
# job can never be mistaken for it: the only producer is _graceful_shutdown, and
# its job is to unblock a worker parked in the blocking _work_q.get() so the
# thread can exit instead of being killed mid-answer.
_WORKER_STOP = object()

# Bounded retry for transient Graph failures (timeouts, connection errors, 5xx).
# Deliberately short and deliberately local: rag.resilience is for the model/vector
# backends, its _TRANSIENT_TYPES does not cover requests' exceptions, and importing it
# here would pull qdrant_client/openai into this module's header (observability-first).
# The poll thread's ack goes through the same call, so this must not become a stall.
_GRAPH_RETRY_BACKOFFS: tuple[float, ...] = (0.5, 1.0)

def _message_key(chat_id, message_id):
    """Identify a message by chat AND id.

    Graph documents chatMessage.id as unique within its containing chat, not
    globally — in practice they are millisecond epochs, so two people posting in
    different chats in the same millisecond collide and the second would be
    silently skipped as already-processed. A plain string, not a tuple, because
    processed_messages is persisted as a JSON list and tuples do not round-trip.
    """
    return f"{chat_id}:{message_id}"


def _run_rag(question: str) -> dict:
    """Run the RAG pipeline directly (no HTTP). Returns a result dict.

    Outcomes:
      - {"status": "unavailable"}            transient backend failure (retried)
      - {"answer", "citations", "escalation", ...}  rag.response.parse_agent_response's dict;
        "answer" is built from the citations, never the model's own text
    """
    # Deferred imports: init_observability() (start_teams_bot.py) must run before LlamaIndex loads.
    import asyncio
    from rag.agent import build_agent
    from rag.response import parse_agent_response
    from rag.resilience import retry_transient, is_transient, RETRY_BACKOFFS
    from rag.observability import record_infra_unavailable
    from rag.search_first import compose_agent_input, prefetch

    try:
        pre = prefetch(question)
    except Exception as e:
        # search_policies already intercepts transient failures itself and
        # returns a status instead of raising (embed_query/search_vectors are
        # wrapped in retry_transient + is_transient inside
        # rag/tools/search_policies.py, which re-raises only when
        # is_transient(exc) is False) — so anything that escapes prefetch() here
        # is non-transient by construction, the same class the LLM branch below
        # already escalates. Without this try/except the exception propagated
        # straight out of _run_rag and past _answer's compliance_request span,
        # which never got an "outcome" attribute — invisible in the Phoenix
        # outcome breakdown — before landing in _worker_loop's catch-all, which
        # sends a generic "something went wrong" reply instead of the
        # escalation the spec promises. Truncated like the transient branch's
        # log message below: an exception string can be arbitrarily long. The
        # reply never shows it (render_escalation takes no reason).
        print(f"RAG pipeline error (retrieval): {e}")
        msg = str(e)
        if len(msg) > 200:
            msg = msg[:200] + "..."
        return {
            "answer": "",
            "citations": [],
            "escalation": {"needed": True, "reason": msg},
        }
    if pre.status == "unavailable":
        return {"status": "unavailable"}
    if pre.status == "no_match":
        return {
            "answer": "",
            "citations": [],
            "escalation": {
                "needed": True,
                "reason": "No relevant policy was found for this question.",
            },
            "parse_success": True,
        }

    async def _run():
        agent = build_agent()
        return await agent.run(user_msg=compose_agent_input(question, pre.sources))

    try:
        response = retry_transient(lambda: asyncio.run(_run()))
    except Exception as e:
        if is_transient(e):
            record_infra_unavailable("llm", type(e).__name__, len(RETRY_BACKOFFS))
            msg = str(e)
            if len(msg) > 200:
                msg = msg[:200] + "..."
            # +1: retry_transient makes len(backoffs)+1 total calls (its own docstring) —
            # the retries_attempted passed above is deliberately the smaller retry count,
            # not the call count. Different numbers on purpose; don't "fix" them to match.
            print(
                f"[worker] Unavailable (llm): {type(e).__name__}: {msg}; "
                f"gave up after {len(RETRY_BACKOFFS) + 1} attempts"
            )
            return {"status": "unavailable"}
        print(f"RAG pipeline error: {e}")
        return {
            "answer": "",
            "citations": [],
            "escalation": {"needed": True, "reason": str(e)},
        }

    result = parse_agent_response(str(response))
    try:
        return add_lead_ins(result, pre.sources)
    except Exception as e:
        # The lead-in is cosmetic (rag/quotes.py): a bug in it must never cost the answer.
        print(f"[worker] WARNING: lead-in step failed, answer sent without it: {type(e).__name__}: {e}")
        return result


def _polling_summary() -> str:
    """The startup line saying how often Graph is polled."""
    fast, idle = settings.teams_poll_interval, settings.teams_idle_poll_interval
    if fast == idle:
        return f"Polling every {fast}s, around the clock"
    start, end = settings.teams_business_hours_start_utc, settings.teams_business_hours_end_utc
    return f"Polling every {fast}s ({start:02d}-{end:02d} UTC Mon-Fri), {idle}s otherwise"


def _startup_identity() -> tuple[list[str], str]:
    """The startup banner's answer to "which code, and which model, is this?"

    Neither is visible anywhere else at runtime. The image bakes the code at build
    time, so `git pull` on the host changes nothing until a rebuild -- the
    2026-10-08 audit found a day-old image still running after a merge, and could
    tell only from the ABSENCE of a log line. And LLM_MODEL names a tag on a host
    this project does not own, which moves whenever anyone there re-pulls it.

    Diagnostic only: a model host that does not answer costs a line of text,
    never the start. Hence the broad except -- whatever goes wrong reading
    /api/tags, the bot still has to come up and poll.

    Returns the banner lines and the 12-digit digest they reported ("" when none
    was read), which run() keeps for the compliance_request span.
    """
    build = f"Build: {settings.git_commit}"
    if settings.git_commit == "unknown":
        build += " (image built without GIT_COMMIT; see SETUP.md, Docker Deployment)"
    lines = [build]

    # That backend reads OPENAI_MODEL and OPENAI_API_BASE (rag/agent.py get_llm),
    # and has no /api/tags to ask.
    if settings.llm_backend == "openai-compatible":
        lines.append(
            f"LLM: {settings.openai_model} ({settings.openai_api_base}; "
            "openai-compatible, no digest to read)"
        )
        return lines, ""

    from rag.agent import request_budget_ok  # deferred: observability-first, like _answer's

    if not request_budget_ok(settings.ollama_num_ctx, settings.ollama_num_predict):
        lines.append(
            f"WARNING: OLLAMA_NUM_PREDICT={settings.ollama_num_predict} does not fit beside the "
            f"largest observed prompt in OLLAMA_NUM_CTX={settings.ollama_num_ctx}; long prompts "
            "will be trimmed by Ollama"
        )

    url = settings.active_ollama_url
    expected = settings.llm_model_digest.strip().lower()
    try:
        digest = ollama_model_digest(url, settings.llm_model).lower().removeprefix("sha256:")
    except Exception as exc:
        reason = str(exc) if isinstance(exc, LookupError) else type(exc).__name__
        lines.append(f"LLM: {settings.llm_model} ({url}) -- digest unavailable: {reason}")
        if expected:
            # Silence would read as a pass.
            lines.append(
                f"WARNING: could not confirm {settings.llm_model} still resolves to "
                f"{expected} (LLM_MODEL_DIGEST) -- the check did not run, which is "
                "not the same as passing."
            )
        return lines, ""

    short = digest[:12]
    if expected and digest.startswith(expected):
        lines.append(f"LLM: {settings.llm_model} @ {short}, as expected ({url})")
        return lines, short
    lines.append(f"LLM: {settings.llm_model} @ {short} ({url})")
    if expected:
        lines.append(
            f"WARNING: {settings.llm_model} now resolves to {short}, not the expected "
            f"{expected} (LLM_MODEL_DIGEST). The tag moved on the model host; "
            "anything measured against the old weights no longer describes production."
        )
    return lines, short


def _identity_lines() -> list[str]:
    return _startup_identity()[0]


# Outcomes where the user did not get what the bot is for: an outage, an answer
# that could not be read, or one that cited nothing. A model's own escalation is
# not here -- that is the bot working as designed.
_FAILED_OUTCOMES = frozenset({"unavailable", "escalated_parse_failure", "escalated_ungrounded"})


def _finish_request_span(span, meta: dict, outcome: str, html: str, delivered: bool) -> None:
    """Fill the root span's Phoenix columns: output, metadata, status.

    output is exactly the reply sent, as plain text. Called after the send, so
    `delivered` is known. Never called on an exception: start_as_current_span
    marks those ERROR itself, and an OK set here first would make that ERROR a
    no-op (OTel treats OK as final).
    """
    # Deferred: observability-first, like _answer's imports.
    from openinference.semconv.trace import OpenInferenceMimeTypeValues, SpanAttributes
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


class _ListReply(NamedTuple):
    """A policy-list reply, in _reply's terms. `log` is the "[worker] ..." success line."""

    outcome: str
    html: str
    log: str
    retry: bool = False


def _build_list_reply(kind, topic: str, question: str) -> tuple[list[str], _ListReply | None]:
    """The reply for a policy-list question, and the policy names it lists.

    A reply of None means answer normally: "where" with no POLICIES_PAGE_URL has
    nothing to point to. Raises on any failure -- _policy_list records it and
    answers normally, so a list failure is never worse than today. The names
    come from the collection, never from the model.
    """
    # Deferred: init_observability() must run before LlamaIndex loads, as in _run_rag.
    from rag.policy_catalog import group_titles
    from rag.policy_list import ListKind, topic_policies
    from rag.vector_store import read_policy_titles

    url = settings.policies_page_url
    if kind == ListKind.WHERE:
        if not url:
            return [], None
        return [], _ListReply("policy_list", render_policy_location(url), "Policy location reply sent")
    if kind == ListKind.ALL:
        groups = group_titles(read_policy_titles())
        if not groups:
            raise ValueError("the collection has no policy titles")
        names = [name for _, members in groups for name in members]
        return names, _ListReply("policy_list", render_policy_overview(groups, url), "Policy overview reply sent")
    if kind == ListKind.TOPIC:
        found = topic_policies(question)
        if found.status == "unavailable":
            return [], _ListReply("unavailable", render_unavailable(), "Unavailable notice sent", True)
        if found.status == "no_match":
            return [], _ListReply("policy_list", render_policy_topic_empty(topic, url),
                                  "Policy topic reply sent (no match)")
        if found.status == "ok":
            return list(found.names), _ListReply("policy_list", render_policy_topic(topic, found.names, url),
                                                 "Policy topic reply sent")
        raise ValueError(f"unexpected topic search status {found.status!r}")
    raise ValueError(f"no list reply for kind {kind!r}")


class TeamsBot:
    def __init__(self, token_refresher):
        self.token_refresher = token_refresher
        self._my_user_id = None
        # Set by run() from the startup banner's /api/tags read; "" until then, or
        # when it could not be read. Read ONCE: per request it would add a network
        # call to every answer, and the banner already warns when it has moved.
        self._llm_digest_at_startup = ""
        state = self._load_state()
        self.last_check = state["last_check"]
        self.processed_messages = state["processed_messages"]
        # Wall-clock time the current last_check hold began; None when not held.
        # process_new_messages sets this the first cycle any fetch comes back
        # incomplete, and clears it the moment last_check next advances (normally
        # or by the force-advance below). Mirrors _load_state's startup staleness
        # clamp, but enforced continuously at runtime: an unbounded hold lets
        # _cleanup_processed_messages evict ids the frozen watermark still needs,
        # and Ruling B's own back-paging then re-fetches and re-answers them — see
        # process_new_messages for the bounded force-advance that prevents it.
        self._hold_since: datetime | None = None
        # EXACTLY ONE worker consumes this queue. Do not raise the worker count.
        # rag/tools/search_policies.py keeps _retrieval_unavailable and
        # _last_search_results as module globals. prefetch() (search-first,
        # Task 5) resets then reads both itself across one full retrieval call
        # (see the keep_alive gotcha in CLAUDE.md) — narrower than the old
        # ~16s agent-run window, not safer: a second worker can still
        # interleave a reset with another's read and turn a transient infra
        # failure into a false content escalation, silently.
        # Fix those globals (ToolCallResult.tool_output is per-request) before
        # ever running more than one.
        self._work_q: "queue.Queue[tuple[str, str, str, str, float]]" = queue.Queue()
        self._worker: threading.Thread | None = None  # started by _ensure_worker() in run()
        # message key -> createdDateTime, for messages accepted but not yet answered.
        self._inflight: dict[str, datetime] = {}
        self._inflight_lock = threading.Lock()
        # Guards _ensure_worker: self._worker is assigned before start(), so two
        # concurrent callers would each see a not-alive worker and start their own.
        # Only the poll thread calls it today — this keeps the one-worker invariant
        # true in code rather than by convention.
        self._worker_lock = threading.Lock()
        # Set by the SIGTERM handler (see _install_signal_handler). Read by the
        # poll loop, waited on between cycles, and checked by the worker before it
        # starts anything new.
        self._shutdown = threading.Event()

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _load_state(self):
        now = datetime.now(timezone.utc)
        fresh_check = now - timedelta(minutes=settings.teams_initial_lookback_minutes)
        default = {
            "last_check": fresh_check,
            "processed_messages": {},
        }
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
            last_check = datetime.fromisoformat(data["last_check"])
            # dict, not set: insertion order is what makes eviction genuinely oldest-first.
            processed = dict.fromkeys(data.get("processed_messages", []))
            # Branch review Fix C: visibility only, never a cap here. _load_state
            # used to inherit a size bound for free, because the writer
            # (_save_state) capped the file on every save — it no longer does
            # (Fix 2 removed that slice; _cleanup_processed_messages, gated on
            # fully_synced, is the only eviction site left). Truncating on load
            # would drop ids that are still newer than last_check — exactly the
            # duplicate-answer bug this branch spent four rounds eliminating —
            # so this only logs. A full-length hold is the NORMAL outcome of a
            # long outage (see Fix D, next to _MESSAGES_MAX_PAGES), so treat the
            # warning below as "go look", not "something is broken".
            print(f"Loaded {len(processed)} processed message id(s) from {STATE_FILE}")
            abnormal_threshold = _ABNORMAL_PROCESSED_MESSAGES_MULTIPLIER * settings.teams_max_processed_messages
            if len(processed) > abnormal_threshold:
                print(
                    f"WARNING: {len(processed)} processed message ids loaded from "
                    f"{STATE_FILE} — more than {_ABNORMAL_PROCESSED_MESSAGES_MULTIPLIER}x "
                    f"teams_max_processed_messages ({settings.teams_max_processed_messages}); "
                    "worth checking for a chat stuck in a long hold. Visibility only — "
                    "nothing here truncates it."
                )
            # Clamp a stale last_check so a long-stopped bot can't treat the whole
            # backlog as new and answer it all into the channel. Normal restarts
            # (downtime < teams_max_state_age_minutes) still resume from last_check.
            if now - last_check > timedelta(minutes=settings.teams_max_state_age_minutes):
                print(
                    f"WARNING: bot_state last_check {last_check.isoformat()} is older than "
                    f"{settings.teams_max_state_age_minutes} min; clamping to {fresh_check.isoformat()} "
                    "to avoid answering the backlog."
                )
                last_check = fresh_check
            return {"last_check": last_check, "processed_messages": processed}
        except (FileNotFoundError, KeyError, ValueError):
            return default

    def _save_state(self):
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with self._inflight_lock:
            pending_times = list(self._inflight.values())
            pending_ids = set(self._inflight)

        # Persist a watermark BEHIND anything still queued, and keep queued ids
        # out of the processed set, so a restart re-delivers unanswered work
        # instead of skipping it. In-memory last_check still advances, so the
        # running process never re-enqueues what it already holds.
        # Bounded by the staleness clamp in _load_state: this re-delivery guarantee
        # only holds for a restart within teams_max_state_age_minutes. After a longer
        # outage the rewound watermark is discarded by the clamp, and these ids were
        # deliberately left out of processed_messages, so in-flight questions are lost
        # rather than re-delivered. That is the anti-backlog-flood trade, not a bug.
        #
        # Branch review Fix 1: must never persist AHEAD of self.last_check. In the
        # healthy case in-flight times are always <= last_check (a message is only
        # ever in-flight because it was just accepted as newer-than-last_check, and
        # last_check itself only ever advances to cover it in the same cycle), so
        # min(pending) - 1ms already sits behind last_check and this floor changes
        # nothing there — see test_saved_watermark_is_held_before_the_oldest_inflight_message
        # and test_saved_watermark_is_last_check_when_nothing_inflight, unchanged, for that.
        # But while last_check is HELD (frozen behind an unreadable chat), a healthy
        # chat can keep producing in-flight messages far NEWER than the freeze point;
        # without the floor, min(pending) - 1ms then runs ahead of the hold — reproduced
        # as a 28-minute jump — and a restart loads that jumped watermark and marks
        # everything the hold was protecting as old_message, permanently. self._hold_since
        # is not itself persisted, but that is fine: _load_state's own staleness clamp
        # (same teams_max_state_age_minutes) bounds a crash-looping restart the same way.
        watermark = self.last_check
        if pending_times:
            watermark = min(watermark, min(pending_times) - timedelta(milliseconds=1))

        # Branch review Fix 2: no slice here. _cleanup_processed_messages (gated on
        # fully_synced in process_new_messages) is the ONLY place eviction happens —
        # this used to apply its own identical [-teams_max_processed_messages:] slice
        # on every save, held or not, silently dropping ids while the in-memory
        # cleanup was correctly blocked. Persist the set as-is; only in-flight ids
        # are still held back, same as always.
        ids = [mid for mid in self.processed_messages if mid not in pending_ids]
        # Atomic: this file is the sole carrier of the crash-recovery guarantee, and
        # a plain open("w") truncates first — a SIGKILL mid-dump would leave truncated
        # JSON, _load_state would fall back to its default, and every in-flight question
        # would be lost. Write beside it and rename over it (atomic on POSIX; the temp
        # file must be in the same directory, since os.replace across filesystems is not).
        tmp_file = STATE_FILE.with_name(STATE_FILE.name + ".tmp")
        with open(tmp_file, "w") as f:
            json.dump(
                {
                    "last_check": watermark.isoformat(),
                    "processed_messages": ids,
                },
                f,
                indent=2,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, STATE_FILE)

    # ------------------------------------------------------------------
    # PID lock
    # ------------------------------------------------------------------

    @staticmethod
    def _pid_is_running(pid):
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ProcessLookupError):
            return False

    def _acquire_pid_lock(self):
        PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        my_pid = os.getpid()
        if PID_FILE.exists():
            try:
                existing_pid = int(PID_FILE.read_text().strip())
                # In Docker, both old and new containers run as PID 1 — the file
                # is stale across restarts. Same-PID always means stale.
                if existing_pid != my_pid and self._pid_is_running(existing_pid):
                    print(f"Another bot instance is already running (PID {existing_pid}). Exiting.")
                    sys.exit(1)
            except ValueError:
                pass
        PID_FILE.write_text(str(my_pid))

    def _release_pid_lock(self):
        try:
            PID_FILE.unlink(missing_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Graph API helpers
    # ------------------------------------------------------------------

    def _get_headers(self):
        token = self.token_refresher.get_access_token()
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def _api_request(self, url, method="GET", json_data=None, retry=False):
        """Call Graph. With retry=True, transient failures get a bounded retry.

        `retry` is OPT-IN, and deliberately off by default. Retrying costs up to
        ~31s of wall clock, and the poll thread must never block that long — that is
        the whole point of the worker queue. Its calls (chat list, per-chat messages,
        the ack) are self-healing anyway: the loop comes back in teams_poll_interval
        seconds and re-reads the same chats, so a transient miss there costs nothing.
        Turn it on ONLY where a lost call cannot be recovered by the next poll — the
        worker's reply in _answer, where ~16s of GPU work is already spent and a
        failed send leaves the user with an acknowledgement and nothing else.

        Retries timeouts, connection errors and 5xx — a Graph blip that clears. Never
        retries 4xx: a deleted chat or a bad payload will not come back, and retrying
        it only burns a poll cycle. Returns None once the attempts are exhausted.
        """
        backoffs = _GRAPH_RETRY_BACKOFFS if retry else ()
        for attempt in range(len(backoffs) + 1):
            try:
                if method == "GET":
                    response = requests.get(url, headers=self._get_headers(), timeout=settings.teams_api_timeout)
                elif method == "POST":
                    response = requests.post(url, json=json_data, headers=self._get_headers(), timeout=settings.teams_api_timeout)
                else:
                    return None

                response.raise_for_status()

                if method == "POST":
                    try:
                        return response.json() or True
                    except Exception:
                        return True
                data = response.json()
                return data if data else None

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                reason = f"{type(e).__name__} for {url}"
            except requests.exceptions.HTTPError as e:
                status = getattr(e.response, "status_code", None)
                if status is None or status < 500:
                    print(f"HTTP error for {url}: {e}")
                    return None
                reason = f"HTTP {status} for {url}"
            except Exception as e:
                print(f"Request failed for {url}: {e}")
                return None

            if attempt < len(backoffs):
                delay = backoffs[attempt]
                print(f"Transient Graph failure ({reason}); retrying in {delay}s")
                time.sleep(delay)
            elif backoffs:
                print(f"Transient Graph failure ({reason}); gave up after "
                      f"{len(backoffs) + 1} attempts")
            else:
                print(f"Transient Graph failure ({reason}); not retried")
        return None

    def _send_message(self, chat_id, text, content_type="html", retry=False):
        """Send to a chat. See _api_request for when `retry` may be turned on."""
        url = f"{GRAPH_API}/me/chats/{chat_id}/messages"
        payload = {"body": {"contentType": content_type, "content": text}}
        return self._api_request(url, method="POST", json_data=payload, retry=retry)

    def _get_all_pages(self, url):
        """GET a Graph collection, following @odata.nextLink until exhausted.

        Graph pages every collection. Reading only the first page of /me/chats
        silently stops polling chats past the first 20 — invisible at 5 users,
        a dropped-user bug at 30.

        Returns (items, complete). `complete` is False when a page fetch failed,
        the page cap (_CHATS_MAX_PAGES) was hit, or a @odata.nextLink was revisited
        (a cyclic or self-referential link would otherwise spin this loop, and
        therefore the poll thread, forever). Running out of @odata.nextLink is the
        only normal, complete termination.

        The caller must not treat an incomplete result as the full chat list: see
        process_new_messages, which holds last_check when this returns incomplete
        so chats behind the gap are retried next cycle instead of being marked
        "already seen" and lost for good.
        """
        items = []
        seen_urls = set()
        pages = 0
        while url:
            if pages >= _CHATS_MAX_PAGES:
                print(
                    f"WARNING: /me/chats pagination hit the {_CHATS_MAX_PAGES}-page cap; "
                    "treating the chat list as incomplete this cycle"
                )
                return items, False
            if url in seen_urls:
                print(
                    "WARNING: @odata.nextLink on /me/chats repeated a URL already "
                    "fetched this cycle (cyclic or self-referential link?); stopping "
                    "pagination and treating the chat list as incomplete this cycle"
                )
                return items, False
            seen_urls.add(url)
            pages += 1
            data = self._api_request(url)
            if not data:
                return items, False
            items.extend(data.get("value", []))
            url = data.get("@odata.nextLink")
        return items, True

    def _get_chat_messages(self, chat_id):
        """Fetch one chat's new messages, paging backward until the window covers last_check.

        A fixed $top page only returns the newest N messages. That is enough in
        the steady state — a quiet chat's newest teams_messages_page_size messages
        already reach back past last_check — but two things make a burst of more
        than N messages in one chat ordinary rather than exotic: the idle interval
        is up to teams_idle_poll_interval seconds, and the bot itself posts 2
        replies (ack, answer) into the same chat per question. A
        fixed small page then silently drops the oldest messages in the burst, and
        also breaks restart re-delivery: a message correctly held in-flight and
        rewound in the persisted watermark becomes unfetchable once enough newer
        messages push it off the single page.

        So: follow @odata.nextLink, accumulating pages, until the oldest message
        retrieved so far is at or before self.last_check — at that point the
        window provably covers everything the watermark claims is unprocessed.
        Capped at _MESSAGES_MAX_PAGES; a short chat history that runs out of
        @odata.nextLink first is a normal, complete result, not a failure.

        Returns (messages, complete). `complete` is False when the page cap was
        hit, or a page fetch failed, before the window reached last_check — the
        caller must not let this chat's absence of older messages advance the
        global last_check watermark this cycle (same reasoning as _get_all_pages).
        """
        messages = []
        oldest_seen = None
        url = (
            f"{GRAPH_API}/me/chats/{chat_id}/messages"
            f"?$top={settings.teams_messages_page_size}"
        )
        for _ in range(_MESSAGES_MAX_PAGES):
            data = self._api_request(url)
            if not data:
                print(
                    f"WARNING: message fetch failed for chat {chat_id}; treating this "
                    "chat as incomplete this cycle so the watermark is not advanced "
                    "past unread messages"
                )
                return messages, False
            page = data.get("value", []) or []
            messages.extend(page)
            for message in page:
                stamp = (message or {}).get("createdDateTime")
                if not stamp:
                    continue
                try:
                    created = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                except ValueError:
                    continue
                if oldest_seen is None or created < oldest_seen:
                    oldest_seen = created
            if oldest_seen is not None and oldest_seen <= self.last_check:
                return messages, True
            url = data.get("@odata.nextLink")
            if not url:
                return messages, True  # short history; ran out of pages normally
        print(
            f"WARNING: message paging for chat {chat_id} hit the {_MESSAGES_MAX_PAGES}-page "
            f"cap without reaching last_check ({self.last_check.isoformat()}); treating this "
            "chat as incomplete this cycle so the watermark is not advanced past unread messages"
        )
        return messages, False

    # ------------------------------------------------------------------
    # Message processing
    # ------------------------------------------------------------------

    def _handle_inbound(self, chat_id, message_text, sender_name="Unknown",
                        message_key=None, created_time=None):
        """Poll thread: answer cheap cases inline, acknowledge and enqueue the rest.

        Nothing here may make an LLM call — the poll loop must keep polling.
        """
        if not message_text or not message_text.strip():
            return False

        text = message_text.strip()

        if text.lower() in ("start", "/start", "help", "/help"):
            self._send_message(chat_id, HELP_HTML)
            return True

        if text == "[media/emoji]":
            return True

        if message_key and created_time:
            with self._inflight_lock:
                self._inflight[message_key] = created_time
        else:
            # Untracked: the watermark advances past this message, so a crash before
            # it is answered drops it silently. Unreachable from process_new_messages
            # (_should_process_message rejects messages with no id or no parseable
            # timestamp) — log it rather than let a future caller lose work quietly.
            print(
                f"WARNING: enqueuing untracked message in {chat_id} "
                f"(message_key={message_key!r}, created_time={created_time!r}); "
                "a crash before it is answered will drop it"
            )

        # Enqueue first: a slow ack POST must not delay the work it acknowledges.
        # In-flight registration stays above both, so a crash anywhere here re-delivers.
        # monotonic, not wall clock: this is a duration, and it must not be skewed by
        # an NTP step. The worker turns it into compliance_request.queue_wait_ms — the
        # only record of what the USER waited. The span itself opens after the dequeue,
        # so without this a question that sat 35s behind four others still reports ~7s.
        self._work_q.put((chat_id, text, sender_name, message_key or "", time.monotonic()))
        # Depth right after enqueueing, so it shows how deep this sender landed in the
        # backlog. qsize() is approximate under concurrency — fine for a log line, not
        # worth a lock. Kept immediately adjacent to process_new_messages' "New message
        # from ..." print: the gap between those two lines is the ack latency.
        depth = self._work_q.qsize()
        acked = self._send_message(chat_id, ACK_HTML)
        if acked:
            print(f"Ack sent to chat {chat_id} (queue depth {depth})")
        else:
            # User-visible degradation: they'll get an answer out of nowhere with no
            # acknowledgement. The question itself is not lost — it was enqueued above.
            print(
                f"ERROR: ack not delivered to chat {chat_id} (queue depth {depth}); "
                "question is still queued and will be answered without ever being acknowledged"
            )
        return True

    def _worker_loop(self):
        """The single consumer. See the __init__ comment before adding a second."""
        while True:
            job = self._work_q.get()
            # Stop before STARTING new work: either the shutdown sentinel (which is
            # what unblocks an idle get()), or the shutdown event, since the ~16s a
            # fresh question needs is no longer available. Either way the unstarted
            # job is still in _inflight, so _save_state keeps its id out of
            # processed_messages and holds the watermark behind it — the next start
            # re-delivers it. An answer already in progress is NOT abandoned here;
            # _graceful_shutdown waits for it, up to the grace.
            if job is _WORKER_STOP or self._shutdown.is_set():
                self._work_q.task_done()
                return
            chat_id, text, sender_name, message_key, queued_at = job
            try:
                if not self._answer(chat_id, text, sender_name=sender_name,
                                    queued_at=queued_at):
                    # The answer was produced but the reply POST failed even after
                    # retries. Nothing re-sends it — the user has an ack and then
                    # silence — so say so loudly instead of dropping it quietly.
                    print(
                        f"[worker] ERROR: answer not delivered to chat {chat_id} "
                        f"(message={message_key or 'unknown'}, question={text[:80]!r})"
                    )
            except Exception as e:
                # Log the detail; never send raw exception text to a user — the
                # renderer does not HTML-escape, and today these never reach the chat.
                print(f"[worker] Error answering in {chat_id}: {e!r}")
                self._send_message(
                    chat_id,
                    render_error(text, "Something went wrong while looking this up."),
                )
            finally:
                if message_key:
                    with self._inflight_lock:
                        self._inflight.pop(message_key, None)
                self._work_q.task_done()

    def _ensure_worker(self):
        """Start the single worker, or restart it if it has died.

        Called once at startup and once per poll cycle. A dead worker would
        otherwise be silent: the poll thread keeps acknowledging and nobody is
        ever answered.
        """
        with self._worker_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            if self._worker is not None:
                print("ERROR: rag-worker thread died; restarting it")
            self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="rag-worker")
            self._worker.start()

    def _identity_attributes(self) -> dict[str, str]:
        """What this answer was made with, under the names eval records them by.

        An experiment's metadata carries the same git_commit / system_prompt_sha12 /
        agent_input_sha12 / llm digest (eval/run_experiment.py), so a trace can be
        matched to the experiment that approved its configuration by comparing
        strings. The prompt hashes are computed per request, not at startup: they
        must describe the prompt this answer used, and they cost microseconds.
        The digest is the one read at startup -- the banner says so if it moved.
        """
        from rag.run_identity import (  # deferred: observability-first
            llm_options_identity,
            prompt_identity,
            reranker_identity,
            list_check_prompt_sha12,
            rewrite_identity,
            router_prompt_sha12,
        )

        return {
            "identity.git_commit": settings.git_commit,
            "identity.llm_digest_at_startup": self._llm_digest_at_startup,
            "identity.router_prompt_sha12": router_prompt_sha12(),
            "identity.list_check_prompt_sha12": list_check_prompt_sha12(),
            **{f"identity.{k}": v for k, v in prompt_identity().items()},
            **{f"identity.{k}": v for k, v in rewrite_identity().items()},
            **{f"identity.{k}": v for k, v in llm_options_identity().items()},
            **{f"identity.{k}": v for k, v in reranker_identity().items()},
            "identity.reranker_doc_header": (
                str(settings.reranker_doc_header).lower() if settings.reranker_enabled else ""
            ),
        }

    def _reply(self, span, meta, chat_id, outcome, html, log, retry=False):
        """Send one of _answer's fixed replies and close the
        root span with it. `log` is the "[worker] ..." success line."""
        span.set_attribute("compliance_request.outcome", outcome)
        sent = bool(self._send_message(chat_id, html, retry=retry))
        _finish_request_span(span, meta, outcome, html, sent)
        if sent:
            print(f"[worker] {log}")
        return sent

    def _policy_list(self, text, meta):
        """The policy-list check for an in_scope message (spec 2026-12-09).

        Returns the reply to send, or None to answer normally. None in watch mode,
        where the reply is built and recorded but not sent, and None after any
        failure, which is recorded and never costs the user the normal answer.
        """
        from rag.observability import record_list_check  # deferred: observability-first
        from rag.policy_list import ListKind, check_list, resolve_list

        check = check_list(text)
        kind = resolve_list(check, settings.policy_list_confidence_floor)
        meta["list_kind"] = kind.value
        meta["list_confidence"] = check.confidence

        # A failed check resolves to NONE, so it never reaches the build: one error slot serves both.
        names, reply, error = [], None, check.error
        if kind != ListKind.NONE:
            try:
                names, reply = _build_list_reply(kind, check.topic, text)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
                print(f"[worker] Policy list build failed, answering normally: {error}")

        served = settings.policy_list_mode == "on" and reply is not None
        record_list_check(
            kind=kind.value,
            model_kind=check.kind.value,
            confidence=check.confidence,
            # As the router's: the safe default overrode the model, or the check failed.
            fallback=(kind != check.kind or check.fallback),
            topic=check.topic,
            mode=settings.policy_list_mode,
            policies=names,
            outcome=reply.outcome if reply is not None else "",
            served=served,
            message=text,
            error=error,
        )
        if not served:
            return None
        if reply.outcome == "policy_list":
            meta["policies_listed"] = len(names)
        return reply

    def _answer(self, chat_id, text, sender_name="Unknown", queued_at=None):
        """Worker thread: route, run RAG, reply. Never called from the poll loop.

        queued_at is the time.monotonic() stamp taken when _handle_inbound enqueued
        this message; the worker passes it through so the root span can carry the
        queue wait. Defaults to None so a direct call still works.
        """
        # Deferred import: init_observability() (start_teams_bot.py) must run before
        # LlamaIndex loads, so this module never imports anything observability-adjacent
        # at module level — same reasoning as the deferred imports below and in _run_rag.
        from rag.observability import get_tracer
        from openinference.semconv.trace import OpenInferenceMimeTypeValues, OpenInferenceSpanKindValues, SpanAttributes

        tracer = get_tracer()
        # What the user actually waited before any work started. This span measures
        # PROCESSING; with one worker, a burst puts the real cost in the queue instead
        # — measured in production 2026-09-24, nine questions from three people left
        # someone at depth 5 waiting ~35s while their span honestly reported ~7s.
        # Sort traces by this to find who had a bad time; span duration alone hides it.
        queue_wait_ms = round((time.monotonic() - queued_at) * 1000) if queued_at is not None else 0
        meta = {"queue_wait_ms": queue_wait_ms, "build": settings.git_commit}
        # One root span for the whole request, opened before the router call and made
        # "current" (start_as_current_span attaches it) so every span started
        # underneath it — the router's own classification span, and, via _run_rag,
        # the agent run and its retrieval leaves (embed_query/search_vectors/rerank) —
        # nests under it instead of each becoming its own disconnected trace. Without
        # the attach, OpenInference's llama-index instrumentor finds no current span
        # and opens its own root, no matter how deep the call stack goes.
        with tracer.start_as_current_span(
            "compliance_request",
            attributes={
                SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.CHAIN.value,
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
                "compliance_request.queue_wait_ms": queue_wait_ms,
                **self._identity_attributes(),
            },
        ) as span:
            # Pre-retrieval classification: only in-scope questions reach policy search.
            if settings.router_enabled:
                from rag.router import classify_message, resolve, Category  # deferred: observability-first
                from rag.observability import record_classification

                decision = classify_message(text)
                category = resolve(decision, settings.router_confidence_floor)
                record_classification(
                    category.value,
                    decision.confidence,
                    fallback=(category != decision.category or decision.fallback),
                    message=text,
                )
                meta["router_category"] = category.value
                meta["router_confidence"] = decision.confidence

                # These three report their send like every other path out of _answer, so a
                # failed delivery reaches the worker's ERROR log instead of being silent.
                # No retry though: no GPU work is lost and the user can just say hello again.
                # They log their SUCCESS too, naming the category: only the failure was
                # ever logged (by _worker_loop), so a working greeting — the most common
                # first message during onboarding — was indistinguishable in the log from
                # a dropped one. Same "[worker] ... sent" shape as the two below.
                if category == Category.GREETING:
                    return self._reply(span, meta, chat_id, "greeting", WELCOME_HTML, "Greeting reply sent")
                if category == Category.OUT_OF_SCOPE:
                    return self._reply(span, meta, chat_id, "out_of_scope", render_out_of_scope(), "Out-of-scope reply sent")
                if category == Category.UNINTELLIGIBLE:
                    return self._reply(span, meta, chat_id, "unintelligible", render_unintelligible(), "Unintelligible reply sent")
                # IN_SCOPE. A question asking for the policies themselves may get a
                # reply built in code instead (spec 2026-12-09). None means answer
                # normally, which is also where every list failure ends up.
                if settings.policy_list_runs:
                    listed = self._policy_list(text, meta)
                    if listed is not None:
                        return self._reply(span, meta, chat_id, listed.outcome, listed.html,
                                           listed.log, retry=listed.retry)
                # Otherwise IN_SCOPE falls through to the RAG pipeline below.

            result = _run_rag(text)

            # Transient backend failure — not an answer, not an escalation.
            if result.get("status") == "unavailable":
                return self._reply(span, meta, chat_id, "unavailable", render_unavailable(),
                                   "Unavailable notice sent", retry=True)

            # Grounding backstop. CLAUDE.md: "Agent must never answer without
            # citing a retrieved chunk." Two ways that was violated before, both
            # reproduced: a failed parse falls back to escalation.needed=False
            # with the raw model text as `answer`, and an answer with no
            # citations rendered as bare prose. Both are escalations, and both
            # get their own outcome so they stay countable in Phoenix instead of
            # hiding inside "answered".
            escalation = result.get("escalation", {})
            if not result.get("parse_success", True):
                outcome = "escalated_parse_failure"
                # Never result["answer"] or raw_response: the renderer does not
                # HTML-escape, so model output must not reach a message.
                html = render_escalation(text)
            elif escalation.get("needed"):
                outcome = "escalated"
                html = render_escalation(text)
            elif result.get("citations"):
                outcome = "answered"
                html = render_answer(result)
            else:
                # Parsed, not escalated, nothing cited. The model's own `answer` text
                # is ignored (rag/response.py rebuilds `answer` from the citations), so
                # an uncited reply is ungrounded whatever else it wrote. Until
                # 2026-12-09 an empty reply was told apart from this as "error".
                outcome = "escalated_ungrounded"
                html = render_escalation(text)
            span.set_attribute("compliance_request.outcome", outcome)
            meta["citations"] = len(result.get("citations") or [])

            # Worth retrying: the pipeline already spent ~16s producing this.
            sent = self._send_message(chat_id, html, retry=True)
            _finish_request_span(span, meta, outcome, html, bool(sent))
            if sent:
                print("[worker] Reply sent")
            return bool(sent)

    def _get_my_user_id(self):
        if self._my_user_id:
            return self._my_user_id

        token = self.token_refresher.get_access_token()
        if not token:
            return None

        try:
            payload_b64 = token.split(".")[1]
            padding = 4 - len(payload_b64) % 4
            if padding != 4:
                payload_b64 += "=" * padding
            claims = json.loads(base64.urlsafe_b64decode(payload_b64))
            self._my_user_id = claims.get("oid")
        except Exception as e:
            print(f"Could not decode user ID from token: {e}")

        return self._my_user_id

    def _should_process_message(self, message, my_user_id, chat_id):
        message_id = message.get("id")
        if not message_id:
            return False, "no_id"

        key = _message_key(chat_id, message_id)
        if key in self.processed_messages:
            return False, "already_processed"

        if message.get("messageType") != "message":
            self._mark_processed(key)
            return False, "system_message"

        sender_id = safe_get_nested(message, "from", "user", "id")
        if sender_id == my_user_id:
            self._mark_processed(key)
            return False, "self_message"

        created_datetime = message.get("createdDateTime")
        if not created_datetime:
            self._mark_processed(key)
            return False, "no_timestamp"

        try:
            created_time = datetime.fromisoformat(created_datetime.replace("Z", "+00:00"))
            if created_time <= self.last_check:
                self._mark_processed(key)
                return False, "old_message"
        except ValueError:
            self._mark_processed(key)
            return False, "invalid_timestamp"

        return True, None

    def _predates_watermark(self, created_datetime):
        """True when a Graph createdDateTime is more than _PREVIEW_SKIP_MARGIN before last_check.

        A stricter form of the comparison _should_process_message uses to file a
        message as old_message (created <= last_check). Anything unreadable --
        missing, malformed, or without a timezone -- is False: the caller then
        fetches, failing open.
        """
        if not isinstance(created_datetime, str) or not created_datetime:
            return False
        try:
            created = datetime.fromisoformat(created_datetime.replace("Z", "+00:00"))
        except ValueError:
            return False
        if created.tzinfo is None:
            return False
        return created <= self.last_check - _PREVIEW_SKIP_MARGIN

    def _mark_processed(self, message_key):
        """Record a message key as seen.

        processed_messages is a dict (values unused) rather than a set purely for
        insertion order: a set iterates by hash, so evicting a slice of it drops
        near-random ids instead of the oldest ones.
        """
        self.processed_messages[message_key] = None

    def _cleanup_processed_messages(self):
        # Branch review Fix B: teams_max_processed_messages is a TRIGGER here,
        # not a cap — crossing it fires this, and this removes only 20% of the
        # current size (remove_count below), so resident size can run well past
        # the configured number (roughly 5x it in practice). Worse during a
        # hold: this only runs when fully_synced (Ruling H), i.e. at most once
        # per teams_max_state_age_minutes instead of every cycle. An operator
        # tuning this number to bound memory should expect "~5x this number",
        # not "this number" — see the setting's own comment in config.py.
        if len(self.processed_messages) > settings.teams_max_processed_messages:
            remove_count = len(self.processed_messages) // 5
            self.processed_messages = dict.fromkeys(list(self.processed_messages)[remove_count:])

    @staticmethod
    def _current_poll_interval(now):
        """Poll fast during the working week, slowly otherwise.

        Both intervals default to 5s (owner, 2026-12-15: offices in Ukraine,
        Argentina and the US, and a quiet cycle is one Graph call), so by
        default this returns 5s at any hour; the window matters only when
        TEAMS_IDLE_POLL_INTERVAL is raised. `now` must be timezone-aware UTC.
        The window is configured in UTC (default 07-19, i.e. 09/10-21/22 Kyiv)
        so it needs no tz database.

        start/end need not be ordered: start > end (e.g. 22-6) is a window that
        wraps past midnight, not an empty one — treating it as start <= hour < end
        would silently degrade to always-idle for any wrapping configuration.
        """
        is_weekday = now.weekday() < 5
        start = settings.teams_business_hours_start_utc
        end = settings.teams_business_hours_end_utc
        if start <= end:
            is_business_hours = start <= now.hour < end
        else:
            is_business_hours = now.hour >= start or now.hour < end  # wraps past midnight
        if is_weekday and is_business_hours:
            return settings.teams_poll_interval
        return settings.teams_idle_poll_interval

    def process_new_messages(self):
        """One poll cycle: read the chat list, read each chat's new messages, answer.

        last_check only advances when every fetch this cycle succeeded in full —
        see the `fully_synced` handling after the main loop below, and R-1 in
        task-4-rereview.md for why an *unbounded* hold on that watermark is itself
        a bug (it lets _cleanup_processed_messages evict ids the hold still needs,
        which then get re-fetched and re-answered by Ruling B's own back-paging).
        """
        my_user_id = self._get_my_user_id()
        if not my_user_id:
            return

        # $expand carries each chat's newest message inline, which is what lets the
        # per-chat fetch below be skipped; $orderby puts the recently active chats
        # on page 1, so a chat list truncated by the page cap keeps the ones that
        # matter. Verified together against live Graph (scripts/probe_graph_preview.py,
        # 2026-10-07: HTTP 200 in 400 ms, every preview carrying id and
        # createdDateTime) — the docs do not promise the three combine. requests
        # percent-encodes the space in "desc".
        url = (
            f"{GRAPH_API}/me/chats"
            f"?$expand=lastMessagePreview"
            f"&$orderby=lastMessagePreview/createdDateTime desc"
            f"&$top={_CHATS_PAGE_SIZE}"
        )
        chats, fully_synced = self._get_all_pages(url)
        # Remembered past this point (fully_synced gets overwritten below) so the
        # force-advance warning can say WHICH kind of incompleteness this cycle
        # had — Fix 6: "a chat" undersold it when the chat list itself is what
        # failed (e.g. a revoked refresh token surfacing as a swallowed 401),
        # which affects every chat's traffic, not one.
        chat_list_incomplete = not fully_synced
        any_chat_incomplete = False
        if chat_list_incomplete:
            print(
                f"WARNING: chat list fetch incomplete ({len(chats)} chat(s) retrieved); "
                "processing them but holding last_check so the chats behind the gap are "
                "retried next cycle instead of being marked as already seen"
            )

        newest_message_time = self.last_check

        for chat in chats:
            if not chat:
                continue
            chat_id = chat.get("id")
            if not chat_id:
                continue

            # The chat list already told us this chat's newest message. If it is one
            # we have handled, the per-chat fetch can only return what we have seen —
            # skip it. This is what stops Graph volume scaling with headcount: 13
            # chats on 2026-10-07, one of them active that day, so 12 of 13 calls per
            # cycle were asking dormant chats whether anything had changed.
            #
            # Three things this must NOT do, each of which loses a question:
            #   - key on the bare message id. processed_messages holds
            #     _message_key(chat_id, id); Graph ids are unique only within a chat
            #     and are millisecond epochs, so two chats collide routinely.
            #   - skip because the preview's sender is the bot. The worker answers
            #     asynchronously, so a user's next question can sit UNDER the bot's
            #     newer reply.
            #   - `break` instead of `continue`. $orderby makes the list descend by
            #     activity, but a chat whose fetch failed on an earlier cycle can hold
            #     an older unprocessed message below chats that are fully handled.
            #
            # A missing or malformed preview falls through to the fetch: absence of
            # evidence is not evidence the chat is quiet.
            #
            # The id skip alone does not scale: processed_messages evicts oldest
            # first, so a dormant chat's newest key goes first, the chat is fetched,
            # its keys re-added and evicted again. Simulated at 600 chats with the
            # production limit: ~132 Graph calls per quiet check instead of 12
            # (tests/load, scenario 7). The watermark skip needs no memory: a chat
            # whose newest message is before last_check holds nothing
            # _should_process_message would accept (it files those as old_message);
            # _PREVIEW_SKIP_MARGIN keeps a minute's distance from the watermark.
            preview_id = safe_get_nested(chat, "lastMessagePreview", "id")
            if preview_id and _message_key(chat_id, preview_id) in self.processed_messages:
                continue
            if self._predates_watermark(safe_get_nested(chat, "lastMessagePreview", "createdDateTime")):
                continue

            messages, chat_complete = self._get_chat_messages(chat_id)
            if not chat_complete:
                # _get_chat_messages logs a WARNING on every path that returns
                # complete=False (fetch failure or page-cap exhaustion) — see its
                # docstring; both branches print before returning. This chat's
                # unread history is not fully in hand, so — same reasoning as the
                # chat-list case above — the cycle as a whole cannot advance
                # last_check without risking messages behind the gap.
                fully_synced = False
                any_chat_incomplete = True
            # Graph returns newest-first. Answer people in the order they asked:
            # createdDateTime is a fixed-width ISO-8601 UTC string, so it sorts
            # chronologically as text. The watermark logic below is order-agnostic.
            messages = sorted(messages, key=lambda m: (m or {}).get("createdDateTime") or "")

            for message in messages:
                if not message:
                    continue

                should_process, _ = self._should_process_message(message, my_user_id, chat_id)
                if not should_process:
                    continue

                message_key = _message_key(chat_id, message.get("id"))
                message_text = safe_get_nested(message, "body", "content", default="")
                sender_name = safe_get_nested(message, "from", "user", "displayName", default="Unknown")

                created_datetime = message.get("createdDateTime")
                created_time = None  # never carry the previous iteration's timestamp
                if created_datetime:
                    try:
                        created_time = datetime.fromisoformat(created_datetime.replace("Z", "+00:00"))
                        if created_time > newest_message_time:
                            newest_message_time = created_time
                    except ValueError:
                        pass

                clean_message = strip_html(message_text)
                display = clean_message if clean_message.strip() else "[media/emoji]"
                print(f'\nNew message from {sender_name}: "{display}"')

                self._mark_processed(message_key)
                self._handle_inbound(
                    chat_id, clean_message,
                    sender_name=sender_name,
                    message_key=message_key,
                    created_time=created_time,
                )

        if fully_synced:
            self._hold_since = None
            # Known, pre-existing, out of this branch's scope (branch review
            # finding 8): newest_message_time is the max across ALL chats, so a
            # message arriving in chat A after A's own fetch, earlier this same
            # cycle, is buried if a later-read chat carries something newer.
            # The window is a fraction of one poll cycle, and unchanged since
            # before this branch. The force-advance below now accepts this exact
            # same race deliberately (Ruling M's lookback window was what used
            # to guard against it there, and it was reverted — see the ABANDONED
            # note), so the two paths are consistent: both prefer a sub-cycle
            # burial to a rewound watermark.
            if newest_message_time > self.last_check:
                self.last_check = newest_message_time
        else:
            # Bound the hold (Ruling G / R-1) — mirrors _load_state's startup
            # staleness clamp, applied continuously at runtime instead of only at
            # startup. Without this, one persistently-unreadable chat freezes
            # last_check forever: nothing here raises, so run()'s
            # consecutive_errors guard never trips; every message after the
            # freeze point stays permanently "new" by timestamp
            # (_should_process_message); and _cleanup_processed_messages evicts
            # the oldest ids with no regard for the freeze, so Ruling B's own
            # back-paging then re-fetches and re-answers them — the exact
            # "bot spams old answers" incident this project already fixed once
            # for the restart path. A bounded, logged, one-time skip is strictly
            # better than an unbounded stream of duplicate answers to everyone
            # else — but "whatever is stuck behind an unreadable chat" undersells
            # it (branch review Fix 6): this same path fires when the CHAT LIST
            # itself is unreadable (e.g. a revoked refresh token surfacing as a
            # swallowed 401, since _api_request never raises on one), in which
            # case it is not one chat's traffic that gets skipped but everyone's,
            # for up to teams_max_state_age_minutes. Either way nothing raises,
            # so run()'s consecutive_errors guard never trips and the process
            # looks healthy throughout — the WARNING below, which now says which
            # of the two happened, is the only signal.
            now = datetime.now(timezone.utc)
            if self._hold_since is None:
                self._hold_since = now
            held_for = now - self._hold_since
            if held_for > timedelta(minutes=settings.teams_max_state_age_minutes):
                # Target `now`. The max() is only a guard against a clock that
                # has stepped backwards: newest_message_time starts at
                # self.last_check and only ever grows, so this can never move
                # the watermark backwards. What targeting `now` buys is an
                # invariant rather than an argument — after a force-advance,
                # nothing still in processed_messages is newer than last_check,
                # so the eviction below cannot drop an id that a later fetch
                # would then re-accept. No counterexample can exist.
                #
                # ABANDONED — DO NOT REINSTATE: this targeted
                # `now - teams_initial_lookback_minutes` (Ruling M), to avoid
                # burying a message that lands in a HEALTHY chat between that
                # chat's own fetch earlier in this cycle and this point, later
                # in the same cycle. That window is real, but paying for it
                # with a rewound watermark opened a far worse hole, because
                # `fully_synced = True` below un-gates
                # _cleanup_processed_messages IN THIS SAME CYCLE: the ids it
                # evicts are exactly the ones sitting inside the re-opened
                # window, so the next cycle re-fetches, re-acks and re-answers
                # them. Measured by tests/load: 435 ids, 87 evicted, 87
                # duplicate answers — and 208 duplicates at the default
                # teams_max_processed_messages=1000. The comment that used to
                # sit here claimed that re-read "cannot create a duplicate"
                # because Ruling H blocks eviction throughout the hold. Ruling
                # H does — but the force-advance ENDS the hold, and eviction
                # runs before the window is ever re-read. Regression test:
                # tests/load/test_teams_load.py
                #   ::test_force_advance_does_not_re_answer_the_lookback_window
                #
                # The cost of `now` is Ruling M's window back: a message
                # arriving in a healthy chat during the second or two between
                # its own fetch and this point is buried. That happens at most
                # once per teams_max_state_age_minutes, inside a state that
                # already logs "may be permanently skipped" — set against
                # 87-208 duplicate answers, it is not close.
                forced_watermark = max(newest_message_time, now)
                # Fix 6: say which kind of incompleteness this is. "A chat" reads
                # as one user's traffic; "the chat list itself" is everyone's.
                if chat_list_incomplete:
                    scope = (
                        "the chat list itself was unreadable this cycle, so every "
                        "chat's traffic (not just one) may be affected"
                    )
                elif any_chat_incomplete:
                    scope = "one or more individual chats were unreadable this cycle"
                else:
                    # Defensive: fully_synced is False, so one of the two flags
                    # above should always be set. Should not be reachable.
                    scope = "an unrecognized incompleteness"
                print(
                    f"WARNING: last_check held for {held_for} (exceeds "
                    f"{settings.teams_max_state_age_minutes} min) because {scope}; "
                    f"force-advancing to {forced_watermark.isoformat()} anyway. "
                    "Messages in the affected chat(s) may be permanently skipped."
                )
                self.last_check = forced_watermark
                # The hold is over: treat this cycle as synced from here on (the
                # cleanup gate below may run), and — this is what un-latches a
                # chat that by itself holds the freeze once far enough behind
                # (R-1's "self-latching" case) — a still-unreadable chat starts a
                # brand new hold timer against the now-current watermark rather
                # than perpetuating this one. It also re-bounds Ruling B's
                # back-paging reach (R-3): reach only grows with how long the
                # hold has run, and the hold is now capped.
                fully_synced = True
                self._hold_since = None

        # Ruling H: never evict while the watermark is held. An evicted id is
        # precisely what becomes re-answerable once its chat's back-paging (Ruling
        # B) reaches far enough to refetch it — eviction and an active hold must
        # never overlap. Safe to run immediately after a forced advance above,
        # but ONLY because that advance now targets `now`: an evicted id is
        # re-answerable exactly when its message is newer than last_check, and
        # after a force-advance to `now` no such id is left in the set. This
        # pairing is load-bearing — rewinding the forced watermark by even a few
        # minutes makes this same line a duplicate-answer machine (see the
        # ABANDONED note above). _cleanup_processed_messages
        # is the ONLY place eviction happens: _save_state (branch review Fix 2) no
        # longer applies its own slice, so there is nothing else to gate — a second,
        # ungated eviction site is exactly how this comment went false once already.
        if fully_synced:
            self._cleanup_processed_messages()
        self._save_state()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _install_signal_handler(self):
        """Stop cleanly on SIGTERM — what `docker compose restart/stop` sends first.

        With no handler nothing acts on it: Docker waits out its stop grace (now
        pinned to 30s in docker-compose-remote.yml, above teams_shutdown_grace_seconds;
        it used to be Docker's 10s default) for an exit that never comes, then
        SIGKILLs — so every deploy is a hard crash. That
        costs real duplicate answers, because an answered id only becomes durable at
        the next _save_state, up to one poll cycle after the reply was sent; a kill
        inside that window leaves the persisted state saying "never processed" and
        the next start re-delivers an already-answered question.

        SIGINT is deliberately left alone: run()'s KeyboardInterrupt branch already
        handles local Ctrl-C. Returns True if the handler was installed.
        """
        def _request_shutdown(signum, frame):
            # Signal-handler context: set the flag and get out. No printing (print
            # takes a lock the interrupted frame may already hold) and no state
            # work — the main thread does all of that once its wait wakes.
            self._shutdown.set()

        try:
            signal.signal(signal.SIGTERM, _request_shutdown)
            return True
        except ValueError as e:
            # signal.signal only works on the main thread of the main interpreter.
            # An embedded or threaded host must still get a running bot, just
            # without the graceful path — log it and carry on rather than refusing
            # to start.
            print(
                f"WARNING: could not install the SIGTERM handler ({e}); shutdown will "
                "not be graceful (the process will be killed after the stop grace)"
            )
            return False

    def _wait_for_next_poll(self, seconds):
        """Wait between poll cycles, but wake immediately on shutdown.

        MUST stay an Event.wait and never go back to time.sleep(): a SIGTERM
        arriving during a long interval (teams_idle_poll_interval raised to 30s) would then
        sit out the whole interval and be SIGKILLed before ever reaching the drain,
        so the handler would be installed and do nothing. Returns True if shutdown
        woke it, False on timeout — same contract as Event.wait.
        """
        return self._shutdown.wait(seconds)

    def _graceful_shutdown(self, reason):
        """Stop accepting work, drain the in-flight answer, persist state.

        `reason` names the exit that asked for this ("SIGTERM", the error limit) —
        an operator reading a container log needs to know which one stopped the bot.

        Bounded by teams_shutdown_grace_seconds, which sits under Docker's stop
        grace so this finishes before SIGKILL. The bound is safe by construction:
        whatever does not finish in time is still in _inflight, so _save_state
        leaves its id out of processed_messages AND holds the watermark behind it —
        the next start re-delivers it. A timed-out drain therefore costs a re-asked
        question, never a lost one, and never a duplicate answer.

        The caller releases the PID lock (run()'s existing finally).
        """
        grace = settings.teams_shutdown_grace_seconds
        print(f"\nShutdown requested ({reason}); draining the worker (grace {grace}s)...")
        started = time.monotonic()
        # Unblock a worker parked in _work_q.get(); a busy one finishes the answer
        # it is on and then stops before taking another (see _worker_loop).
        self._work_q.put(_WORKER_STOP)
        worker = self._worker
        if worker is not None:
            worker.join(grace)
        elapsed = time.monotonic() - started
        if worker is None or not worker.is_alive():
            print(f"Worker drained in {elapsed:.1f}s")
        else:
            print(
                f"WARNING: worker still busy after {elapsed:.1f}s (grace {grace}s); "
                "stopping without it — its message stays in flight and is re-delivered "
                "on the next start"
            )
        with self._inflight_lock:
            still_inflight = len(self._inflight)
        self._save_state()
        print(
            f"State saved to {STATE_FILE} ({still_inflight} message(s) left in flight, "
            "held for re-delivery on the next start)"
        )

    def run(self):
        graceful = self._install_signal_handler()
        self._acquire_pid_lock()
        try:
            # Inside the try: a failure to start the worker must still release the PID lock.
            self._ensure_worker()
            print("Starting Compliance Teams Bot...")
            print("=" * 50)
            lines, self._llm_digest_at_startup = _startup_identity()
            for line in lines:
                print(line)
            print(_polling_summary())
            print("Workers: 1 (single-threaded by design — see _work_q comment)")
            if graceful:
                print(
                    f"Shutdown: graceful on SIGTERM "
                    f"(drain grace {settings.teams_shutdown_grace_seconds}s)"
                )
            print("=" * 50)
            print("\nWaiting for messages...\n")

            consecutive_errors = 0
            # Names the exit in the shutdown log; the error limit overwrites it below.
            stop_reason = "SIGTERM"

            while not self._shutdown.is_set():
                try:
                    self._ensure_worker()  # restarts the worker if it ever died
                    self.process_new_messages()
                    consecutive_errors = 0
                    self._wait_for_next_poll(self._current_poll_interval(datetime.now(timezone.utc)))
                except KeyboardInterrupt:
                    # The ONE exit that does not drain. Ctrl-C is an operator asking
                    # to stop NOW, and making local dev wait up to
                    # teams_shutdown_grace_seconds for an answer nobody is waiting on
                    # is a bad trade. Nothing is lost that was not already covered:
                    # the in-flight id stays out of the persisted state either way,
                    # so the next start re-delivers it.
                    print("\n\nBot stopped by user")
                    break
                except Exception as e:
                    consecutive_errors += 1
                    print(f"Error in main loop ({consecutive_errors}/{settings.teams_max_consecutive_errors}): {e}")
                    if consecutive_errors >= settings.teams_max_consecutive_errors:
                        print("Too many consecutive errors, stopping bot")
                        # Drain like SIGTERM: this is a controlled decision to stop,
                        # not a crash. Every failure counted here comes from the POLL
                        # loop (Graph unreachable), which says nothing about the
                        # worker — its answer may well complete and reach the user.
                        # Abandoning it would make them wait for a restart to get an
                        # answer the bot had already produced. Setting the event also
                        # stops the worker picking up new work while we drain.
                        stop_reason = "too many consecutive errors"
                        self._shutdown.set()
                        break
                    error_sleep = min(settings.teams_poll_interval * (2 ** consecutive_errors), 60)
                    print(f"Retrying in {error_sleep}s...")
                    # Interruptible for the same reason as the poll wait above, and
                    # more so: this backoff runs to 60s, six times Docker's stop grace.
                    self._wait_for_next_poll(error_sleep)

            # Both controlled exits drain — SIGTERM and the error limit, which sets
            # the event on its way out. KeyboardInterrupt does not, and that is the
            # one deliberate asymmetry: see its branch above for why.
            if self._shutdown.is_set():
                self._graceful_shutdown(stop_reason)
        finally:
            self._release_pid_lock()
