import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

import channels.teams.bot as bot
import rag.search_first as sf
from rag.resilience import RETRY_BACKOFFS


def _drain(work_q, timeout=5):
    """Bounded wait for the queue to empty.

    queue.Queue.join() takes no timeout, so a worker that dies before task_done()
    would hang the whole suite. Wait on a helper thread instead: a stuck queue
    fails the test rather than blocking CI. When join() returns, _worker_loop's
    finally block has already popped the in-flight id.
    """
    joiner = threading.Thread(target=work_q.join, daemon=True)
    joiner.start()
    joiner.join(timeout)
    assert not joiner.is_alive(), f"queue did not drain within {timeout}s"


@pytest.fixture
def qbot(monkeypatch, tmp_path):
    """A TeamsBot with network mocked; records every HTML it 'sends'."""
    # Hermetic: never read or write the developer's real bot_state.json.
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    b = bot.TeamsBot(token_refresher=object())
    sent = []
    monkeypatch.setattr(b, "_send_message",
                        lambda chat_id, text, content_type="html", retry=False: sent.append(text) or True)
    while not b._work_q.empty():
        b._work_q.get_nowait()
    b._inflight.clear()
    b._sent = sent
    return b


def test_inbound_acks_immediately_and_does_not_run_rag(monkeypatch, qbot):
    monkeypatch.setattr(bot, "_run_rag", lambda q: pytest.fail("poll thread must not run RAG"))
    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "Can I install software?", "Ann", "m1", now)
    assert any("Got your message" in h for h in qbot._sent)
    assert qbot._work_q.qsize() == 1


def test_inbound_logs_ack_sent_with_queue_depth(monkeypatch, qbot, capsys):
    """The ack line is what makes the branch's headline claim (~2s ack latency,
    measured against process_new_messages' "New message from ..." print) checkable
    after the fact. No [worker] prefix: _handle_inbound runs on the poll thread."""
    monkeypatch.setattr(bot, "_run_rag", lambda q: pytest.fail("poll thread must not run RAG"))
    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "Can I install software?", "Ann", "m1", now)

    logged = capsys.readouterr().out
    assert "Ack sent to chat chat1 (queue depth 1)" in logged
    assert "[worker]" not in logged


def test_inbound_logs_ack_failure_but_keeps_the_question_queued(monkeypatch, qbot, capsys):
    """A failed ack is silent today: the user gets an answer out of nowhere with no
    acknowledgement, because the question was enqueued before the ack was attempted.
    The log line must stand out and say the question was not lost."""
    monkeypatch.setattr(qbot, "_send_message",
                        lambda chat_id, text, content_type="html", retry=False: None)
    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "Can I install software?", "Ann", "m1", now)

    logged = capsys.readouterr().out
    assert "ERROR: ack not delivered to chat chat1 (queue depth 1)" in logged
    assert "still queued" in logged
    assert "[worker]" not in logged
    # The failed ack must not drop the question: it is still enqueued.
    assert qbot._work_q.qsize() == 1


def test_inbound_marks_message_inflight(qbot):
    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "Can I install software?", "Ann", "m1", now)
    assert qbot._inflight == {"m1": now}


def test_a_digit_after_an_answer_is_a_new_question(monkeypatch, qbot):
    """Ratings were removed (owner, 2026-12-09): '2' right after an answer is
    acked and queued like any message, not captured."""
    # raising=False: only so the RED run against the old code cannot append to the
    # developer's real feedback.jsonl; the name does not exist after this task.
    monkeypatch.setattr(bot, "save_feedback", lambda **kw: None, raising=False)
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    monkeypatch.setattr(bot, "_run_rag", lambda q: {
        "answer": "See AUP.", "citations": [{"doc_title": "AUP", "quote": "See AUP."}],
        "escalation": {"needed": False}})
    qbot._answer("chat1", "Can I install software?")
    qbot._handle_inbound("chat1", "2", "Ann", "m2", datetime.now(timezone.utc))
    assert qbot._work_q.qsize() == 1
    assert any("Got your message" in h for h in qbot._sent)


def test_worker_drains_job_and_clears_inflight(monkeypatch, qbot):
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    monkeypatch.setattr(bot, "_run_rag",
                        lambda q: {
                            "answer": "See AUP.",
                            "citations": [{"doc_title": "AUP", "quote": "See AUP."}],
                            "escalation": {"needed": False},
                        })
    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "Can I install software?", "Ann", "m1", now)

    t = threading.Thread(target=qbot._worker_loop, daemon=True)
    t.start()
    _drain(qbot._work_q)

    assert qbot._inflight == {}
    assert any("See AUP." in h for h in qbot._sent)


def test_worker_survives_an_exception_and_never_leaks_its_text(monkeypatch, qbot):
    """A failing job gets a fixed message, not the exception, and the worker lives on."""
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    secret = "Traceback-detail-that-must-not-be-rendered"
    calls = {"n": 0}

    def _rag(question):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(secret)
        return {
            "answer": "See AUP.",
            "citations": [{"doc_title": "AUP", "quote": "See AUP."}],
            "escalation": {"needed": False},
        }

    monkeypatch.setattr(bot, "_run_rag", _rag)
    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "first question", "Ann", "m1", now)
    qbot._handle_inbound("chat1", "second question", "Ann", "m2", now)

    t = threading.Thread(target=qbot._worker_loop, daemon=True)
    t.start()
    _drain(qbot._work_q)

    assert any("Something went wrong while looking this up." in h for h in qbot._sent)
    # The renderer does not HTML-escape — raw exception text must never reach a user.
    assert not any(secret in h for h in qbot._sent)
    # The worker survived the failure and drained the next job.
    assert any("See AUP." in h for h in qbot._sent)
    assert qbot._inflight == {}


def test_undelivered_answer_is_logged_and_the_worker_moves_on(monkeypatch, qbot, capsys):
    """A reply POST that failed even after retries must not leave the user in silence."""
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    answers = iter([
        {
            "answer": "UNDELIVERABLE",
            "citations": [{"doc_title": "AUP", "quote": "UNDELIVERABLE"}],
            "escalation": {"needed": False},
        },
        {
            "answer": "second answer",
            "citations": [{"doc_title": "AUP", "quote": "second answer"}],
            "escalation": {"needed": False},
        },
    ])
    monkeypatch.setattr(bot, "_run_rag", lambda q: next(answers))

    def _send(chat_id, text, content_type="html", retry=False):
        qbot._sent.append(text)
        return None if "UNDELIVERABLE" in text else True  # transport gave up

    monkeypatch.setattr(qbot, "_send_message", _send)

    now = datetime.now(timezone.utc)
    qbot._handle_inbound("chat1", "first question", "Ann", "m1", now)
    qbot._handle_inbound("chat1", "second question", "Ann", "m2", now)

    t = threading.Thread(target=qbot._worker_loop, daemon=True)
    t.start()
    _drain(qbot._work_q)

    logged = capsys.readouterr().out
    assert "ERROR: answer not delivered" in logged
    assert "chat1" in logged and "first question" in logged
    # The worker drained the failed job and went on to the next one.
    assert any("second answer" in h for h in qbot._sent)
    assert qbot._inflight == {}


def test_saved_watermark_is_held_before_the_oldest_inflight_message(qbot, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    old = datetime.now(timezone.utc) - timedelta(minutes=2)
    new = datetime.now(timezone.utc)
    qbot.last_check = new
    qbot.processed_messages = dict.fromkeys(["m_old", "m_done"])
    qbot._inflight = {"m_old": old}

    qbot._save_state()
    saved = json.loads((tmp_path / "bot_state.json").read_text())

    # Watermark rewound behind the queued message, so a restart re-delivers it.
    assert datetime.fromisoformat(saved["last_check"]) < old
    # ...and it is not in the processed set, which would otherwise skip it.
    assert "m_old" not in saved["processed_messages"]
    assert "m_done" in saved["processed_messages"]


def test_saved_watermark_is_last_check_when_nothing_inflight(qbot, tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    now = datetime.now(timezone.utc)
    qbot.last_check = now
    qbot.processed_messages = dict.fromkeys(["m1"])
    qbot._inflight = {}

    qbot._save_state()
    saved = json.loads((tmp_path / "bot_state.json").read_text())
    assert datetime.fromisoformat(saved["last_check"]) == now


def test_saved_watermark_never_advances_past_a_held_last_check(qbot, tmp_path, monkeypatch):
    """Branch review Fix 1: while last_check is HELD (frozen behind an unreadable
    chat), a healthy chat can keep producing in-flight messages far NEWER than the
    freeze point. The old formula (min(pending) - 1ms, no floor against last_check)
    then persisted a watermark AHEAD of the hold -- reproduced in the review as a
    28-minute jump. A restart loading that jumped watermark permanently marks
    everything the hold was protecting as old_message. min(self.last_check, ...)
    must keep the persisted value pinned behind the freeze regardless of how much
    newer the in-flight message is."""
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    frozen = datetime.now(timezone.utc) - timedelta(minutes=30)
    much_newer_inflight = datetime.now(timezone.utc)  # a healthy chat, well after the freeze
    qbot.last_check = frozen
    qbot.processed_messages = dict.fromkeys(["m1"])
    qbot._inflight = {"m1": much_newer_inflight}

    qbot._save_state()
    saved = json.loads((tmp_path / "bot_state.json").read_text())

    assert datetime.fromisoformat(saved["last_check"]) == frozen


def test_save_state_never_evicts_on_its_own(qbot, tmp_path, monkeypatch):
    """Branch review Fix 2: _save_state used to apply its own, identical
    [-teams_max_processed_messages:] slice on every call, regardless of whether
    the watermark was held -- a second, ungated eviction site alongside the
    correctly-gated _cleanup_processed_messages, and one that made the "Ruling H:
    never evict while the watermark is held" comment false. Reproduced in the
    review as 5 ids silently dropped from the persisted file while held.
    _save_state must never evict at all now -- only the gated
    _cleanup_processed_messages may -- regardless of whether this specific call
    happens during a hold."""
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    monkeypatch.setattr(bot.settings, "teams_max_processed_messages", 10)
    qbot.processed_messages = dict.fromkeys([f"k{i}" for i in range(15)])  # over the cap
    qbot._inflight = {}

    qbot._save_state()
    saved = json.loads((tmp_path / "bot_state.json").read_text())

    assert len(saved["processed_messages"]) == 15


def test_ensure_worker_is_idempotent_while_alive(qbot):
    """The headline invariant: exactly one worker, never more."""
    qbot._ensure_worker()
    first = qbot._worker
    qbot._ensure_worker()
    assert qbot._worker is first


def test_ensure_worker_restarts_a_dead_worker(qbot):
    qbot._ensure_worker()
    first = qbot._worker
    assert first is not None and first.is_alive()

    # Simulate the worker dying: swap in a thread that has already finished.
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    qbot._worker = dead

    qbot._ensure_worker()
    assert qbot._worker is not dead
    assert qbot._worker.is_alive()


def test_messages_are_enqueued_oldest_first(qbot, monkeypatch):
    """Graph returns newest-first; people must be answered in the order they asked."""
    monkeypatch.setattr(qbot, "_get_my_user_id", lambda: "me")
    future = datetime.now(timezone.utc) + timedelta(minutes=5)

    def _msg(n):
        stamp = (future + timedelta(seconds=n)).isoformat().replace("+00:00", "Z")
        return {"id": f"m{n}", "messageType": "message",
                "from": {"user": {"id": "someone", "displayName": "Ann"}},
                "createdDateTime": stamp, "body": {"content": f"question {n}"}}

    def _api(url, method="GET", json_data=None, retry=False):
        # Match on the chat-list call without assuming its exact query string:
        # it now carries "$top=..." (Task 4) and may gain "$expand=..." (Task 5).
        if "/messages" not in url:
            return {"value": [{"id": "chat1"}]}
        return {"value": [_msg(3), _msg(1), _msg(2)]}  # newest-first, as Graph returns

    monkeypatch.setattr(qbot, "_api_request", _api)

    qbot.process_new_messages()

    queued = [qbot._work_q.get_nowait()[1] for _ in range(qbot._work_q.qsize())]
    assert queued == ["question 1", "question 2", "question 3"]


def test_a_failed_reply_send_reports_not_delivered(monkeypatch, qbot):
    """A failed reply send is reported as not delivered after one attempt — no
    fallback second call."""
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    monkeypatch.setattr(bot, "_run_rag",
                        lambda q: {"answer": "See AUP.", "citations": [], "escalation": {"needed": False}})

    def _send(chat_id, text, content_type="html", retry=False):
        qbot._sent.append(text)
        return None  # the one combined send fails

    monkeypatch.setattr(qbot, "_send_message", _send)

    assert qbot._answer("chat1", "Can I install software?") is False  # nothing was delivered
    assert len(qbot._sent) == 1  # still one attempt, not a fallback second call


# --- _run_rag diagnostic logging (CLAUDE.md gotcha: "unavailable" with no cause in the log) ---
#
# These call the real bot._run_rag rather than faking it wholesale like the tests above:
# the new log lines live inside it, so a faked _run_rag would only prove the test's own
# fake prints something, not that the real code does. To reach the transient LLM branch
# without a real network or LLM, only a dependency deep inside _run_rag is faked
# (rag.resilience.retry_transient) — same module-attribute-patch technique as
# tests/unit/test_resilience.py's `time.sleep` patch. Retrieval now runs before the agent
# (rag.search_first.prefetch), so it must resolve to "ok" here or these tests would reach
# a real, un-mocked search — prefetch's own unavailable-logging is covered by
# tests/unit/test_search_first.py::test_an_unavailable_prefetch_logs_which_component_failed
# instead, which is where retrieval failure now belongs.

def test_run_rag_logs_transient_llm_failure_type_and_message(monkeypatch, capsys):
    """Reproduces the production incident: a poisoned Ollama runner raises a builtin
    ConnectionError. The log must name the component (llm), the exception type and
    message, and that it was retried — that detail is otherwise only in Phoenix, and
    only as a type, not a message."""
    monkeypatch.setattr(sf, "prefetch", lambda q: sf.PrefetchResult("ok", "[Source 1] x"))

    def fake_retry_transient(fn):
        raise ConnectionError("CUDA error: an illegal memory access was encountered (status code: 500)")

    monkeypatch.setattr("rag.resilience.retry_transient", fake_retry_transient)

    result = bot._run_rag("Can I install software?")

    assert result == {"status": "unavailable"}
    logged = capsys.readouterr().out
    assert "[worker]" in logged
    assert "llm" in logged
    assert "ConnectionError" in logged
    assert "CUDA error: an illegal memory access was encountered" in logged
    assert f"gave up after {len(RETRY_BACKOFFS) + 1} attempts" in logged


def test_run_rag_truncates_a_long_llm_error_message(monkeypatch, capsys):
    """A backend can return a long body; the log line must not carry all of it."""
    monkeypatch.setattr(sf, "prefetch", lambda q: sf.PrefetchResult("ok", "[Source 1] x"))

    def fake_retry_transient(fn):
        raise ConnectionError("x" * 500)

    monkeypatch.setattr("rag.resilience.retry_transient", fake_retry_transient)

    bot._run_rag("Can I install software?")

    logged = capsys.readouterr().out
    assert "x" * 500 not in logged
    assert "x" * 200 in logged


@pytest.mark.parametrize("command", ["start", "/help"])
def test_start_and_help_send_the_intro_and_the_how_to(monkeypatch, qbot, command):
    """The how-to left the welcome for the ack, and a command gets no ack — so the
    command reply must carry both, or `help` would stop showing any instructions."""
    from channels.teams.renderer import HELP_HTML
    monkeypatch.setattr(bot, "_run_rag", lambda q: pytest.fail("a command must not run RAG"))
    qbot._handle_inbound("chat1", command, "Ann", "m1", datetime.now(timezone.utc))
    assert qbot._sent == [HELP_HTML]
    assert qbot._work_q.qsize() == 0
