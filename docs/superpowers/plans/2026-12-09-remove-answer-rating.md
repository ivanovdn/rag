# Remove the Answer Rating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replies no longer end with "Was this helpful? Reply -1 … 2", and a digit sent after a reply is an ordinary message, not a rating.

**Architecture:** Delete the feature, don't hide it. The prompt (`RATING_PROMPT_HTML`), the thanks (`RATING_THANKS_HTML`), the capture state (`_pending_ratings`, `_VALID_RATINGS`), the capture branch in `_handle_inbound`, and the storage module (`channels/teams/feedback.py`) all go. `_answer` sends the reply HTML alone. The ratings already collected stay on disk, untouched.

**Tech Stack:** Python 3.12, pytest.

**Spec:** none written. Owner decision in conversation, 2026-12-09: "we should remove this feedback feature: Was this helpful? Reply -1 (should have been escalated), 0 (wrong), 1 (partially), or 2 (correct)".

## Global Constraints

- Tests never touch the network or 172.20.0.22: run `python -m pytest -m "not live_llm"`, never bare `pytest`.
- Never delete, move, or print `channels/teams/data/feedback.jsonl` or `feedback.db`. They hold the ratings collected so far, and employee display names. Never delete `channels/teams/data/refresh_token.json`. No `git clean -fdx`.
- Imports at the top of every module.
- Unchanged: exactly one worker, the queue and `last_check` watermark logic, the `escalated*` outcome names, and the `compliance_request` span attributes.
- No new dependencies.
- The owner pushes and deploys. VM commands go to the owner one at a time.

## Review Focus

1. **A user replies "2" to an answer sent before the deploy.** The old prompt is still on their screen. Now it is an ordinary message: it gets the acknowledgement and the router's reply, and nothing is saved. Pinned by `test_a_digit_after_an_answer_is_a_new_question` (Task 1). The router's reply to a bare digit is not pinned offline; Task 3 records it.
2. **The collected ratings survive the deploy.** No code path may delete them. Checked by file sizes before and after (Task 3).
3. **The Phoenix output column now equals what the user saw.** There is no prompt left to strip. Pinned by `test_root_span_output_is_exactly_the_reply_sent` (Task 1).
4. **A failed send still reports "not delivered" after one attempt.** Before, this guard was tied to rating arming. Kept as `test_a_failed_reply_send_reports_not_delivered` (Task 1).
5. **No script or eval module still reads `channels.teams.feedback`.** `tests/unit/test_no_undefined_names.py` plus the full suite catch dangling names (Task 1 Step 6).

---

### Task 1: Stop asking, stop capturing

**Files:**
- Modify: `channels/teams/bot.py`
  - imports at lines 21–33;
  - `_VALID_RATINGS` at line 68 and `_pending_ratings` at lines 83–85;
  - `_handle_inbound` at lines 679–704;
  - the end of `_answer` at lines 952–973.
- Modify: `channels/teams/renderer.py`: delete `RATING_PROMPT_HTML` and `RATING_THANKS_HTML`.
- Delete: `channels/teams/feedback.py` (`git rm`).
- Modify: `CLAUDE.md`.
- Test: `tests/unit/test_bot_routing.py`, `tests/unit/test_bot_queue.py`, `tests/unit/test_request_span.py`, `tests/load/conftest.py`.

**Interfaces:**
- Produces:
  - `_answer` sends `self._send_message(chat_id, html, retry=True)`, i.e. the reply alone, and still returns `bool(sent)`.
  - `_handle_inbound` has no rating branch.
  - Removed names: `RATING_PROMPT_HTML`, `RATING_THANKS_HTML`, `_pending_ratings`, `_VALID_RATINGS`, `save_feedback`, `load_feedback`, `load_feedback_db`, `FEEDBACK_FILE`, `FEEDBACK_DB`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_bot_routing.py`:
- Delete `bot._pending_ratings.clear()` from the fixture.
- Delete every `assert "chat1" … in bot._pending_ratings` line.
- Rename and assert:

```python
def test_in_scope_answer_is_sent_once_without_a_rating_prompt(...):   # was ..._and_prompts_rating
    assert len(teams_bot._sent) == 1
    assert "See AUP." in teams_bot._sent[0]
    assert "Was this helpful" not in teams_bot._sent[0]

def test_escalation_path_sends_the_no_policy_reply_once(...):          # was ..._still_carries_rating_prompt_...
    assert len(teams_bot._sent) == 1
    assert "I couldn't find a policy that answers this." in teams_bot._sent[0]
    assert "Was this helpful" not in teams_bot._sent[0]

def test_error_path_sends_the_error_reply_once(...):                   # was ..._still_carries_rating_prompt_...
    assert len(teams_bot._sent) == 1
    assert "Compliance lookup failed" in teams_bot._sent[0]
    assert "Was this helpful" not in teams_bot._sent[0]
```

`test_router_disabled_bypasses_classifier` used `_pending_ratings` as its evidence that search ran. Replace that with a `called` flag set by the `_run_rag` stub, as `test_greeting_replies_welcome_no_search` does, and assert `called["rag"] is True`.

`tests/unit/test_bot_queue.py`:
- Delete `bot._pending_ratings.clear()` from the fixture.
- Replace `test_rating_is_handled_inline_and_not_enqueued` with:

```python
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
```

- Rename `test_pending_rating_is_not_armed_when_the_combined_send_fails` to `test_a_failed_reply_send_reports_not_delivered`. Keep its `is False` and `len(qbot._sent) == 1` asserts, delete the `_pending_ratings` assert, and rewrite the docstring: a failed send is reported as not delivered after one attempt.

`tests/unit/test_request_span.py`:
- Delete `bot_mod._pending_ratings.clear()` from the fixture.
- Add `from channels.teams.utils import html_to_text` to the top imports.
- Replace `test_root_span_output_is_the_reply_without_the_rating_prompt` with:

```python
def test_root_span_output_is_exactly_the_reply_sent(monkeypatch, request_span_tracer, teams_bot):
    _tracer, exporter = request_span_tracer
    _rag_returns(monkeypatch, _CITED)
    teams_bot._answer("chat1", "Can I install software?", "Ann")
    assert _root(exporter).attributes["output.value"] == html_to_text(teams_bot._sent[0])
    assert "Was this helpful" not in teams_bot._sent[0]
```

`tests/load/conftest.py`: delete `bot._pending_ratings.clear()`.

- [ ] **Step 2: Run the changed tests and watch them fail**

Run: `python -m pytest tests/unit/test_bot_routing.py tests/unit/test_bot_queue.py tests/unit/test_request_span.py -m "not live_llm" -q`

Expected: FAIL on exactly these 5 tests, each on its new assertion:
- `test_in_scope_answer_is_sent_once_without_a_rating_prompt`, `test_escalation_path_sends_the_no_policy_reply_once` and `test_error_path_sends_the_error_reply_once`: `"Was this helpful" not in …`.
- `test_a_digit_after_an_answer_is_a_new_question`: `qsize() == 1`, because the old code captures the digit.
- `test_root_span_output_is_exactly_the_reply_sent`: output ≠ sent.

Everything else passes. `test_a_failed_reply_send_reports_not_delivered` passes before and after; it is a kept guard, not a RED test.

- [ ] **Step 3: Remove the feature**

- `renderer.py`: delete `RATING_PROMPT_HTML` and `RATING_THANKS_HTML`.
- `git rm channels/teams/feedback.py`.
- `bot.py`:
  - drop the three imports;
  - delete `_VALID_RATINGS`, and `_pending_ratings` with its comment;
  - delete the `_pending_ratings.pop` in the start/help branch;
  - delete the whole "Check if this is a rating" branch;
  - delete the "Not a rating — clear any pending state" pop and its comment;
  - in `_answer`, send `html` alone. Replace the combined-send comment with its last line only: `# Worth retrying: the pipeline already spent ~16s producing this.`;
  - delete the `_pending_ratings[chat_id] = {…}` arming block and its comment. Keep `print("[worker] Reply sent")` and `return bool(sent)`.
- `CLAUDE.md`:
  - line 51: `bot.py (poll→queue→1 worker; RAG+feedback), auth.py, renderer.py, feedback.py, utils.py` → `bot.py (poll→queue→1 worker; router+RAG+reply), auth.py, renderer.py, utils.py`.
  - line 60: `(commands, ratings, an immediate` → `(commands, an immediate`. Delete the sentence "The answer and its rating prompt go out as **one** Graph send (`<hr>`-joined), so rating capture can only be armed for a user who actually saw the prompt."
  - line 62: `(no search, no rating)` → `(no search)`.
  - line 64: delete "The unavailable reply gets no rating prompt and creates no feedback row."
  - delete the gotcha row `| Teams rating mis-detected | … |`.

- [ ] **Step 4: Run the changed tests and watch them pass**

Run: the Step 2 command. Expected: all pass.

- [ ] **Step 5: Confirm no live code or doc mentions the feature**

Run: `grep -rn -E "Was this helpful|RATING_|_pending_ratings|_VALID_RATINGS|save_feedback|load_feedback|channels\.teams\.feedback" channels rag eval scripts tests CLAUDE.md`

Expected: one line only: the `raising=False` stub in `test_a_digit_after_an_answer_is_a_new_question`.

- [ ] **Step 6: Run the full offline suite**

Run: `python -m pytest -m "not live_llm" -q`

Expected: all pass, 0 failed. `test_no_undefined_names.py` is included. The count stays 744: the rating test is replaced, not dropped.

- [ ] **Step 7: Commit**

```bash
git add -A channels/teams/bot.py channels/teams/renderer.py channels/teams/feedback.py CLAUDE.md \
  tests/unit/test_bot_routing.py tests/unit/test_bot_queue.py tests/unit/test_request_span.py tests/load/conftest.py
git commit -m "feat(reply): no rating prompt, no rating capture -- a digit is an ordinary message"
```

---

### Task 2: User docs

**Files:**
- Modify: `README.md` at lines 17, 42–43, 55–59 and 76.
- Modify: `SETUP.md` at line 234, lines 236 to just before `#### Migrating from named volume to bind mount`, line 567 and line 794.

**Interfaces:**
- Consumes: Task 1's removed names. The docs may mention ratings only as history.

- [ ] **Step 1: Edit README.md**

- Delete the sentence "After each answer, users rate quality (`-1` / `0` / `1` / `2`), and feedback is persisted."
- Diagram: change `render HTML → send reply → ask for rating` to `render HTML → send reply`, padded so the box's right edge stays aligned. Delete the line `user rates → save (JSONL + SQLite)`.
- Delete the `### Feedback loop` section: its heading and two paragraphs.
- Delete the Stack table row `| Feedback | JSONL + SQLite | -1 / 0 / 1 / 2 ratings, indexed |`.

- [ ] **Step 2: Edit SETUP.md**

- Line 234: change "The bot replies with the answer + a rating prompt (`-1`, `0`, `1`, `2`)." to "The bot acknowledges it, then replies with the answer."
- Replace everything from `### Rating values` down to, but not including, `#### Migrating from named volume to bind mount` with exactly:

````markdown
### Ratings collected before 2026-12-09

Until 2026-12-09 the bot asked users to rate each answer: `-1` should have been escalated, `0` wrong, `1` partially, `2` correct. The ratings were removed then. The rows collected stay in `channels/teams/data/feedback.jsonl` and `feedback.db`, gitignored. They contain employee display names, so keep them out of docs and tickets. Nothing writes to them any more. Count by rating:

```bash
sqlite3 channels/teams/data/feedback.db "SELECT rating, COUNT(*) FROM feedback GROUP BY rating;"
```

### Data folder

`docker-compose-remote.yml` mounts `./channels/teams/data` as a **bind mount**. The refresh token, the bot state and the old feedback files appear directly on the host in the project folder.
````

- Line 567: change `(bind mount — feedback DB, refresh token, bot state appear directly in the project folder` to `(bind mount — refresh token, bot state and the pre-2026-12-09 feedback files appear directly in the project folder`.
- Line 794: change `- Microsoft Teams bot with feedback loop (-1, 0, 1, 2 ratings → JSONL + SQLite)` to `- Microsoft Teams bot`.

- [ ] **Step 3: Verify**

Run: `grep -n -E "Was this helpful|rating prompt|ask for rating|feedback loop|load_feedback" README.md SETUP.md`

Expected: no output.

- [ ] **Step 4: Commit**

```bash
git add README.md SETUP.md
git commit -m "docs: ratings removed -- the collected rows stay, nothing writes them"
```

---

### Task 3: Deploy and check (the owner runs these, one at a time)

- [ ] **Step 1:** Merge into `main` locally and run `python -m pytest -m "not live_llm" -q` on the merged tree. Expected: all pass.
- [ ] **Step 2 (VM, before the deploy):** `ls -l ~/rag/channels/teams/data/feedback.*` and note both sizes. This prints sizes, never contents.
- [ ] **Step 3 (laptop):** `git push ado main`
- [ ] **Step 4 (VM):** `cd ~/rag && git pull`
- [ ] **Step 5 (VM):** `GIT_COMMIT=$(git describe --always --dirty) docker compose -f docker-compose-remote.yml up -d --build`. The banner shows the merge commit.
- [ ] **Step 6 (Teams):**
  - Ask a policy question. The reply has no "Was this helpful" line.
  - Then send `2`. It gets "Got your message…" and a router reply, not "Thanks for the feedback!". Record which router reply it was (Review Focus 1).
- [ ] **Step 7 (VM):** `ls -l ~/rag/channels/teams/data/feedback.*`. Both sizes are the same as in Step 2.
- [ ] **Step 8 (Phoenix):** the question's `compliance_request` output is the Teams reply, with no prompt line.
