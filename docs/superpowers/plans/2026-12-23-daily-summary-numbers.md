# Daily Summary Numbers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The weekday watchdog summary shows each container's memory against its limit, the questions of the last 24 h (72 h on Mondays) by result, and the typical and slowest answer time.

**Architecture:** A new daily-only collector in `scripts/watchdog.py` reads cgroup v2 memory files and Phoenix's REST API (`/v1/projects/compliance-bot/spans?name=compliance_request`); `summary()` gains an optional `daily` argument and formats it. The 5-minute run is untouched.

**Tech Stack:** Python standard library only (`urllib`, `json`, `statistics`), pytest with injected fakes.

**Spec:** `docs/superpowers/specs/2026-12-23-daily-summary-numbers-design.md`

## Global Constraints

- Standard library only; Python 3.8 syntax (`test_the_watchdog_imports_only_the_standard_library` already guards imports).
- Imports at the top of the module.
- Tests touch no network, no `/sys`, no Docker: opener and filesystem root are injected.
- Never put a question's text or a person's name (`compliance_request.question`, `user.id`, `input.value`, `output.value`) into a returned dict, a printed line or the card.
- A Phoenix failure becomes one summary line; the summary is still sent.
- No new alert keys; `evaluate`, `plan_messages`, the 5-minute run and `--outside` do not change.
- Values: `MEMORY_SUMMARY_WARN_PCT = 75`; `PHOENIX_URL = "http://localhost:6006"`; `PHOENIX_PROJECT = "compliance-bot"`; `PHOENIX_PAGE = 1000`; `PHOENIX_MAX_PAGES = 50`; Monday (UTC) window 72 h, otherwise 24 h.

## Review Focus

- A span with no `queue_wait_ms`, or a non-numeric one → wait counts as 0, the question still counts (test in Task 2).
- A span whose timestamps cannot be parsed → counted by outcome, left out of the times, never an error for the whole fetch (test in Task 2).
- Phoenix answering 404 (project renamed through `PHOENIX_PROJECT_NAME`) or with non-JSON → the error line, not a crash (test in Task 2).
- A container whose cgroup files are unreadable or that has no limit (`max`) → "memory not readable" / "(no limit)" (test in Task 1).
- The `--daily` path of `main()` in tests must never reach the real `collect_daily` (it would read `/sys` and call localhost:6006): the `env` fixture fakes it (Task 3).

---

### Task 1: Container memory in the summary

**Files:**
- Modify: `scripts/watchdog.py` (constants block; new `_container_memory`, `_size`; `summary`)
- Test: `tests/unit/test_watchdog.py` (new section `# --- daily numbers: memory`)

**Interfaces:**
- Produces: `_container_memory(root: Path, cid: str) -> dict | None` → `{"used": int, "limit": int | None}` (bytes; `used = memory.current − inactive_file`; `limit` None when `memory.max` is `max`); None when any file is missing or unparsable. Path: `root / f"sys/fs/cgroup/system.slice/docker-{cid}.scope"`.
- Produces: `summary(facts: dict, state: dict, daily: dict | None = None) -> list[str]`; `daily = {"memory": {name: dict | None}, "questions": dict | None}`. With `daily=None` the output is exactly today's.

- [ ] **Step 1: Write the failing tests**

```python
GIB = 1024 ** 3

def fake_cgroup(root, cid, current, inactive, limit=str(2 * GIB)):
    d = root / f"sys/fs/cgroup/system.slice/docker-{cid}.scope"
    d.mkdir(parents=True)
    (d / "memory.current").write_text(f"{current}\n")
    (d / "memory.max").write_text(f"{limit}\n")
    (d / "memory.stat").write_text(f"anon {current - inactive}\ninactive_file {inactive}\nactive_file 4096\n")
    return root

def test_container_memory_is_what_docker_stats_shows(tmp_path):
    root = fake_cgroup(tmp_path, BOT_ID, current=416038912, inactive=2834432)
    assert wd._container_memory(root, BOT_ID) == {"used": 413203480, "limit": 2 * GIB}

def test_a_container_without_a_limit_has_none(tmp_path):
    root = fake_cgroup(tmp_path, BOT_ID, current=416038912, inactive=0, limit="max")
    assert wd._container_memory(root, BOT_ID)["limit"] is None

@pytest.mark.parametrize("broken", ["missing", "garbage"])
def test_unreadable_memory_is_none(tmp_path, broken):
    if broken == "garbage":
        fake_cgroup(tmp_path, BOT_ID, current=1, inactive=0)
        (tmp_path / f"sys/fs/cgroup/system.slice/docker-{BOT_ID}.scope/memory.current").write_text("n/a\n")
    assert wd._container_memory(tmp_path, BOT_ID) is None

def daily(memory=None, questions=None):
    return {"memory": memory or {}, "questions": questions}

def test_the_summary_shows_memory_against_the_limit():
    mem = {"rag-bot-1": {"used": 413203480, "limit": 2 * GIB}, "rag-phoenix-1": None}
    text = "\n".join(wd.summary(make_facts(), {"last_run": NOW - 60}, daily(mem)))
    assert "• rag-bot-1: running, up 1 h 0 min, 0 restart(s), memory 394 MiB of 2.0 GiB (19%)" in text
    assert "rag-phoenix-1: running (healthy), up 1 h 0 min, 0 restart(s), memory not readable" in text

@pytest.mark.parametrize("pct, flagged", [(74, False), (75, True), (80, True)])
def test_memory_from_three_quarters_of_the_limit_is_flagged(pct, flagged):
    mem = {"rag-bot-1": {"used": 2 * GIB * pct // 100, "limit": 2 * GIB}}
    line = next(l for l in wd.summary(make_facts(), {}, daily(mem)) if "rag-bot-1" in l)
    assert line.startswith("• ⚠️ rag-bot-1:") is flagged

def test_memory_without_a_limit_says_so():
    mem = {"rag-bot-1": {"used": 413203480, "limit": None}}
    assert any(l.endswith("memory 394 MiB (no limit)") for l in wd.summary(make_facts(), {}, daily(mem)))

def test_large_memory_is_shown_in_gib():
    mem = {"rag-bot-1": {"used": int(1.6 * GIB), "limit": 2 * GIB}}
    assert any("memory 1.6 GiB of 2.0 GiB (80%)" in l for l in wd.summary(make_facts(), {}, daily(mem)))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -k "memory" -q`
Expected: FAIL — `AttributeError: module 'scripts.watchdog' has no attribute '_container_memory'` / `summary() takes 2 positional arguments`.

- [ ] **Step 3: Implement**

`MEMORY_SUMMARY_WARN_PCT = 75` beside the other thresholds, with a one-line comment (the 2 GiB caps of 2026-12-22; summary-only, a crash already alerts as a restart). `_container_memory` reads the three files, catching `OSError`, `ValueError`, `KeyError`. `_size(n: int) -> str`: below 1024 MiB `f"{mib:.0f} MiB"`, else `f"{gib:.1f} GiB"`. In `summary`, the container loop appends `, memory {used} of {limit} ({pct:.0f}%)`, `, memory {used} (no limit)` or `, memory not readable` only when `daily` is given, and prefixes `⚠️ ` after the bullet when `used >= limit * MEMORY_SUMMARY_WARN_PCT / 100`.

- [ ] **Step 4: Run to verify they pass, then the file**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -q`
Expected: all pass (the two existing summary tests unchanged).

- [ ] **Step 5: Commit**

```bash
git add scripts/watchdog.py tests/unit/test_watchdog.py
git commit -m "feat(watchdog): the daily summary shows each container's memory against its limit"
```

---

### Task 2: Questions and answer times from Phoenix

**Files:**
- Modify: `scripts/watchdog.py` (`import statistics`, `import urllib.parse`; constants; new `_phoenix_time`, `collect_questions`, `_question_lines`; `summary`)
- Test: `tests/unit/test_watchdog.py` (new section `# --- daily numbers: questions`)

**Interfaces:**
- Consumes: `summary(facts, state, daily)` from Task 1.
- Produces: `collect_questions(opener, now: float, base: str = PHOENIX_URL) -> dict` → `{"window_h": int, "counts": {"answered", "no_policy", "policy_list", "other", "unavailable", "failed": int}, "times": list[float]}` or `{"window_h": int, "error": str}`. `times` are seconds waited (queue + processing) for answered and no-policy questions only.
- Produces: `_phoenix_time(value: str) -> float` (UTC epoch; accepts naive, `Z` and `+00:00`).
- Constants: `PHOENIX_SPAN = "compliance_request"`, `OUTCOME_ATTR = "compliance_request.outcome"`, `WAIT_ATTR = "compliance_request.queue_wait_ms"`.

- [ ] **Step 1: Write the failing tests**

```python
class JsonResponse(FakeResponse):
    def __init__(self, body):
        super().__init__(200)
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def read(self, *args):
        return self.body

def phoenix(*pages, error=None):
    def opener(request, timeout):
        opener.urls.append(request.full_url)
        if error:
            raise error
        return JsonResponse(pages[min(len(opener.urls), len(pages)) - 1])
    opener.urls = []
    return opener

def span(outcome="answered", took=10.0, wait_ms=0, start="2026-10-24T09:00:00.000000"):
    attrs = {"compliance_request.question": "SECRET-QUESTION about bonuses", "user.id": "Jane Doe",
             "input.value": "SECRET-QUESTION about bonuses"}
    if wait_ms is not None:
        attrs["compliance_request.queue_wait_ms"] = wait_ms
    if outcome is not None:
        attrs["compliance_request.outcome"] = outcome
    end = (datetime.fromisoformat(start) + timedelta(seconds=took)).isoformat()
    return {"name": "compliance_request", "start_time": start, "end_time": end, "attributes": attrs}

def page(*spans, cursor=None):
    return {"data": list(spans), "next_cursor": cursor}

ALL_OUTCOMES = ["answered", "answered", "answered", "escalated", "escalated_ungrounded", "policy_list",
                "greeting", "unintelligible", "something_new", "unavailable", None]

def test_questions_are_counted_by_what_happened_to_them():
    q = wd.collect_questions(phoenix(page(*[span(o) for o in ALL_OUTCOMES])), NOW)
    assert q["counts"] == {"answered": 3, "no_policy": 2, "policy_list": 1, "other": 3, "unavailable": 1, "failed": 1}

def test_answer_time_is_what_the_person_waited():
    spans = [span("answered", took=10, wait_ms=4000), span("escalated", took=30), span("greeting", took=2)]
    assert sorted(wd.collect_questions(phoenix(page(*spans)), NOW)["times"]) == [14.0, 30.0]

@pytest.mark.parametrize("wait_ms", [None, "soon"])
def test_a_missing_or_odd_queue_wait_counts_as_zero(wait_ms):
    assert wd.collect_questions(phoenix(page(span(took=10, wait_ms=wait_ms))), NOW)["times"] == [10.0]

def test_a_span_with_unreadable_times_is_counted_but_not_timed():
    bad = dict(span(), end_time=None)
    q = wd.collect_questions(phoenix(page(bad, span(took=5))), NOW)
    assert q["counts"]["answered"] == 2 and q["times"] == [5.0]

def test_it_asks_phoenix_only_for_question_spans_of_the_last_day():
    opener = phoenix(page())
    q = wd.collect_questions(opener, NOW)  # NOW is Sunday 2026-10-25
    url = opener.urls[0]
    assert url.startswith("http://localhost:6006/v1/projects/compliance-bot/spans?")
    assert "name=compliance_request" in url and "limit=1000" in url
    assert "start_time=2026-10-24T" in url and "end_time=2026-10-25T" in url
    assert q["window_h"] == 24

def test_monday_counts_the_weekend():
    opener = phoenix(page())
    assert wd.collect_questions(opener, NOW + 86400)["window_h"] == 72
    assert "start_time=2026-10-23T" in opener.urls[0]

def test_every_page_is_read():
    opener = phoenix(page(span(), cursor="abc"), page(span()))
    assert wd.collect_questions(opener, NOW)["counts"]["answered"] == 2
    assert "cursor=abc" in opener.urls[1]

@pytest.mark.parametrize("opener, error", [
    (phoenix(error=urllib.error.URLError("refused")), "URLError"),
    (phoenix(error=urllib.error.HTTPError("u", 404, "Not Found", {}, None)), "HTTPError"),
    (phoenix(b"<html>not json</html>"), "JSONDecodeError"),
    (phoenix({"rows": []}), "KeyError"),
])
def test_a_phoenix_failure_is_reported_not_raised(opener, error):
    assert wd.collect_questions(opener, NOW) == {"window_h": 24, "error": error}

def test_endless_pages_stop_with_an_error():
    q = wd.collect_questions(phoenix(page(span(), cursor="again")), NOW)
    assert q["error"] == f"more than {wd.PHOENIX_MAX_PAGES} pages"

def test_phoenix_times_with_and_without_a_zone_agree():
    a = wd._phoenix_time("2026-12-22T09:00:00.500000")
    assert a == wd._phoenix_time("2026-12-22T09:00:00.500000Z") == wd._phoenix_time("2026-12-22T09:00:00.500000+00:00")
    assert a == datetime(2026, 12, 22, 9, 0, 0, 500000, tzinfo=timezone.utc).timestamp()

def questions(window_h=24, times=(), **counts):
    base = {"answered": 0, "no_policy": 0, "policy_list": 0, "other": 0, "unavailable": 0, "failed": 0}
    return {"window_h": window_h, "counts": {**base, **counts}, "times": list(times)}

def test_the_summary_counts_the_questions():
    q = questions(answered=25, no_policy=6, other=2, times=[14.0, 30.0, 41.4])
    lines = wd.summary(make_facts(), {}, daily(questions=q))
    assert "• questions (last 24 h): 33 — 25 answered, 6 no policy found, 2 other replies" in lines
    assert "• answer time: typical 30 s, slowest 41 s (queue included)" in lines

def test_trouble_in_the_questions_is_flagged():
    lines = wd.summary(make_facts(), {}, daily(questions=questions(answered=3, unavailable=1, failed=1, policy_list=2)))
    assert "• ⚠️ questions (last 24 h): 7 — 3 answered, 2 policy lists, 1 unavailable, 1 failed" in lines

def test_a_quiet_day_has_no_answer_time():
    lines = wd.summary(make_facts(), {}, daily(questions=questions()))
    assert "• questions (last 24 h): none" in lines
    assert not any("answer time" in l for l in lines)

def test_monday_says_what_it_counted():
    lines = wd.summary(make_facts(), {}, daily(questions=questions(window_h=72, answered=1, times=[9.0])))
    assert "• questions (last 72 h, since Friday): 1 — 1 answered" in lines

def test_a_phoenix_failure_is_one_line():
    lines = wd.summary(make_facts(), {}, daily(questions={"window_h": 24, "error": "URLError"}))
    assert "• questions: could not read Phoenix (URLError)" in lines

def test_no_question_text_or_name_leaves_the_watchdog():
    q = wd.collect_questions(phoenix(page(*[span(o) for o in ALL_OUTCOMES])), NOW)
    out = json.dumps(q) + "\n".join(wd.summary(make_facts(), {}, daily(questions=q)))
    assert "SECRET-QUESTION" not in out and "Jane Doe" not in out

def test_the_phoenix_fields_it_reads_still_exist_in_the_bot():
    """A rename in the bot would make every day read 'none' in silence."""
    bot = (Path(wd.__file__).resolve().parent.parent / "channels/teams/bot.py").read_text(encoding="utf-8")
    for literal in (wd.PHOENIX_SPAN, wd.OUTCOME_ATTR, wd.WAIT_ATTR):
        assert f'"{literal}"' in bot
```

Exact wording rules the tests pin: zero buckets are left out; order answered, no policy found, policy list(s), other replies, unavailable, failed; "policy list" singular at 1; ⚠️ after the bullet when unavailable or failed > 0; seconds via `round()`.

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -k "question or phoenix or monday or answer_time or quiet_day or every_page or endless" -q`
Expected: FAIL — `AttributeError: ... has no attribute 'collect_questions'`.

- [ ] **Step 3: Implement**

`collect_questions`: window 72 h when `datetime.fromtimestamp(now, timezone.utc).weekday() == 0`, else 24 h; query built with `urllib.parse.urlencode({"name": PHOENIX_SPAN, "start_time": ..., "end_time": ..., "limit": PHOENIX_PAGE})` (+ `cursor`), timestamps as `%Y-%m-%dT%H:%M:%SZ`; `json.load(response)` per page, `timeout=20`; follow `next_cursor` up to `PHOENIX_MAX_PAGES`. From each span read only `attributes[OUTCOME_ATTR]`, `attributes[WAIT_ATTR]`, `start_time`, `end_time`. Any exception from the fetch or the page structure → `{"window_h": h, "error": type(e).__name__}`; per-span time problems (`TypeError`, `ValueError`, `AttributeError`) only drop that span's time. Bucket map: `answered`; `escalated`, `escalated_ungrounded`, `escalated_parse_failure` → `no_policy`; `policy_list`; `unavailable`; missing → `failed`; anything else → `other`. `_question_lines(q) -> list[str]` holds the formatting; `summary` appends it after the secret line, before "last 5-minute check", when `daily` and `daily["questions"]` are present; median via `statistics.median`.

- [ ] **Step 4: Run to verify they pass, then the full suite**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -q && .venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/watchdog.py tests/unit/test_watchdog.py
git commit -m "feat(watchdog): the daily summary counts the questions and their answer times from Phoenix"
```

---

### Task 3: Wire it into `--daily`, document, verify on the VM

**Files:**
- Modify: `scripts/watchdog.py` (new `collect_daily`; `_run_vm`)
- Modify: `tests/unit/test_watchdog.py` (`env` fixture; new tests)
- Modify: `SETUP.md` ("How alerts behave": the summary bullet)

**Interfaces:**
- Consumes: `_container_memory` (Task 1), `collect_questions` (Task 2), `summary(..., daily)`.
- Produces: `collect_daily(opener, now: float, containers: dict, root: Path = Path("/"), phoenix: str = PHOENIX_URL) -> dict` → `{"memory": {name: _container_memory(root, c["id"]) or None for a missing container}, "questions": collect_questions(opener, now, phoenix)}`.

- [ ] **Step 1: Write the failing tests**

In the `env` fixture: `box["daily"] = {"memory": {}, "questions": questions(answered=2, times=[12.0])}`, `box["daily_calls"] = []`, and `monkeypatch.setattr(wd, "collect_daily", lambda *a, **k: box["daily_calls"].append(a) or box["daily"])`.

```python
def test_the_daily_summary_includes_the_numbers(env):
    assert run_main(env, "--daily") == 0
    (_, payload), = env["sent"]
    assert "questions (last 24 h): 2 — 2 answered" in json.dumps(payload, ensure_ascii=False)
    assert len(env["box"]["daily_calls"]) == 1

def test_the_five_minute_run_never_asks_phoenix(env):
    assert run_main(env) == 0
    assert env["box"]["daily_calls"] == []

def test_collect_daily_reads_each_existing_container(tmp_path):
    root = fake_cgroup(tmp_path, BOT_ID, current=416038912, inactive=2834432)
    d = wd.collect_daily(phoenix(page()), NOW, {"rag-bot-1": running(), "rag-phoenix-1": None}, root=root)
    assert d["memory"] == {"rag-bot-1": {"used": 413203480, "limit": 2 * GIB}, "rag-phoenix-1": None}
    assert d["questions"]["counts"]["answered"] == 0
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -k "daily" -q`
Expected: FAIL — `AttributeError: ... has no attribute 'collect_daily'` (the fixture's setattr).

- [ ] **Step 3: Implement**

`collect_daily` as in Interfaces. In `_run_vm`'s `if args.daily:` branch: `daily = collect_daily(urllib.request.urlopen, now, facts["containers"])` then `summary(facts, state, daily)`. Nothing else in `_run_vm` changes.

SETUP.md, "How alerts behave", the summary bullet gains: each container's memory against its limit (⚠️ from 75 %); the questions of the last 24 h (72 h on Mondays) by result and the typical and slowest answer time, queue included — read from Phoenix on the VM (`localhost:6006`, project `compliance-bot`); question text and names are never read into the card; if Phoenix does not answer, that line says so and the rest is sent.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass, 1 skipped.

- [ ] **Step 5: Commit**

```bash
git add scripts/watchdog.py tests/unit/test_watchdog.py SETUP.md
git commit -m "feat(watchdog): --daily collects the numbers; SETUP describes them"
```

- [ ] **Step 6: Verify on the VM (read-only, nothing sent or saved)**

Recreate `~/wd-test` as on 2026-12-22 (`scripts/watchdog.py` copied from this branch, symlinks `.env → ~/rag/.env`, `channels → ~/rag/channels`), then `cd ~/wd-test && python3 scripts/watchdog.py --daily --dry-run`.
Expected: memory figures within a few MiB of `docker stats --no-stream` for both containers; `questions (last 24 h): none` (no questions since 2026-12-15) and no Phoenix error.
Then a real-data cross-check over a busy window, from `~/wd-test`: `python3 -c "import sys; sys.path.insert(0, 'scripts'); import watchdog as wd, urllib.request, calendar; print(wd.collect_questions(urllib.request.urlopen, calendar.timegm((2026, 12, 12, 7, 5, 0))))"` (Saturday 07:05 → the 24 h after Friday 07:05).
Expected: the same total and outcomes as an independent `curl … name=compliance_request&start_time=2026-12-11T07:05:00Z&end_time=2026-12-12T07:05:00Z` count; no question text in the output.
Remove `~/wd-test` (literal paths, symlinks without `-r`).

- [ ] **Step 7: Final whole-branch review, then ask the owner before merging and pushing.**
