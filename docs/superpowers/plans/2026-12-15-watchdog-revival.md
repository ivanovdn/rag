# Watchdog Revival Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship the October watchdog (branch `feat/watchdog-alert`) for the company rollout. It must be current with `main`, and it must also warn the owner before the Teams app's Azure client secret expires.

**Architecture:**
- The watchdog was built and reviewed on 2026-10-27 but never merged or installed. `scripts/watchdog.py` is the stdlib script: cron on the VM, launchd on the laptop with `--outside`, Teams Workflows webhook.
- This plan merges 62 commits of `main` into the branch and repairs what they broke. It adds one new check: the secret's expiry date, read from the `# Expires: YYYY-MM-DD` comment that `.env.example` already prescribes above `TEAMS_CLIENT_SECRET`.
- Then it merges to `main`. Installing it is the owner's job, following SETUP.md "Watchdog alert".

**Tech Stack:** Python 3 standard library only (`re`, `datetime` added), pytest.

**Spec:** `docs/superpowers/plans/2026-10-21-watchdog-alert.md` (the October plan; its Global Constraints still bind) plus the owner's requests of 2026-12-15:
- alerts go to the owner;
- "proceed";
- an advance warning before the client secret expires, because the last one expired without warning on 2026-10-06 and took the bot down.

## Global Constraints

- Everything in the October plan's Global Constraints still holds. In particular:
  - the stdlib only, Python ≥ 3.8 syntax;
  - no repo imports in `scripts/watchdog.py`;
  - no network, Docker, `/proc` or `ssh` in tests;
  - the watchdog never changes anything;
  - the webhook URL is never printed.
- **Nothing from `.env` except the expiry date may leave `_secret_expiry`.** No other line, value or exception text may reach facts, logs, cards or the state file. `.env` holds the client secret and the refresh token.
- The secret's expiry is computed in **UTC calendar days** from the run's `now`.
- **Thresholds, as module constants:**
  - `SECRET_ALERT_DAYS = 7`: at 7 days or fewer, the watchdog raises a problem, which reminds every 4 h through the existing lifecycle;
  - `SECRET_SUMMARY_WARN_DAYS = 30`: at 30 days or fewer, the daily-summary line gets a ⚠️.
- CLAUDE.md stays at 150 lines or fewer.

## Review Focus

1. **A `.env` value or exception text leaks into a card, log line or state file.** Task 2's `test_collect_reads_the_secret_expiry_date_and_nothing_else` checks that the secret value never appears in facts, `evaluate` output, `summary` output or the saved state.
2. **The template placeholder, an impossible date or a missing file.** `# Expires: <date>` (copied from `.env.example` unedited), `2027-02-30` and a missing file must each read as "not recorded", never crash a run. This is pinned by `test_an_unusable_env_gives_no_date` in Task 2.
3. **The boundary between "fine" and "alert".** Day 8 gives no problem, day 7 gives `secret:expiring`, day −1 gives `secret:expired` only. This is pinned in Task 2.
4. **A bot log line reworded in the 62 merged commits silently switches a check off.** Task 1 re-runs the source-pin test against today's bot. It already fails for `[worker] Unavailable notice sent`, which bot.py now builds as `print(f"[worker] {log}")`.
5. **Tests reading the developer's real `.env`.** The test helper `collect` must pass `env_file=tmp_path / ".env"`, so no test opens the repo's `.env`. This is pinned by the helper change in Task 2.

---

### Task 1: Bring the branch up to date with main

**Files:**
- Modify (merge): everything `main` changed since the branch point; conflict in `CLAUDE.md` only
- Modify: `scripts/watchdog.py` (the comment above `GRAPH_FAILS_PER_RUN`)
- Test: `tests/unit/test_watchdog.py::test_the_log_lines_it_watches_still_exist_in_the_bot`

**Interfaces:**
- Produces: a branch whose full suite is green on top of `main` `2f2733a`. `wd.LOG_UNAVAILABLE` is unchanged (`"[worker] Unavailable notice sent"`, the line the running bot prints).

- [ ] **Step 1: Commit this plan, then merge.** Run `git merge main`. Resolve `CLAUDE.md` by taking `main`'s file and appending `, watchdog (VM cron + laptop --outside → Teams webhook)` to its `scripts/` architecture line. That is the branch's only CLAUDE.md change, and it adds no new line.
- [ ] **Step 2: Run the full suite.**
  - Run: `python -m pytest -p no:warnings`
  - Expected: exactly one failure, `test_the_log_lines_it_watches_still_exist_in_the_bot`, on `[worker] Unavailable notice sent`. Any other failure is a merge defect to fix before going on.
- [ ] **Step 3: Pin the split line.** In that test, check `wd.LOG_UNAVAILABLE` by its two source halves instead of as one string. Keep the needle loop for the other five lines.

```python
bot_source = Path("channels/teams/bot.py").read_text(encoding="utf-8")
assert 'print(f"[worker] {log}")' in bot_source
assert '"Unavailable notice sent"' in bot_source
assert wd.LOG_UNAVAILABLE == "[worker] " + "Unavailable notice sent"
```

- [ ] **Step 4: Re-justify `GRAPH_FAILS_PER_RUN = 5` in its comment.** The value stays the same; only the arithmetic in the comment changes. Since `2af3b65` the bot polls every 5 s around the clock, and a timeout adds 10 s, so an outage leaves about 20 failed polls per 5-minute run. 5 still catches an outage and still ignores a single slow poll, and the problem must repeat on the next run.
- [ ] **Step 5: Run the full suite.** Expected: all pass. Commit with the message `fix(watchdog): current with main — split unavailable log line, 5s polling arithmetic`.

### Task 2: Warn before the Azure client secret expires

**Files:**
- Modify: `scripts/watchdog.py`:
  - constants;
  - new `_secret_expiry`;
  - `collect_facts` gains `env_file`;
  - `evaluate`;
  - `summary`.
- Test: `tests/unit/test_watchdog.py`:
  - `make_facts` gains `secret_expires`;
  - `collect` passes `env_file`;
  - new tests below.

**Interfaces:**
- Produces:
  - `ENV_FILE = REPO / ".env"`;
  - `_secret_expiry(env_file: Path) -> str | None`, which returns the ISO date (`"2027-04-06"`) from the first line matching `^#\s*Expires:\s*(\d{4}-\d{2}-\d{2})\s*$` that parses with `date.fromisoformat`, and `None` for a missing or unreadable file, no such line, or an impossible date;
  - `facts["secret_expires"]`;
  - problem keys `secret:expiring` and `secret:expired`.

Test dates are relative to `NOW`, which is 2026-10-25 03:46 UTC. Define a helper `day(n) -> str`: the UTC date of `NOW` plus `n` days, in ISO format.

- [ ] **Step 1: Write the failing tests**
  - **`test_collect_reads_the_secret_expiry_date_and_nothing_else(tmp_path)`**
    - Setup: `.env` holds:
      - `TEAMS_CLIENT_SECRET=s3cr3t-value`;
      - `# Expires: 2027-04-06`;
      - `TEAMS_REFRESH_TOKEN=r3fresh-value`.
    - Asserts:
      - `facts["secret_expires"] == "2027-04-06"`;
      - neither `s3cr3t-value` nor `r3fresh-value` appears in `json.dumps(facts)`;
      - neither appears in `wd.evaluate(facts, BASELINE)` or in `"\n".join(wd.summary(facts, {}))`.
  - **`test_an_unusable_env_gives_no_date(tmp_path, content)`**, parametrised:
    - no file;
    - `"TEAMS_CLIENT_SECRET=x\n"`;
    - `"# Expires: <date>\n"`;
    - `"# Expires: 2027-02-30\n"`.

    Assert `wd._secret_expiry(path) is None`, and that `collect` does not raise.
  - **`test_a_secret_expiring_within_a_week_is_a_problem`**
    - `problems_of(secret_expires=day(7))` has key `secret:expiring`, and its text contains `"7 day(s)"` and `day(7)`;
    - `problems_of(secret_expires=day(8))` has no `secret:` key.
  - **`test_an_expired_secret_is_its_own_problem`**
    - `problems_of(secret_expires=day(-1))` has `secret:expired` and not `secret:expiring`;
    - `day(0)` gives `secret:expiring`.
  - **`test_an_unrecorded_expiry_date_is_not_an_alert`**: `problems_of(secret_expires=None)` has no `secret:` key.
  - **`test_the_daily_summary_shows_the_secret_expiry`**: the summary of `make_facts` gives:
    - `secret_expires=day(100)`: a line containing `f"expires {day(100)} (in 100 days)"`, without ⚠️;
    - `day(20)`: a line starting `"• ⚠️"`;
    - `day(-3)`: `"EXPIRED"`;
    - `None`: `"expiry date not recorded"` and `"# Expires: YYYY-MM-DD"`.
- [ ] **Step 2: Run them.**
  - Run: `python -m pytest tests/unit/test_watchdog.py -p no:warnings -q`
  - Expected: the new tests fail (`_secret_expiry` is missing, there is no `secret:` key, no summary line). The existing tests pass once `make_facts` defaults `secret_expires` to `day(365)`.
- [ ] **Step 3: Implement.**
  - **Constants:**
    - `SECRET_ALERT_DAYS = 7`;
    - `SECRET_SUMMARY_WARN_DAYS = 30`;
    - `ENV_FILE`;
    - a compiled `_EXPIRES_RE`.
  - **`_secret_expiry`:** catches `OSError` and `UnicodeDecodeError` when reading, and `ValueError` from `date.fromisoformat`. It returns only the date string.
  - **`collect_facts(..., env_file: Path = ENV_FILE)`:** sets `facts["secret_expires"]`.
  - **`evaluate`:** `days = (date.fromisoformat(expires) - datetime.fromtimestamp(now, timezone.utc).date()).days`.
    - Fewer than 0 days gives `secret:expired`: `"The Teams app's Azure client secret expired on {date}: the bot cannot sign in to Teams until it is replaced (SETUP.md Step 10)."`
    - 7 days or fewer gives `secret:expiring`: `"The Teams app's Azure client secret expires in {days} day(s), on {date}. Create a new one in Azure, put it and its new '# Expires:' line in ~/rag/.env, then `up -d` (SETUP.md Step 10)."`
  - **`summary`:** adds one line before the "last 5-minute check" line:
    - `"• Teams client secret: expires {date} (in {days} days)"`, prefixed `"• ⚠️ "` instead of `"• "` at 30 days or fewer;
    - `"• ⚠️ Teams client secret: EXPIRED on {date}"`;
    - `"• Teams client secret: expiry date not recorded (add '# Expires: YYYY-MM-DD' to ~/rag/.env)"`.
- [ ] **Step 4: Run the full suite.**
  - Run: `python -m pytest -p no:warnings`. Expected: all pass.
  - Then mutation-check that each threshold test fails when it should:
    - `<= SECRET_ALERT_DAYS` changed to `<`;
    - `< 0` changed to `<= 0`;
    - the summary's `<=` changed to `<`.

  Restore after each.
- [ ] **Step 5: Commit** with the message `feat(watchdog): warn before the Teams app's client secret expires`.

### Task 3: Setup docs, review, merge

**Files:**
- Modify:
  - `SETUP.md` ("Watchdog alert": what it watches, plus an install step);
  - `.env.example` (the comment above `# Expires:`).

**Interfaces:**
- Consumes: the `secret:` keys and summary line from Task 2.

- [ ] **Step 1: SETUP.md.**
  - Add `secret:expiring`/`secret:expired` to the VM-mode list.
  - Add the summary line to "How alerts behave".
  - Add an install step before the test card. Record the expiry date from Azure portal → App registrations → the bot's app → Certificates & secrets → Expires:

```
printf '%s\n' '# Expires: YYYY-MM-DD' >> ~/rag/.env
cd ~/rag && docker compose -f docker-compose-remote.yml config -q && echo ".env OK"
```

  The plain append is deliberate: a `{ ...; } >> file` group leaks VS Code terminal markers into the file, as it did on 2026-12-11.
- [ ] **Step 2: `.env.example`.** One line saying the watchdog reads this date and warns 7 days ahead.
- [ ] **Step 3: Run the full suite, then the whole-branch review.** Give a fresh reviewer the diff `main...HEAD`, this plan's Review Focus, and the October plan's Global Constraints.
- [ ] **Step 4:** Fix any Critical or Important finding with a test that fails first. Then fast-forward or merge into `main`, run the suite on `main`, and push `main` to GitHub. Only after the owner approves the merge and push.
