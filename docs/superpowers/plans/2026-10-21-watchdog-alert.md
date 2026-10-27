# Watchdog Alert Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every way the bot's VM failed between 2026-10-21 and 10-23 posts to a Teams chat within about 10 minutes, and again when it recovers. That includes the failures the VM cannot report about itself.

**Architecture:** One standard-library script, `scripts/watchdog.py`, runs in two modes.
- **On the VM, from cron every 5 minutes**, it reads:
  - `docker inspect` and `docker logs` for the bot and its Phoenix;
  - the bot's poll heartbeat: the modification time of `bot_state.json`, which the bot rewrites after every poll;
  - the backends the bot calls (HTTP probes);
  - `/var/crash`, where kdump leaves a folder after every kernel panic;
  - the boot id, disk usage, available memory, and the kernel log when it's readable.

  It saves what it saw in `~/.local/state/`.
- **With `--outside`, from the laptop through launchd**, it checks over SSH that the VM still answers and that the VM's own watchdog is still completing runs. It also checks that Phoenix answers. Before any of that, it makes sure the laptop is on the office network, so being at home is never reported as a dead VM.

Both modes turn what they see into named problems, then compare them with what they already alerted on:
- **new problems** alert once;
- **lasting ones** get a reminder every 4 h;
- **cleared ones** get a recovery message;
- **one-off events**, such as a reboot or a crash dump, are reported once;
- **flaky kinds of problem** (a failed probe, Graph timeouts, anything seen from outside) must show up on two runs in a row first.

Alerts go to a Teams Workflows webhook as one Adaptive Card. The laptop also shows a macOS notification. A morning summary on weekdays proves the whole chain is alive.

**Tech Stack:** the Python 3 standard library (`subprocess`, `json`, `urllib.request`, `socket`, `shutil`, `argparse`), the `docker` CLI, `journalctl`, `ssh`, cron (VM), launchd plus `osascript` (laptop), and a Teams Workflows "Post to a chat when a webhook request is received" flow. Plus a `mem_limit` in `docker-compose-remote.yml`.

**Spec:** No separate spec. The design was settled in conversation on 2026-10-21 and revised on 10-26 after the full incident history, recorded in memory `vm-host-memory-corruption-2026-10-21`. The user asked: "do the best on watchdog to not miss anything." Every requirement below traces to an observed failure:
- (R1) **The bot crash-looped 467 times over about 8 h** (10-21) → container restarts, down, unhealthy, missing.
- (R2) **The bot ran with tracing off** after a bad start (10-21) → the log line `Failed to initialize Phoenix`.
- (R3) **There were 10 kernel panics** (10-21 to 10-23), each rebooting the VM and killing everything on it, the watchdog included → on the first run after a boot: a reboot (the boot id changed) and new folders in `/var/crash`.
- (R4) **The VM hung silently** (10-23 11:01 to 15:57: SSH logged in but never opened a shell) and **was down after a reset that Docker didn't recover from** (10-21 20:10 to 10-22 09:15) → a check from outside the VM.
- (R5) **Process crashes in the kernel log** (traps, segfaults) → reported when the log is readable.
- (R6) **What users see** → `service temporarily unavailable` replies (a backend on the GPU host failing), Teams sign-in failures, a dead answer worker, and Teams unreachable (Graph timeouts on most polls).
- (R7) **Backends** → HTTP probes of Ollama, Qdrant and the reranker on the GPU host, before a user meets the failure.
- (R8) **Resources** → disk and memory. And a `mem_limit` on our two containers, so a leak takes down one container instead of the VM.
- (R9) **No lost alerts** → a failed send is retried. And a VM watchdog that can't deliver shows up outside as "has not completed a run".
- (R10) **No noise** → dedup, a reminder every 4 h, two sightings for flaky kinds, no history on a first run, and nothing reported while the laptop is off the network.
- (R11) **Proof it's alive** → a summary every weekday morning.
- (R12) **No secrets in git or logs.**

## Global Constraints

- **Standard library only:** the script runs on the VM's bare `python3` and on macOS `/usr/bin/python3` (3.9.6). Nothing gets `pip install`ed on the shared VM. No imports from `config`, `rag`, `channels` or any other repo module.
- **Python 3.8 or later:**
  - `from __future__ import annotations`;
  - no `match` statements;
  - no `X | Y` outside annotations;
  - no `datetime.fromisoformat` on Docker's nanosecond timestamps.
- **No new dependencies** in `requirements*.txt`. The compose test uses `yaml`, which is already in the venv.
- **Imports at the top of every module**, never inside functions (CLAUDE.md Code Style).
- **No network or Docker in tests:** they must not touch the network, Docker, `journalctl`, `ssh`, `osascript`, `/proc`, `/var/crash` or `172.20.0.22`. Inject the runner, the opener, the connector and a fake filesystem root.
- **The webhook URL is a secret:** whoever holds it can post into the chat. It lives only in `~/.config/compliance-bot/watchdog-webhook-url` (mode 600), on the VM and on the laptop. It is never committed, printed or logged, including in error messages: print the exception type only, never `str(e)` of a send failure.
- **The watchdog never changes anything.** It only reads; it never restarts, stops or prunes. The one config change in this plan is `mem_limit`, and the user applies it.
- **Thresholds, as module constants:**

  | Constant | Value |
  |---|---|
  | `HEARTBEAT_MAX_AGE_S` | 600 |
  | `REMIND_EVERY_S` | 14400 |
  | `FIRST_RUN_LOOKBACK_S` | 300 |
  | `DISK_MAX_USED_PCT` | 90 |
  | `MEM_MIN_AVAILABLE_PCT` | 10 |
  | `GRAPH_FAILS_PER_RUN` | 10 |
  | `WATCHDOG_MAX_AGE_S` | 900 |

  The memory cap is `mem_limit: 2g` for both `bot` and `phoenix` (measured on 10-26: 807 MiB and 524 MiB, on a 7.2 GiB VM).
- **The problem keys are stable**, because dedup depends on them:
  - **Alerts that can recover:** `docker`, `missing:<c>`, `restarts:<c>`, `down:<c>`, `unhealthy:<c>`, `heartbeat`, `tracing-off`, `teams-auth`, `graph`, `probe:<name>`, `disk`, `memory`, `host-faults`.
  - **One-off events**, never recovered: `event:reboot`, `event:crash`, `event:unavailable`, `event:worker`.
  - **Seen from outside:** `outside:ssh`, `outside:watchdog`, `outside:heartbeat`, `outside:phoenix`.
- **VM and laptop install steps are run by the user, one command at a time, never in a loop.** Pushes are the user's too. Keep the existing lines in the VM crontab: the `@reboot` line and legal-plugin's nightly `pg_dump`.

## Review Focus

1. **A laptop off the office network** (home, no VPN) must report nothing, not "the VM is unreachable". Tests: `test_off_the_office_network_reports_nothing` and `test_outside_off_network_skips_and_saves_nothing` (Task 3).
2. **A log line renamed in the bot would silently switch a check off.** The watched strings are pinned to the bot's source by `test_the_log_lines_it_watches_still_exist_in_the_bot` (Task 2).
3. **A kernel panic reboots the VM and kills the watchdog with it.** The first run after the boot must report the reboot and the new `/var/crash` folder. The very first run, with no saved state, must report no history. Tests: `test_a_reboot_is_reported`, `test_a_new_crash_dump_is_reported` and `test_the_first_run_reports_no_history` (Task 1).
4. **A VM watchdog that can't send doesn't lose alerts.** It keeps its state for a retry, and the outside check then reports "has not completed a run". Tests: `test_a_failed_webhook_keeps_the_state_for_a_retry` (Task 2) and `test_a_stopped_vm_watchdog_is_reported` (Task 3).
5. **One-off blips don't page anyone:** a single failed probe, a burst of Graph timeouts or one failed SSH. Tests: `test_a_flaky_kind_of_problem_needs_two_runs_in_a_row` (Task 1), `test_a_flaky_problem_alerts_on_the_second_run` (Task 2) and `test_outside_alerts_only_on_the_second_failed_run` (Task 3).

---

### Task 1: Problem detection, confirmation, alert lifecycle, daily summary (pure logic)

**Files:**
- Create: `scripts/watchdog.py`
- Test: `tests/unit/test_watchdog.py`

**Interfaces:**
- Produces:
  - `evaluate(facts: dict, baseline: dict) -> tuple[dict[str, str], dict]`
  - `confirm(problems: dict[str, str], previous_keys: set) -> dict[str, str]`
  - `plan_messages(problems: dict[str, str], active: dict, now: float) -> tuple[list[str], dict]`
  - `summary(facts: dict, state: dict) -> list[str]`
  - `_ago(seconds: float) -> str`
  - the constants in Global Constraints, `WATCHED`, `BOT`, the `LOG_*` strings and `CONFIRM_PREFIXES`
- `facts` shape (VM), which Task 2's `collect_facts` produces:
  ```python
  {"now": float, "docker_error": str | None,
   "containers": {name: None | {"id": str, "status": str, "health": str | None,
                                "restarts": int, "started_at": float}},
   "heartbeat_mtime": float | None,
   "kernel_faults": int | None,            # None = kernel log not readable
   "kernel_sample": str,
   "logs": None | {"tracing_off": bool, "auth": int, "unavailable": int,
                   "worker_died": int, "graph": int},   # counts since the last run
   "probes": {name: None | str},           # None = answered; str = the error
   "boot_id": str, "uptime_s": float,
   "crash_entries": [ "name|mtime", ... ], # sorted /var/crash listing
   "disk_used_pct": float, "mem_available_pct": float}
  ```
- Baseline shape: `{"containers": {name: {"id": str, "restarts": int}}, "boot_id": str, "crash": [str]}`
- Active-problem shape: `{key: {"since": float, "alerted": float, "text": str}}`
- State shape (written by Task 2): `{"last_run": float, "baseline": ..., "active": ..., "seen": [keys]}`

- [ ] **Step 1: Write the failing tests.** Create `tests/unit/test_watchdog.py`:

```python
"""scripts/watchdog.py — the watchdog for the bot's VM, run on the VM and from outside it.

Nothing here touches Docker, journalctl, ssh, osascript, /proc, /var/crash or the
network: the runner, the opener, the connector and the filesystem root are all
injected.
"""
import ast
import json
import os
import subprocess
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

import scripts.watchdog as wd

NOW = 1_792_900_000.0
BOT_ID = "a" * 64
PHX_ID = "b" * 64
CRASH = ["202610230707|1792738071", "_usr_bin_runc.0.crash|1792738070"]
QUIET_LOGS = {"tracing_off": False, "auth": 0, "unavailable": 0, "worker_died": 0, "graph": 0}
BASELINE = {
    "containers": {"rag-bot-1": {"id": BOT_ID, "restarts": 0}, "rag-phoenix-1": {"id": PHX_ID, "restarts": 0}},
    "boot_id": "boot-1",
    "crash": list(CRASH),
}


def running(restarts=0, cid=BOT_ID, health=None, status="running", started_ago=3600):
    return {"id": cid, "status": status, "health": health, "restarts": restarts, "started_at": NOW - started_ago}


def make_facts(bot=None, phoenix=None, containers=None, heartbeat_age=30, kernel_faults=0,
               docker_error=None, logs=QUIET_LOGS, probes=None, boot_id="boot-1",
               uptime_s=3 * 86400, crash_entries=None, disk=40.0, mem=60.0):
    if containers is None:
        containers = {
            "rag-bot-1": bot if bot is not None else running(),
            "rag-phoenix-1": phoenix if phoenix is not None else running(cid=PHX_ID, health="healthy"),
        }
    return {
        "now": NOW,
        "docker_error": docker_error,
        "containers": containers,
        "heartbeat_mtime": None if heartbeat_age is None else NOW - heartbeat_age,
        "kernel_faults": kernel_faults,
        "kernel_sample": "python[1] trap invalid opcode" if kernel_faults else "",
        "logs": logs,
        "probes": probes if probes is not None else {"ollama": None},
        "boot_id": boot_id,
        "uptime_s": uptime_s,
        "crash_entries": crash_entries if crash_entries is not None else list(CRASH),
        "disk_used_pct": disk,
        "mem_available_pct": mem,
    }


def problems_of(**kw):
    return wd.evaluate(make_facts(**kw), BASELINE)[0]


# --- evaluate: containers and heartbeat ---------------------------------------

def test_a_healthy_vm_has_no_problems():
    assert problems_of() == {}


def test_restarts_since_the_last_check_are_a_problem():
    problems, baseline = wd.evaluate(make_facts(bot=running(restarts=3)), BASELINE)
    assert "3 time(s)" in problems["restarts:rag-bot-1"]
    assert baseline["containers"]["rag-bot-1"] == {"id": BOT_ID, "restarts": 3}


def test_the_first_run_reports_no_history():
    """No baseline yet: 467 old restarts, the current boot and old crash dumps are not news."""
    problems, baseline = wd.evaluate(make_facts(bot=running(restarts=467)), {})
    assert problems == {}
    assert baseline == {
        "containers": {"rag-bot-1": {"id": BOT_ID, "restarts": 467}, "rag-phoenix-1": {"id": PHX_ID, "restarts": 0}},
        "boot_id": "boot-1",
        "crash": CRASH,
    }


def test_a_recreated_container_resets_the_baseline():
    """A deploy (`up -d --build` / `--force-recreate`) gives a new Id and RestartCount 0."""
    base = {**BASELINE, "containers": {**BASELINE["containers"], "rag-bot-1": {"id": BOT_ID, "restarts": 5}}}
    problems, baseline = wd.evaluate(make_facts(bot=running(cid="c" * 64)), base)
    assert problems == {}
    assert baseline["containers"]["rag-bot-1"] == {"id": "c" * 64, "restarts": 0}


def test_a_crash_looping_container_is_down():
    assert problems_of(bot=running(status="restarting"))["down:rag-bot-1"] == "rag-bot-1 is restarting"


def test_an_unhealthy_container_is_a_problem():
    assert "unhealthy:rag-phoenix-1" in problems_of(phoenix=running(cid=PHX_ID, health="unhealthy"))


def test_a_missing_container_is_a_problem():
    problems = problems_of(containers={"rag-bot-1": None, "rag-phoenix-1": running(cid=PHX_ID)})
    assert problems["missing:rag-bot-1"] == "rag-bot-1 does not exist"


def test_docker_unreachable_keeps_the_container_baseline_and_still_checks_the_host():
    problems, baseline = wd.evaluate(
        make_facts(docker_error="Cannot connect to the Docker daemon", logs=None, disk=95.0), BASELINE)
    assert set(problems) == {"docker", "disk"}
    assert baseline["containers"] == BASELINE["containers"]


def test_a_stale_heartbeat_is_a_problem():
    assert "15 min" in problems_of(heartbeat_age=900)["heartbeat"]


def test_a_just_started_bot_gets_time_before_its_heartbeat_counts():
    """bot_state.json still carries the previous run's mtime until the first poll ends."""
    assert "heartbeat" not in problems_of(bot=running(started_ago=120), heartbeat_age=5000)


def test_no_heartbeat_check_while_the_bot_is_down():
    problems = problems_of(bot=running(status="exited"), heartbeat_age=5000)
    assert "down:rag-bot-1" in problems
    assert "heartbeat" not in problems


# --- evaluate: the host ---------------------------------------------------------

def test_a_reboot_is_reported():
    problems = problems_of(boot_id="boot-2", uptime_s=240)
    assert "rebooted" in problems["event:reboot"]
    assert "4 min" in problems["event:reboot"]


def test_a_new_crash_dump_is_reported():
    problems = problems_of(crash_entries=CRASH + ["202610261200|1792999999"])
    assert "202610261200" in problems["event:crash"]
    assert "kernel panic" in problems["event:crash"]


def test_kernel_faults_are_a_host_problem():
    assert "4 process crash(es)" in problems_of(kernel_faults=4)["host-faults"]


def test_an_unreadable_kernel_log_is_not_an_alert():
    """Without the systemd-journal group the log is unreadable; the daily summary says so instead."""
    assert problems_of(kernel_faults=None) == {}


def test_a_full_disk_and_low_memory_are_problems():
    problems = problems_of(disk=92.0, mem=6.0)
    assert "92% full" in problems["disk"]
    assert "6%" in problems["memory"]


# --- evaluate: the bot's log and its backends ----------------------------------

def test_tracing_off_is_a_problem():
    assert "tracing-off" in problems_of(logs={**QUIET_LOGS, "tracing_off": True})


def test_teams_sign_in_failures_are_a_problem():
    assert "Step 10" in problems_of(logs={**QUIET_LOGS, "auth": 2})["teams-auth"]


def test_service_unavailable_replies_are_reported_as_an_event():
    assert "2 user(s)" in problems_of(logs={**QUIET_LOGS, "unavailable": 2})["event:unavailable"]


def test_a_dead_worker_is_reported_as_an_event():
    assert "event:worker" in problems_of(logs={**QUIET_LOGS, "worker_died": 1})


def test_graph_failures_count_only_past_the_threshold():
    assert "graph" not in problems_of(logs={**QUIET_LOGS, "graph": wd.GRAPH_FAILS_PER_RUN - 1})
    assert "graph" in problems_of(logs={**QUIET_LOGS, "graph": wd.GRAPH_FAILS_PER_RUN})


def test_a_failed_probe_is_a_problem():
    assert "TimeoutError" in problems_of(probes={"ollama": "TimeoutError: timed out"})["probe:ollama"]


# --- confirm ------------------------------------------------------------------

def test_a_flaky_kind_of_problem_needs_two_runs_in_a_row():
    problems = {"probe:ollama": "x", "graph": "y", "outside:ssh": "z", "down:rag-bot-1": "w"}
    assert wd.confirm(problems, set()) == {"down:rag-bot-1": "w"}
    assert wd.confirm(problems, set(problems)) == problems


# --- plan_messages --------------------------------------------------------------

def test_a_new_problem_alerts_once():
    messages, active = wd.plan_messages({"down:rag-bot-1": "rag-bot-1 is restarting"}, {}, NOW)
    assert messages == ["⚠️ rag-bot-1 is restarting"]
    again, _ = wd.plan_messages({"down:rag-bot-1": "rag-bot-1 is restarting"}, active, NOW + 300)
    assert again == []


def test_a_lasting_problem_is_repeated_every_four_hours():
    _, active = wd.plan_messages({"k": "x broke"}, {}, NOW)
    messages, active = wd.plan_messages({"k": "x broke"}, active, NOW + wd.REMIND_EVERY_S)
    assert messages == ["⚠️ Still failing after 4.0 h: x broke"]
    assert active["k"]["since"] == NOW


def test_a_cleared_problem_sends_a_recovery():
    _, active = wd.plan_messages({"k": "x broke"}, {}, NOW)
    messages, active = wd.plan_messages({}, active, NOW + 600)
    assert messages == ["✅ Recovered after 10 min: x broke"]
    assert active == {}


def test_an_event_is_sent_and_never_tracked():
    messages, active = wd.plan_messages({"event:reboot": "the VM rebooted"}, {}, NOW)
    assert messages == ["⚠️ the VM rebooted"]
    assert active == {}


# --- summary ------------------------------------------------------------------

def test_the_daily_summary_says_all_clear():
    lines = wd.summary(make_facts(), {"last_run": NOW - 120, "active": {}})
    text = "\n".join(lines)
    assert lines[0] == "Daily check: all clear"
    assert "rag-bot-1: running, up 1 h 0 min, 0 restart(s)" in text
    assert "kernel crash dumps in /var/crash: 1, newest 202610230707" in text
    assert "last 5-minute check: 2 min ago" in text


def test_the_daily_summary_lists_open_problems_and_an_unreadable_kernel_log():
    state = {"last_run": NOW - 60,
             "active": {"disk": {"since": NOW - 7200, "alerted": NOW - 7200, "text": "the VM's disk is 95% full"}}}
    lines = wd.summary(make_facts(kernel_faults=None), state)
    assert lines[0] == "Daily check: 1 open problem(s)"
    assert "open for 2 h 0 min: the VM's disk is 95% full" in lines[1]
    assert any("kernel log: not readable" in line for line in lines)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'scripts.watchdog'`.

- [ ] **Step 3: Write the minimal implementation.** Create `scripts/watchdog.py`:

```python
#!/usr/bin/env python3
"""Watchdog for the compliance bot's VM: posts to a Teams chat when something goes wrong, and again when it recovers.

Two modes, one file:
- on the VM, from cron every 5 min: containers, the bot's poll heartbeat, its
  log, the backends it calls, kernel crashes, reboots, disk and memory;
- `--outside USER@HOST`, from the laptop: whether the VM answers at all and
  whether its watchdog still completes runs. These are the failures the VM
  cannot report about itself.

Built after 2026-10-21..23 on srv-agent-01: ten kernel panics, an 8-hour crash
loop and a silent hang, each found by a person hours later. Standard library
only: it runs on the VM's bare python3 and on macOS's /usr/bin/python3, and
nothing gets installed on a VM three teams share. Setup: SETUP.md, "Watchdog alert".
"""
from __future__ import annotations

WATCHED = ("rag-bot-1", "rag-phoenix-1")
BOT = "rag-bot-1"
# The bot rewrites bot_state.json at the end of every poll (5s in business
# hours, 30s otherwise), so its mtime is a heartbeat for "still polling Teams".
HEARTBEAT_MAX_AGE_S = 600
REMIND_EVERY_S = 4 * 3600
FIRST_RUN_LOOKBACK_S = 300
DISK_MAX_USED_PCT = 90.0
MEM_MIN_AVAILABLE_PCT = 10.0
# At 5s polling a 5-minute window holds ~60 polls; 10 failures is most of a
# minute's worth, and it must repeat on the next run (CONFIRM_PREFIXES).
GRAPH_FAILS_PER_RUN = 10
WATCHDOG_MAX_AGE_S = 900

# Lines the bot prints (channels/teams/bot.py, channels/teams/auth.py,
# rag/observability.py). Matched as substrings, so a rename there would switch
# a check off in silence -- test_the_log_lines_it_watches_still_exist_in_the_bot
# pins each one to the source.
LOG_TRACING_OFF = "Failed to initialize Phoenix"
LOG_AUTH = ("is terminal — retrying will not fix it", "Error refreshing token")
LOG_UNAVAILABLE = "[worker] Unavailable notice sent"
LOG_WORKER_DIED = "rag-worker thread died"
LOG_GRAPH = "Transient Graph failure"
# Problems that must be seen on two runs in a row before they alert: one failed
# probe, a burst of Graph timeouts or one dropped SSH is weather, not an outage.
CONFIRM_PREFIXES = ("probe:", "graph", "outside:")


def _ago(seconds: float) -> str:
    s = int(max(seconds, 0))
    if s >= 86400:
        return f"{s // 86400} d {s % 86400 // 3600} h"
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60} min"
    return f"{s // 60} min"


def evaluate(facts: dict, baseline: dict) -> tuple[dict[str, str], dict]:
    """Turn one run's observations into named problems.

    Keys are stable across runs (that is what dedups alerts); values are the
    human text. The baseline is what the last run saw: each container's Id and
    RestartCount, the boot id, the /var/crash listing. A restart, reboot or
    crash alert needs a baseline to differ from, so a first run never alerts on
    history, and a deploy that recreated a container (new Id) starts it afresh.
    """
    problems: dict[str, str] = {}
    now = facts["now"]
    old = baseline.get("containers", {})
    containers = dict(old)

    if facts["docker_error"]:
        problems["docker"] = f"docker is not answering: {facts['docker_error']}"
    else:
        containers = {}
        for name, c in facts["containers"].items():
            if c is None:
                problems[f"missing:{name}"] = f"{name} does not exist"
                continue
            containers[name] = {"id": c["id"], "restarts": c["restarts"]}
            prev = old.get(name)
            if prev and prev["id"] == c["id"] and c["restarts"] > prev["restarts"]:
                problems[f"restarts:{name}"] = (
                    f"{name} restarted {c['restarts'] - prev['restarts']} time(s) "
                    f"since the last check (total {c['restarts']})"
                )
            if c["status"] != "running":
                problems[f"down:{name}"] = f"{name} is {c['status']}"
            elif c["health"] == "unhealthy":
                problems[f"unhealthy:{name}"] = f"{name} is running but unhealthy"

        bot = facts["containers"].get(BOT)
        # A bot that just started still carries the previous run's mtime until
        # its first poll ends, so the heartbeat only counts once it has been up a while.
        if bot and bot["status"] == "running" and now - bot["started_at"] > HEARTBEAT_MAX_AGE_S:
            mtime = facts["heartbeat_mtime"]
            if mtime is None or now - mtime > HEARTBEAT_MAX_AGE_S:
                last = "never" if mtime is None else f"{_ago(now - mtime)} ago"
                problems["heartbeat"] = (
                    f"{BOT} is running but has not finished a Teams poll for over "
                    f"{HEARTBEAT_MAX_AGE_S // 60} min (last: {last})"
                )

    logs = facts["logs"]
    if logs:
        if logs["tracing_off"]:
            problems["tracing-off"] = (
                f"{BOT} started without tracing ('{LOG_TRACING_OFF}'): it answers, but Phoenix "
                "records nothing until it is restarted"
            )
        if logs["auth"]:
            problems["teams-auth"] = (
                f"{BOT} cannot refresh its Teams sign-in ({logs['auth']} failure(s) since the last "
                "check): see SETUP.md Step 10"
            )
        if logs["unavailable"]:
            problems["event:unavailable"] = (
                f"{logs['unavailable']} user(s) got 'service temporarily unavailable': a backend "
                "on the GPU host failed"
            )
        if logs["worker_died"]:
            problems["event:worker"] = f"{BOT}'s answer worker died and was restarted ({logs['worker_died']}x)"
        if logs["graph"] >= GRAPH_FAILS_PER_RUN:
            problems["graph"] = f"{BOT} cannot reach Microsoft Teams: {logs['graph']} failed polls since the last check"

    for name, error in sorted(facts["probes"].items()):
        if error:
            problems[f"probe:{name}"] = f"{name} is not answering ({error})"

    if baseline.get("boot_id") and facts["boot_id"] != baseline["boot_id"]:
        problems["event:reboot"] = (
            f"the VM rebooted (up {_ago(facts['uptime_s'])}). A kernel crash leaves a folder in /var/crash."
        )
    if baseline.get("crash") is not None:
        new = sorted(set(facts["crash_entries"]) - set(baseline["crash"]))
        if new:
            names = ", ".join(entry.split("|")[0] for entry in new)
            problems["event:crash"] = (
                f"new crash report(s) in /var/crash: {names}. A 12-digit folder is a kernel panic, "
                "as on 2026-10-21..23: host hardware suspected."
            )
    if facts["disk_used_pct"] >= DISK_MAX_USED_PCT:
        problems["disk"] = f"the VM's disk is {facts['disk_used_pct']:.0f}% full"
    if facts["mem_available_pct"] < MEM_MIN_AVAILABLE_PCT:
        problems["memory"] = f"the VM has only {facts['mem_available_pct']:.0f}% of its memory available"
    if facts["kernel_faults"]:
        problems["host-faults"] = (
            f"the kernel logged {facts['kernel_faults']} process crash(es) since the last check: "
            f"host hardware suspected (as on 2026-10-21). Latest: {facts['kernel_sample']}"
        )

    return problems, {"containers": containers, "boot_id": facts["boot_id"], "crash": facts["crash_entries"]}


def confirm(problems: dict[str, str], previous_keys: set) -> dict[str, str]:
    """Drop flaky kinds of problem that were not also seen on the previous run."""
    return {key: text for key, text in problems.items()
            if not key.startswith(CONFIRM_PREFIXES) or key in previous_keys}


def plan_messages(problems: dict[str, str], active: dict, now: float) -> tuple[list[str], dict]:
    """One alert when a problem appears, a reminder every REMIND_EVERY_S while it
    lasts, one recovery when it clears. `event:` keys are one-off happenings
    (a reboot, a crash dump): sent each time they occur, never tracked."""
    messages: list[str] = []
    new_active: dict = {}
    for key, text in problems.items():
        if key.startswith("event:"):
            messages.append(f"⚠️ {text}")
            continue
        prev = active.get(key)
        if prev is None:
            messages.append(f"⚠️ {text}")
            new_active[key] = {"since": now, "alerted": now, "text": text}
        elif now - prev["alerted"] >= REMIND_EVERY_S:
            messages.append(f"⚠️ Still failing after {(now - prev['since']) / 3600:.1f} h: {text}")
            new_active[key] = {**prev, "alerted": now, "text": text}
        else:
            new_active[key] = {**prev, "text": text}
    for key, prev in active.items():
        if key not in problems:
            messages.append(f"✅ Recovered after {_ago(now - prev['since'])}: {prev['text']}")
    return messages, new_active


def summary(facts: dict, state: dict) -> list[str]:
    """The weekday-morning status card. Its arrival is itself the proof that the
    VM, cron, the script and the webhook all still work."""
    now = facts["now"]
    active = state.get("active", {})
    lines = [f"Daily check: {len(active)} open problem(s)" if active else "Daily check: all clear"]
    lines += [f"• open for {_ago(now - a['since'])}: {a['text']}" for a in active.values()]
    if facts["docker_error"]:
        lines.append(f"• docker is not answering: {facts['docker_error']}")
    for name, c in facts["containers"].items():
        if c is None:
            lines.append(f"• {name}: does not exist")
            continue
        health = f" ({c['health']})" if c["health"] else ""
        lines.append(f"• {name}: {c['status']}{health}, up {_ago(now - c['started_at'])}, {c['restarts']} restart(s)")
    lines.append(
        f"• VM: up {_ago(facts['uptime_s'])}, disk {facts['disk_used_pct']:.0f}% used, "
        f"{facts['mem_available_pct']:.0f}% memory available"
    )
    kernel = [entry.split("|")[0] for entry in facts["crash_entries"] if entry.split("|")[0].isdigit()]
    lines.append(f"• kernel crash dumps in /var/crash: {len(kernel)}" + (f", newest {max(kernel)}" if kernel else ""))
    if facts["kernel_faults"] is None:
        lines.append("• kernel log: not readable by this user; crash dumps and reboots are still watched")
    last = state.get("last_run")
    lines.append(f"• last 5-minute check: {_ago(now - last)} ago" if last else "• last 5-minute check: never")
    return lines
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -q`
Expected: 29 passed.

- [ ] **Step 5: Commit**

```bash
git add scripts/watchdog.py tests/unit/test_watchdog.py
git commit -m "feat(watchdog): problem detection, confirmation, alert lifecycle, daily summary"
```

---

### Task 2: VM mode: collecting facts, the webhook, state and the cron CLI

**Files:**
- Modify: `scripts/watchdog.py`
- Modify: `tests/unit/test_watchdog.py` (append)

**Interfaces:**
- Consumes: Task 1's `evaluate`, `confirm`, `plan_messages`, `summary`, constants and shapes.
- Produces:
  - `collect_facts(run, opener, now, since, containers: list[str], probes: dict[str, str], root: Path = Path("/"), heartbeat: Path = HEARTBEAT_FILE) -> dict`. `run` has `subprocess.run`'s signature; `opener` has `urllib.request.urlopen`'s.
  - `_probe(opener, url) -> str | None`
  - `card(messages, host) -> dict`
  - `send(url, payload, opener=urllib.request.urlopen) -> None`
  - `_deliver(url, payload, stamp) -> int`
  - `load_state(path) -> dict` and `save_state(path, state) -> None`
  - `main(argv=None) -> int`, with flags `--dry-run`, `--test`, `--daily`, `--containers` and `--probe NAME=URL` (repeatable), plus `--state`
  - paths `HEARTBEAT_FILE`, `STATE_FILE`, `WEBHOOK_FILE`

- [ ] **Step 1: Write the failing tests.** Append to `tests/unit/test_watchdog.py`:

```python
# --- collect_facts ----------------------------------------------------------

def ok(stdout, stderr=""):
    return subprocess.CompletedProcess([], 0, stdout, stderr)


def failed(stderr, code=1):
    return subprocess.CompletedProcess([], code, "", stderr)


class FakeRun:
    """Stands in for subprocess.run: `docker inspect <name>` answers from a map,
    `docker logs` and `journalctl` from one canned result each. Records every argv."""

    def __init__(self, inspect=None, logs=None, journal=None):
        self.inspect = inspect or {}
        self.logs = logs or ok("")
        self.journal = journal or ok("")
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[:2] == ["docker", "inspect"]:
            result = self.inspect[argv[-1]]
            if isinstance(result, Exception):
                raise result
            return result
        if argv[:2] == ["docker", "logs"]:
            return self.logs
        return self.journal


class FakeResponse:
    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_opener(error=None, status=200):
    def opener(request, timeout):
        opener.calls.append(request)
        if error:
            raise error
        return FakeResponse(status)
    opener.calls = []
    return opener


def inspected(status="running", health=None, restarts=0, cid=BOT_ID,
              started="2026-10-21T10:32:50.146088384Z"):
    state = {"Status": status, "StartedAt": started}
    if health:
        state["Health"] = {"Status": health}
    return ok(f"{json.dumps(state)}|{restarts}|{cid}\n")


def fake_root(tmp_path, crash=("202610230707",)):
    (tmp_path / "proc/sys/kernel/random").mkdir(parents=True)
    (tmp_path / "proc/sys/kernel/random/boot_id").write_text("boot-9\n")
    (tmp_path / "proc/uptime").write_text("12345.67 999.0\n")
    (tmp_path / "proc/meminfo").write_text("MemTotal: 8000000 kB\nMemFree: 1 kB\nMemAvailable: 2000000 kB\n")
    (tmp_path / "var/crash").mkdir(parents=True)
    for name in crash:
        entry = tmp_path / "var/crash" / name
        entry.mkdir()
        os.utime(entry, (1792738071, 1792738071))
    return tmp_path


def collect(run, tmp_path, containers=("rag-bot-1",), probes=None, opener=None):
    return wd.collect_facts(run, opener or fake_opener(), NOW, since=NOW - 300, containers=list(containers),
                            probes=probes or {}, root=fake_root(tmp_path), heartbeat=tmp_path / "bot_state.json")


def stamp_of(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")


def test_collect_reads_status_restarts_and_start_time(tmp_path):
    facts = collect(FakeRun({"rag-bot-1": inspected(restarts=2, health="healthy")}), tmp_path)
    c = facts["containers"]["rag-bot-1"]
    assert (c["id"], c["status"], c["health"], c["restarts"]) == (BOT_ID, "running", "healthy", 2)
    expected = datetime(2026, 10, 21, 10, 32, 50, tzinfo=timezone.utc).timestamp() + 0.146088384
    assert c["started_at"] == pytest.approx(expected)
    assert facts["docker_error"] is None
    assert facts["heartbeat_mtime"] is None


def test_collect_marks_a_missing_container(tmp_path):
    facts = collect(FakeRun({"rag-bot-1": failed("Error: No such object: rag-bot-1\n")}), tmp_path)
    assert facts["containers"]["rag-bot-1"] is None
    assert facts["docker_error"] is None
    assert facts["logs"] is None


def test_collect_reports_docker_down(tmp_path):
    down = failed("Cannot connect to the Docker daemon at unix:///var/run/docker.sock\n")
    facts = collect(FakeRun({"rag-bot-1": down}), tmp_path)
    assert "Cannot connect" in facts["docker_error"]
    assert facts["logs"] is None


def test_collect_reports_a_missing_docker_binary(tmp_path):
    facts = collect(FakeRun({"rag-bot-1": FileNotFoundError("docker")}), tmp_path)
    assert facts["docker_error"]


def test_collect_reads_the_host(tmp_path):
    facts = collect(FakeRun({"rag-bot-1": inspected()}), tmp_path)
    assert facts["boot_id"] == "boot-9"
    assert facts["uptime_s"] == pytest.approx(12345.67)
    assert facts["mem_available_pct"] == pytest.approx(25.0)
    assert facts["crash_entries"] == ["202610230707|1792738071"]
    assert 0.0 < facts["disk_used_pct"] < 100.0


def test_collect_counts_kernel_faults_since_the_last_run(tmp_path):
    log = ("traps: python[1] general protection fault ip:1\n"
           "bochs-drm 0000:00:01.0: [drm] Registered 1 planes\n"
           "python3.13[2]: segfault at 145 ip 2\n")
    run = FakeRun({"rag-bot-1": inspected()}, journal=ok(log))
    facts = collect(run, tmp_path)
    assert facts["kernel_faults"] == 2
    assert facts["kernel_sample"].startswith("python3.13[2]: segfault")
    journal_call = [c for c in run.calls if c[0] == "journalctl"][0]
    assert f"@{int(NOW - 300)}" in journal_call


def test_collect_reports_an_unreadable_kernel_log(tmp_path):
    hint = ok("", "Hint: You are currently not seeing messages from other users and the system.\n")
    facts = collect(FakeRun({"rag-bot-1": inspected()}, journal=hint), tmp_path)
    assert facts["kernel_faults"] is None


def test_the_heartbeat_is_the_state_file_mtime(tmp_path):
    beat = tmp_path / "bot_state.json"
    beat.write_text("{}")
    os.utime(beat, (NOW - 42, NOW - 42))
    facts = collect(FakeRun({"rag-bot-1": inspected()}), tmp_path)
    assert facts["heartbeat_mtime"] == NOW - 42


def test_collect_scans_the_bot_log(tmp_path):
    lines = [
        f"{stamp_of(NOW - 3000)} Failed to initialize Phoenix: boom. Continuing without observability.",
        f"{stamp_of(NOW - 3000)} [worker] Unavailable notice sent",   # before the last run: not counted
        f"{stamp_of(NOW - 100)} [worker] Unavailable notice sent",
        f"{stamp_of(NOW - 90)} ERROR: AADSTS7000222 is terminal — retrying will not fix it. Rotate the secret.",
        f"{stamp_of(NOW - 80)} ERROR: rag-worker thread died; restarting it",
    ] + [f"{stamp_of(NOW - 50)} Transient Graph failure (ReadTimeout for x); not retried"] * 3
    run = FakeRun({"rag-bot-1": inspected()}, logs=ok("\n".join(lines) + "\n"))
    facts = collect(run, tmp_path)
    assert facts["logs"] == {"tracing_off": True, "auth": 1, "unavailable": 1, "worker_died": 1, "graph": 3}
    logs_call = [c for c in run.calls if c[:2] == ["docker", "logs"]][0]
    assert "--timestamps" in logs_call


def test_collect_probes_each_backend(tmp_path):
    probes = {"ollama": "http://gpu:11434/api/version"}
    good = collect(FakeRun({"rag-bot-1": inspected()}), tmp_path / "a", probes=probes)
    bad = collect(FakeRun({"rag-bot-1": inspected()}), tmp_path / "b", probes=probes,
                  opener=fake_opener(error=urllib.error.URLError("refused")))
    assert good["probes"] == {"ollama": None}
    assert bad["probes"]["ollama"].startswith("URLError")


# --- card / send ------------------------------------------------------------

def test_the_card_is_a_teams_adaptive_card():
    payload = wd.card(["⚠️ rag-bot-1 is restarting"], "srv-agent-01")
    attachment = payload["attachments"][0]
    assert payload["type"] == "message"
    assert attachment["contentType"] == "application/vnd.microsoft.card.adaptive"
    texts = [block["text"] for block in attachment["content"]["body"]]
    assert "srv-agent-01" in texts[0]
    assert "rag-bot-1 is restarting" in texts[1]


def test_send_posts_the_card_as_json():
    opener = fake_opener(status=202)
    wd.send("https://example.invalid/hook", {"a": 1}, opener=opener)
    request = opener.calls[0]
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == {"a": 1}


# --- main (VM mode) -----------------------------------------------------------

SECRET_URL = "https://prod.example.invalid/workflows/SECRET-SIG"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """main() wired to tmp files, a fake collector and a recording sender."""
    hook = tmp_path / "hook"
    hook.write_text(SECRET_URL + "\n")
    monkeypatch.setattr(wd, "WEBHOOK_FILE", hook)
    sent = []
    monkeypatch.setattr(wd, "send", lambda url, payload: sent.append((url, payload)))
    box = {"facts": make_facts(), "calls": []}

    def fake_collect(*args, **kwargs):
        box["calls"].append(args)
        return box["facts"]

    monkeypatch.setattr(wd, "collect_facts", fake_collect)
    monkeypatch.setattr(wd.time, "time", lambda: NOW)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"last_run": NOW - 300, "baseline": BASELINE, "active": {}, "seen": []}))
    return {"state": state, "sent": sent, "box": box, "tmp": tmp_path}


def run_main(env, *flags):
    return wd.main([*flags, "--state", str(env["state"])])


def test_main_sends_a_new_problem_and_saves_state(env):
    env["box"]["facts"] = make_facts(bot=running(status="restarting"))
    assert run_main(env) == 0
    (url, payload), = env["sent"]
    assert url == SECRET_URL
    assert "rag-bot-1 is restarting" in json.dumps(payload, ensure_ascii=False)
    saved = json.loads(env["state"].read_text())
    assert "down:rag-bot-1" in saved["active"]
    assert "down:rag-bot-1" in saved["seen"]
    assert saved["last_run"] == NOW


def test_a_healthy_run_sends_nothing_and_saves(env):
    assert run_main(env) == 0
    assert env["sent"] == []
    assert json.loads(env["state"].read_text())["last_run"] == NOW


def test_a_flaky_problem_alerts_on_the_second_run(env):
    env["box"]["facts"] = make_facts(probes={"ollama": "TimeoutError: timed out"})
    assert run_main(env) == 0
    assert env["sent"] == []
    assert run_main(env) == 0
    assert len(env["sent"]) == 1


def test_a_failed_webhook_keeps_the_state_for_a_retry(env, monkeypatch, capsys):
    env["box"]["facts"] = make_facts(bot=running(restarts=3))

    def boom(url, payload):
        raise urllib.error.URLError(f"cannot reach {url}")

    monkeypatch.setattr(wd, "send", boom)
    before = env["state"].read_text()
    assert run_main(env) == 1
    assert env["state"].read_text() == before
    out = capsys.readouterr()
    assert "SECRET-SIG" not in out.out + out.err


def test_a_corrupt_state_file_starts_fresh(env):
    env["state"].write_text("{not json")
    env["box"]["facts"] = make_facts(bot=running(restarts=5))
    assert run_main(env) == 0
    assert env["sent"] == []
    assert json.loads(env["state"].read_text())["baseline"]["containers"]["rag-bot-1"]["restarts"] == 5


def test_dry_run_sends_and_saves_nothing(env):
    env["box"]["facts"] = make_facts(bot=running(status="exited"))
    before = env["state"].read_text()
    assert run_main(env, "--dry-run") == 0
    assert env["sent"] == []
    assert env["state"].read_text() == before


def test_without_a_webhook_file_the_run_fails_and_keeps_state(env, monkeypatch):
    monkeypatch.setattr(wd, "WEBHOOK_FILE", env["tmp"] / "absent")
    env["box"]["facts"] = make_facts(bot=running(status="exited"))
    before = env["state"].read_text()
    assert run_main(env) == 1
    assert env["state"].read_text() == before


def test_the_daily_summary_is_sent_and_touches_no_state(env):
    before = env["state"].read_text()
    assert run_main(env, "--daily") == 0
    (_, payload), = env["sent"]
    assert "Daily check: all clear" in json.dumps(payload, ensure_ascii=False)
    assert env["state"].read_text() == before


def test_probes_come_from_the_command_line(env):
    assert run_main(env, "--probe", "ollama=http://gpu:11434/api/version", "--probe", "qdrant=http://gpu:6333/readyz") == 0
    probes = env["box"]["calls"][0][5]
    assert probes == {"ollama": "http://gpu:11434/api/version", "qdrant": "http://gpu:6333/readyz"}


# --- guards -----------------------------------------------------------------

def test_the_watchdog_imports_only_the_standard_library():
    """It runs on the VM's bare python3 and macOS /usr/bin/python3: a repo or
    third-party import would make every cron run die with ModuleNotFoundError."""
    tree = ast.parse(Path(wd.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names)


def test_the_log_lines_it_watches_still_exist_in_the_bot():
    """A reworded print() in the bot would silently switch a watchdog check off."""
    source = "".join(Path(p).read_text(encoding="utf-8")
                     for p in ("channels/teams/bot.py", "channels/teams/auth.py", "rag/observability.py"))
    for needle in (wd.LOG_TRACING_OFF, *wd.LOG_AUTH, wd.LOG_UNAVAILABLE, wd.LOG_WORKER_DIED, wd.LOG_GRAPH):
        assert needle in source, needle
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -q`
Expected:
- the 29 Task 1 tests pass;
- the new ones fail with `AttributeError: module 'scripts.watchdog' has no attribute 'collect_facts'` (and `card`, `send`, `main`);
- the two guard tests pass already.

- [ ] **Step 3: Implement.** In `scripts/watchdog.py`, replace the single `from __future__ import annotations` line with:

```python
from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
```

After `CONFIRM_PREFIXES`, add:

```python
REPO = Path(__file__).resolve().parent.parent
HEARTBEAT_FILE = REPO / "channels/teams/data/bot_state.json"
STATE_FILE = Path.home() / ".local/state/compliance-bot-watchdog.json"
# A secret: whoever holds the URL can post into the chat. Never print it.
WEBHOOK_FILE = Path.home() / ".config/compliance-bot/watchdog-webhook-url"
FAULT_PATTERNS = ("traps:", "segfault", "general protection")
UNREADABLE_JOURNAL_HINT = "not seeing messages from other users"
```

At the end of the file, add:

```python
def _docker_time(value: str) -> float:
    """Docker timestamps are UTC with nanoseconds ("...50.146088384Z"), which
    datetime.fromisoformat rejects before Python 3.11."""
    base, _, fraction = value.rstrip("Z").partition(".")
    seconds = datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    return seconds + (float("0." + fraction) if fraction else 0.0)


def _scan_logs(run, started_at: float, since: float) -> dict | None:
    """Count the bot's failure lines since the last run, and whether tracing
    failed to start at any point since the container started."""
    try:
        r = run(["docker", "logs", "--timestamps", "--since", str(int(started_at)), BOT],
                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    logs = {"tracing_off": False, "auth": 0, "unavailable": 0, "worker_died": 0, "graph": 0}
    for line in (r.stdout + r.stderr).splitlines():
        stamp, _, text = line.partition(" ")
        try:
            t = _docker_time(stamp)
        except ValueError:
            continue
        if LOG_TRACING_OFF in text:
            logs["tracing_off"] = True
        if t <= since:
            continue
        logs["auth"] += any(p in text for p in LOG_AUTH)
        logs["unavailable"] += LOG_UNAVAILABLE in text
        logs["worker_died"] += LOG_WORKER_DIED in text
        logs["graph"] += LOG_GRAPH in text
    return logs


def _kernel(run, since: float) -> tuple[int | None, str]:
    try:
        r = run(["journalctl", "-k", "--since", f"@{int(since)}", "-o", "cat", "--no-pager"],
                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None, ""
    if r.returncode != 0 or UNREADABLE_JOURNAL_HINT in r.stderr + r.stdout:
        return None, ""
    faults = [line for line in r.stdout.splitlines() if any(p in line for p in FAULT_PATTERNS)]
    return len(faults), (faults[-1][:200] if faults else "")


def _host(root: Path) -> dict:
    """Boot id, uptime, memory, the /var/crash listing and disk use. None of it
    needs root: /var/crash is world-listable even though its files are not."""
    out = {"boot_id": "", "uptime_s": 0.0, "crash_entries": [], "disk_used_pct": 0.0, "mem_available_pct": 100.0}
    try:
        out["boot_id"] = (root / "proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        pass
    try:
        out["uptime_s"] = float((root / "proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    try:
        info = dict(line.split(":", 1) for line in (root / "proc/meminfo").read_text().splitlines() if ":" in line)
        out["mem_available_pct"] = 100.0 * int(info["MemAvailable"].split()[0]) / int(info["MemTotal"].split()[0])
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        pass
    try:
        out["crash_entries"] = sorted(f"{p.name}|{int(p.stat().st_mtime)}" for p in (root / "var/crash").iterdir())
    except OSError:
        pass
    usage = shutil.disk_usage(root)
    out["disk_used_pct"] = 100.0 * usage.used / usage.total
    return out


def _probe(opener, url: str) -> str | None:
    try:
        with opener(urllib.request.Request(url, method="GET"), timeout=10) as response:
            return None if response.status < 400 else f"HTTP {response.status}"
    except Exception as e:  # any failure is the answer: the backend did not respond
        return f"{type(e).__name__}: {e}"[:160]


def collect_facts(run, opener, now: float, since: float, containers: list[str], probes: dict[str, str],
                  root: Path = Path("/"), heartbeat: Path = HEARTBEAT_FILE) -> dict:
    """Observe; never change anything. `run` is subprocess.run, `opener` is
    urllib.request.urlopen and `root` is "/" -- all injected for tests."""
    facts: dict = {"now": now, "docker_error": None, "containers": {}, "heartbeat_mtime": None, "logs": None}
    for name in containers:
        try:
            r = run(["docker", "inspect", "-f", "{{json .State}}|{{.RestartCount}}|{{.Id}}", name],
                    capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            facts["docker_error"] = f"{type(e).__name__}: {e}"
            break
        if r.returncode != 0:
            if "No such" in r.stderr:
                facts["containers"][name] = None
                continue
            facts["docker_error"] = r.stderr.strip() or f"docker inspect exited {r.returncode}"
            break
        state_json, restarts, cid = r.stdout.strip().rsplit("|", 2)
        state = json.loads(state_json)
        facts["containers"][name] = {
            "id": cid,
            "status": state["Status"],
            "health": (state.get("Health") or {}).get("Status"),
            "restarts": int(restarts),
            "started_at": _docker_time(state["StartedAt"]),
        }

    bot = facts["containers"].get(BOT)
    if bot and not facts["docker_error"]:
        facts["logs"] = _scan_logs(run, bot["started_at"], since)
    try:
        facts["heartbeat_mtime"] = heartbeat.stat().st_mtime
    except FileNotFoundError:
        pass
    facts["kernel_faults"], facts["kernel_sample"] = _kernel(run, since)
    facts["probes"] = {name: _probe(opener, url) for name, url in probes.items()}
    facts.update(_host(root))
    return facts


def card(messages: list[str], host: str) -> dict:
    """A Teams Workflows webhook expects a message with one Adaptive Card attachment."""
    return {
        "type": "message",
        "attachments": [{
            "contentType": "application/vnd.microsoft.card.adaptive",
            "content": {
                "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                "type": "AdaptiveCard",
                "version": "1.4",
                "body": [
                    {"type": "TextBlock", "text": f"compliance-bot watchdog on {host}", "weight": "Bolder", "wrap": True},
                    {"type": "TextBlock", "text": "\n\n".join(messages), "wrap": True},
                ],
            },
        }],
    }


def send(url: str, payload: dict, opener=urllib.request.urlopen) -> None:
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with opener(request, timeout=15) as response:
        if response.status >= 300:
            raise RuntimeError(f"webhook answered HTTP {response.status}")


def _deliver(url: str | None, payload: dict, stamp: str) -> int:
    if not url:
        print(f"{stamp} no webhook URL in {WEBHOOK_FILE}; nothing was sent", file=sys.stderr)
        return 1
    try:
        send(url, payload)
    except Exception as e:  # report the type only: some urllib errors embed the (secret) URL
        print(f"{stamp} webhook failed ({type(e).__name__}); will retry next run", file=sys.stderr)
        return 1
    return 0


def load_state(path: Path) -> dict:
    """Missing or unreadable -> a fresh start. A corrupt file must not stop the
    watchdog (this VM corrupted files in memory on 2026-10-21); a fresh baseline
    only costs one run of history."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"state file {path} unreadable ({type(e).__name__}); starting fresh", file=sys.stderr)
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(path)


def _webhook_url() -> str | None:
    try:
        return WEBHOOK_FILE.read_text().strip() or None
    except FileNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true", help="print the messages; send and save nothing")
    p.add_argument("--test", action="store_true", help="send one test message and exit")
    p.add_argument("--daily", action="store_true", help="send the status summary and exit")
    p.add_argument("--containers", default=",".join(WATCHED), help="comma-separated container names")
    p.add_argument("--probe", action="append", default=[], metavar="NAME=URL",
                   help="a backend URL that must answer (repeatable)")
    p.add_argument("--state", type=Path, default=None)
    args = p.parse_args(argv)

    now = time.time()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    host = socket.gethostname()
    url = _webhook_url()

    if args.test:
        return _deliver(url, card(["✅ Test message: the watchdog can reach this chat."], host), stamp)

    state_path = args.state or STATE_FILE
    state = load_state(state_path)
    probes = dict(item.split("=", 1) for item in args.probe)
    since = state.get("last_run", now - FIRST_RUN_LOOKBACK_S)
    facts = collect_facts(subprocess.run, urllib.request.urlopen, now, since, args.containers.split(","), probes)

    if args.daily:
        lines = summary(facts, state)
        for line in lines:
            print(f"{stamp} {line}")
        return 0 if args.dry_run else _deliver(url, card(lines, host), stamp)

    raw, baseline = evaluate(facts, state.get("baseline", {}))
    problems = confirm(raw, set(state.get("seen", [])))
    messages, active = plan_messages(problems, state.get("active", {}), now)
    for m in messages:
        print(f"{stamp} {m}")
    if args.dry_run:
        return 0
    if messages and _deliver(url, card(messages, host), stamp) != 0:
        return 1  # state untouched: the next run sees the same problems and re-sends
    save_state(state_path, {"last_run": now, "baseline": baseline, "active": active, "seen": sorted(raw)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py tests/unit/test_no_undefined_names.py -q`
Expected: all pass, 52 of them in `test_watchdog.py` (29 + 23).

- [ ] **Step 5: Commit**

```bash
git add scripts/watchdog.py tests/unit/test_watchdog.py
git commit -m "feat(watchdog): VM mode: docker, bot log, probes, host, crash dumps; Teams webhook; cron CLI"
```

---

### Task 3: Outside mode: the laptop checks that the VM answers at all

**Files:**
- Modify: `scripts/watchdog.py`
- Modify: `tests/unit/test_watchdog.py` (append)

**Interfaces:**
- Consumes: Task 1's `confirm` and `plan_messages`; Task 2's `_probe`, `card`, `_deliver`, `load_state`, `save_state` and `main`.
- Produces:
  - `collect_outside(run, opener, connect, now, target: str, gate=GATE) -> dict`. `connect` has `socket.create_connection`'s signature.
  - `evaluate_outside(o: dict) -> dict[str, str]`
  - `notify_local(messages, run, platform=sys.platform) -> None`
  - `_run_outside(args, now, stamp, url) -> int`
  - constants `GATE`, `REMOTE_WATCHDOG_STATE`, `REMOTE_HEARTBEAT` and `OUTSIDE_STATE_FILE`
  - the `--outside USER@HOST` flag on `main`
- The outside-facts shape:
  ```python
  {"now": float, "gate_ok": bool, "ssh_error": str | None,
   "watchdog_mtime": float | None, "heartbeat_mtime": float | None, "phoenix_error": str | None}
  ```

- [ ] **Step 1: Write the failing tests.** Append to `tests/unit/test_watchdog.py`:

```python
# --- outside mode -------------------------------------------------------------

TARGET = "sa.ivanov@172.20.1.10"


class FakeSocket:
    def close(self):
        pass


def connect_ok(address, timeout):
    return FakeSocket()


def connect_down(address, timeout):
    raise OSError("no route to host")


def runs(result):
    def run(argv, **kwargs):
        run.argv = argv
        if isinstance(result, Exception):
            raise result
        return result
    return run


def stat_lines(watchdog_age=60, heartbeat_age=10):
    return ok(f"{wd.REMOTE_WATCHDOG_STATE} {int(NOW - watchdog_age)}\n"
              f"{wd.REMOTE_HEARTBEAT} {int(NOW - heartbeat_age)}\n")


def outside(run, opener=None, connect=connect_ok):
    return wd.collect_outside(run, opener or fake_opener(), connect, NOW, TARGET)


def test_off_the_office_network_reports_nothing():
    o = outside(runs(stat_lines()), connect=connect_down)
    assert o["gate_ok"] is False
    assert wd.evaluate_outside(o) == {}


def test_a_healthy_vm_seen_from_outside_has_no_problems():
    o = outside(runs(stat_lines()))
    assert o["watchdog_mtime"] == int(NOW - 60)
    assert wd.evaluate_outside(o) == {}


def test_a_hung_vm_is_reported():
    """2026-10-23: SSH authenticated, then never opened a shell."""
    o = outside(runs(subprocess.TimeoutExpired(["ssh"], 45)))
    assert "hung" in wd.evaluate_outside(o)["outside:ssh"]


def test_an_unreachable_vm_is_reported():
    o = outside(runs(failed("ssh: connect to host 172.20.1.10 port 22: Operation timed out", code=255)))
    assert "Operation timed out" in wd.evaluate_outside(o)["outside:ssh"]


def test_a_stopped_vm_watchdog_is_reported():
    """Cron stopped, the VM is struggling, or its alerts cannot be sent: its state stops updating."""
    problems = wd.evaluate_outside(outside(runs(stat_lines(watchdog_age=1800))))
    assert "outside:watchdog" in problems


def test_a_bot_that_stopped_polling_is_reported_from_outside():
    problems = wd.evaluate_outside(outside(runs(stat_lines(heartbeat_age=1800))))
    assert "outside:heartbeat" in problems


def test_phoenix_down_is_reported_from_outside():
    o = outside(runs(stat_lines()), opener=fake_opener(error=urllib.error.URLError("refused")))
    assert "outside:phoenix" in wd.evaluate_outside(o)


def test_ssh_runs_in_batch_mode_with_keepalives():
    run = runs(stat_lines())
    outside(run)
    assert "BatchMode=yes" in run.argv
    assert "ServerAliveInterval=5" in run.argv
    assert TARGET in run.argv


def test_notify_local_uses_osascript_on_macos():
    calls = []
    wd.notify_local(['⚠️ the VM "x" is down'], lambda argv, **kw: calls.append(argv), platform="darwin")
    (argv,) = calls
    assert argv[:2] == ["osascript", "-e"]
    assert "compliance-bot watchdog" in argv[2]
    assert '\\"x\\"' in argv[2]


def test_notify_local_does_nothing_elsewhere():
    calls = []
    wd.notify_local(["x"], lambda argv, **kw: calls.append(argv), platform="linux")
    assert calls == []


def outside_facts(**kw):
    o = {"now": NOW, "gate_ok": True, "ssh_error": None, "watchdog_mtime": NOW - 60,
         "heartbeat_mtime": NOW - 10, "phoenix_error": None}
    o.update(kw)
    return o


@pytest.fixture
def outside_env(env, monkeypatch):
    box = {"o": outside_facts(), "notified": []}
    monkeypatch.setattr(wd, "collect_outside", lambda *a, **k: box["o"])
    monkeypatch.setattr(wd, "notify_local", lambda messages, run: box["notified"].append(messages))
    box["state"] = env["tmp"] / "outside.json"
    box["sent"] = env["sent"]
    return box


def run_outside(box):
    return wd.main(["--outside", TARGET, "--state", str(box["state"])])


def test_outside_alerts_only_on_the_second_failed_run(outside_env):
    outside_env["o"] = outside_facts(ssh_error="SSH timed out")
    assert run_outside(outside_env) == 0
    assert outside_env["sent"] == [] and outside_env["notified"] == []
    assert run_outside(outside_env) == 0
    assert len(outside_env["sent"]) == 1
    assert len(outside_env["notified"]) == 1


def test_outside_off_network_skips_and_saves_nothing(outside_env):
    outside_env["o"] = outside_facts(gate_ok=False)
    assert run_outside(outside_env) == 0
    assert not outside_env["state"].exists()


def test_outside_keeps_its_state_even_if_the_webhook_fails(outside_env, monkeypatch):
    """The macOS notification already told the person; re-sending would repeat it every run."""
    def boom(url, payload):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(wd, "send", boom)
    outside_env["o"] = outside_facts(phoenix_error="URLError: refused")
    run_outside(outside_env)
    run_outside(outside_env)
    assert len(outside_env["notified"]) == 1
    assert "outside:phoenix" in json.loads(outside_env["state"].read_text())["active"]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py -q`
Expected: the 52 earlier tests pass. The new ones fail with `AttributeError: module 'scripts.watchdog' has no attribute 'REMOTE_WATCHDOG_STATE'` (and `collect_outside`, `evaluate_outside`, `notify_local`). The `main` ones fail with `unrecognized arguments: --outside`.

- [ ] **Step 3: Implement.** In `scripts/watchdog.py`, after `UNREADABLE_JOURNAL_HINT`, add:

```python
OUTSIDE_STATE_FILE = Path.home() / ".local/state/compliance-bot-watchdog-outside.json"
# The GPU host: if the laptop cannot reach it either, the laptop is off the
# office network, and "the VM is unreachable" would be a lie.
GATE = ("172.20.0.22", 11434)
# Relative to the SSH user's home on the VM.
REMOTE_WATCHDOG_STATE = ".local/state/compliance-bot-watchdog.json"
REMOTE_HEARTBEAT = "rag/channels/teams/data/bot_state.json"
```

Before `def main`, add:

```python
def collect_outside(run, opener, connect, now: float, target: str, gate=GATE) -> dict:
    """From another machine: does the VM answer SSH, has its watchdog completed a
    run lately, is the bot polling, does Phoenix answer. Reads two mtimes; changes nothing."""
    o: dict = {"now": now, "gate_ok": True, "ssh_error": None, "watchdog_mtime": None,
               "heartbeat_mtime": None, "phoenix_error": None}
    try:
        connect(gate, timeout=5).close()
    except OSError:
        o["gate_ok"] = False
        return o
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5",
           "-o", "ServerAliveCountMax=2", target, f"stat -c '%n %Y' {REMOTE_WATCHDOG_STATE} {REMOTE_HEARTBEAT}"]
    try:
        r = run(cmd, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired:
        o["ssh_error"] = "SSH timed out: the VM accepts connections but does not respond (hung, as on 2026-10-23)"
    except OSError as e:
        o["ssh_error"] = f"ssh could not run ({type(e).__name__})"
    else:
        if r.returncode == 255:
            o["ssh_error"] = "SSH failed: " + (r.stderr.strip().splitlines() or ["no detail"])[-1]
        for line in r.stdout.splitlines():
            name, _, mtime = line.rpartition(" ")
            if name == REMOTE_WATCHDOG_STATE:
                o["watchdog_mtime"] = float(mtime)
            elif name == REMOTE_HEARTBEAT:
                o["heartbeat_mtime"] = float(mtime)
    o["phoenix_error"] = _probe(opener, f"http://{target.rpartition('@')[2]}:6006/healthz")
    return o


def evaluate_outside(o: dict) -> dict[str, str]:
    if not o["gate_ok"]:
        return {}
    problems: dict[str, str] = {}
    now = o["now"]
    if o["ssh_error"]:
        problems["outside:ssh"] = f"the VM does not answer over SSH: {o['ssh_error']}"
    else:
        w = o["watchdog_mtime"]
        if w is None or now - w > WATCHDOG_MAX_AGE_S:
            last = "never" if w is None else f"{_ago(now - w)} ago"
            problems["outside:watchdog"] = (
                f"the watchdog on the VM has not completed a run for over {WATCHDOG_MAX_AGE_S // 60} min "
                f"(last: {last}): cron stopped, the VM is struggling, or its alerts cannot be sent"
            )
        h = o["heartbeat_mtime"]
        if h is None or now - h > HEARTBEAT_MAX_AGE_S:
            last = "never" if h is None else f"{_ago(now - h)} ago"
            problems["outside:heartbeat"] = (
                f"the bot has not finished a Teams poll for over {HEARTBEAT_MAX_AGE_S // 60} min (last: {last})"
            )
    if o["phoenix_error"]:
        problems["outside:phoenix"] = f"Phoenix on the VM does not answer ({o['phoenix_error']})"
    return problems


def notify_local(messages: list[str], run, platform: str = sys.platform) -> None:
    """A macOS notification, so an alert reaches the person even when Teams or
    the webhook is the thing that is down."""
    if platform != "darwin":
        return
    text = " / ".join(messages)[:400]
    script = f'display notification {json.dumps(text, ensure_ascii=False)} with title "compliance-bot watchdog"'
    try:
        run(["osascript", "-e", script], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        pass


def _run_outside(args, now: float, stamp: str, url: str | None) -> int:
    path = args.state or OUTSIDE_STATE_FILE
    state = load_state(path)
    o = collect_outside(subprocess.run, urllib.request.urlopen, socket.create_connection, now, args.outside)
    if not o["gate_ok"]:
        print(f"{stamp} office network not reachable; skipped")
        return 0
    raw = evaluate_outside(o)
    problems = confirm(raw, set(state.get("seen", [])))
    messages, active = plan_messages(problems, state.get("active", {}), now)
    for m in messages:
        print(f"{stamp} {m}")
    if args.dry_run:
        return 0
    if messages:
        notify_local(messages, subprocess.run)
        _deliver(url, card(messages, f"{socket.gethostname()} (outside the VM)"), stamp)
    save_state(path, {"last_run": now, "active": active, "seen": sorted(raw)})
    return 0
```

In `main`:
- add the argument after `--daily`:
  ```python
  p.add_argument("--outside", metavar="USER@HOST", help="check the VM from another machine instead")
  ```
- after the `if args.test:` block, add:
  ```python
  if args.outside:
      return _run_outside(args, now, stamp, url)
  ```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/unit/test_watchdog.py tests/unit/test_no_undefined_names.py -q`
Expected: all pass, 65 of them in `test_watchdog.py` (52 + 13).

- [ ] **Step 5: Commit**

```bash
git add scripts/watchdog.py tests/unit/test_watchdog.py
git commit -m "feat(watchdog): outside mode: SSH, watchdog freshness, Phoenix, office-network gate, macOS notification"
```

---

### Task 4: Memory caps on our containers; docs

**Files:**
- Modify: `docker-compose-remote.yml` (the `bot` and `phoenix` services)
- Create: `tests/unit/test_compose_limits.py`
- Modify: `SETUP.md` (a new `### Watchdog alert` subsection at the end of "## Docker Deployment (Remote Bot Host)", before "## Quick-Start")
- Modify: `CLAUDE.md` (the `scripts/` line of the Architecture block, in place; it must stay at most 150 lines)

**Interfaces:** consumes nothing from the code. Produces `mem_limit: 2g` on both services, which the install task applies.

- [ ] **Step 1: Write the failing test.** Create `tests/unit/test_compose_limits.py`:

```python
"""docker-compose-remote.yml caps our containers' memory.

On a 7.2 GiB VM shared with another team, an uncapped leak in either container
would take the whole VM down; capped, Docker OOM-kills and restarts just that
container, and the watchdog reports the restart.
"""
from pathlib import Path

import yaml


def test_both_services_have_a_memory_cap():
    compose = yaml.safe_load(Path("docker-compose-remote.yml").read_text(encoding="utf-8"))
    for service in ("bot", "phoenix"):
        assert compose["services"][service].get("mem_limit") == "2g", service
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m pytest tests/unit/test_compose_limits.py -q`
Expected: FAIL with `AssertionError: bot`.

- [ ] **Step 3: Implement.** In `docker-compose-remote.yml`, under the `bot` service, add the cap right after its `restart: unless-stopped` line:

```yaml
    restart: unless-stopped
    # Capped 2026-10-26: measured ~807 MiB in use on a 7.2 GiB VM shared with
    # legal-plugin. A leak now gets this container OOM-killed and restarted (the
    # watchdog reports the restart) instead of starving the whole VM.
    mem_limit: 2g
```

Under the `phoenix` service, add the cap right after its `restart: unless-stopped` line:

```yaml
    restart: unless-stopped
    # Capped 2026-10-26: measured ~524 MiB; it grows with stored traces. Same
    # reasoning as the bot's cap above.
    mem_limit: 2g
```

- [ ] **Step 4: Run it to verify it passes, plus the existing compose test**

Run: `.venv/bin/python -m pytest tests/unit/test_compose_limits.py tests/unit/test_build_identity.py -q`
Expected: all pass.

- [ ] **Step 5: Document.**
  - **`SETUP.md`:** add a `### Watchdog alert` subsection covering:
    - what it watches, as one list, keyed to the problem names;
    - the VM install (Task 5, steps 1–9) and the laptop install (steps 10–13), each command copied verbatim;
    - where the logs and state live;
    - "a deploy can produce one alert and its recovery; that is expected";
    - "the watchdog only reads, it never restarts anything";
    - "the morning summary is the proof it is alive: no card on a weekday morning means something in the chain is broken".
  - **`CLAUDE.md`:** change the `scripts/` line in place to:
    ```
    scripts/             # ingest_all, test_query, run_eval, make_dataset, start_*.sh, watchdog (VM cron + laptop --outside → Teams webhook)
    ```
  - Check `wc -l CLAUDE.md`: it must be at most 150.

- [ ] **Step 6: Run the whole suite and commit**

Run: `.venv/bin/python -m pytest -q -p no:warnings`
Expected: no failures.

```bash
git add docker-compose-remote.yml tests/unit/test_compose_limits.py SETUP.md CLAUDE.md
git commit -m "feat(deploy): 2g memory caps on bot and phoenix; watchdog setup docs"
```

---

### Task 5: Install on the VM and the laptop (after review and merge; run by the user)

**Files:** none in the repo, except Step 14.

**Interfaces:** consumes `scripts/watchdog.py` and `docker-compose-remote.yml` on `main`.

Commands run one at a time. Each `Expected:` is checked before the next step.

**On the VM** (`~/rag`):

- [ ] **Step 1: Pre-check**:
  ```bash
  python3 --version; id -nG; ls /var/crash | head -3; grep -E '^(OLLAMA_REMOTE_URL|QDRANT_REMOTE_URL|RERANKER_URL)=' ~/rag/.env
  ```
  Expected:
  - Python 3.8 or later;
  - a group list;
  - `/var/crash` entries listed without sudo;
  - three URL lines, which are the probe targets for Step 7.

  These lines hold hosts, not secrets; no other `.env` line is printed.
- [ ] **Step 2 (the user decides): let the watchdog read the kernel log.** If `id -nG` shows neither `adm` nor `systemd-journal`, this adds the user to `systemd-journal`. It's a change to the shared VM, so it's the user's call:
  ```bash
  sudo usermod -aG systemd-journal $USER
  ```
  It takes effect at the next login and for cron after the next cron restart or reboot. Without it, kernel crash dumps and reboots are still watched; the morning summary says the kernel log isn't readable.
- [ ] **Step 3: Create the webhook (user, in Teams).**
  - Open the Workflows app and pick the template "Post to a chat when a webhook request is received".
  - Choose the chat for alerts and copy the URL.
- [ ] **Step 4: Store the URL** without it landing in shell history:
  ```bash
  mkdir -p ~/.config/compliance-bot ~/.local/state && install -m 600 /dev/null ~/.config/compliance-bot/watchdog-webhook-url && cat > ~/.config/compliance-bot/watchdog-webhook-url
  ```
  Paste the URL, press Enter, then Ctrl-D.
- [ ] **Step 5: Pull and send a test message**:
  ```bash
  cd ~/rag && git pull && python3 scripts/watchdog.py --test
  ```
  Expected: exit 0, and the test card appears in the chat.
- [ ] **Step 6: End-to-end, on throwaway state**, faking one missing container. It touches nothing real:
  ```bash
  python3 scripts/watchdog.py --containers rag-bot-1,watchdog-test-missing --state /tmp/wd-e2e.json; python3 scripts/watchdog.py --containers rag-bot-1,watchdog-test-missing --state /tmp/wd-e2e.json
  ```
  Expected: one card with "⚠️ watchdog-test-missing does not exist". The second run sends nothing, because it's deduplicated.
  ```bash
  python3 scripts/watchdog.py --containers rag-bot-1 --state /tmp/wd-e2e.json; rm /tmp/wd-e2e.json
  ```
  Expected: "✅ Recovered after 0 min: watchdog-test-missing does not exist".
- [ ] **Step 7: Dry-run with the probes.** Use the three URLs from Step 1, with their health paths: Ollama `/api/version`, Qdrant `/readyz`, the reranker (vLLM) `/health`.
  ```bash
  python3 scripts/watchdog.py --dry-run --probe ollama=<OLLAMA_REMOTE_URL>/api/version --probe qdrant=<QDRANT_REMOTE_URL>/readyz --probe reranker=<RERANKER_URL>/health
  ```
  Expected: no output. Probe failures need two runs, a dry run saves nothing, and a first run reports no history. Then run the same command without `--dry-run`, twice. If a probe line appears on the second run, its URL or path is wrong: fix it before Step 8.
- [ ] **Step 8: Install the cron entries.** This keeps the existing lines. Fill in the same three probe URLs:
  ```bash
  (crontab -l 2>/dev/null; echo '*/5 * * * * cd $HOME/rag && /usr/bin/python3 scripts/watchdog.py --probe ollama=<OLLAMA_REMOTE_URL>/api/version --probe qdrant=<QDRANT_REMOTE_URL>/readyz --probe reranker=<RERANKER_URL>/health >> $HOME/.local/state/compliance-bot-watchdog.log 2>&1'; echo '5 7 * * 1-5 cd $HOME/rag && /usr/bin/python3 scripts/watchdog.py --daily >> $HOME/.local/state/compliance-bot-watchdog.log 2>&1') | crontab - && crontab -l
  ```
  Expected: the `@reboot` line and the legal-plugin `pg_dump` line are still there, plus these two lines, each exactly once.
- [ ] **Step 9: Apply the memory caps.** Pulled in Step 5; this recreates the two containers from the same image, with no build:
  ```bash
  docker compose -f docker-compose-remote.yml up -d && docker inspect -f '{{.Name}} {{.HostConfig.Memory}}' rag-bot-1 rag-phoenix-1
  ```
  Expected: both report `2147483648`. Then check the bot started with tracing:
  ```bash
  docker compose -f docker-compose-remote.yml logs --since 2m bot | grep -E "Tracing Details|Failed to initialize|Build:"
  ```

**On the laptop:**

- [ ] **Step 10: Install a copy outside the repo**, so a branch checkout can never remove it from under launchd, and store the webhook URL the same way as in Step 4:
  ```bash
  cd ~/projects/compliance-bot && git checkout main && git pull && mkdir -p ~/.local/bin ~/.local/state ~/.config/compliance-bot && cp scripts/watchdog.py ~/.local/bin/compliance-bot-watchdog.py && install -m 600 /dev/null ~/.config/compliance-bot/watchdog-webhook-url && cat > ~/.config/compliance-bot/watchdog-webhook-url
  ```
  Paste, Enter, Ctrl-D.
- [ ] **Step 11: Dry-run against the real VM**:
  ```bash
  /usr/bin/python3 ~/.local/bin/compliance-bot-watchdog.py --outside sa.ivanov@172.20.1.10 --dry-run; echo "exit=$?"
  ```
  Expected: no problem lines and `exit=0`. Once the VM cron from Step 8 has run, the VM's state file exists and is fresh.
- [ ] **Step 12: Run it every 5 minutes with launchd.** The plist is written with Python's `plistlib`, so there is no heredoc whose indentation could break the file:
  ```bash
  /usr/bin/python3 -c "import plistlib, os; h = os.path.expanduser('~'); log = h + '/.local/state/compliance-bot-watchdog-outside.log'; plistlib.dump({'Label': 'com.compliance-bot.watchdog', 'ProgramArguments': ['/usr/bin/python3', h + '/.local/bin/compliance-bot-watchdog.py', '--outside', 'sa.ivanov@172.20.1.10'], 'StartInterval': 300, 'StandardOutPath': log, 'StandardErrorPath': log}, open(h + '/Library/LaunchAgents/com.compliance-bot.watchdog.plist', 'wb'))" && plutil -lint ~/Library/LaunchAgents/com.compliance-bot.watchdog.plist
  ```
  Expected: `... OK`.
  ```bash
  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.compliance-bot.watchdog.plist && launchctl kickstart gui/$(id -u)/com.compliance-bot.watchdog
  ```
  After about 30 seconds:
  ```bash
  launchctl print gui/$(id -u)/com.compliance-bot.watchdog | grep -E 'last exit code'; cat ~/.local/state/compliance-bot-watchdog-outside.log
  ```
  Expected: `last exit code = 0`; the log is empty or only shows skipped runs. If SSH fails under launchd but worked in Step 11, the key isn't available to background jobs: run `ssh-add --apple-use-keychain ~/.ssh/<key>` and kickstart again.
- [ ] **Step 13: End-to-end from outside, on throwaway state.** A non-existent VM address stands in for a dead VM:
  ```bash
  /usr/bin/python3 ~/.local/bin/compliance-bot-watchdog.py --outside sa.ivanov@172.20.1.250 --state /tmp/wdo.json; /usr/bin/python3 ~/.local/bin/compliance-bot-watchdog.py --outside sa.ivanov@172.20.1.250 --state /tmp/wdo.json; rm /tmp/wdo.json
  ```
  Expected: the first run is silent (an outside problem needs two runs). The second run shows a macOS notification and a Teams card saying "the VM does not answer over SSH", plus "Phoenix on the VM does not answer".

**Record:**

- [ ] **Step 14: Record it.**
  - Add a dated follow-up entry to `docs/superpowers/specs/2026-10-06-one-candidate-knob-results.md`: the watchdog is installed, with its log paths on both machines and the cron and launchd entries. Commit it.
  - Update memory `vm-host-memory-corruption-2026-10-21`: alerts exist now (VM cron, laptop launchd, the 07:05 weekday summary), and the containers are capped at 2g.
