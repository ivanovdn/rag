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
