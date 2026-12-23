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

import argparse
import json
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

WATCHED = ("rag-bot-1", "rag-phoenix-1")
BOT = "rag-bot-1"
# The bot rewrites bot_state.json at the end of every poll (5s in business
# hours, 30s otherwise), so its mtime is a heartbeat for "still polling Teams".
HEARTBEAT_MAX_AGE_S = 600
REMIND_EVERY_S = 4 * 3600
FIRST_RUN_LOOKBACK_S = 300
DISK_MAX_USED_PCT = 90.0
MEM_MIN_AVAILABLE_PCT = 10.0
# Failed chat-list polls per run. The bot prints LOG_GRAPH once per poll whose
# chat list did not come back, whatever the cause (timeout, 5xx, 429, 403). Since
# 2026-12-15 it polls every 5s around the clock and a timeout adds 10s, so an
# outage leaves ~20 per 5-minute run; 5 catches that while one slow poll does not,
# and it must repeat on the next run (CONFIRM_PREFIXES).
GRAPH_FAILS_PER_RUN = 5
WATCHDOG_MAX_AGE_S = 900
# The Teams app's Azure client secret. The first one expired on 2026-10-06 with no
# warning and took the bot down. At SECRET_ALERT_DAYS or fewer it is a problem
# (reminded every REMIND_EVERY_S); the daily summary flags it from
# SECRET_SUMMARY_WARN_DAYS. Days are UTC calendar days.
SECRET_ALERT_DAYS = 7
SECRET_SUMMARY_WARN_DAYS = 30
# The bot and Phoenix run under 2 GiB caps since 2026-12-22 (docker-compose-remote.yml).
# The daily summary flags a container from this share of its limit. Summary only:
# reaching the cap ends in an out-of-memory restart, and a restart already alerts.
MEMORY_SUMMARY_WARN_PCT = 75
# A problem that replaces another about the same thing: when it appears, the one it
# replaces is dropped without a "Recovered" line (an expiring secret that expires has
# got worse, not recovered). Explicit pairs only: a same-prefix rule would also hide
# real recoveries, e.g. of one probe while another fails.
SUPERSEDES = {"secret:expired": "secret:expiring"}

# Lines the bot prints (channels/teams/bot.py, channels/teams/auth.py,
# rag/observability.py). Matched as substrings, so a rename there would switch
# a check off in silence -- test_the_log_lines_it_watches_still_exist_in_the_bot
# pins each one to the source.
LOG_TRACING_OFF = "Failed to initialize Phoenix"
LOG_AUTH = ("is terminal — retrying will not fix it", "Error refreshing token")
LOG_UNAVAILABLE = "[worker] Unavailable notice sent"
LOG_WORKER_DIED = "rag-worker thread died"
LOG_GRAPH = "WARNING: chat list fetch incomplete"
# Problems that must be seen on two runs in a row before they alert: one failed
# probe, a burst of Graph timeouts or one dropped SSH is weather, not an outage.
CONFIRM_PREFIXES = ("probe:", "graph", "outside:")
REPO = Path(__file__).resolve().parent.parent
HEARTBEAT_FILE = REPO / "channels/teams/data/bot_state.json"
# Holds the client secret and the refresh token: only the expiry date is read out
# of it (_secret_expiry), never any other line, value or error text.
ENV_FILE = REPO / ".env"
_EXPIRES_RE = re.compile(r"^#\s*Expires:\s*(\d{4}-\d{2}-\d{2})\s*$")
STATE_FILE = Path.home() / ".local/state/compliance-bot-watchdog.json"
# A secret: whoever holds the URL can post into the chat. Never print it.
WEBHOOK_FILE = Path.home() / ".config/compliance-bot/watchdog-webhook-url"
FAULT_PATTERNS = ("traps:", "segfault", "general protection")
UNREADABLE_JOURNAL_HINT = "not seeing messages from other users"
OUTSIDE_STATE_FILE = Path.home() / ".local/state/compliance-bot-watchdog-outside.json"
# The GPU host: if the laptop cannot reach it either, the laptop is off the
# office network, and "the VM is unreachable" would be a lie.
GATE = ("172.20.0.22", 11434)
# Relative to the SSH user's home on the VM.
REMOTE_WATCHDOG_STATE = ".local/state/compliance-bot-watchdog.json"
REMOTE_HEARTBEAT = "rag/channels/teams/data/bot_state.json"
# The daily summary's question counts come from Phoenix on this VM: one span per
# question (channels/teams/bot.py, _answer), with its outcome and queue wait. A
# rename there would make every day read "none" in silence --
# test_the_phoenix_fields_it_reads_still_exist_in_the_bot pins the three names.
PHOENIX_URL = "http://localhost:6006"
PHOENIX_PROJECT = "compliance-bot"
PHOENIX_SPAN = "compliance_request"
OUTCOME_ATTR = "compliance_request.outcome"
WAIT_ATTR = "compliance_request.queue_wait_ms"
PHOENIX_PAGE = 1000
PHOENIX_MAX_PAGES = 50
# outcome → summary bucket. No outcome at all means an exception escaped _answer
# ("failed"); an outcome not listed here counts as an other reply.
OUTCOME_BUCKETS = {"answered": "answered", "escalated": "no_policy", "escalated_ungrounded": "no_policy",
                   "escalated_parse_failure": "no_policy", "policy_list": "policy_list",
                   "unavailable": "unavailable"}
TIMED_BUCKETS = ("answered", "no_policy")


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
    days = _days_left(facts["secret_expires"], now)
    if days is not None and days < 0:
        problems["secret:expired"] = (
            f"The Teams app's Azure client secret expired on {facts['secret_expires']}: the bot "
            "cannot sign in to Teams until it is replaced (SETUP.md Step 10)."
        )
    elif days is not None and days <= SECRET_ALERT_DAYS:
        problems["secret:expiring"] = (
            f"The Teams app's Azure client secret expires in {days} day(s), on {facts['secret_expires']}. "
            "Create a new one in Azure, put it in ~/rag/.env and change its '# Expires:' line "
            "to the new date, then `up -d` (SETUP.md Step 10)."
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
    superseded = {SUPERSEDES[key] for key in problems if key in SUPERSEDES}
    for key, prev in active.items():
        if key not in problems and key not in superseded:
            messages.append(f"✅ Recovered after {_ago(now - prev['since'])}: {prev['text']}")
    return messages, new_active


def summary(facts: dict, state: dict, daily: dict | None = None) -> list[str]:
    """The weekday-morning status card. Its arrival is itself the proof that the
    VM, cron, the script and the webhook all still work. `daily` holds the
    numbers only the summary needs (collect_daily); without it they are left out."""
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
        flag, memory = _memory_part(daily["memory"].get(name)) if daily is not None else ("", "")
        lines.append(f"• {flag}{name}: {c['status']}{health}, up {_ago(now - c['started_at'])}, "
                     f"{c['restarts']} restart(s){memory}")
    lines.append(
        f"• VM: up {_ago(facts['uptime_s'])}, disk {facts['disk_used_pct']:.0f}% used, "
        f"{facts['mem_available_pct']:.0f}% memory available"
    )
    kernel = [entry.split("|")[0] for entry in facts["crash_entries"] if entry.split("|")[0].isdigit()]
    lines.append(f"• kernel crash dumps in /var/crash: {len(kernel)}" + (f", newest {max(kernel)}" if kernel else ""))
    if facts["kernel_faults"] is None:
        lines.append("• kernel log: not readable by this user; crash dumps and reboots are still watched")
    lines.append(_secret_line(facts["secret_expires"], now))
    if daily is not None and daily.get("questions") is not None:
        lines += _question_lines(daily["questions"])
    last = state.get("last_run")
    lines.append(f"• last 5-minute check: {_ago(now - last)} ago" if last else "• last 5-minute check: never")
    return lines


def _size(n: int) -> str:
    mib = n / 1024 ** 2
    return f"{mib:.0f} MiB" if mib < 1024 else f"{mib / 1024:.1f} GiB"


def _memory_part(m: dict | None) -> tuple[str, str]:
    """(flag, text) for a container line: the flag goes after the bullet."""
    if m is None:
        return "", ", memory not readable"
    if m["limit"] is None:
        return "", f", memory {_size(m['used'])} (no limit)"
    pct = 100.0 * m["used"] / m["limit"]
    flag = "⚠️ " if pct >= MEMORY_SUMMARY_WARN_PCT else ""
    return flag, f", memory {_size(m['used'])} of {_size(m['limit'])} ({pct:.0f}%)"


def _container_memory(root: Path, cid: str) -> dict | None:
    """What `docker stats` shows for a container: cgroup v2 memory.current minus
    inactive file cache, against memory.max (limit None when unlimited). The
    cache is left out because the kernel drops it before it kills anything, and
    Phoenix's SQLite cache alone grows toward the limit (96 of its 464 MiB on
    2026-12-23). The files are world-readable; None when they cannot be read."""
    d = root / f"sys/fs/cgroup/system.slice/docker-{cid}.scope"
    try:
        current = int((d / "memory.current").read_text())
        stat = dict(line.split(" ", 1) for line in (d / "memory.stat").read_text().splitlines() if " " in line)
        inactive = int(stat["inactive_file"])
        limit = (d / "memory.max").read_text().strip()
        return {"used": current - inactive, "limit": None if limit == "max" else int(limit)}
    except (OSError, ValueError, KeyError):
        return None


def _question_lines(q: dict) -> list[str]:
    if "error" in q:
        return [f"• questions: could not read Phoenix ({q['error']})"]
    window = "last 72 h, since Friday" if q["window_h"] == 72 else f"last {q['window_h']} h"
    c = q["counts"]
    total = sum(c.values())
    if not total:
        return [f"• questions ({window}): none"]
    parts = [(c["answered"], "answered"), (c["no_policy"], "no policy found"),
             (c["policy_list"], "policy list" if c["policy_list"] == 1 else "policy lists"),
             (c["other"], "other reply" if c["other"] == 1 else "other replies"),
             (c["unavailable"], "unavailable"), (c["failed"], "failed")]
    flag = "⚠️ " if c["unavailable"] or c["failed"] else ""
    lines = [f"• {flag}questions ({window}): {total} — " + ", ".join(f"{n} {label}" for n, label in parts if n)]
    if q["times"]:
        lines.append(f"• answer time: typical {round(statistics.median(q['times']))} s, "
                     f"slowest {round(max(q['times']))} s (queue included)")
    return lines


def _phoenix_time(value: str) -> float:
    """Phoenix span times are UTC: 15.2 writes "2026-12-11T09:14:05.606233+00:00".
    A zoneless time is read as UTC and a 'Z' is accepted too (fromisoformat
    rejects 'Z' before 3.11)."""
    t = datetime.fromisoformat(value[:-1] if value.endswith("Z") else value)
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def _waited(span: dict, attrs: dict) -> float | None:
    """Seconds the person waited: the queue, then the span. None when the span's
    times cannot be read; an absent or non-numeric queue wait counts as 0."""
    try:
        took = _phoenix_time(span["end_time"]) - _phoenix_time(span["start_time"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    wait = attrs.get(WAIT_ATTR)
    return took + (wait / 1000 if isinstance(wait, (int, float)) and not isinstance(wait, bool) else 0.0)


def collect_questions(opener, now: float, base: str = PHOENIX_URL) -> dict:
    """The questions of the last 24 h (72 h on a Monday, so the weekend is counted
    once) by what happened to them, and how long each answered or no-policy one
    took, queue included. A span also holds the question and the asker's name:
    only the outcome, the two times and the queue wait are read from it."""
    hours = 72 if datetime.fromtimestamp(now, timezone.utc).weekday() == 0 else 24
    counts = dict.fromkeys(("answered", "no_policy", "policy_list", "other", "unavailable", "failed"), 0)
    times = []
    query = {"name": PHOENIX_SPAN, "limit": PHOENIX_PAGE,
             "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - hours * 3600)),
             "end_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))}
    try:
        for _ in range(PHOENIX_MAX_PAGES):
            url = f"{base}/v1/projects/{PHOENIX_PROJECT}/spans?{urllib.parse.urlencode(query)}"
            with opener(urllib.request.Request(url, method="GET"), timeout=20) as response:
                body = json.load(response)
            for span in body["data"]:
                if span.get("name") != PHOENIX_SPAN:  # the server-side filter is recent; never trust it alone
                    continue
                attrs = span.get("attributes") or {}
                outcome = attrs.get(OUTCOME_ATTR)
                bucket = "failed" if outcome is None else OUTCOME_BUCKETS.get(outcome, "other")
                counts[bucket] += 1
                waited = _waited(span, attrs) if bucket in TIMED_BUCKETS else None
                if waited is not None:
                    times.append(waited)
            if not body.get("next_cursor"):
                return {"window_h": hours, "counts": counts, "times": times}
            query["cursor"] = body["next_cursor"]
    except Exception as e:  # any failure is one summary line; the summary itself still goes out
        return {"window_h": hours, "error": type(e).__name__}
    return {"window_h": hours, "error": f"more than {PHOENIX_MAX_PAGES} pages"}


def _days_left(expires: str | None, now: float) -> int | None:
    """Whole UTC calendar days from `now` until the recorded expiry date."""
    if expires is None:
        return None
    return (date.fromisoformat(expires) - datetime.fromtimestamp(now, timezone.utc).date()).days


def _secret_line(expires: str | None, now: float) -> str:
    days = _days_left(expires, now)
    if days is None:
        return ("• Teams client secret: expiry date not recorded "
                "(add '# Expires: YYYY-MM-DD' to ~/rag/.env)")
    if days < 0:
        return f"• ⚠️ Teams client secret: EXPIRED on {expires}"
    flag = "⚠️ " if days <= SECRET_SUMMARY_WARN_DAYS else ""
    return f"• {flag}Teams client secret: expires {expires} (in {days} days)"


def _secret_expiry(env_file: Path) -> str | None:
    """The date on the first '# Expires: YYYY-MM-DD' line of .env, or None.

    .env holds the client secret and the refresh token, so nothing else leaves
    this function: no other line, and no exception text (a missing file, an
    unreadable one or an impossible date all read as "not recorded")."""
    try:
        text = env_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    for line in text.splitlines():
        match = _EXPIRES_RE.match(line)
        if match:
            try:
                return date.fromisoformat(match.group(1)).isoformat()
            except ValueError:
                return None
    return None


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
                capture_output=True, text=True, errors="replace", timeout=60)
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
                capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None, ""
    if r.returncode != 0 or UNREADABLE_JOURNAL_HINT in r.stderr + r.stdout:
        return None, ""
    if not r.stdout.strip() and not _kernel_log_readable(run):
        return None, ""
    faults = [line for line in r.stdout.splitlines() if any(p in line for p in FAULT_PATTERNS)]
    return len(faults), (faults[-1][:200] if faults else "")


def _kernel_log_readable(run) -> bool:
    """Whether this user can read the kernel log at all. On the VM (2026-12-22)
    journalctl exits 0 with no lines and no hint for a user outside adm /
    systemd-journal, so an empty window cannot tell "quiet" from "blind". The
    running kernel has always logged something this boot: an empty answer here
    means blind."""
    try:
        r = run(["journalctl", "-k", "-b", "-n", "1", "-o", "cat", "--no-pager"],
                capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and bool(r.stdout.strip())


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
    try:
        usage = shutil.disk_usage(root)
        out["disk_used_pct"] = 100.0 * usage.used / usage.total
    except (OSError, ZeroDivisionError):
        pass
    return out


def _probe(opener, url: str) -> str | None:
    try:
        with opener(urllib.request.Request(url, method="GET"), timeout=10) as response:
            return None if response.status < 400 else f"HTTP {response.status}"
    except Exception as e:  # any failure is the answer: the backend did not respond
        return f"{type(e).__name__}: {e}"[:160]


def collect_facts(run, opener, now: float, since: float, containers: list[str], probes: dict[str, str],
                  root: Path = Path("/"), heartbeat: Path = HEARTBEAT_FILE, env_file: Path = ENV_FILE) -> dict:
    """Observe; never change anything. `run` is subprocess.run, `opener` is
    urllib.request.urlopen and `root` is "/" -- all injected for tests."""
    facts: dict = {"now": now, "docker_error": None, "containers": {}, "heartbeat_mtime": None, "logs": None}
    for name in containers:
        try:
            r = run(["docker", "inspect", "-f", "{{json .State}}|{{.RestartCount}}|{{.Id}}", name],
                    capture_output=True, text=True, errors="replace", timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            facts["docker_error"] = f"{type(e).__name__}: {e}"
            break
        if r.returncode != 0:
            if "no such" in r.stderr.lower():  # "Error: No such object" (old) / "error: no such object" (Docker 29)
                facts["containers"][name] = None
                continue
            facts["docker_error"] = r.stderr.strip() or f"docker inspect exited {r.returncode}"
            break
        try:
            state_json, restarts, cid = r.stdout.strip().rsplit("|", 2)
            state = json.loads(state_json)
            facts["containers"][name] = {
                "id": cid,
                "status": state["Status"],
                "health": (state.get("Health") or {}).get("Status"),
                "restarts": int(restarts),
                "started_at": _docker_time(state["StartedAt"]),
            }
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            facts["docker_error"] = f"unreadable docker inspect output for {name} ({type(e).__name__})"
            break

    bot = facts["containers"].get(BOT)
    if bot and not facts["docker_error"]:
        facts["logs"] = _scan_logs(run, bot["started_at"], since)
    try:
        facts["heartbeat_mtime"] = heartbeat.stat().st_mtime
    except OSError:
        pass
    facts["kernel_faults"], facts["kernel_sample"] = _kernel(run, since)
    facts["probes"] = {name: _probe(opener, url) for name, url in probes.items()}
    facts.update(_host(root))
    facts["secret_expires"] = _secret_expiry(env_file)
    return facts


def collect_daily(opener, now: float, containers: dict, root: Path = Path("/"), phoenix: str = PHOENIX_URL) -> dict:
    """The numbers only the daily summary shows: each existing container's memory
    and the questions since the previous summary. Kept out of collect_facts so the
    5-minute run never calls Phoenix."""
    return {
        "memory": {name: _container_memory(root, c["id"]) if c else None for name, c in containers.items()},
        "questions": collect_questions(opener, now, phoenix),
    }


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
        state = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"state file {path} unreadable ({type(e).__name__}); starting fresh", file=sys.stderr)
        return {}
    if not _state_shape_ok(state):
        # Valid JSON of the wrong shape (a flipped bit in a key) would otherwise
        # crash every run before save_state could replace it.
        print(f"state file {path} has an unexpected shape; starting fresh", file=sys.stderr)
        return {}
    return state


def _state_shape_ok(state) -> bool:
    num = (int, float)
    if not isinstance(state, dict) or not isinstance(state.get("last_run", 0), num):
        return False
    active, seen, base = state.get("active", {}), state.get("seen", []), state.get("baseline", {})
    if not (isinstance(active, dict) and isinstance(seen, list) and isinstance(base, dict)):
        return False
    if not all(isinstance(a, dict) and isinstance(a.get("since"), num) and isinstance(a.get("alerted"), num)
               and isinstance(a.get("text"), str) for a in active.values()):
        return False
    containers, crash = base.get("containers", {}), base.get("crash", [])
    return (all(isinstance(k, str) for k in seen)
            and isinstance(containers, dict)
            and all(isinstance(c, dict) and isinstance(c.get("id"), str) and isinstance(c.get("restarts"), int)
                    for c in containers.values())
            and isinstance(base.get("boot_id", ""), str)
            and isinstance(crash, list) and all(isinstance(x, str) for x in crash))


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(path)


def _webhook_url() -> str | None:
    try:
        return WEBHOOK_FILE.read_text().strip() or None
    except OSError:
        return None


def collect_outside(run, opener, connect, now: float, target: str, gate=GATE) -> dict:
    """From another machine: does the VM answer SSH, has its watchdog completed a
    run lately, is the bot polling, does Phoenix answer. Reads two mtimes; changes nothing."""
    o: dict = {"now": now, "gate_ok": True, "ssh_error": None, "watchdog_mtime": None,
               "heartbeat_mtime": None, "phoenix_error": None}
    try:
        connect(gate, timeout=5).close()
    except ConnectionRefusedError:
        pass  # the host answered, only that port is closed (Ollama down or restarting): on the network
    except OSError as e:
        o["gate_ok"] = False
        o["gate_error"] = type(e).__name__
        return o
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5",
           "-o", "ServerAliveCountMax=2", target, f"stat -c '%n %Y' {REMOTE_WATCHDOG_STATE} {REMOTE_HEARTBEAT}"]
    try:
        r = run(cmd, capture_output=True, text=True, errors="replace", timeout=45)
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
        print(f"{stamp} office network not reachable ({o.get('gate_error')}); skipped")
        return 0
    raw = evaluate_outside(o)
    problems = confirm(raw, set(state.get("seen", [])))
    messages, active = plan_messages(problems, state.get("active", {}), now)
    _print_run(stamp, messages, raw, problems)
    if args.dry_run:
        return 0
    if messages:
        notify_local(messages, subprocess.run)
        _deliver(url, card(messages, f"{socket.gethostname()} (outside the VM)"), stamp)
    save_state(path, {"last_run": now, "active": active, "seen": sorted(raw)})
    return 0


def _print_run(stamp: str, messages: list[str], raw: dict[str, str], problems: dict[str, str]) -> None:
    for m in messages:
        print(f"{stamp} {m}")
    # Shown so a dry run (and the log) reveal a failing check before it alerts.
    for key in sorted(set(raw) - set(problems)):
        print(f"{stamp} (held back until it repeats on the next run) {raw[key]}")


def _probe_arg(value: str) -> tuple[str, str]:
    name, sep, url = value.partition("=")
    if not (sep and name and url):
        raise argparse.ArgumentTypeError(f"expected NAME=URL, got {value!r}")
    return name, url


def _failure_file(state_path: Path) -> Path:
    return state_path.with_name(state_path.name + ".failed")


def _report_failure(state_path: Path, error: Exception, now: float, stamp: str, host: str,
                    url: str | None, dry_run: bool) -> int:
    """A run that crashed is a blind watchdog: say so, once per REMIND_EVERY_S.
    Its own small file, because the state file may be what broke the run."""
    traceback.print_exc()
    marker = _failure_file(state_path)
    try:
        alerted = float(marker.read_text())
    except (OSError, ValueError):
        alerted = None
    if dry_run or (alerted is not None and now - alerted < REMIND_EVERY_S):
        return 1
    text = (f"⚠️ The watchdog run itself failed ({type(error).__name__}): it sees nothing until fixed. "
            "Details: ~/.local/state/compliance-bot-watchdog.log")
    if _deliver(url, card([text], host), stamp) == 0:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(str(now))
        except OSError:
            pass
    return 1


def _run_vm(args, now: float, stamp: str, host: str, url: str | None, state_path: Path) -> int:
    state = load_state(state_path)
    probes = dict(args.probe)
    since = state.get("last_run", now - FIRST_RUN_LOOKBACK_S)
    facts = collect_facts(subprocess.run, urllib.request.urlopen, now, since, args.containers.split(","), probes)

    if args.daily:
        daily = collect_daily(urllib.request.urlopen, now, facts["containers"])
        lines = summary(facts, state, daily)
        for line in lines:
            print(f"{stamp} {line}")
        return 0 if args.dry_run else _deliver(url, card(lines, host), stamp)

    raw, baseline = evaluate(facts, state.get("baseline", {}))
    problems = confirm(raw, set(state.get("seen", [])))
    messages, active = plan_messages(problems, state.get("active", {}), now)
    failure = _failure_file(state_path)
    if failure.exists():
        messages.append("✅ The watchdog runs again.")
    _print_run(stamp, messages, raw, problems)
    if args.dry_run:
        return 0
    if messages and _deliver(url, card(messages, host), stamp) != 0:
        return 1  # state untouched: the next run sees the same problems and re-sends
    save_state(state_path, {"last_run": now, "baseline": baseline, "active": active, "seen": sorted(raw)})
    if failure.exists():
        failure.unlink()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true", help="print the messages; send and save nothing")
    p.add_argument("--test", action="store_true", help="send one test message and exit")
    p.add_argument("--daily", action="store_true", help="send the status summary and exit")
    p.add_argument("--outside", metavar="USER@HOST", help="check the VM from another machine instead")
    p.add_argument("--containers", default=",".join(WATCHED), help="comma-separated container names")
    p.add_argument("--probe", action="append", default=[], type=_probe_arg, metavar="NAME=URL",
                   help="a backend URL that must answer (repeatable)")
    p.add_argument("--state", type=Path, default=None)
    args = p.parse_args(argv)

    now = time.time()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    host = socket.gethostname()
    url = _webhook_url()

    if args.test:
        return _deliver(url, card(["✅ Test message: the watchdog can reach this chat."], host), stamp)

    if args.outside:
        return _run_outside(args, now, stamp, url)

    state_path = args.state or STATE_FILE
    try:
        return _run_vm(args, now, stamp, host, url, state_path)
    except Exception as e:  # anything unforeseen: report the blind spot instead of dying silently
        return _report_failure(state_path, e, now, stamp, host, url, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
