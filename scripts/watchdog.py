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
