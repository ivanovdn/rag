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
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import scripts.watchdog as wd

NOW = 1_792_900_000.0


def day(n):
    """The UTC date n days after NOW (2026-10-25), as the ISO string .env holds."""
    return (datetime.fromtimestamp(NOW, timezone.utc).date() + timedelta(days=n)).isoformat()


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
               uptime_s=3 * 86400, crash_entries=None, disk=40.0, mem=60.0, secret_expires=day(365)):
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
        "secret_expires": secret_expires,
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


# --- collect_facts ----------------------------------------------------------

def ok(stdout, stderr=""):
    return subprocess.CompletedProcess([], 0, stdout, stderr)


def failed(stderr, code=1):
    return subprocess.CompletedProcess([], code, "", stderr)


class FakeRun:
    """Stands in for subprocess.run: `docker inspect <name>` answers from a map,
    `docker logs` and `journalctl` from one canned result each, except the
    `journalctl -b` readability check, which has its own (readable by default).
    Records every argv."""

    def __init__(self, inspect=None, logs=None, journal=None, journal_boot=None):
        self.inspect = inspect or {}
        self.logs = logs or ok("")
        self.journal = journal or ok("")
        self.journal_boot = journal_boot or ok("Linux version 6.8.0-90-generic\n")
        self.calls = []
        self.kwargs = []

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        self.kwargs.append(kwargs)
        if argv[:2] == ["docker", "inspect"]:
            result = self.inspect[argv[-1]]
            if isinstance(result, Exception):
                raise result
            return result
        if argv[:2] == ["docker", "logs"]:
            return self.logs
        if "-b" in argv:
            return self.journal_boot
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
                            probes=probes or {}, root=fake_root(tmp_path), heartbeat=tmp_path / "bot_state.json",
                            env_file=tmp_path / ".env")  # never the developer's real .env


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


@pytest.mark.parametrize("stderr", [
    "Error: No such object: rag-bot-1\n",   # Docker up to ~25
    "error: no such object: rag-bot-1\n",   # Docker 29.10 on the VM, 2026-12-22
])
def test_collect_marks_a_missing_container(tmp_path, stderr):
    facts = collect(FakeRun({"rag-bot-1": failed(stderr)}), tmp_path)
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


@pytest.mark.parametrize("boot", [
    ok(""),                                        # the VM, 2026-12-22: exit 0, no lines, no hint
    failed("Failed to get journal access"),
    ok("", "Hint: You are currently not seeing messages from other users and the system.\n"),
])
def test_a_silent_kernel_log_that_cannot_be_read_is_unreadable(tmp_path, boot):
    """journalctl can answer "nothing" for a user who may not read the system
    journal. The running kernel has always logged something this boot, so an
    empty boot log means the check is blind, not that the host is clean."""
    facts = collect(FakeRun({"rag-bot-1": inspected()}, journal=ok(""), journal_boot=boot), tmp_path)
    assert facts["kernel_faults"] is None


def test_a_quiet_window_on_a_readable_kernel_log_is_zero_faults(tmp_path):
    run = FakeRun({"rag-bot-1": inspected()}, journal=ok(""))
    assert collect(run, tmp_path)["kernel_faults"] == 0
    assert ["journalctl", "-k", "-b", "-n", "1", "-o", "cat", "--no-pager"] in run.calls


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
    ] + [f"{stamp_of(NOW - 50)} Transient Graph failure (ReadTimeout for x); not retried"] * 3 + [
        f"{stamp_of(NOW - 40)} WARNING: chat list fetch incomplete (0 chat(s) retrieved); processing them"] * 2
    run = FakeRun({"rag-bot-1": inspected()}, logs=ok("\n".join(lines) + "\n"))
    facts = collect(run, tmp_path)
    assert facts["logs"] == {"tracing_off": True, "auth": 1, "unavailable": 1, "worker_died": 1, "graph": 2}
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
    # The real one reads /sys and calls Phoenix on localhost:6006.
    box["daily"] = {"memory": {}, "questions": questions(answered=2, times=[12.0])}
    box["daily_calls"] = []
    monkeypatch.setattr(wd, "collect_daily", lambda *a, **k: box["daily_calls"].append(a) or box["daily"])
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


# --- the Teams app's client secret ----------------------------------------------
# The first one expired on 2026-10-06 with no warning and took the bot down. The
# date lives in the "# Expires: YYYY-MM-DD" comment .env.example puts above
# TEAMS_CLIENT_SECRET; .env also holds the secret itself, so only the date may leave.

def test_collect_reads_the_secret_expiry_date_and_nothing_else(tmp_path):
    (tmp_path / ".env").write_text(
        "TEAMS_CLIENT_SECRET=s3cr3t-value\n# Expires: 2027-04-06\nTEAMS_REFRESH_TOKEN=r3fresh-value\n")
    facts = collect(FakeRun({"rag-bot-1": inspected()}), tmp_path)
    assert facts["secret_expires"] == "2027-04-06"
    problems, baseline = wd.evaluate(facts, BASELINE)
    out = "\n".join([json.dumps(facts), json.dumps(problems), json.dumps(baseline),
                     *wd.summary(facts, {})])
    for secret in ("s3cr3t-value", "r3fresh-value"):
        assert secret not in out


@pytest.mark.parametrize("content", [
    None,                                 # no .env at all
    "TEAMS_CLIENT_SECRET=x\n",            # no date recorded
    "# Expires: <date>\n",                # .env.example's placeholder, copied unedited
    "# Expires: 2027-02-30\n",            # not a real day
])
def test_an_unusable_env_gives_no_date(tmp_path, content):
    env = tmp_path / ".env"
    if content is not None:
        env.write_text(content)
    assert wd._secret_expiry(env) is None
    assert collect(FakeRun({"rag-bot-1": inspected()}), tmp_path)["secret_expires"] is None


def test_a_secret_expiring_within_a_week_is_a_problem():
    problems = problems_of(secret_expires=day(7))
    assert "7 day(s)" in problems["secret:expiring"]
    assert day(7) in problems["secret:expiring"]
    assert not [k for k in problems_of(secret_expires=day(8)) if k.startswith("secret:")]


def test_an_expired_secret_is_its_own_problem():
    problems = problems_of(secret_expires=day(-1))
    assert "secret:expired" in problems
    assert "secret:expiring" not in problems
    assert "secret:expiring" in problems_of(secret_expires=day(0))


def test_an_unrecorded_expiry_date_is_not_an_alert():
    assert not [k for k in problems_of(secret_expires=None) if k.startswith("secret:")]


def test_a_secret_that_expires_is_not_reported_as_recovered():
    """Expiring → expired is the problem getting worse: one 'expired' alert, no green line."""
    _, active = wd.plan_messages(problems_of(secret_expires=day(0)), {}, NOW)
    messages, active = wd.plan_messages(problems_of(secret_expires=day(-1)), active, NOW + 60)
    assert len(messages) == 1
    assert messages[0].startswith("⚠️") and "expired on" in messages[0]
    assert set(active) == {"secret:expired"}


@pytest.mark.parametrize("before", [day(3), day(-1)])
def test_a_rotated_secret_is_a_recovery(before):
    _, active = wd.plan_messages(problems_of(secret_expires=before), {}, NOW)
    messages, active = wd.plan_messages(problems_of(secret_expires=day(700)), active, NOW + 60)
    assert len(messages) == 1 and messages[0].startswith("✅ Recovered")
    assert active == {}


def test_the_daily_summary_shows_the_secret_expiry():
    def secret_line(expires):
        lines = wd.summary(make_facts(secret_expires=expires), {"last_run": NOW - 60, "active": {}})
        return next(line for line in lines if "client secret" in line)

    assert f"expires {day(100)} (in 100 days)" in secret_line(day(100))
    assert "⚠️" not in secret_line(day(100))
    assert secret_line(day(20)).startswith("• ⚠️")
    assert secret_line(day(30)).startswith("• ⚠️")        # the flag's edge, inclusive
    assert "⚠️" not in secret_line(day(31))
    assert "EXPIRED" in secret_line(day(-3))
    assert "EXPIRED" not in secret_line(day(0))            # expires today: not yet expired
    unrecorded = secret_line(None)
    assert "expiry date not recorded" in unrecorded
    assert "# Expires: YYYY-MM-DD" in unrecorded


def test_the_log_lines_it_watches_still_exist_in_the_bot():
    """A reworded print() in the bot would silently switch a watchdog check off."""
    source = "".join(Path(p).read_text(encoding="utf-8")
                     for p in ("channels/teams/bot.py", "channels/teams/auth.py", "rag/observability.py"))
    for needle in (wd.LOG_TRACING_OFF, *wd.LOG_AUTH, wd.LOG_WORKER_DIED, wd.LOG_GRAPH):
        assert needle in source, needle
    # Since the policy-list change the bot builds this line from two parts:
    # print(f"[worker] {log}") with log="Unavailable notice sent". Pin both halves.
    bot_source = Path("channels/teams/bot.py").read_text(encoding="utf-8")
    assert 'print(f"[worker] {log}")' in bot_source
    assert '"Unavailable notice sent"' in bot_source
    assert wd.LOG_UNAVAILABLE == "[worker] " + "Unavailable notice sent"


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


# --- final review fixes ---------------------------------------------------------

def test_a_graph_outage_in_idle_hours_crosses_the_threshold():
    """Outside business hours the bot polls every 30 s and a timeout adds 10 s:
    an outage leaves one failed poll per ~40 s, ~7 per 5-minute run."""
    assert wd.GRAPH_FAILS_PER_RUN <= 300 // 40
    assert wd.LOG_GRAPH == "WARNING: chat list fetch incomplete"


def test_an_unexpected_error_alerts_once_and_then_recovers(env, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise KeyError("Status")

    monkeypatch.setattr(wd, "collect_facts", broken)
    assert run_main(env) == 1
    (url, payload), = env["sent"]
    text = json.dumps(payload, ensure_ascii=False)
    assert "watchdog run itself failed" in text and "KeyError" in text
    assert run_main(env) == 1
    assert len(env["sent"]) == 1                      # not repeated every 5 minutes
    monkeypatch.setattr(wd, "collect_facts", lambda *a, **k: env["box"]["facts"])
    assert run_main(env) == 0
    assert "runs again" in json.dumps(env["sent"][-1][1], ensure_ascii=False)
    assert run_main(env) == 0
    assert len(env["sent"]) == 2                      # the recovery is sent once
    assert "SECRET-SIG" not in "".join(capsys.readouterr())


def test_collect_survives_garbled_docker_inspect(tmp_path):
    facts = collect(FakeRun({"rag-bot-1": ok("garbage\n")}), tmp_path)
    assert "rag-bot-1" in facts["docker_error"]


def test_subprocess_output_is_decoded_leniently(tmp_path):
    """Undecodable bytes in a log (this host corrupted memory) must not crash the run."""
    run = FakeRun({"rag-bot-1": inspected()})
    collect(run, tmp_path)
    assert all(kw.get("errors") == "replace" for kw in run.kwargs)


@pytest.mark.parametrize("content", ["[]", "null", json.dumps(
    {"last_run": NOW - 300, "baseline": BASELINE, "seen": [],
     "active": {"disk": {"sinse": NOW - 600, "alerted": NOW - 600, "text": "x"}}})])
def test_a_valid_json_state_of_the_wrong_shape_starts_fresh(env, content):
    env["state"].write_text(content)
    assert run_main(env) == 0
    assert json.loads(env["state"].read_text())["last_run"] == NOW


def test_a_refused_gate_still_counts_as_on_the_network():
    """Ollama down on the GPU host refuses the port; the network is still there."""
    def refused(address, timeout):
        raise ConnectionRefusedError("refused")

    o = outside(runs(subprocess.TimeoutExpired(["ssh"], 45)), connect=refused)
    assert o["gate_ok"] is True
    assert "outside:ssh" in wd.evaluate_outside(o)


def test_dry_run_shows_problems_held_back_for_a_second_run(env, capsys):
    env["box"]["facts"] = make_facts(probes={"ollama": "TimeoutError: timed out"})
    assert run_main(env, "--dry-run") == 0
    assert "ollama is not answering" in capsys.readouterr().out


def test_outside_dry_run_shows_problems_held_back(outside_env, capsys):
    outside_env["o"] = outside_facts(ssh_error="SSH failed: Permission denied (publickey)")
    assert wd.main(["--outside", TARGET, "--state", str(outside_env["state"]), "--dry-run"]) == 0
    assert "Permission denied" in capsys.readouterr().out


def test_a_malformed_probe_flag_is_rejected():
    with pytest.raises(SystemExit):
        wd.main(["--probe", "no-equals-sign", "--dry-run"])


# --- daily numbers: memory ----------------------------------------------------
# The 2 GiB caps went live on 2026-12-22. The summary shows what `docker stats`
# shows (cgroup v2 memory.current minus inactive file cache) against memory.max.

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
    assert wd._container_memory(root, BOT_ID) == {"used": 416038912 - 2834432, "limit": 2 * GIB}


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


# --- daily numbers: questions -------------------------------------------------
# Read from Phoenix's REST API on the VM: one compliance_request span per
# question, carrying its outcome and queue wait. The spans also carry the
# question's text and the asker's name; neither may leave the watchdog.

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


def test_only_question_spans_count_even_if_phoenix_ignores_the_name_filter():
    """Phoenix 13.8 has no `name` filter and ignores unknown parameters; the image
    is :latest. Each question's child spans carry no outcome and would read as
    "failed" -- about fifteen false failures per real question."""
    child = {"name": "search_vectors", "start_time": "2026-10-24T09:00:01", "end_time": "2026-10-24T09:00:02",
             "attributes": {}}
    q = wd.collect_questions(phoenix(page(span(), child, dict(child, name="Ollama.chat"))), NOW)
    assert q["counts"] == {"answered": 1, "no_policy": 0, "policy_list": 0, "other": 0, "unavailable": 0, "failed": 0}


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


# --- daily numbers: wiring ----------------------------------------------------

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
    assert d["memory"] == {"rag-bot-1": {"used": 416038912 - 2834432, "limit": 2 * GIB}, "rag-phoenix-1": None}
    assert d["questions"]["counts"]["answered"] == 0
