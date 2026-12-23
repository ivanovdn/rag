# Daily summary numbers — design (short)

Approved by the owner 2026-12-23 ("go"), after "do we need Grafana/Prometheus?" was answered "no, add a few
numbers to the daily summary instead".

## Intent

The weekday 07:05 UTC watchdog summary (`scripts/watchdog.py --daily`) gains three things:

1. **Each container's memory against its limit**, because the 2 GiB caps went live on 2026-12-22. A slow climb
   should show day by day before it ends in an out-of-memory restart.
2. **How many questions came in, and what happened to them** (answered / no policy found / policy list /
   other replies / unavailable / failed), so the owner sees use and trouble during the 600-person rollout.
3. **Answer times**: typical (median) and slowest, measured as what the person waited, queue included.

## Goals, non-goals, anti-goals

- Goal: numbers in the existing card, nothing new installed or run.
- Non-goals: no new alert cards (an out-of-memory crash already alerts as a restart); no change to the bot,
  the 5-minute run or the laptop's `--outside` mode.
- Anti-goals: the card must never show a question's text or a person's name; a Phoenix outage must not stop
  the summary.

## Approaches

| Approach | Trade-off | Verdict |
|---|---|---|
| Read Phoenix's REST API from the VM (`/v1/projects/compliance-bot/spans?name=compliance_request`) | Already records outcome, start/end and `queue_wait_ms` for every question, and survives redeploys (volume). Couples to the Phoenix API (`arizephoenix/phoenix:latest`, 15.2.0 today) | **Chosen** |
| Count the bot's log lines (`[worker] Reply sent` etc.) | `docker logs` is wiped on every redeploy (the 2026-12-22 deploy erased it), and the lines carry no outcome or timing; adding them means a bot change | Rejected |
| Prometheus + Grafana | 3–4 more services on a shared VM, for one VM and one owner | Rejected (owner, 2026-12-23) |

## Decisions

- **Memory = what `docker stats` shows**: cgroup v2 `memory.current − inactive_file` (from `memory.stat`), limit
  from `memory.max`, read from `/sys/fs/cgroup/system.slice/docker-<id>.scope/` (VM: cgroup2, systemd driver,
  world-readable — verified 2026-12-23). ⚠️ at **75 %** of the limit or more.
- **No "peak" figure** (it was in the approved sketch; changed by me, flagged to the owner): `memory.peak`
  includes file cache, which for Phoenix's SQLite grows toward the limit (96 MiB of its 464 MiB today), so it
  would read "≈2 GiB of 2 GiB" with nothing wrong. A Python process rarely hands memory back, so the morning
  reading of the bot already reflects yesterday's high point.
- **Window**: the 24 h before the run; on a Monday (UTC) 72 h, so the weekend is counted once.
- **Buckets** from `compliance_request.outcome`: `answered`; `escalated*` → no policy found; `policy_list`;
  `greeting`/`out_of_scope`/`unintelligible` → other replies; `unavailable` (⚠️); no outcome at all → failed
  (⚠️: an exception escaped `_answer`). An outcome the watchdog does not know counts as an other reply.
- **Answer time** over answered + no-policy questions: `queue_wait_ms / 1000 + (end − start)`, median and max,
  whole seconds.
- **Phoenix failure** (any error, or more than 50 pages) → one line naming the error type; the rest of the card
  is sent as usual.
- Only outcome, the two timestamps and `queue_wait_ms` are read from each span; nothing else is kept.

## Constraints

Standard library only, Python 3.8 syntax (VM python3, macOS `/usr/bin/python3` 3.9); tests touch no network;
the span name and the two attribute names are pinned to `channels/teams/bot.py` by a test, like the log lines.

## Left to the builder

Exact helper names and the page size (1000 per request).
