# Compliance Q&A Bot — Setup & Run Guide

## Prerequisites

| Dependency | Min Version | Check |
|---|---|---|
| Python | 3.12.x (not 3.14) | `python3.12 --version` |
| Docker | 20+ | `docker --version` |
| Ollama | 0.3+ | `ollama --version` |
| llama.cpp / `llama-server` | recent | `llama-server --version` |
| uv (recommended) | any | `uv --version` |

> **Why Python 3.12?** LlamaIndex/Pydantic break on Python 3.14. Use `python3.12` explicitly or `uv python install 3.12`.

### macOS install

```bash
brew install ollama docker uv llama.cpp
uv python install 3.12
ollama serve   # background
```

---

## Step 1 — Configure

```bash
cd compliance-bot
cp .env.example .env
```

`.env` is the single source of truth. `config.py` only has fallback defaults.

### Key toggles

| Variable | Purpose |
|---|---|
| `LLM_BACKEND` | `ollama` (default) or `openai-compatible` (llama-server / vLLM via `/v1/chat/completions`) |
| `USE_REMOTE_OLLAMA` | `true` → use `OLLAMA_REMOTE_URL` (Spark) |
| `USE_REMOTE_QDRANT` | `true` → use `QDRANT_REMOTE_URL` (Spark) |
| `EMBEDDING_SOURCE` | `huggingface` or `ollama` |
| `EMBEDDING_MODEL` | model name; dim must match `QDRANT_VECTOR_DIM` |
| `RERANKER_ENABLED` | `true` to enable `/v1/rerank` reranking |
| `RERANKER_BACKEND` | `llama-server` (local) or `vllm` (remote) |

---

## Step 2 — Install Dependencies

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# OR plain Python
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify:
```bash
python -c "from config import settings; print(settings.llm_model, settings.embedding_model)"
```

---

## Step 3 — Start Local Infrastructure

```bash
docker compose up -d   # Qdrant (6333) + Phoenix (6006)
```

Verify:
```bash
curl http://localhost:6333/healthz   # Qdrant
open http://localhost:6006           # Phoenix UI
```

---

## Step 4 — Pull Ollama Models

```bash
# LLM
ollama pull qwen2.5:32b-instruct-q8_0   # ~33 GB, 50-90s on M4 Pro
# OR smaller for dev
ollama pull qwen2.5:14b                 # ~9 GB

# Embedding (only if EMBEDDING_SOURCE=ollama)
ollama pull embeddinggemma              # 768 dim
ollama pull qwen3-embedding             # 4096 dim
```

`EMBEDDING_SOURCE=huggingface` (default) downloads automatically on first use to `~/.cache/huggingface/`. We use `nvidia/llama-nemotron-embed-1b-v2` (2048 dim) by default.

---

## Step 5 — Start Reranker (llama-server)

The reranker runs as a separate llama-server process. Default config in `.env`:

```
RERANKER_ENABLED=true
RERANKER_BACKEND=llama-server
RERANKER_URL=http://localhost:8081
RERANKER_MODEL=qwen3-reranker-4b-q8
```

Start the reranker:
```bash
llama-server -hf Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp:Q8_0 \
  --reranking --pooling rank --embedding --port 8081
```

> **Important**: only the `Voodisss/...-llama_cpp` GGUF includes the classifier head needed for proper rerank scores. Other community GGUFs produce garbage scores.

Verify:
```bash
curl -s http://localhost:8081/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"query":"<Instruct>: x\n<Query>: software install policy",
       "documents":["Team Members are forbidden to install software.","Annual leave..."],
       "top_n":2}' | python3 -m json.tool
```
Expected: first doc ~0.97, second ~0.0002.

To disable reranker entirely: `RERANKER_ENABLED=false`.

---

## Step 6 — Add Policy Documents

```bash
mkdir -p policies
cp /path/to/your/policies/*.docx policies/
```

`.docx` only. Use Word's Heading 1/2/3 styles for hierarchy. Auto-numbered clauses are detected via `NumberingResolver` (handles cross-`numId` continuation that Word renders as a single sequence).

---

## Step 7 — Ingest

```bash
PYTHONPATH=. python scripts/ingest_all.py --folder ./policies
```

Expected: `Done. Ingested 52 documents, ~1602 total chunks.`

Verify:
```bash
curl -s http://localhost:6333/collections/compliance_policies | python3 -m json.tool | grep points_count
```

Re-ingestion is safe — old chunks for each doc are deleted before insert. After changing the **embedding model or dimension**, delete the collection first:

```bash
PYTHONPATH=. python -c "from qdrant_client import QdrantClient; QdrantClient('http://localhost:6333').delete_collection('compliance_policies')"
PYTHONPATH=. python scripts/ingest_all.py --folder ./policies
```

---

## Step 8 — Test the Pipeline

### Test a query

```bash
PYTHONPATH=. python scripts/test_query.py -q "What is the policy on software installation?"
```

Returns `ComplianceAnswer` JSON with `answer`, `citations[]` (with `source_number`, `doc_title`, `section`, `clause`, `clause_number`, `quote`), and `escalation`.

---

## Step 9 — View Traces

```
http://localhost:6006
```

- **Agentic**: full ReAct trace — every Thought/Action/Observation, tool calls, LLM prompts, latency

---

## Step 10 — Run Teams Bot

The bot polls Microsoft Graph and runs the RAG pipeline directly via Python imports — no HTTP layer between bot and pipeline.

### Required `.env` vars

```
TEAMS_TENANT_ID=...
TEAMS_CLIENT_ID=...
TEAMS_CLIENT_SECRET=...
TEAMS_REFRESH_TOKEN=...
```

#### `TEAMS_CLIENT_SECRET` — it expires; record the date so the watchdog can warn you

It comes from the Azure app registration: **App registrations → the app → Certificates
& secrets → Client secrets → New client secret**. Copy the **Value** column the moment
it appears — it is rendered once, and the **Secret ID** beside it is a different thing.
`TEAMS_CLIENT_ID` and `TEAMS_TENANT_ID` are on the app's Overview page.

The dialog defaults to a **6-month** lifetime. Prefer 24 months: it is the same amount
of work and four times the runway.

A secret's expiry is knowable the day it is created, but it lives only in the portal —
the app cannot read its own registration without `Application.Read.All`, which it should
not have for this. So **write the date in the deployed `~/rag/.env`, as a
`# Expires: YYYY-MM-DD` line above `TEAMS_CLIENT_SECRET`** (the format `.env.example`
shows). The watchdog reads that line and nothing else from `.env`: it shows the date in
the weekday summary, flags it from 30 days, and alerts from 7 days (see "Watchdog
alert"). It reads the **first** dated line, so on rotation replace that line rather than
adding a second one — "Watchdog alert" install step 5 has the commands and a read-back.

When it does expire, the bot logs `AADSTS7000222 is terminal — retrying will not fix
it` once, then keeps polling and failing with a 401 per cycle. Create a new secret, put
it in `.env`, replace its `# Expires:` line (install step 5 below), and recreate the container — `docker compose -f docker-compose-remote.yml
up -d`, **not** `restart`, which reuses the environment the container was created with
and would come back on the dead secret.

#### `TEAMS_REFRESH_TOKEN`

The refresh token is obtained via the device-code flow: `PYTHONPATH=. python scripts/get_refresh_token.py` (run from the repo root; sign in with the bot's Teams account when prompted). The bot then rotates and persists the token to `channels/teams/data/refresh_token.json` on every use.

This same command is also the **recovery** procedure if `channels/teams/data/refresh_token.json` is ever lost or corrupted — not just a one-time setup step. Azure invalidates a refresh token as soon as it is used, so the `TEAMS_REFRESH_TOKEN` seed in `.env` is superseded after the bot's very first refresh; restoring an old copy of the token file does not work either, since that copy has already been rotated past too. Re-running the script and signing in again is the only way back.

### Start

```bash
PYTHONPATH=. python scripts/start_teams_bot.py
```

Send a message in Teams to the bot user. The bot acknowledges it, then replies with the answer.

### Ratings collected before 2026-12-09

Until 2026-12-09 the bot asked users to rate each answer: `-1` should have been escalated, `0` wrong, `1` partially, `2` correct. The ratings were removed then. The rows collected stay in `channels/teams/data/feedback.jsonl` and `feedback.db`, gitignored. They contain employee display names, so keep them out of docs and tickets. Nothing writes to them any more. Count by rating:

```bash
sqlite3 channels/teams/data/feedback.db "SELECT rating, COUNT(*) FROM feedback GROUP BY rating;"
```

### Data folder

`docker-compose-remote.yml` mounts `./channels/teams/data` as a **bind mount**. The refresh token, the bot state and the old feedback files appear directly on the host in the project folder.

#### Migrating from named volume to bind mount

If you previously ran with a named volume (older compose), copy the data out before switching:

```bash
mkdir -p channels/teams/data
docker compose -f docker-compose-remote.yml cp bot:/app/channels/teams/data/. ./channels/teams/data/
docker compose -f docker-compose-remote.yml up -d --force-recreate bot

# Optional: remove the now-unused named volume
docker volume rm compliance-bot_teams_data
```

---

## Step 11 — Run Evaluation

### Upload datasets to Phoenix

```bash
python scripts/make_dataset.py eval/datasets/retrieval_test.json
python scripts/make_dataset.py eval/datasets/e2e_test.json
python scripts/make_dataset.py eval/datasets/chatbot_test_cases.json
```

### Run experiments

Local invocation — valid for `tier1` only; see the next section before running
`tier2` or `chatbot`.

```bash
# Tier 1 — retrieval only (fast, no LLM)
python eval/run_experiment.py --tier tier1 --name baseline-retrieval

# Tier 2 — full agent e2e
python eval/run_experiment.py --tier tier2 --name agentic-baseline

# Chatbot — realistic user questions
python eval/run_experiment.py --tier chatbot --name chatbot-baseline
```

Auto-generated experiment names include backend + reranker config. Metadata captures infra (`local`/`remote`) and URLs.

### Where to run it: the VM, not your laptop

**A `tier2` or `chatbot` run from the Mac is silently invalid.** The dev `.env`
points `RERANKER_URL` at `localhost:8081`; an unreachable reranker falls back to
the original ranking with only a log warning, so the run completes and reports
numbers that were never reranked. `tier1` is safe locally with
`USE_REMOTE_QDRANT=true` — anything touching the LLM or reranker is not.

On `srv-agent-01` (user `sa.ivanov`) the project is **one repo with two linked
git worktrees**, not two clones:

| path | role |
|---|---|
| `~/rag` | the deployed checkout, always on `main`. `rag-bot-1` and `rag-phoenix-1` run from its compose project. |
| `~/rag-eval` | the experiment workbench — check out the branch under test here. |

Two consequences of them being worktrees, both of which have cost time:

- `~/rag-eval` **cannot hold `main`** while `~/rag` does (`fatal: 'main' is
  already used by worktree at '/home/sa.ivanov/rag'`). Check out the branch
  under test, or a detached HEAD. Use `git worktree move`, never `mv`.
- `~/rag-eval` **has no `.env`** — worktrees do not share gitignored files.
  That is why eval runs from `~/rag`, not from the worktree it measures.

> ⚠️ `git clean -fdx` in `~/rag` deletes `channels/teams/data/refresh_token.json`,
> the live rotating Azure credential. Azure invalidates superseded tokens, so a
> backup is not a restore path. It is the only unrecoverable command here.

### Running an experiment on the VM

Eval runs as a throwaway container from `~/rag`, whose compose supplies the
production config, with the other worktree's source mounted over the baked image:

```bash
cd ~/rag
EVAL="-v /home/sa.ivanov/rag-eval/config.py:/app/config.py \
      -v /home/sa.ivanov/rag-eval/rag:/app/rag \
      -v /home/sa.ivanov/rag-eval/eval:/app/eval \
      -v /home/sa.ivanov/rag-eval/scripts:/app/scripts"

# 1. Assert you are running the code you think you are — BEFORE spending GPU.
docker compose -f docker-compose-remote.yml run --rm $EVAL --entrypoint python bot \
  -c "import rag.vector_store as vs; from rag.agent import ALL_TOOLS; print('tools:', ALL_TOOLS, '| RRF_K:', vs.RRF_K)"

# 2. Upload the dataset (once per dataset change). eval/datasets/*.json is
#    gitignored with the policies, so the VM worktree has no copy: upload from the
#    machine that has the files, straight to Phoenix, under a NEW name per label
#    change (chatbot-test-v2, role-mismatch-v1) -- never --overwrite a set that
#    experiments already point at.
PYTHONPATH=. python scripts/make_dataset.py eval/datasets/chatbot_test_cases.json \
  --name chatbot-test-v2 --phoenix-url http://172.20.1.10:6006

# 3. Run.
docker compose -f docker-compose-remote.yml run --rm $EVAL \
  -e GIT_COMMIT=$(git -C /home/sa.ivanov/rag-eval describe --always --dirty) \
  -e QDRANT_COLLECTION=compliance_policies_v2 -e BM25_ENABLED=true \
  --entrypoint python bot eval/run_experiment.py \
  --tier chatbot --name <run-name> --phoenix-url http://phoenix:6006
```

**Pass `-e GIT_COMMIT` on every run.** The container has no `.git`, so the
experiment's `git_commit` comes from that variable — and without the override it
is the image's, i.e. the *deployed* commit, not the worktree being measured.
Nothing can detect that from inside. The prompt hashes beside it
(`system_prompt_sha12`, `agent_input_sha12`) are content hashes and are right
either way; every production `compliance_request` span carries the same values
as `identity.*`, so an experiment and a trace match by string comparison.

### Query-rewrite comparison (design 2026-10-09)

Retrieval only, over the chatbot questions, once per mode — no answering model:

```bash
for MODE in off multi multi_titles hyde; do
  docker compose -f docker-compose-remote.yml run --rm $EVAL \
    -e GIT_COMMIT=$(git -C /home/sa.ivanov/rag-eval describe --always --dirty) \
    -e QUERY_REWRITE=$MODE \
    --entrypoint python bot eval/run_experiment.py \
    --tier tier1 --dataset chatbot-test-v1 --name rewrite-$MODE --phoenix-url http://phoenix:6006
done
```

Then compare each against `rewrite-off` (ids from Phoenix → Datasets & Experiments):

```bash
docker compose -f docker-compose-remote.yml run --rm $EVAL --entrypoint python bot \
  eval/compare_runs.py <rewrite-off id> <rewrite-multi id> --phoenix-url http://phoenix:6006
```

On chatbot runs it also prints a CITATIONS block: each question's status
(cited / **selection** = the labelled clause was in the sources and the model
cited another / retrieval / escalated) and the citations gained and lost. A
label change shows up there too, since each run is graded against its own
dataset's labels, so compare runs on the same dataset version.

Tier1 retrieves through `search_policies` since 2026-10-09, so it applies the
relevance floors as production does. Run it on the production profile (reranker
ON): with reranker and BM25 both off, the cosine floor judges `off` but not the
rewrite modes (their scores are RRF), and floor lifts would read as recoveries.
Tier1 runs from before that date skipped the floors.

Each mode's prompt is mirrored into Phoenix → Prompts as
`compliance-rewrite-prompt-<mode>` (read-only; edit `rag/query_rewrite.py`), and
the experiment metadata carries its `rewrite_prompt_version_id` and
`rewrite_prompt_sha12` — edit a prompt, rerun, and Phoenix diffs the two versions.

Decide on the RECOVERED / LOST lists, not the means. Stop rule: no mode that
recovers ≥ 2 of the 4 misses without losing a working question → rewriting is
not worth its latency on this corpus.

### Reranker-header comparison (design 2026-10-09, plan 2026-10-13)

`RERANKER_DOC_HEADER=true` makes the reranker score `Document | Section | Clause`
+ text instead of the bare text; the agent still sees the bare text. Take BOTH
arms the same day: the reranker's scores moved slightly when it restarted on
2026-10-13, so a baseline from before then is not a clean control.

```bash
for HDR in false true; do
  for TIER in tier1 chatbot; do
    docker compose -f docker-compose-remote.yml run --rm $EVAL \
      -e GIT_COMMIT=$(git -C /home/sa.ivanov/rag-eval describe --always --dirty) \
      -e RERANKER_DOC_HEADER=$HDR \
      --entrypoint python bot eval/run_experiment.py \
      --tier $TIER --dataset chatbot-test-v1 --name header-$HDR-$TIER --phoenix-url http://phoenix:6006
  done
done
```

Compare each tier's `false` against its `true` with `eval/compare_runs.py` (as
above), then read the chatbot answers of every question it lists as RECOVERED,
LOST, BETTER or WORSE. The experiment metadata carries `reranker_doc_header`,
and every `rerank` span carries `reranker.doc_header`. Stop rule: turn it on only
if tier1 recovers ≥ 1 and loses 0, and no chatbot answer reads worse.

`RERANKER_INSTRUCTION` is set in `.env`, not in the repo, so experiments record
it both verbatim (`reranker_instruction`) and by hash (`reranker_prompt_sha12`,
the instruction plus the backend's wrapper as sent); production spans carry
`identity.reranker_prompt_sha12` and `identity.reranker_doc_header`. Quote an
instruction that contains `;` or spaces: `-e "RERANKER_INSTRUCTION=…"`.

`--phoenix-url` takes the compose network name `phoenix` — the same instance you
reach at `172.20.1.10:6006` from outside. The `-e` overrides let one image
measure several configurations without an edit or a rebuild, which is how a
control run isolates one variable. `--no-trace` turns tracing off for a run.

To sweep the candidate count, either `-e RERANKER_CANDIDATES=40` or the
`--candidates 40` flag — they reach the same setting, so both apply to every
tier. It is the only candidate knob there is: it sizes the dense prefetch, the
sparse prefetch, and the fused limit together, so raising it actually widens the
pool rather than leaving it pinned by a per-branch cap.

**Step 1 is not optional.** The image bakes `config.py` and `rag/` at build time,
so mounting only `eval/` gives you the new harness running main's pipeline — a
green run that measured the wrong code. Mount all four, and assert something
version-specific before the GPU bill starts.

Traces land under **Datasets & Experiments → the dataset → the experiment → a
row's trace link**, never on the Projects page: Phoenix files task spans under
its own per-experiment project. See the gotcha table in `CLAUDE.md`.

### Policy-list replay (design 2026-12-09)

The list check (`POLICY_LIST_MODE`) is invisible to experiments, because eval never runs the
router. Its gate is `scripts/replay_list_check.py`, which runs the branch's check on:
- every message the router sent to search;
- the 92 eval questions;
- its own synthetic phrasings.

It prints what each catch would get. Topic lists ship off (`config.POLICY_LIST_TOPICS`), so a
topic verdict shows as a near miss and rule 4 counts only `where` and `all` asks; once they are
on, topic catches run the real search and show each listed policy's rerank score. Under each
source it also lists:
- **near misses:** messages the model gave a list kind that still get the normal answer, marked
  "under the floor" (a floor problem, not a prompt problem), "topic lists off" or "blank topic";
- **failed checks:** no verdict at all (a timeout or unparseable output, after one retry).
  Rules 1–4 count only when the line `failed checks in all: 0` appears; otherwise run step 2
  again. If the same message fails again, its error decides: a timeout points at the host (run
  again later); unparseable output is a prompt problem, handled like a failed rule.

It reads the whole classification history (`--limit N` caps it and says so). It's read-only and
never writes the messages anywhere. The pass rules
are in the design doc (`docs/superpowers/specs/2026-12-09-policy-list-design.md`, "Shipping"):
rules 1–4 gate the merge (step 2), and once topic lists are on, rule 5 gates switching on
(step 4), where `POLICY_LIST_TOPIC_MIN_SCORE` is tuned from the printed scores.

```bash
cd ~/rag
LIST="-v /home/sa.ivanov/rag-eval/config.py:/app/config.py \
      -v /home/sa.ivanov/rag-eval/rag:/app/rag \
      -v /home/sa.ivanov/rag-eval/scripts:/app/scripts"

# 1. Assert the branch's code is mounted: prints the list-check prompt hash.
docker compose -f docker-compose-remote.yml run --rm $LIST --entrypoint python bot \
  -c "from rag.run_identity import list_check_prompt_sha12; print(list_check_prompt_sha12())"

# 2. Replay.
docker compose -f docker-compose-remote.yml run --rm $LIST \
  -e QDRANT_COLLECTION=compliance_policies_v2 -e BM25_ENABLED=true \
  --entrypoint python bot scripts/replay_list_check.py
```

---

## Remote Stack (Spark @ 172.20.0.22)

For the production deployment, models run on Spark:
- Ollama (LLM + embedding) on port 11434
- Qdrant on port 6333
- vLLM (reranker) on port 8267

Switch via `.env`:

```
USE_REMOTE_OLLAMA=true
USE_REMOTE_QDRANT=true
EMBEDDING_SOURCE=ollama
OLLAMA_EMBEDDING_URL=http://172.20.0.22:11434
RERANKER_BACKEND=vllm-score
RERANKER_URL=http://172.20.0.22:8267
RERANKER_MODEL=Qwen/Qwen3-Reranker-4B
```

Re-ingest if embedding dimensions change. Verify connectivity to Spark before starting bot:

```bash
curl http://172.20.0.22:6333/collections
curl http://172.20.0.22:11434/api/tags
curl http://172.20.0.22:8267/v1/models
```

---

## Docker Deployment (Remote Bot Host)

For hosting the Teams bot on a separate machine that connects to Spark:

```bash
# On the bot host (Linux):
git clone <repo> compliance-bot && cd compliance-bot

# Copy a .env configured for remote stack (TEAMS_* + USE_REMOTE_*=true)
scp local:/path/to/.env .env

# Build & run. The code is baked into the image, so `git pull` alone deploys
# nothing -- always --build. GIT_COMMIT puts the commit in the startup banner.
GIT_COMMIT=$(git describe --always --dirty) docker compose -f docker-compose-remote.yml up -d --build
```

The first two banner lines say what is actually running: `Build: <commit>` — the
image's commit, which is not the checkout's until you rebuild — and
`LLM: <model> @ <digest>`. Set `LLM_MODEL_DIGEST` in `.env` to the digest you
have tested against and the banner warns when the tag on the model host has
moved; production's is `07d35212591f` (`qwen3.6:latest`, 2026-10-08). The check
runs at startup only, so a re-pull while the bot is running shows up at the
next restart.

The compose file runs:
- **bot** container (Python 3.12-slim) — code only, polls Graph API outbound
- **phoenix** container — observability, healthchecked

Volumes:
- **`./channels/teams/data` → `/app/channels/teams/data`** (bind mount — refresh token, bot state and the pre-2026-12-09 feedback files appear directly in the project folder so you can read them in your IDE)
- `phoenix_data` (named) → `/data` (traces)

`.env` is mounted via `env_file:`. Phoenix endpoint is overridden to `http://phoenix:6006/v1/traces` inside the compose network.

Logs: `docker compose -f docker-compose-remote.yml logs -f bot`

> **Ingestion is a one-time admin task** done before deploying. The bot image does not include `policies/` or `ingest/`.

### Single-poller handoff (local ↔ remote)

**Only one bot instance may run per Teams account.** Both poll the same Graph mailbox and share one **single-use refresh-token chain** — running two at once causes duplicate replies and corrupts the token chain.

When moving the bot between hosts (local testing → remote, or back), do this in order:

```bash
# 1. Stop the currently-running bot (frees the single-poller slot + lets it flush
#    the latest rotated token to disk).
#    Local:  Ctrl-C  (or  kill -INT <pid>)
#    Docker: docker compose -f docker-compose-remote.yml stop bot

# 2. Copy BOTH state files from the OLD host to the NEW host's channels/teams/data/:
#    - refresh_token.json : the *current* rotated token. The old host advanced the
#      chain while running, so the new host's stored token is stale and will fail auth.
#    - bot_state.json     : last_check + processed_messages, so the new host resumes
#      exactly where the old one stopped and re-answers NOTHING.
scp <old-host>:<repo>/channels/teams/data/refresh_token.json ./channels/teams/data/
scp <old-host>:<repo>/channels/teams/data/bot_state.json     ./channels/teams/data/

# 3. Start the bot on the new host.
```

**Why copy `bot_state.json`?** Each host keeps its own state. Start the new host with a stale or missing `bot_state.json` and it treats recent channel messages as new and re-answers them. The old host's file has `last_check ≈ now` and a `processed_messages` set listing what was already answered, so the handoff is silent.

**Backstop if you don't copy state:** `_load_state` clamps a stale `last_check` on startup — if it is older than `TEAMS_MAX_STATE_AGE_MINUTES` (default 60) it resets to `now − TEAMS_INITIAL_LOOKBACK_MINUTES` (default 5 min). That caps the worst case at re-answering the **last 5 minutes** of messages instead of the whole backlog. To re-answer *nothing* without copying state: either wait >5 min (no new messages) before starting, or set `TEAMS_INITIAL_LOOKBACK_MINUTES=0` for the handoff (answers only messages that arrive after startup).

### Watchdog alert

`scripts/watchdog.py` posts to a Teams chat when the bot's VM goes wrong, and again when it recovers. It was built after 2026-10-21..23, when ten kernel panics on the host, an 8-hour crash loop and a silent hang were each found by a person hours later. It uses only the standard library, so it runs on the VM's bare `python3` and on macOS's `/usr/bin/python3`. **It only reads; it never restarts, stops or prunes anything.**

**What it watches** (the problem key is in brackets):
- **On the VM, every 5 min from cron:**
  - containers `rag-bot-1` and `rag-phoenix-1`: restarted, down, unhealthy, missing (`restarts:`, `down:`, `unhealthy:`, `missing:`), or Docker itself not answering (`docker`);
  - the bot's poll heartbeat, the mtime of `bot_state.json`, older than 10 min (`heartbeat`);
  - the bot's log: tracing failed to start (`tracing-off`), Teams sign-in failing (`teams-auth`), users got "service temporarily unavailable" (`event:unavailable`), the answer worker died (`event:worker`), Teams unreachable on most polls (`graph`);
  - the backends on the GPU host, through `--probe` (`probe:<name>`);
  - a reboot (`event:reboot`) and a new folder in `/var/crash`, which kdump leaves after every kernel panic (`event:crash`);
  - process crashes in the kernel log, if it is readable (`host-faults`); disk at least 90% full (`disk`); under 10% memory available (`memory`);
  - the Teams app's Azure client secret, from the `# Expires: YYYY-MM-DD` line in `~/rag/.env` (Step 10): 7 days or fewer left (`secret:expiring`), already expired (`secret:expired`). Only that date is read from `.env`.
- **From the laptop, every 5 min from launchd (`--outside`):** the VM doesn't answer SSH or hangs (`outside:ssh`), the VM's watchdog hasn't completed a run for 15 min (`outside:watchdog`), the bot stopped polling (`outside:heartbeat`), Phoenix doesn't answer (`outside:phoenix`). If the laptop can't reach the GPU host either, it's off the office network and the run is skipped silently.

**How alerts behave:**
- One card when a problem appears, a reminder every 4 h while it lasts, and one recovery when it clears.
- Probes, Graph failures and everything seen from outside must appear on two runs in a row first.
- A failed send is retried on the next run. A run that crashes posts "the watchdog run itself failed" (once per 4 h) and "runs again" when it recovers.
- Held-back problems are printed to the log with "(held back until it repeats on the next run)", so a `--dry-run` shows them too.
- A deploy can produce one alert and its recovery; that is expected.
- **The 07:05 UTC weekday summary is the proof it's alive:** no card on a weekday morning means something in the chain is broken.
- The summary always has a "Teams client secret" line: its expiry date and days left, ⚠️ from 30 days, or "expiry date not recorded" if `.env` has no dated `# Expires:` line.
- It also shows each container's memory against its limit (what `docker stats` shows; ⚠️ from 75 %), the questions of the last 24 h — 72 h on Mondays, so the weekend counts once — by result (answered, no policy found, policy lists, other replies, ⚠️ unavailable, ⚠️ failed), and the typical and slowest answer time, queue included. The questions are read from Phoenix on the VM (`localhost:6006`, project `compliance-bot`), and only their results and times: never their text or who asked. If Phoenix does not answer, that line says so and the rest of the summary is sent. Summary only: none of these numbers sends an alert of its own.

**Where things live:**

| | VM | Laptop |
|---|---|---|
| Webhook URL (a secret, mode 600) | `~/.config/compliance-bot/watchdog-webhook-url` | the same path |
| State | `~/.local/state/compliance-bot-watchdog.json` | `~/.local/state/compliance-bot-watchdog-outside.json` |
| Log | `~/.local/state/compliance-bot-watchdog.log` | `~/.local/state/compliance-bot-watchdog-outside.log` |
| Schedule | crontab | `~/Library/LaunchAgents/com.compliance-bot.watchdog.plist` |

**Install on the VM** (`~/rag`), one command at a time:

```bash
# 1. Pre-check: Python 3.8+, your groups, /var/crash listable, the three probe targets
python3 --version; id -nG; ls /var/crash | head -3; grep -E '^(OLLAMA_REMOTE_URL|QDRANT_REMOTE_URL|RERANKER_URL)=' ~/rag/.env
# 2. Optional, a change to the shared VM: let the watchdog read the kernel log
#    (only if `id -nG` shows neither adm nor systemd-journal; takes effect after re-login / cron restart)
sudo usermod -aG systemd-journal $USER
# 3. In Teams: Apps → Workflows → Create → search "webhook" → "Send webhook alerts from anyone to Teams"
#    → conversation type "Myself privately" (a private chat with Workflows that only you see) → copy the URL.
#    Not "…to a chat" (group chats only) nor "…from people in your org" (rejects the watchdog's unsigned posts).
# 4. Store the URL (paste it, Enter, Ctrl-D), so it never lands in shell history
mkdir -p ~/.config/compliance-bot ~/.local/state && install -m 600 /dev/null ~/.config/compliance-bot/watchdog-webhook-url && cat > ~/.config/compliance-bot/watchdog-webhook-url
# 5. The client secret's expiry date (Azure portal → App registrations → the bot's app → Certificates & secrets
#    → the secret in use → Expires). Also on every rotation. Remove any old '# Expires:' line, then add the new one;
#    the leading \n keeps it off the last KEY=value if .env doesn't end in a newline. Plain printf: a `{ ...; } >> file`
#    group leaks VS Code terminal markers into the file.
sed -i '/^#[[:space:]]*Expires:/d' ~/rag/.env
printf '\n%s\n' '# Expires: YYYY-MM-DD' >> ~/rag/.env
cd ~/rag && docker compose -f docker-compose-remote.yml config -q && echo ".env OK"
# 5b. A test card
cd ~/rag && git pull && python3 scripts/watchdog.py --test
# 5c. Read the date back (prints only the summary's secret line): it must show the date, not "not recorded"
python3 scripts/watchdog.py --daily --dry-run | grep 'client secret'
# 6. End-to-end on throwaway state: one "does not exist" card, then nothing (deduplicated), then a recovery
python3 scripts/watchdog.py --containers rag-bot-1,watchdog-test-missing --state /tmp/wd-e2e.json; python3 scripts/watchdog.py --containers rag-bot-1,watchdog-test-missing --state /tmp/wd-e2e.json
python3 scripts/watchdog.py --containers rag-bot-1 --state /tmp/wd-e2e.json; rm /tmp/wd-e2e.json
# 7. Probes: the dry run must print nothing — a "(held back …) <name> is not answering" line means that URL or path is wrong
python3 scripts/watchdog.py --dry-run --probe ollama=<OLLAMA_REMOTE_URL>/api/version --probe qdrant=<QDRANT_REMOTE_URL>/readyz --probe reranker=<RERANKER_URL>/health
# 8. Cron, keeping the existing lines (@reboot, legal-plugin's pg_dump): copy, append, install, show.
#    Through files, one simple command per redirect (a ( ... ) group can carry VS Code terminal markers).
#    ~/crontab.before is the undo: crontab ~/crontab.before
#    The log folder first: without it cron's `>> ...log` fails before the watchdog starts, and MAILTO="" hides it.
mkdir -p ~/.local/state
crontab -l > ~/crontab.before; cp ~/crontab.before ~/crontab.new
printf '%s\n' '*/5 * * * * cd $HOME/rag && /usr/bin/python3 scripts/watchdog.py --probe ollama=<OLLAMA_REMOTE_URL>/api/version --probe qdrant=<QDRANT_REMOTE_URL>/readyz --probe reranker=<RERANKER_URL>/health >> $HOME/.local/state/compliance-bot-watchdog.log 2>&1' '5 7 * * 1-5 cd $HOME/rag && /usr/bin/python3 scripts/watchdog.py --daily >> $HOME/.local/state/compliance-bot-watchdog.log 2>&1' >> ~/crontab.new
crontab ~/crontab.new && crontab -l && rm ~/crontab.new
# 9. Apply the 2g memory caps (recreates the two containers, no build); both must print 2147483648
docker compose -f docker-compose-remote.yml up -d && docker inspect -f '{{.Name}} {{.HostConfig.Memory}}' rag-bot-1 rag-phoenix-1
docker compose -f docker-compose-remote.yml logs --since 2m bot | grep -E "Tracing Details|Failed to initialize|Build:"
```

**Install on the laptop.** The copy lives outside the repo, so a branch checkout can never remove it from under launchd:

```bash
# 10. Copy the script and store the webhook URL (paste, Enter, Ctrl-D)
cd ~/projects/compliance-bot && git checkout main && git pull && mkdir -p ~/.local/bin ~/.local/state ~/.config/compliance-bot && cp scripts/watchdog.py ~/.local/bin/compliance-bot-watchdog.py && install -m 600 /dev/null ~/.config/compliance-bot/watchdog-webhook-url && cat > ~/.config/compliance-bot/watchdog-webhook-url
# 11. Dry run against the real VM, once the VM cron has run: no lines at all, exit=0 (a "held back" line names what is wrong)
/usr/bin/python3 ~/.local/bin/compliance-bot-watchdog.py --outside sa.ivanov@172.20.1.10 --dry-run; echo "exit=$?"
# 12. launchd every 5 min (the plist is written by plistlib, no heredoc), then load and start it
/usr/bin/python3 -c "import plistlib, os; h = os.path.expanduser('~'); log = h + '/.local/state/compliance-bot-watchdog-outside.log'; plistlib.dump({'Label': 'com.compliance-bot.watchdog', 'ProgramArguments': ['/usr/bin/python3', h + '/.local/bin/compliance-bot-watchdog.py', '--outside', 'sa.ivanov@172.20.1.10'], 'StartInterval': 300, 'StandardOutPath': log, 'StandardErrorPath': log}, open(h + '/Library/LaunchAgents/com.compliance-bot.watchdog.plist', 'wb'))" && plutil -lint ~/Library/LaunchAgents/com.compliance-bot.watchdog.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.compliance-bot.watchdog.plist && launchctl kickstart gui/$(id -u)/com.compliance-bot.watchdog
#     While in the office: exit code 0, and the log must NOT say "office network not reachable" (see below)
launchctl print gui/$(id -u)/com.compliance-bot.watchdog | grep -E 'last exit code'; cat ~/.local/state/compliance-bot-watchdog-outside.log
# 13. End-to-end on throwaway state, with a non-existent VM: silent first run, then a notification + a card
/usr/bin/python3 ~/.local/bin/compliance-bot-watchdog.py --outside sa.ivanov@172.20.1.250 --state /tmp/wdo.json; /usr/bin/python3 ~/.local/bin/compliance-bot-watchdog.py --outside sa.ivanov@172.20.1.250 --state /tmp/wdo.json; rm /tmp/wdo.json
```

If the launchd log says "office network not reachable" while you are in the office, macOS is blocking the background job from the local network (System Settings → Privacy & Security → Local Network): allow it, or the outside check is silently off. If SSH fails under launchd but worked in step 11, the key isn't available to background jobs: run `ssh-add --apple-use-keychain ~/.ssh/<key>` and kickstart again. **After updating the script on `main`, repeat the `cp` in step 10;** launchd runs the copy.

---

## Quick-Start (All Steps Combined)

```bash
# 1. Setup
cp .env.example .env
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Infrastructure
docker compose up -d
ollama pull qwen2.5:32b-instruct-q8_0

# 3. Reranker (separate terminal, optional)
llama-server -hf Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp:Q8_0 \
  --reranking --pooling rank --embedding --port 8081

# 4. Documents + ingest
cp /path/to/policies/*.docx policies/
PYTHONPATH=. python scripts/ingest_all.py --folder ./policies

# 5. Test
PYTHONPATH=. python scripts/test_query.py -q "What is the policy on annual leave?"

# 6. View traces
open http://localhost:6006

# 7. Run Teams bot (after filling in TEAMS_* in .env)
PYTHONPATH=. python scripts/start_teams_bot.py
```

---

## Troubleshooting

### Reranker scores compressed (0.5-0.9 range)

Likely vLLM with default `/v1/rerank` not applying the Qwen3 chat template. Set `RERANKER_BACKEND=vllm` — our reranker module wraps query/documents with `<|im_start|>` + `<Document>:` + think suffix. Score discrimination should jump to 0.99 vs 0.0003.

### `OpenAILike` agent emits ReAct JSON instead of calling tools

In `rag/agent.py:get_llm()`, ensure `is_function_calling_model=True` for `OpenAILike`. Do NOT use `response_format={"type":"json_object"}` — it conflicts with tool calling.

### Teams bot can't load refresh token

Bot prefers `channels/teams/data/refresh_token.json` (rotated copy) over `.env` (initial seed). On first run with no file, it falls back to `TEAMS_REFRESH_TOKEN` from `.env`. After the first refresh, the file takes over.

### Docker bot can't reach Phoenix

Ensure compose overrides `PHOENIX_ENDPOINT=http://phoenix:6006/v1/traces` (already in `docker-compose-remote.yml`). Inside the bot container, `localhost:6006` is the bot itself.

### Embedding dim mismatch on re-ingestion

Different models produce different vector sizes (nemotron 2048, gemma 768, qwen3-embedding 4096). Delete the collection first:

```bash
python -c "from qdrant_client import QdrantClient; QdrantClient('http://localhost:6333').delete_collection('compliance_policies')"
```

Update `QDRANT_VECTOR_DIM` in `.env` and re-ingest.

### `\n` in env vars sent literally

`.env` stores `\n` as two chars. The reranker (`_build_query`) and Ollama embedding (`_ollama_embed`) convert `\\n` → `\n` at runtime. If you write a new place that reads `EMBEDDING_QUERY_PREFIX` or `RERANKER_QUERY_TEMPLATE` with `\n`, do the same conversion.

### Eval logs show stale results / `'results'` KeyError

`eval/agent_wrapper.py:_logged_search_policies` uses `import rag.tools.search_policies as sp` then reads `sp._last_search_results`. Don't switch to `from ... import _last_search_results` — that captures a stale reference.

### Phoenix UI not loading / no traces

```bash
docker compose ps phoenix
docker compose logs phoenix
grep PHOENIX .env
```

### Qdrant collection missing

```bash
PYTHONPATH=. python scripts/ingest_all.py --folder ./policies
```

### Python 3.14 / Pydantic errors

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

---

## Configuration Reference

All settings live in `.env`. See `config.py` for full schema. Notable groups:

### LLM & Backend
`LLM_BACKEND`, `LLM_MODEL`, `OPENAI_MODEL`, `OPENAI_API_BASE`, `OPENAI_API_KEY`, `LLM_TEMPERATURE`, `USE_REMOTE_OLLAMA`, `OLLAMA_BASE_URL`, `OLLAMA_REMOTE_URL`, `LLM_REQUEST_TIMEOUT`, `LLM_REMOTE_REQUEST_TIMEOUT`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_NUM_CTX`

### Embeddings
`EMBEDDING_SOURCE`, `EMBEDDING_MODEL`, `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_PASSAGE_PREFIX`, `OLLAMA_EMBEDDING_URL`, `HF_TOKEN`

### Vector Store
`USE_REMOTE_QDRANT`, `QDRANT_URL`, `QDRANT_REMOTE_URL`, `QDRANT_COLLECTION`, `QDRANT_VECTOR_DIM`

### Search & Reranker
`MIN_CONFIDENCE_SCORE`, `BM25_ENABLED`, `RERANKER_ENABLED`, `RERANKER_BACKEND`, `RERANKER_URL`, `RERANKER_MODEL`, `RERANKER_TOP_N`, `RERANKER_CANDIDATES`, `RERANKER_INSTRUCTION`, `RERANKER_QUERY_TEMPLATE`

### Agent
`AGENT_TIMEOUT`

### Teams Bot
`TEAMS_TENANT_ID`, `TEAMS_CLIENT_ID`, `TEAMS_CLIENT_SECRET`, `TEAMS_REFRESH_TOKEN`, `TEAMS_POLL_INTERVAL`

### Observability
`PHOENIX_ENABLED`, `PHOENIX_ENDPOINT`, `PHOENIX_PROJECT_NAME`

---

## Testing

Tier-A unit tests (pure logic, no services), an offline poll-loop soak under
`tests/load/`, plus an auto-skipping corpus layer.

`tests/load/` drives the real `process_new_messages` against a fake Graph (30
chats, paging, injected timeouts and cyclic `@odata.nextLink`) on a simulated
clock, so a 65-minute watermark hold runs in milliseconds. It never touches
Microsoft Graph, the Spark box, the real `bot_state.json` or the refresh token
— a fixture makes `requests`/`httpx` raise, so that isolation is proven rather
than assumed. It runs in the default suite (~0.3s) and asserts the invariants
that matter: no message answered twice, none lost, `last_check` monotonic,
exactly one worker thread.

```bash
pip install -r requirements-dev.txt

# Unit tests only — fast, no policy docs needed (CI-safe)
PYTHONPATH=. pytest -m "not corpus" -q

# Everything, including corpus parsing/numbering (needs local policies/*.docx)
PYTHONPATH=. pytest -q

# Parsing-coverage report over the local corpus
PYTHONPATH=. python scripts/parse_coverage.py
```

The `corpus` tests require the gitignored `policies/*.docx` and **auto-skip**
when they're absent (e.g. on CI or a fresh checkout).

The `live_llm` tests (`tests/live/`) send real messages to the router model and
are **opt-in**: without `LIVE_LLM=1` they skip without any network call, whatever
`-m` you pass. They call whatever LLM `.env` points at — with
`USE_REMOTE_OLLAMA=true` that is the shared Spark host, so run them only on purpose:

```bash
LIVE_LLM=1 PYTHONPATH=. pytest -m live_llm
```

### Manual: transient-infra resilience

Confirm a down backend yields a clean "unavailable" notice (not an escalation,
no raw error). Requires the local env; points embeddings at a dead port:

```bash
PYTHONPATH=. python -c "
from config import settings
settings.phoenix_enabled=False; settings.bm25_enabled=False
settings.ollama_embedding_url='http://127.0.0.1:1'
import channels.teams.bot as bot
print(bot._run_rag('remote access policy'))   # -> {'status': 'unavailable'}
"
```

And the LLM-backend-down path (leave embeddings/Qdrant up, kill only the LLM):

```bash
PYTHONPATH=. python -c "
from config import settings
settings.phoenix_enabled=False; settings.use_remote_ollama=False
settings.ollama_base_url='http://127.0.0.1:1'
import channels.teams.bot as bot
print(bot._run_rag('remote access policy'))   # -> {'status': 'unavailable'}
"
```

With Phoenix running, the event appears as an `infra_unavailable` span
(attributes: `failed_component`, `error_type`, `retries_attempted`).

---

## Project Status

### Completed
- DOCX ingestion with structure-aware chunking + cross-numId numbering fix
- Hybrid search + reranker (`/v1/rerank`, supports llama-server and vLLM with model-specific templates)
- Dual LLM backend (Ollama + OpenAI-compatible)
- Agentic RAG (LlamaIndex AgentWorkflow + structured `ComplianceAnswer` JSON with `source_number`)
- Microsoft Teams bot
- Phoenix observability with infra metadata in experiments
- Eval system with `match_mode='any'` for multi-citation
- Remote stack support (Spark)
- Docker images & remote-host compose

### Not Yet Implemented
- Email escalation notifications
- React frontend
- Tier 3 escalation evaluators
- pytest test suite
