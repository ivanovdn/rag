# Policy-list questions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Employees who ask for the policies themselves (where they are, all of them, or the ones on a topic) get a reply built in code: the link and the policy names. It sits behind `POLICY_LIST_MODE`, whose default keeps today's behaviour exactly.

**Architecture:**
- **The check:** a second temperature-0 check (`rag/policy_list.py`) runs after the unchanged router. It runs only on `in_scope` messages, and only when `POLICY_LIST_MODE` is `watch` or `on`.
- **The reply:** built from the collection's titles (grouped by `rag/policy_catalog.py`) or from the normal search's reranked candidates (`topic_policies`), rendered in `channels/teams/renderer.py`, and sent by `TeamsBot._answer`.
- **`watch` mode** builds and records the reply but still sends today's.
- **The replay:** a read-only script previews the check on Phoenix history and the eval datasets before the merge.

**Tech Stack:** Python 3, pydantic / pydantic-settings, the LlamaIndex Ollama client via `rag.agent.get_llm`, Qdrant via `search_policies`, OpenTelemetry → Phoenix, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-policy-list-design.md`

## Global Constraints

- **The LLM call:**
  - temperature 0 (`get_llm` already sets it);
  - never cache the LLM client: call `get_llm(...)` inside every check;
  - the list-check call is a plain `llm.chat(messages)`, with no JSON mode, structured output or tools (constrained decoding is one of the five conditions of the Ollama crash).
- **Exactly one worker.** The topic search relies on `search_policies`' module globals under the same contract: `import rag.tools.search_policies as sp` and read `sp._last_search_results`, never a from-import of the global.
- **No new dependencies.** Use stdlib `html.escape` for escaping.
- **Imports at module top.** The one exception is `channels/teams/bot.py`, which imports `rag.*` inside functions (observability-first), as it already does.
- **The list check's prompt examples are synthetic:**
  - no real message and no eval question appears in it;
  - none of the replay's synthetic phrasings appears in it (a Task 7 test checks this).
- **`POLICY_LIST_MODE` defaults to `off`,** and with it off `_answer` behaves exactly as today (Task 6 tests).
- **Tests are hermetic:**
  - no network and no Spark (172.20.0.22);
  - the LLM, Qdrant and Graph are mocked the way the existing tests do it.
- **Teams HTML:** only `<p> <b> <i> <ul>/<li> <br> <a href>`, and every inserted value is escaped.
- **CLAUDE.md is at 150 lines and must stay at 150 or fewer.**
- **Every commit message** ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Suite:** `.venv/bin/python -m pytest -p no:warnings -q`. The baseline on `main` (da3e2b6) is 775 passed, 1 skipped.

## Review Focus

1. **The reranker falls back during a topic search,** so no candidate has a score. The policies must still be listed, not "no policies on that topic". Tested in Task 4: `test_the_floor_is_ignored_when_the_reranker_did_not_score`.
2. **A title, topic or URL carries markup** (`&`, `<script>`, quotes) or the topic is very long. It must be escaped and shortened. Tested in Task 5: the escaping and shortening tests.
3. **Building a reply fails** (Qdrant down while reading titles) in `watch` or `on` mode. The user must get the normal answer, and the error must be recorded. Tested in Task 6: `test_a_failed_build_answers_normally_and_records_the_error`.
4. **A developer's `.env` sets `POLICY_LIST_MODE=on`.** Unit tests must still never reach the LLM. Tested in Task 1: `test_unit_tests_run_with_the_list_check_off`, run with the variable set.
5. **The catalog drifts from the collection:**
   - an ingested policy the catalog doesn't know is listed under "Other policies", not dropped;
   - a catalog entry with no document is not listed.

   Tested in Task 2: the catalog tests and the corpus drift test.

## Files

| File | Change |
|---|---|
| `config.py`, `.env.example`, `tests/unit/conftest.py` | four settings, the `policy_list_runs` predicate, startup warnings, unit-test pin (Task 1) |
| `rag/policy_catalog.py` | new: topic groups, display names, grouping (Task 2) |
| `rag/policy_list.py` | new: the list check (Task 3) and `topic_policies` (Task 4) |
| `rag/run_identity.py` | `list_check_prompt_sha12()` (Task 3) |
| `rag/tools/search_policies.py`, `rag/search_first.py` | optional `rerank_top_n`; a `reranked` flag on each result (Task 4) |
| `channels/teams/renderer.py` | four list replies (Task 5) |
| `rag/observability.py`, `channels/teams/bot.py` | `record_list_check`; the `_answer` hook (Task 6) |
| `CLAUDE.md`, `docs/router-guide.md` | the feature, in place (Task 6) |
| `scripts/replay_list_check.py`, `SETUP.md` | the replay gate (Task 7) |

---

### Task 1: Settings, startup warnings, unit-test isolation

**Files:**
- Modify: `config.py`. In the Router block after `router_confidence_floor` (~line 233), add three fields and a predicate. In `_INERT_WHEN` (~line 401), add three entries.
- Modify: `.env.example`, after the Router block (~line 77).
- Modify: `tests/unit/conftest.py` (`_no_network_hops_by_default`).
- Create: `tests/unit/test_policy_list_config.py`.

**Interfaces:**
- Produces:
  - `settings.policy_list_mode: Literal["off", "watch", "on"]`, default `"off"`;
  - `settings.policy_list_confidence_floor: float`, default `0.8`;
  - `settings.policies_page_url: str`, default `""`;
  - `settings.policy_list_topic_min_score: float`, default `0.2`. This is the topic lists' own floor, separate from `reranker_min_score` so tuning lists never moves answers;
  - the property `Settings.policy_list_runs -> bool`, which is `router_enabled and policy_list_mode != "off"`. It's the one predicate both `_INERT_WHEN` and `bot.py` read, per CLAUDE.md's "do not re-derive inline".

- [ ] **Step 0: Branch, and commit the design docs**

  Create the branch in place: the spec and this plan are untracked in the main working tree, and a new worktree wouldn't have them.

```bash
git checkout -b feat/policy-list main
git add docs/superpowers/specs/2026-12-09-policy-list-design.md docs/superpowers/plans/2026-12-09-policy-list.md
git commit -m "docs: policy-list questions — design and plan"
```

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_policy_list_config.py`

```python
import pytest
from pydantic import ValidationError

import config
from config import Settings, inert_env_keys


def test_the_list_check_is_off_by_default():
    cfg = Settings(_env_file=None)
    assert (cfg.policy_list_mode, cfg.policy_list_confidence_floor, cfg.policies_page_url,
            cfg.policy_list_topic_min_score) == ("off", 0.8, "", 0.2)
    assert cfg.policy_list_runs is False


def test_a_mode_other_than_off_watch_or_on_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, policy_list_mode="maybe")


@pytest.mark.parametrize("mode", ["watch", "on"])
def test_the_list_check_runs_in_watch_and_on(mode):
    assert Settings(_env_file=None, policy_list_mode=mode).policy_list_runs is True


def test_the_router_kill_switch_turns_the_list_check_off_too():
    assert Settings(_env_file=None, policy_list_mode="on", router_enabled=False).policy_list_runs is False


@pytest.mark.parametrize("key", ["POLICY_LIST_CONFIDENCE_FLOOR", "POLICIES_PAGE_URL", "POLICY_LIST_TOPIC_MIN_SCORE"])
def test_list_settings_are_named_while_the_check_is_off(key):
    cfg = Settings(_env_file=None, reranker_enabled=True)
    reported = inert_env_keys(cfg, env_text=f"{key}=x\n", environ={})
    assert any(key in r for r in reported), reported


@pytest.mark.parametrize("key", ["POLICY_LIST_MODE", "POLICY_LIST_CONFIDENCE_FLOOR", "POLICIES_PAGE_URL",
                                 "POLICY_LIST_TOPIC_MIN_SCORE"])
def test_list_settings_are_named_while_the_router_is_off(key):
    cfg = Settings(_env_file=None, router_enabled=False, policy_list_mode="on", reranker_enabled=True)
    reported = inert_env_keys(cfg, env_text=f"{key}=x\n", environ={})
    assert any(key in r for r in reported), reported


def test_the_topic_floor_is_named_while_the_reranker_is_off():
    cfg = Settings(_env_file=None, policy_list_mode="on", reranker_enabled=False)
    reported = inert_env_keys(cfg, env_text="POLICY_LIST_TOPIC_MIN_SCORE=0.5\n", environ={})
    assert any("POLICY_LIST_TOPIC_MIN_SCORE" in r for r in reported), reported


def test_list_settings_are_left_alone_while_the_check_runs():
    cfg = Settings(_env_file=None, policy_list_mode="watch", reranker_enabled=True)
    text = ("POLICY_LIST_MODE=watch\nPOLICY_LIST_CONFIDENCE_FLOOR=0.8\n"
            "POLICIES_PAGE_URL=https://example.test/p\nPOLICY_LIST_TOPIC_MIN_SCORE=0.5\n")
    assert inert_env_keys(cfg, env_text=text, environ={}) == []


def test_unit_tests_run_with_the_list_check_off():
    """A developer .env with POLICY_LIST_MODE=on must not send unit tests to the LLM."""
    assert config.settings.policy_list_mode == "off"
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_policy_list_config.py -p no:warnings -q`
  Expected: FAIL. `Settings` has no `policy_list_mode` (AttributeError), and `extra="ignore"` swallows the unknown keyword.

- [ ] **Step 3: Implement the settings, the predicate and the four `_INERT_WHEN` entries in `config.py`**

  The reasons, verbatim:
  - **`POLICY_LIST_TOPIC_MIN_SCORE`**, inert when `not s.policy_list_runs or not s.reranker_enabled`: `"it is the lowest rerank score a topic list keeps, and either the list check does not run (POLICY_LIST_MODE is off, or ROUTER_ENABLED is off) or RERANKER_ENABLED is off, so there are no scores."`
  - **`POLICY_LIST_MODE`**, inert when `not s.router_enabled`: `"the list check runs only on messages the router classified, and ROUTER_ENABLED is off."`
  - **`POLICY_LIST_CONFIDENCE_FLOOR`**, inert when `not s.policy_list_runs`: `"it is the list check's confidence floor, and the list check does not run (POLICY_LIST_MODE is off, or ROUTER_ENABLED is off)."`
  - **`POLICIES_PAGE_URL`**, inert when `not s.policy_list_runs`: `"it is the link in policy-list replies, and the list check does not run (POLICY_LIST_MODE is off, or ROUTER_ENABLED is off)."`

  Give `policy_list_runs` a docstring saying the check needs the router's `in_scope` decision, so `ROUTER_ENABLED=false` turns it off too.

- [ ] **Step 4: Watch the isolation test fail with the variable set**

  Run: `POLICY_LIST_MODE=on .venv/bin/python -m pytest tests/unit/test_policy_list_config.py -p no:warnings -q`
  Expected: five failures, every one of them reading the variable that nothing removes yet:
  - `test_unit_tests_run_with_the_list_check_off` (`'on' == 'off'`);
  - `test_the_list_check_is_off_by_default`;
  - the three cases of `test_list_settings_are_named_while_the_check_is_off`.

  Every test that passes its mode explicitly passes.

- [ ] **Step 5: Pin the mode in `tests/unit/conftest.py`**

  In `_no_network_hops_by_default`, add `monkeypatch.delenv("POLICY_LIST_MODE", raising=False)` and `monkeypatch.setattr(config.settings, "policy_list_mode", "off")`. Extend the docstring: the list check is a network hop too, and a test that wants it sets it itself.

- [ ] **Step 6: Add the block to `.env.example`, after `ROUTER_CONFIDENCE_FLOOR=0.6`** (verbatim)

```
# Policy-list questions (docs/superpowers/specs/2026-12-09-policy-list-design.md).
# A second check after the router, on policy questions only: "where are the policies?",
# "which policies do you have?" and "which policies cover X?" get a reply built from the
# policy titles instead of quoted clauses. Needs ROUTER_ENABLED=true.
# off: never runs (today's behaviour) | watch: builds and records the reply, users still
# get today's | on: sends it.
POLICY_LIST_MODE=off
# POLICY_LIST_CONFIDENCE_FLOOR=0.8   (uncomment with POLICY_LIST_MODE on; set while off, it is reported inert at startup)
# The page where the policies are published. Blank = no link line, and "where are the
# policies?" gets today's reply. Not POLICY_BASE_URL above: that one is ingest-only.
# POLICIES_PAGE_URL=
# Lowest rerank score for a policy to be listed in a "which policies cover X?" reply.
# Separate from RERANKER_MIN_SCORE so tuning lists never moves answers. Tune it from
# scripts/replay_list_check.py before switching on.
# POLICY_LIST_TOPIC_MIN_SCORE=0.2   (uncomment with POLICY_LIST_MODE on; inert while off, or with the reranker off)
```

  **Ruling:** `POLICY_LIST_TOPIC_MIN_SCORE` is not added to `FLOORS` in `tests/unit/test_env_example_floors.py`. That test requires an uncommented `.env.example` line, and the list keys stay commented while the feature is off, as `QUERY_REWRITE_TIMEOUT` does. If a key were uncommented in the template, every copy of it would warn "inert" at startup.

- [ ] **Step 7: Run the tests with and without the variable, then the suite**

  Run: `POLICY_LIST_MODE=on .venv/bin/python -m pytest tests/unit/test_policy_list_config.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass, including `tests/unit/test_dead_config.py`, whose `unknown_env_keys` test must still be quiet about the new keys.

- [ ] **Step 8: Commit**

```bash
git add config.py .env.example tests/unit/conftest.py tests/unit/test_policy_list_config.py
git commit -m "feat(config): POLICY_LIST_MODE, its floors and the policies page URL — off by default"
```

---

### Task 2: Policy catalog

**Files:**
- Create: `rag/policy_catalog.py`
- Create: `tests/unit/test_policy_catalog.py`
- Create: `tests/docs/test_policy_catalog_corpus.py`

**Interfaces:**
- Produces:
  - `POLICY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...]`: group name, then policy file names (`.docx` stems);
  - `OTHER_GROUP = "Other policies"`;
  - `display_name(title: str) -> str`: the catalog's casing when `title` matches an entry, otherwise `title`, in both cases without a trailing `[...]` tag;
  - `group_titles(titles: Iterable[str]) -> list[tuple[str, list[str]]]`, which follows these rules:
    - groups and the names in them come in catalog order;
    - a group with no title present is left out;
    - titles the catalog doesn't know go last, sorted, under `OTHER_GROUP`;
    - each unknown title is logged once per process (WARNING, logger `rag.policy_catalog`), tracked in a module-level `_reported_unknown: set[str]`;
    - a title is listed once, whatever its case.

  Matching: compare `s.replace("_", " ").casefold()` on both sides. Ingest stores `stem.replace("_", " ").title()`, so `(AI)` arrives as `(Ai)`. Tag stripping: remove a trailing `\s*\[[^\]]*\]\s*$`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_policy_catalog.py`

```python
import logging

import rag.policy_catalog as pc
from rag.policy_catalog import OTHER_GROUP, POLICY_GROUPS, display_name, group_titles


def test_display_name_uses_the_catalog_casing_without_the_tag():
    assert display_name("Artificial Intelligence (Ai) Usage Policy [Internal]") == "Artificial Intelligence (AI) Usage Policy"
    assert display_name("Code Of Ethics & Conduct [Public]") == "Code of Ethics & Conduct"


def test_display_name_of_an_unknown_title_drops_only_the_tag():
    assert display_name("Travel Policy [Internal]") == "Travel Policy"
    assert display_name("Travel Policy") == "Travel Policy"


def test_groups_follow_catalog_order_and_absent_groups_are_left_out():
    titles = ["Password Policy [Internal]", "Code Of Ethics & Conduct [Public]", "Backup Policy [Internal]"]
    assert group_titles(titles) == [
        ("IT and security", ["Backup Policy", "Password Policy"]),
        ("Ethics, conduct and reporting concerns", ["Code of Ethics & Conduct"]),
    ]


def test_an_unknown_title_is_listed_under_other_policies_and_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(pc, "_reported_unknown", set())
    with caplog.at_level(logging.WARNING, logger="rag.policy_catalog"):
        group_titles(["Travel Policy [Internal]"])
        groups = group_titles(["Travel Policy [Internal]", "Backup Policy [Internal]"])
    assert groups == [("IT and security", ["Backup Policy"]), (OTHER_GROUP, ["Travel Policy"])]
    assert sum("Travel Policy" in r.getMessage() for r in caplog.records) == 1


def test_a_title_is_listed_once_whatever_its_case():
    assert group_titles(["Backup Policy [Internal]", "backup policy [internal]"]) == [("IT and security", ["Backup Policy"])]


def test_no_titles_give_no_groups():
    assert group_titles([]) == []


def test_the_catalog_lists_each_policy_once_and_has_no_empty_group():
    keys = [s.casefold() for _, members in POLICY_GROUPS for s in members]
    assert len(keys) == len(set(keys))
    assert all(members for _, members in POLICY_GROUPS)
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_policy_catalog.py -p no:warnings -q`
  Expected: FAIL with `ModuleNotFoundError: No module named 'rag.policy_catalog'`.

- [ ] **Step 3: Implement `rag/policy_catalog.py`**

  The module docstring says:
  - the groups are a draft for the owner or Compliance to review (spec 2026-12-09);
  - `tests/docs/test_policy_catalog_corpus.py` fails when a policy file is added without an entry.

  `POLICY_GROUPS` (verbatim; these are the 52 file names in `policies/`):

```python
POLICY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Using devices, information and AI", (
        "Acceptable Use Policy [Internal]",
        "Artificial Intelligence (AI) Usage Policy [Internal]",
        "Clear Desk and Clear Screen Policy [Internal]",
        "Disposal and Destruction Policy [Internal]",
        "Document Management Procedure [Internal]",
        "Information Classification Policy [Internal]",
        "Information Transfer Policy [Internal]",
        "Mobile Device and Teleworking Policy [Internal]",
        "Physical Security and Visitors Policy [Internal]",
    )),
    ("IT and security", (
        "Access Management Policy [Internal]",
        "Asset Control Policy [Internal]",
        "Backup Policy [Internal]",
        "Change Management Policy [Internal]",
        "Default Workstation Configuration Standard [Internal]",
        "Encryption Policy [Internal]",
        "External Host Access Policy [Internal]",
        "Information Security and Privacy Policy [Internal]",
        "Logging and Monitoring Policy [Internal]",
        "Open Source (FOSS) Usage Policy [Internal]",
        "Password Policy [Internal]",
        "Patch Management Policy [Internal]",
        "Secure Development Policy [Internal]",
        "Threat Intelligence Policy [Internal]",
        "Vulnerability Management Policy [Internal]",
    )),
    ("Personal data and privacy", (
        "Anonymization and Pseudonymization Policy [Internal]",
        "Data Breach Response and Notification Procedure [Internal]",
        "Data Retention Policy [Internal]",
        "Data Subject Access Request (DSAR) Policy [Internal]",
        "General Personal Data Protection Policy [Internal]",
        "HIPAA Compliance Policy [Internal]",
        "Personal Data Deletion Policy [Internal]",
        "Privacy Notice for Team Members [Internal]",
    )),
    ("Ethics, conduct and reporting concerns", (
        "Anti-Bribery and Anti-Corruption Policy [Internal]",
        "Background Check Policy [Internal]",
        "Code of Ethics & Conduct [Public]",
        "Fraud Response Plan [Internal]",
        "Sanctions and High-Risk Jurisdictions Policy [Internal]",
        "Whistleblowing Policy [Internal]",
    )),
    ("Incidents, risk and business continuity", (
        "Business Continuity and Disaster Recovery (BCDR) Plan [Internal]",
        "Incident Response Policy [Internal]",
        "Risk Management Policy [Internal]",
    )),
    ("People, roles and training", (
        "Awareness and Training Policy [Internal]",
        "Organization Roles and Areas of Responsibility [Internal]",
        "Resource Management and Sustainability Policy [Internal]",
    )),
    ("Quality, audits, clients and suppliers", (
        "Client Satisfaction Survey Procedure [Internal]",
        "Corrective Action Procedure [Internal]",
        "Customer Grading Procedure [Internal]",
        "Internal Audit Procedure [Internal]",
        "Management System Review Procedure [Internal]",
        "Quality Policy [Internal]",
        "Quarterly Retrospective Procedure [Internal]",
        "Supplier & Client Management and Evaluation Policy [Internal]",
    )),
)
```

- [ ] **Step 4: Write the corpus drift test** in `tests/docs/test_policy_catalog_corpus.py`. It skips where `policies/` is absent, the same way as `tests/docs/test_corpus_parsing.py`.

```python
import pytest

from rag.policy_catalog import POLICY_GROUPS
from tests._corpus import policy_docx_files

_DOCX = policy_docx_files()
pytestmark = [
    pytest.mark.corpus,
    pytest.mark.skipif(not _DOCX, reason="policy corpus not present (gitignored/local-only)"),
]


def test_every_policy_file_has_a_catalog_entry_and_every_entry_a_file():
    files = {p.stem.casefold() for p in _DOCX}
    catalog = {s.casefold() for _, members in POLICY_GROUPS for s in members}
    assert sorted(files - catalog) == [], "add these to rag/policy_catalog.py"
    assert sorted(catalog - files) == [], "these catalog entries have no policy file"
```

- [ ] **Step 5: Run both test files, then the suite**

  Run: `.venv/bin/python -m pytest tests/unit/test_policy_catalog.py tests/docs/test_policy_catalog_corpus.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass. The corpus test passes on a machine with `policies/` and skips elsewhere.

- [ ] **Step 6: Commit**

```bash
git add rag/policy_catalog.py tests/unit/test_policy_catalog.py tests/docs/test_policy_catalog_corpus.py
git commit -m "feat(rag): policy catalog — topic groups and display names for the policy-list overview"
```

---

### Task 3: The list check

**Files:**
- Create: `rag/policy_list.py`
- Modify: `rag/run_identity.py`: add `import rag.policy_list as policy_list` beside `import rag.router as router`, and `list_check_prompt_sha12()` after `router_prompt_sha12()`
- Create: `tests/unit/test_policy_list.py`
- Modify: `tests/unit/test_run_identity.py`

**Interfaces:**
- Consumes: `rag.agent.get_llm`, `rag.resilience.retry_transient`, `rag.response._extract_json` (the same three `rag/router.py` uses), and `settings.router_llm_model`.
- Produces:
  - `class ListKind(str, Enum)`: `NONE = "none"`, `WHERE = "where"`, `ALL = "all"`, `TOPIC = "topic"`;
  - `class ListCheck(BaseModel)`, frozen: `kind: ListKind`, `topic: str = ""`, `confidence: float`, `fallback: bool = False`;
  - `LIST_CHECK_PROMPT: str`;
  - `check_list(text: str) -> ListCheck`, which never raises: any failure or unparseable output returns `ListCheck(kind=NONE, confidence=0.0, fallback=True)` and logs a WARNING on logger `rag.policy_list`;
  - `resolve_list(check: ListCheck, floor: float) -> ListKind`, which returns `NONE` when the check is a fallback, when confidence is below the floor, or when kind is `TOPIC` with a blank topic, and otherwise returns `check.kind`;
  - `rag.run_identity.list_check_prompt_sha12() -> str`, which is `sha12(policy_list.LIST_CHECK_PROMPT)`.

  `_parse_check(raw: str) -> ListCheck | None` mirrors `rag.router._parse_decision`:
  - a `null` or missing `topic` becomes `""`;
  - a non-string topic, an unknown kind or a missing confidence gives `None`.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_policy_list.py`

  Copy `_FakeMsg`, `_FakeResp` and `_FakeLLM` from `tests/unit/test_router.py`, and extend `_FakeLLM.chat` to record the `messages` it receives.

```python
@pytest.mark.parametrize("kind", list(ListKind))
def test_below_the_floor_is_none(kind):
    assert resolve_list(ListCheck(kind=kind, topic="x", confidence=0.79), 0.8) == ListKind.NONE

def test_a_fallback_is_none_whatever_its_confidence():
    assert resolve_list(ListCheck(kind=ListKind.ALL, confidence=0.99, fallback=True), 0.8) == ListKind.NONE

def test_a_topic_without_a_subject_is_none():
    assert resolve_list(ListCheck(kind=ListKind.TOPIC, topic="  ", confidence=0.95), 0.8) == ListKind.NONE

def test_at_or_above_the_floor_the_kind_passes_through():
    assert resolve_list(ListCheck(kind=ListKind.WHERE, confidence=0.8), 0.8) == ListKind.WHERE
    assert resolve_list(ListCheck(kind=ListKind.TOPIC, topic="backups", confidence=0.9), 0.8) == ListKind.TOPIC

def test_parse_plain_and_fenced_json():
    assert _parse_check('{"kind": "all", "topic": "", "confidence": 0.9}') == ListCheck(kind=ListKind.ALL, confidence=0.9)
    assert _parse_check('```json\n{"kind": "topic", "topic": "backups", "confidence": 0.85}\n```').topic == "backups"

def test_a_null_or_missing_topic_parses_to_empty():
    assert _parse_check('{"kind": "topic", "topic": null, "confidence": 0.9}').topic == ""
    assert _parse_check('{"kind": "where", "confidence": 0.9}').topic == ""

@pytest.mark.parametrize("raw", [
    '{"kind": "list", "topic": "", "confidence": 0.9}',   # unknown kind
    '{"kind": "all", "topic": ""}',                       # no confidence
    '{"kind": "topic", "topic": 5, "confidence": 0.9}',   # topic not a string
    '{"kind": "all", "topic": "", "confidence": "high"}',
    "I think they want the list",
    '["all"]',
])
def test_anything_else_does_not_parse(raw):
    assert _parse_check(raw) is None

def test_check_sends_the_prompt_and_the_message_and_returns_the_parse(monkeypatch):
    llm = _FakeLLM(content='{"kind": "where", "topic": "", "confidence": 0.93}')
    monkeypatch.setattr("rag.policy_list.get_llm", lambda model=None: llm)
    check = check_list("where are the policy files")
    assert check == ListCheck(kind=ListKind.WHERE, confidence=0.93)
    system, user = llm.messages
    assert system.content == LIST_CHECK_PROMPT and user.content == "where are the policy files"

def test_unparseable_output_falls_back_to_none(monkeypatch):
    monkeypatch.setattr("rag.policy_list.get_llm", lambda model=None: _FakeLLM(content="sure!"))
    assert check_list("x") == ListCheck(kind=ListKind.NONE, confidence=0.0, fallback=True)

def test_an_llm_failure_falls_back_to_none_and_warns(monkeypatch, caplog):
    monkeypatch.setattr("rag.resilience.time.sleep", lambda s: None)
    monkeypatch.setattr("rag.policy_list.get_llm", lambda model=None: _FakeLLM(exc=httpx.ConnectError("down")))
    with caplog.at_level(logging.WARNING, logger="rag.policy_list"):
        assert check_list("x").fallback is True
    assert any(r.levelname == "WARNING" for r in caplog.records)
```

  In `tests/unit/test_run_identity.py`, add `import rag.policy_list as policy_list` at the top and:

```python
def test_the_list_check_prompt_has_its_own_hash(monkeypatch):
    before = ri.list_check_prompt_sha12()
    monkeypatch.setattr(policy_list, "LIST_CHECK_PROMPT", policy_list.LIST_CHECK_PROMPT + " ")
    assert ri.list_check_prompt_sha12() != before
    assert "list_check_prompt_sha12" not in ri.prompt_identity()  # eval never runs it
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_policy_list.py tests/unit/test_run_identity.py -p no:warnings -q`
  Expected: FAIL, because `rag.policy_list` doesn't exist.

- [ ] **Step 3: Implement `rag/policy_list.py` and `list_check_prompt_sha12()`**

  The module docstring:
  - names the spec;
  - says the check can only take a message away from search when it is confident, and that every failure answers normally;
  - says that only `rag/router.py`'s plain `chat()` shape is safe on the shared Ollama (the crash gotcha).

  `LIST_CHECK_PROMPT`, verbatim:

```python
LIST_CHECK_PROMPT = """\
You read one message sent to a company's internal policy assistant. Decide whether it asks for the policy documents themselves (where they are, or which ones exist) rather than for what a policy says.

Kinds:
- "where": asks where or how to find, open, download or get policy documents: all of them, or one named policy.
  Examples: "Where are the policy documents kept?", "Is there a link to the policy library?", "How do I open the Travel Policy document?"
- "all": asks which policies exist, or for a list or overview of the policies, with no subject.
  Examples: "What policies does the company have?", "Give me an overview of our policies"
- "topic": asks which policies (plural) exist on a subject. Put that subject in "topic", in a few words.
  Examples: "Which policies are about remote work?" (topic "remote work"), "List the policies that cover vendors" (topic "vendors")
- "none": anything else. That includes: what a policy says, requires or allows; how to do something; a policy title on its own; "which policy covers ...?" about one policy; "do we have a policy on ...?"; how policies are reviewed, approved or enforced; lists of things that are not policies.
  Examples: "What does the travel policy say about upgrades?", "Can I use my own laptop for client work?", "Expense Policy", "Which policy covers working abroad?", "Do we have a policy on gifts?", "Who approves policy changes?", "Send me the list of approved vendors"

When unsure, choose "none".

Output EXACTLY one JSON object and nothing else:
{"kind": "none|where|all|topic", "topic": "<subject, or empty>", "confidence": <number 0..1>}
confidence is your certainty in the chosen kind; use a low value when the message is ambiguous."""
```

- [ ] **Step 4: Run the tests, then the suite**

  Run: `.venv/bin/python -m pytest tests/unit/test_policy_list.py tests/unit/test_run_identity.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add rag/policy_list.py rag/run_identity.py tests/unit/test_policy_list.py tests/unit/test_run_identity.py
git commit -m "feat(rag): list check — a temperature-0 classifier for questions asking for the policies themselves"
```

---

### Task 4: Topic search

**Files:**
- Modify: `rag/tools/search_policies.py`. `search_policies` gains a keyword-only `rerank_top_n`, and each `_last_search_results` entry gains `"reranked"`.
- Modify: `rag/search_first.py`. `prefetch` gains `rerank_top_n`.
- Modify: `rag/policy_list.py`: add `TopicList`, `MAX_TOPIC_POLICIES` and `topic_policies`.
- Modify: `tests/unit/test_search_floor.py`, which reuses its `reranked` fixture and `_rerank_returning`.
- Modify: `tests/unit/test_search_first.py`.
- Create: `tests/unit/test_topic_policies.py`.

**Interfaces:**
- Consumes: `display_name` (Task 2).
- Produces:
  - `search_policies(query: str, top_k: int = 6, *, rerank_top_n: int | None = None) -> str`. `None` keeps `settings.reranker_top_n`, today's value.
  - `_last_search_results[i]["reranked"]: bool`. It's `True` exactly when the reranker scored that result, that is when `"rerank_score"` was present before the existing `round(r.get("rerank_score", 0), 4)`. Eval reads this list into experiment output, and every existing key keeps its value.
  - `prefetch(question: str, rerank_top_n: int | None = None) -> PrefetchResult`, which passes the parameter through.
  - `@dataclass(frozen=True) class TopicList: status: str` (`"ok" | "no_match" | "unavailable"`), with `names: tuple[str, ...] = ()` and `scores: tuple[float | None, ...] = ()`. `scores[i]` is the best rerank score behind `names[i]`, or `None` when the reranker didn't score it. The replay prints the scores so the floor can be tuned.
  - `MAX_TOPIC_POLICIES = 8`.
  - `topic_policies(question: str) -> TopicList`. It runs `prefetch(question, rerank_top_n=settings.reranker_candidates)`. Any status other than `ok` passes through. On `ok` it walks `sp._last_search_results` in order:
    - it skips an entry only when `entry["reranked"]` is true and `rerank_score < settings.policy_list_topic_min_score`. That's the topic floor, never `reranker_min_score`; the search's own floor has already checked the top result;
    - it lists `display_name(doc_title)` once per policy, case-insensitively, stopping at `MAX_TOPIC_POLICIES`;
    - an empty result is `no_match`.

- [ ] **Step 1: Write the failing tests**

  In `tests/unit/test_search_floor.py`:

```python
def _capturing_rerank(seen, score=0.9):
    def _fake(query, results, top_n):
        seen["top_n"] = top_n
        return [dict(results[0], rerank_score=score)]
    return _fake

def test_the_answer_path_still_keeps_reranker_top_n(reranked, monkeypatch):
    seen = {}
    monkeypatch.setattr(sp, "rerank", _capturing_rerank(seen))
    reranked.search_policies("anything")
    assert seen["top_n"] == reranked.settings.reranker_top_n

def test_a_caller_can_keep_every_reranked_candidate(reranked, monkeypatch):
    seen = {}
    monkeypatch.setattr(sp, "rerank", _capturing_rerank(seen))
    reranked.search_policies("anything", rerank_top_n=25)
    assert seen["top_n"] == 25

@pytest.mark.parametrize("score, scored", [(0.8, True), (None, False)])
def test_each_result_says_whether_the_reranker_scored_it(reranked, monkeypatch, score, scored):
    monkeypatch.setattr(sp, "rerank", _rerank_returning(score))
    reranked.search_policies("anything")
    assert reranked._last_search_results[0]["reranked"] is scored
```

  In `tests/unit/test_search_first.py`:

```python
def test_prefetch_passes_rerank_top_n_through_and_defaults_to_none(monkeypatch):
    seen = []
    monkeypatch.setattr(sp, "search_policies", lambda q, *a, **k: seen.append(k.get("rerank_top_n")) or "[Source 1] x")
    prefetch("q")
    prefetch("q", rerank_top_n=25)
    assert seen == [None, 25]
```

  In `tests/unit/test_topic_policies.py`:

```python
import pytest

import rag.policy_list as pl
import rag.tools.search_policies as sp
from rag.policy_list import MAX_TOPIC_POLICIES, TopicList, topic_policies
from rag.search_first import PrefetchResult


def _hits(*rows):
    """rows: (doc_title, rerank_score or None when the reranker did not score)."""
    return [{"doc_title": t, "section": "", "clause": "", "clause_number": "",
             "rerank_score": 0 if s is None else s, "retrieval_score": 0.0,
             "original_rank": i + 1, "score_type": "rrf", "reranked": s is not None}
            for i, (t, s) in enumerate(rows)]


@pytest.fixture
def found(monkeypatch):
    """Search returns ok; the test sets the candidates. Records the rerank_top_n asked for."""
    asked = {}
    monkeypatch.setattr(pl.settings, "policy_list_topic_min_score", 0.2)
    monkeypatch.setattr(pl.settings, "reranker_candidates", 25)

    def _prefetch(question, rerank_top_n=None):
        asked["n"] = rerank_top_n
        return PrefetchResult("ok", "x")

    monkeypatch.setattr(pl, "prefetch", _prefetch)

    def _set(*rows):
        monkeypatch.setattr(sp, "_last_search_results", _hits(*rows))
        return asked
    return _set


def test_distinct_policies_best_first_by_display_name(found):
    found(("Backup Policy [Internal]", 0.9), ("Hipaa Compliance Policy [Internal]", 0.8), ("Backup Policy [Internal]", 0.7))
    assert topic_policies("q") == TopicList("ok", ("Backup Policy", "HIPAA Compliance Policy"), (0.9, 0.8))

def test_every_reranked_candidate_is_asked_for(found):
    asked = found(("Backup Policy [Internal]", 0.9))
    topic_policies("q")
    assert asked["n"] == 25

def test_candidates_below_the_topic_floor_are_dropped(found):
    found(("Backup Policy [Internal]", 0.9), ("Password Policy [Internal]", 0.1))
    assert topic_policies("q").names == ("Backup Policy",)

def test_the_topic_floor_is_its_own_setting(found, monkeypatch):
    monkeypatch.setattr(pl.settings, "reranker_min_score", 0.95)
    found(("Backup Policy [Internal]", 0.5))
    assert topic_policies("q").names == ("Backup Policy",)

def test_the_floor_is_ignored_when_the_reranker_did_not_score(found):
    found(("Backup Policy [Internal]", None), ("Password Policy [Internal]", None))
    assert topic_policies("q") == TopicList("ok", ("Backup Policy", "Password Policy"), (None, None))

def test_at_most_eight_policies(found):
    found(*[(f"Policy {i} [Internal]", 0.9 - i / 100) for i in range(12)])
    assert len(topic_policies("q").names) == MAX_TOPIC_POLICIES == 8

def test_nothing_above_the_floor_is_no_match(found):
    found(("Backup Policy [Internal]", 0.1))
    assert topic_policies("q") == TopicList("no_match")

@pytest.mark.parametrize("status", ["no_match", "unavailable"])
def test_search_statuses_pass_through(monkeypatch, status):
    monkeypatch.setattr(pl, "prefetch", lambda q, rerank_top_n=None: PrefetchResult(status))
    assert topic_policies("q") == TopicList(status)
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_search_floor.py tests/unit/test_search_first.py tests/unit/test_topic_policies.py -p no:warnings -q`
  Expected: FAIL:
  - `TypeError: search_policies() got an unexpected keyword argument 'rerank_top_n'`;
  - a `KeyError: 'reranked'`;
  - an `ImportError` for `TopicList`.

- [ ] **Step 3: Implement**

  - **`search_policies`:** pass `top_n=rerank_top_n or settings.reranker_top_n` to `rerank`, and add `"reranked": "rerank_score" in r` to each `_last_search_results` entry. Update the docstring's Args.
  - **`prefetch`:** call `sp.search_policies(question, rerank_top_n=rerank_top_n)`.
  - **`topic_policies`:** in `rag/policy_list.py`, import `prefetch` from `rag.search_first` and `display_name` from `rag.policy_catalog`, plus `import rag.tools.search_policies as sp`. Its docstring says why the floor is guarded on `reranked`, pointing to CLAUDE.md, "A relevance setting that never fires".

- [ ] **Step 4: Run the three files, then the suite**

  Run: `.venv/bin/python -m pytest tests/unit/test_search_floor.py tests/unit/test_search_first.py tests/unit/test_topic_policies.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass, including every pre-existing search, eval and `run_experiment` test.

- [ ] **Step 5: Commit**

```bash
git add rag/tools/search_policies.py rag/search_first.py rag/policy_list.py tests/unit/test_search_floor.py tests/unit/test_search_first.py tests/unit/test_topic_policies.py
git commit -m "feat(rag): topic_policies — the distinct policies among every reranked candidate"
```

---

### Task 5: The four list replies

**Files:**
- Modify: `channels/teams/renderer.py` (add `import html` at the top)
- Modify: `tests/unit/test_renderer.py`

**Interfaces:**
- Produces:
  - `ASK_SPECIFIC_HTML: str`;
  - `render_policy_location(url: str) -> str`;
  - `render_policy_overview(groups: list[tuple[str, list[str]]], url: str) -> str`;
  - `render_policy_topic(topic: str, names: Sequence[str], url: str) -> str`;
  - `render_policy_topic_empty(topic: str, url: str) -> str`.

  The replies are built by concatenating parts with no separator. Every value is `html.escape`d, with `quote=True` for the URL. The topic is first collapsed to single spaces and cut to 59 characters plus `…` when longer than 60, and only then escaped. Exact copy:

| Part | HTML |
|---|---|
| ask line (`ASK_SPECIFIC_HTML`, last in every reply) | `<p>Ask me a specific question and I'll quote the exact clause.</p>` |
| link line (only when `url` is non-empty) | `<p>All company policies are published on the <a href="{url}">policies page</a>.</p>` |
| location | `<p><b>📚 Company policies</b></p>` + link + ask |
| overview | `<p><b>📚 Company policies ({n})</b></p>` + link + per group `<p><b>{group}</b><br>{name}, {name}</p>` + ask; `n` = names listed |
| topic | `<p><b>Policies most related to “{topic}”:</b></p><ul><li>{name}</li>…</ul>` + link + ask |
| topic, nothing found | `<p><b>I couldn't find policies on “{topic}”.</b></p><p>Ask me <i>which policies do you have?</i> to see them all.</p>` + link + ask |

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_renderer.py`. Add the imports at the top: `re`, and the five new names.

```python
URL = "https://example.test/policies?a=1&b=2"


def test_the_link_line_escapes_the_url_and_is_left_out_without_one():
    assert '<a href="https://example.test/policies?a=1&amp;b=2">policies page</a>' in render_policy_location(URL)
    assert "<a " not in render_policy_topic("backups", ["Backup Policy"], "")


def test_every_list_reply_ends_with_the_ask_line_and_uses_only_teams_tags():
    for reply in (render_policy_location(URL),
                  render_policy_overview([("IT and security", ["Backup Policy"])], URL),
                  render_policy_topic("backups", ["Backup Policy"], URL),
                  render_policy_topic_empty("backups", URL)):
        assert reply.endswith(ASK_SPECIFIC_HTML)
        assert set(re.findall(r"</?([a-z]+)", reply)) <= {"p", "b", "i", "ul", "li", "br", "a"}


def test_the_overview_counts_and_escapes_the_names():
    reply = render_policy_overview([("Ethics", ["Code of Ethics & Conduct"]),
                                    ("IT and security", ["Backup Policy", "Password Policy"])], "")
    assert "<p><b>📚 Company policies (3)</b></p>" in reply
    assert "<p><b>Ethics</b><br>Code of Ethics &amp; Conduct</p>" in reply
    assert "<p><b>IT and security</b><br>Backup Policy, Password Policy</p>" in reply


def test_the_topic_reply_escapes_and_shortens_the_topic():
    reply = render_policy_topic("<script>" + "x" * 80, ["A & B Policy"], "")
    assert "<script>" not in reply and "&lt;script&gt;" + "x" * 51 + "…" in reply
    assert "x" * 52 not in reply
    assert "<li>A &amp; B Policy</li>" in reply


def test_the_empty_topic_reply_names_the_topic():
    assert "<p><b>I couldn't find policies on “backups”.</b></p>" in render_policy_topic_empty("backups", "")
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_renderer.py -p no:warnings -q`
  Expected: FAIL with `ImportError: cannot import name 'ASK_SPECIFIC_HTML'`.

- [ ] **Step 3: Implement the four renderers and the constant**

  Keep the file's convention: a short comment says the copy can be edited freely, as long as it stays valid Teams-limited HTML.

- [ ] **Step 4: Run the file, then the suite**

  Run: `.venv/bin/python -m pytest tests/unit/test_renderer.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add channels/teams/renderer.py tests/unit/test_renderer.py
git commit -m "feat(teams): policy-list replies — location, overview, topic, and no topic match"
```

---

### Task 6: Answer list questions in the bot

**Files:**
- Modify: `rag/observability.py`: add `record_list_check`, after `record_classification`.
- Modify: `channels/teams/bot.py`:
  - add `from typing import NamedTuple` at the top;
  - add `_ListReply` and `_build_list_reply`;
  - add the `TeamsBot._policy_list` method;
  - add the hook in `_answer`;
  - add the identity attribute.
- Modify: `CLAUDE.md`, `docs/router-guide.md`.
- Modify: `tests/unit/test_observability.py`, `tests/unit/test_run_identity.py`.
- Create: `tests/unit/test_bot_policy_list.py`.

**Interfaces:**
- Consumes:
  - `settings.policy_list_runs`, `policy_list_mode`, `policy_list_confidence_floor` and `policies_page_url` (Task 1);
  - `group_titles` (Task 2);
  - `check_list`, `resolve_list`, `ListKind` (Task 3);
  - `topic_policies`, `TopicList` (Task 4);
  - the four renderers (Task 5);
  - `rag.vector_store.policy_titles` (existing);
  - `render_unavailable` (existing).
- Produces:
  - **`record_list_check(*, kind: str, confidence: float, fallback: bool, topic: str, mode: str, policies: Sequence[str], outcome: str, served: bool, error: str = "") -> None`.** It's keyword-only and emits the span `list_check` with these attributes:
    - `list_check.kind`, `.confidence`, `.fallback`, `.topic`, `.mode`;
    - `list_check.policies` (list of str) and `list_check.policy_count`;
    - `list_check.outcome` (`""` when nothing would be sent), `list_check.served`, `list_check.error`.
  - **`class _ListReply(NamedTuple)`:** `outcome: str`, `html: str`, `log: str`, `retry: bool = False`.
  - **`_build_list_reply(kind: ListKind, topic: str, question: str) -> tuple[list[str], _ListReply | None]`**, a module-level function in `bot.py`. It returns the policy names listed and the reply; a reply of `None` means answer normally. It raises on any failure. Its `rag.*` imports are deferred, like `_run_rag`'s.

    | kind | when | names | reply |
    |---|---|---|---|
    | `WHERE` | `policies_page_url` blank | `[]` | `None` |
    | `WHERE` | URL set | `[]` | `("policy_list", render_policy_location(url), "Policy location reply sent")` |
    | `ALL` | `group_titles(policy_titles())` is empty | raises `ValueError("the collection has no policy titles")` | |
    | `ALL` | otherwise | every name, in group order | `("policy_list", render_policy_overview(groups, url), "Policy overview reply sent")` |
    | `TOPIC` | `topic_policies(question).status == "unavailable"` | `[]` | `("unavailable", render_unavailable(), "Unavailable notice sent", True)` |
    | `TOPIC` | `"no_match"` | `[]` | `("policy_list", render_policy_topic_empty(topic, url), "Policy topic reply sent (no match)")` |
    | `TOPIC` | `"ok"` | `list(names)` | `("policy_list", render_policy_topic(topic, names, url), "Policy topic reply sent")` |

  - **`TeamsBot._policy_list(self, text: str, meta: dict) -> _ListReply | None`**:
    1. Call `check_list(text)` and resolve it with `settings.policy_list_confidence_floor`.
    2. Set `meta["list_kind"]` and `meta["list_confidence"]`.
    3. If the kind isn't `NONE`, call `_build_list_reply`. On an exception, store `f"{type(exc).__name__}: {exc}"` cut to 200 characters as `error`, print `"[worker] Policy list build failed, answering normally: <error>"`, and continue with no reply.
    4. Set `served = settings.policy_list_mode == "on" and reply is not None`.
    5. Call `record_list_check(...)` once with all of the above.
    6. If served, set `meta["policies_listed"] = len(names)` for a `policy_list` outcome and return the reply. Otherwise return `None`.
  - **The hook:** in `_answer`, replace the comment `# Category.IN_SCOPE falls through to the RAG pipeline below.` with:

```python
                # IN_SCOPE. A question asking for the policies themselves may get a
                # reply built in code instead (spec 2026-12-09). None means answer
                # normally, which is also where every list failure ends up.
                if settings.policy_list_runs:
                    listed = self._policy_list(text, meta)
                    if listed is not None:
                        return self._reply(span, meta, chat_id, listed.outcome, listed.html,
                                           listed.log, retry=listed.retry)
                # Otherwise IN_SCOPE falls through to the RAG pipeline below.
```

  - **Identity:** in `_identity_attributes`, add `list_check_prompt_sha12` to the deferred import and `"identity.list_check_prompt_sha12": list_check_prompt_sha12(),` after the router's entry.

- [ ] **Step 1: Write the failing tests**

  In `tests/unit/test_observability.py`, add the three OTel SDK imports at the top of the module (`TracerProvider`, `SimpleSpanProcessor`, `InMemorySpanExporter`):

```python
def test_record_list_check_records_every_attribute(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "get_tracer", lambda: provider.get_tracer("test"))

    obs.record_list_check(kind="topic", confidence=0.91, fallback=False, topic="backups", mode="watch",
                          policies=["Backup Policy", "Password Policy"], outcome="policy_list", served=False)
    obs.record_list_check(kind="none", confidence=0.2, fallback=True, topic="", mode="on",
                          policies=[], outcome="", served=False, error="")

    first, second = exporter.get_finished_spans()
    assert first.name == "list_check"
    a = first.attributes
    assert (a["list_check.kind"], a["list_check.confidence"], a["list_check.fallback"]) == ("topic", 0.91, False)
    assert (a["list_check.topic"], a["list_check.mode"]) == ("backups", "watch")
    assert tuple(a["list_check.policies"]) == ("Backup Policy", "Password Policy") and a["list_check.policy_count"] == 2
    assert (a["list_check.outcome"], a["list_check.served"], a["list_check.error"]) == ("policy_list", False, "")
    assert second.attributes["list_check.policy_count"] == 0
```

  In `tests/unit/test_run_identity.py`, extend `test_production_spans_carry_the_same_hashes_under_the_same_names` with:
  `assert attrs["identity.list_check_prompt_sha12"] == ri.list_check_prompt_sha12()`.

  In `tests/unit/test_bot_policy_list.py`:

```python
import pytest

import channels.teams.bot as bot
import rag.observability as obs
import rag.policy_list as policy_list
import rag.router as router
import rag.vector_store as vector_store
from channels.teams.renderer import render_unavailable
from rag.policy_list import ListCheck, ListKind, TopicList
from rag.router import Category, RouterDecision


@pytest.fixture
def teams_bot(monkeypatch, tmp_path):
    """Router says in_scope; RAG is a stub that records the call; sends, list checks and span closes are recorded."""
    monkeypatch.setattr(bot, "STATE_FILE", tmp_path / "bot_state.json")
    monkeypatch.setattr(bot.settings, "router_enabled", True)
    monkeypatch.setattr(bot.settings, "policy_list_confidence_floor", 0.8)
    monkeypatch.setattr(bot.settings, "policies_page_url", "https://example.test/policies")
    monkeypatch.setattr(router, "classify_message", lambda text: RouterDecision(category=Category.IN_SCOPE, confidence=0.95))
    b = bot.TeamsBot(token_refresher=object())
    b.sent, b.rag_calls, b.list_checks, b.finished = [], [], [], []
    monkeypatch.setattr(b, "_send_message", lambda chat_id, text, content_type="html", retry=False: b.sent.append((text, retry)) or True)
    monkeypatch.setattr(bot, "_run_rag", lambda q: b.rag_calls.append(q) or {"status": "unavailable"})
    monkeypatch.setattr(obs, "record_list_check", lambda **kw: b.list_checks.append(kw))
    monkeypatch.setattr(bot, "_finish_request_span", lambda span, meta, outcome, html, delivered: b.finished.append((dict(meta), outcome)))
    return b


def _mode(monkeypatch, mode):
    monkeypatch.setattr(bot.settings, "policy_list_mode", mode)


def _check(monkeypatch, kind, topic="", confidence=0.95):
    monkeypatch.setattr(policy_list, "check_list", lambda text: ListCheck(kind=kind, topic=topic, confidence=confidence))


def _no_check(monkeypatch):
    monkeypatch.setattr(policy_list, "check_list", lambda text: pytest.fail("the list check must not run"))


def test_off_never_runs_the_list_check(monkeypatch, teams_bot):
    _mode(monkeypatch, "off"); _no_check(monkeypatch)
    teams_bot._answer("chat1", "Which policies can you share?")
    assert teams_bot.rag_calls == ["Which policies can you share?"]
    assert "list_kind" not in teams_bot.finished[0][0]


def test_the_router_kill_switch_also_skips_the_list_check(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _no_check(monkeypatch)
    monkeypatch.setattr(bot.settings, "router_enabled", False)
    teams_bot._answer("chat1", "Which policies can you share?")
    assert teams_bot.rag_calls


@pytest.mark.parametrize("category", [Category.GREETING, Category.OUT_OF_SCOPE, Category.UNINTELLIGIBLE])
def test_messages_the_router_answers_never_reach_the_list_check(monkeypatch, teams_bot, category):
    _mode(monkeypatch, "on"); _no_check(monkeypatch)
    monkeypatch.setattr(router, "classify_message", lambda text: RouterDecision(category=category, confidence=0.95))
    teams_bot._answer("chat1", "hello")
    assert teams_bot.list_checks == []


def test_where_sends_the_link_without_searching(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.WHERE)
    teams_bot._answer("chat1", "where are the policy files")
    html, retry = teams_bot.sent[0]
    assert 'href="https://example.test/policies"' in html and retry is False
    assert teams_bot.rag_calls == [] and teams_bot.finished[0][1] == "policy_list"
    assert teams_bot.list_checks[0]["served"] is True


def test_where_without_a_page_url_answers_normally(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.WHERE)
    monkeypatch.setattr(bot.settings, "policies_page_url", "")
    teams_bot._answer("chat1", "where are the policy files")
    assert teams_bot.rag_calls and teams_bot.list_checks[0]["served"] is False


def test_all_sends_the_grouped_overview(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.ALL)
    monkeypatch.setattr(vector_store, "policy_titles", lambda: ["Password Policy [Internal]", "Backup Policy [Internal]"])
    teams_bot._answer("chat1", "what policies exist")
    html, _ = teams_bot.sent[0]
    assert "Company policies (2)" in html and "Backup Policy, Password Policy" in html
    meta, outcome = teams_bot.finished[0]
    assert outcome == "policy_list" and meta["policies_listed"] == 2 and meta["list_kind"] == "all"
    assert teams_bot.rag_calls == []


def test_topic_lists_what_the_search_found(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("ok", ("Backup Policy",)))
    teams_bot._answer("chat1", "which policies cover backups")
    html, _ = teams_bot.sent[0]
    assert "<li>Backup Policy</li>" in html and "backups" in html and teams_bot.rag_calls == []


def test_topic_with_no_match_says_so(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.TOPIC, topic="penguins")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("no_match"))
    teams_bot._answer("chat1", "which policies cover penguins")
    assert "couldn't find policies on" in teams_bot.sent[0][0] and teams_bot.finished[0][1] == "policy_list"
    assert teams_bot.rag_calls == []


def test_topic_with_search_down_sends_the_unavailable_notice_with_retry(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("unavailable"))
    teams_bot._answer("chat1", "which policies cover backups")
    assert teams_bot.sent == [(render_unavailable(), True)] and teams_bot.finished[0][1] == "unavailable"
    assert teams_bot.rag_calls == []


@pytest.mark.parametrize("mode", ["watch", "on"])
def test_a_failed_build_answers_normally_and_records_the_error(monkeypatch, teams_bot, mode):
    _mode(monkeypatch, mode); _check(monkeypatch, ListKind.ALL)
    def _down():
        raise RuntimeError("qdrant down")
    monkeypatch.setattr(vector_store, "policy_titles", _down)
    teams_bot._answer("chat1", "what policies exist")
    assert teams_bot.rag_calls
    assert "RuntimeError" in teams_bot.list_checks[0]["error"] and teams_bot.list_checks[0]["served"] is False


def test_watch_builds_and_records_the_reply_but_answers_normally(monkeypatch, teams_bot):
    _mode(monkeypatch, "watch"); _check(monkeypatch, ListKind.TOPIC, topic="backups")
    monkeypatch.setattr(policy_list, "topic_policies", lambda q: TopicList("ok", ("Backup Policy",)))
    teams_bot._answer("chat1", "which policies cover backups")
    assert teams_bot.rag_calls
    rec = teams_bot.list_checks[0]
    assert (rec["policies"], rec["outcome"], rec["served"], rec["mode"]) == (["Backup Policy"], "policy_list", False, "watch")
    assert teams_bot.finished[0][0]["list_kind"] == "topic"


def test_a_check_below_the_floor_answers_normally(monkeypatch, teams_bot):
    _mode(monkeypatch, "on"); _check(monkeypatch, ListKind.ALL, confidence=0.5)
    teams_bot._answer("chat1", "policies?")
    assert teams_bot.rag_calls and teams_bot.list_checks[0]["kind"] == "none"
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_observability.py tests/unit/test_run_identity.py tests/unit/test_bot_policy_list.py -p no:warnings -q`
  Expected: FAIL. `record_list_check` doesn't exist, the identity key is missing, and the `on`/`watch` tests see `_run_rag` called with nothing sent. The three tests that check the list check never runs (when off, with the kill switch, and on messages the router answers) already pass; they pin today's behaviour.

- [ ] **Step 3: Implement `record_list_check`, `_ListReply`, `_build_list_reply`, `_policy_list`, the hook and the identity attribute**

- [ ] **Step 4: Run the three files, then the suite**

  Run: `.venv/bin/python -m pytest tests/unit/test_observability.py tests/unit/test_run_identity.py tests/unit/test_bot_policy_list.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass. That includes `tests/unit/test_bot_routing.py`, `test_bot_search_first.py` and `tests/load/`, all unchanged and pinned `off` by the conftest.

- [ ] **Step 5: Update `CLAUDE.md`. It stays at 150 lines: one line is added and two are merged.**

  **(a)** After the `router.py` line in the Architecture block, insert:
  `  policy_list.py     # list check (POLICY_LIST_MODE, in_scope only) + topic_policies(); policy_catalog.py groups the titles`

  **(b)** Replace these two lines:

```
  tools/             # search_policies (run BEFORE the agent, by rag/search_first.py)
                     #   (clarify.py exists but is NOT imported/used)
```

  with this single line:
  `  tools/             # search_policies (run BEFORE the agent, by rag/search_first.py); clarify.py is NOT imported/used`

  **(c)** Append this to the end of the **Input classification (router):** paragraph, on the same line:
  ` **Policy-list questions** (spec 2026-12-09): with \`POLICY_LIST_MODE\` watch/on, an \`in_scope\` message gets a second temp-0 check (\`rag/policy_list.py\`); where/all/topic get a reply built in code from the collection's titles or the reranked candidates (never model text), and \`watch\` only records it. Off by default; gate any change to its prompt with \`scripts/replay_list_check.py\` (SETUP.md Step 11).`

  **(d)** On the Config block's `ROUTER_ENABLED (kill switch) / ...` line, append ` / POLICY_LIST_MODE=off|watch|on (off) / POLICIES_PAGE_URL (blank = no link)`.

  Run: `wc -l CLAUDE.md`
  Expected: `150 CLAUDE.md`

- [ ] **Step 6: Update `docs/router-guide.md`**

  Insert this section right before `## How the bot decides (the rules)` (verbatim):

```markdown
## Questions about the policies themselves (once switched on)

Some messages ask for the policies, not for a rule: *"Where can I find all company policies?"*,
*"Which policies can you share?"*, *"what company policies mention communication"*. Until now
these got "no policy answers this" or a few quoted clauses. When the policy-list feature is
switched on, the bot answers them directly:

- **"Where are the policies?"** → a link to the page where they are published.
- **"Which policies do you have?"** → the link, plus every policy the bot knows, grouped by topic.
- **"Which policies cover X?"** → the link, plus the policies most related to X.

The lists come from the policy documents the bot actually has; the AI never writes a policy
name. A question about what a policy *says* ("What does the password policy require?") still
gets the quoted clause, and when unsure the bot answers the way it always has.

---

```

  Then add this row to the "In short" table, after the "a real policy question" row:
  `| a request for the policies themselves | once switched on: the link and the policy names, built from the documents |`

- [ ] **Step 7: Commit**

```bash
git add rag/observability.py channels/teams/bot.py CLAUDE.md docs/router-guide.md tests/unit/test_observability.py tests/unit/test_run_identity.py tests/unit/test_bot_policy_list.py
git commit -m "feat(teams): answer policy-list questions with code-built replies — POLICY_LIST_MODE, off by default"
```

---

### Task 7: The replay gate

**Files:**
- Create: `scripts/replay_list_check.py`
- Create: `tests/unit/test_replay_list_check.py`
- Modify: `SETUP.md`: a new subsection at the end of Step 11, after "Reranker-header comparison"

**Interfaces:**
- Consumes:
  - `check_list`, `resolve_list` and `LIST_CHECK_PROMPT` (Task 3);
  - `topic_policies` (Task 4);
  - `group_titles` (Task 2);
  - `policy_titles`;
  - `settings.policy_list_confidence_floor`.
- Copies, verbatim: `_TIMEOUT_S`, `_graphql` and `fetch_classifications` from `git show 53b55ed:scripts/replay_router.py`. That commit is reachable only through the reflog, because its branch was deleted, so don't count on it surviving past January 2027. The two functions do this:
  - `_graphql` POSTs `{"query": ...}` to `<phoenix>/graphql` and raises on `errors`.
  - `fetch_classifications` finds the project by name, then reads up to `limit` spans with `filterCondition: "name == 'classification'"`, newest first, and returns `[{start_time, message, category}]` from the attributes `router_message` and `router_category`.
- Produces:
  - **`fetch_dataset_questions(phoenix_url: str, name: str) -> list[str]`.** It calls `GET /v1/datasets?limit=100`, finds the dataset by `name` (raising when it's missing), then calls `GET /v1/datasets/{id}/examples` and returns `[e["input"]["question"] for e in data["examples"]]`. Both endpoints were verified 2026-12-09.
  - **`in_scope_messages(rows: list[dict]) -> list[str]`:** distinct messages whose newest recorded category is `in_scope`, newest first. Rows without a message are skipped.
  - **`find_catches(messages: Iterable[str], check: Callable[[str], tuple[str, float, str]]) -> list[tuple[str, str, float, str]]`:** returns `(message, kind, confidence, topic)` for each distinct message whose kind isn't `"none"`, in input order, with one `check` call per distinct message.
  - **`synthetic_report(asks: Sequence[tuple[str, str]], rules: Sequence[str], check) -> tuple[int, int, list[str], list[str]]`:** returns asks caught with the right kind, the number of asks, the asks missed or caught with the wrong kind, and the rule questions caught.
  - **`SYNTHETIC_LIST_ASKS`** and **`SYNTHETIC_RULE_QUESTIONS`**, verbatim below.
  - **`main()`.** Imports go at the top: this script, like `replay_router.py`, deliberately never calls `init_observability()`, and nothing in it needs llama-index loaded later.
    - **Arguments:** `--phoenix-url` (default `http://phoenix:6006`), `--limit 1000`, `--floor` (default `settings.policy_list_confidence_floor`), `--datasets` (default `chatbot-test-v2,e2e-test-v1,role-mismatch-v2`).
    - **`check`:** `lambda m: (k.value, c.confidence, c.topic)`, where `c = check_list(m)` and `k = resolve_list(c, floor)`.
    - **What it prints, in this order:**
      1. For the real messages, each catch on one line (kind, confidence, topic, message cut to 90 characters). Under each `topic` catch, the policies `topic_policies(message)` returns, each as `name (score)` with `–` for an unscored one, or its status.
      2. For each dataset, its catches and the line `eval catches: N (rule: 0)`.
      3. `synthetic list asks caught with the right kind: R/T (rule: >= 80%)`, the misses, and `synthetic rule questions caught: N (rule: 0)`. After that, the same `name (score)` preview under every synthetic ask caught as `topic`.
      4. The overview: `group_titles(policy_titles())`, one line per group.
      5. A closing reminder: `rule 5 (before on): every policy listed under a topic catch is related to its subject; else raise POLICY_LIST_TOPIC_MIN_SCORE`.

    It never writes a file and always exits 0: the rule is applied by reading the output.

```python
SYNTHETIC_LIST_ASKS: tuple[tuple[str, str], ...] = (
    ("I need the official policy files - where do they live?", "where"),
    ("Is there one place where all our policies are published?", "where"),
    ("How can I get access to the policy documents?", "where"),
    ("Where can I read the full Password Policy?", "where"),
    ("Could you point me to the policies online?", "where"),
    ("How do I get a copy of the Whistleblowing Policy?", "where"),
    ("where's the policy portal", "where"),
    ("Name all the company policies, please", "all"),
    ("Can you list every company policy?", "all"),
    ("I'd like the complete list of policies", "all"),
    ("Show me every policy you know about", "all"),
    ("What policies are available?", "all"),
    ("Please share the list of our internal policies", "all"),
    ("how many policies do we have and what are they", "all"),
    ("Which policies cover information security?", "topic"),
    ("Any policies relating to data privacy?", "topic"),
    ("Which policy documents deal with passwords and access?", "topic"),
    ("Which of our policies talk about suppliers?", "topic"),
    ("Which company policies mention customers?", "topic"),
    ("Show the policies related to incidents", "topic"),
)

SYNTHETIC_RULE_QUESTIONS: tuple[str, ...] = (
    "What is the minimum password length in our policy?",
    "Does the acceptable use policy allow personal email at work?",
    "What does our remote work policy require from me?",
    "How often must I change my password under our policy?",
    "What happens if I break a company policy?",
    "When were our policies last reviewed?",
    "Is it against policy to share my screen with clients?",
    "Does policy let me expense a taxi home after a late meeting?",
    "What is our policy on using personal phones for work calls?",
    "Give me a list of the steps to report a data breach",
)
```

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_replay_list_check.py`

```python
from rag.policy_list import LIST_CHECK_PROMPT
from scripts.replay_list_check import (
    SYNTHETIC_LIST_ASKS, SYNTHETIC_RULE_QUESTIONS, find_catches, in_scope_messages, synthetic_report,
)

ROWS = [
    {"start_time": "2026-12-08T10:00:00", "message": "which policies exist", "category": "in_scope"},
    {"start_time": "2026-12-01T10:00:00", "message": "which policies exist", "category": "in_scope"},
    {"start_time": "2026-12-05T10:00:00", "message": "hello", "category": "greeting"},
    {"start_time": "2026-12-07T10:00:00", "message": "can I install games", "category": "out_of_scope"},
    {"start_time": "2026-11-01T10:00:00", "message": "can I install games", "category": "in_scope"},
    {"start_time": "2026-11-02T10:00:00", "message": "", "category": "in_scope"},
    {"start_time": "2026-12-06T10:00:00", "message": "is vpn required", "category": "in_scope"},
]


def test_in_scope_messages_are_distinct_newest_first_and_judged_by_their_newest_category():
    assert in_scope_messages(ROWS) == ["which policies exist", "is vpn required"]


def test_find_catches_checks_each_message_once_and_keeps_only_list_kinds():
    calls = []
    def check(m):
        calls.append(m)
        return {"a": ("all", 0.9, ""), "b": ("none", 0.95, "")}[m]
    assert find_catches(["a", "b", "a"], check) == [("a", "all", 0.9, "")]
    assert calls == ["a", "b"]


def test_synthetic_report_counts_right_kinds_and_flags_caught_rule_questions():
    kinds = {"w": "where", "t": "all", "r1": "none", "r2": "topic"}
    report = synthetic_report((("w", "where"), ("t", "topic")), ("r1", "r2"), lambda m: (kinds[m], 0.9, ""))
    assert report == (1, 2, ["t"], ["r2"])


def test_no_synthetic_phrasing_appears_in_the_prompt():
    """Rule 4 of the gate measures generalisation; a phrasing the prompt quotes would measure recall."""
    prompt = LIST_CHECK_PROMPT.casefold()
    for message in [m for m, _ in SYNTHETIC_LIST_ASKS] + list(SYNTHETIC_RULE_QUESTIONS):
        assert message.casefold() not in prompt, message


def test_the_synthetic_asks_cover_the_three_kinds():
    assert {kind for _, kind in SYNTHETIC_LIST_ASKS} == {"where", "all", "topic"}
```

- [ ] **Step 2: Run them and watch them fail**

  Run: `.venv/bin/python -m pytest tests/unit/test_replay_list_check.py -p no:warnings -q`
  Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.replay_list_check'`.

- [ ] **Step 3: Implement `scripts/replay_list_check.py`**

  Keep `replay_router.py`'s docstring pattern: what it reads, that it is read-only, and why it skips `init_observability()`. Give the VM commands from Step 5 below, and name the pass rule's location (spec, "Shipping", step 2).

- [ ] **Step 4: Run the file, then the suite**

  Run: `.venv/bin/python -m pytest tests/unit/test_replay_list_check.py tests/unit/test_no_undefined_names.py -p no:warnings -q && .venv/bin/python -m pytest -p no:warnings -q`
  Expected: all pass. `test_no_undefined_names` covers `scripts/*`, so `main()`'s names are checked without running it.

- [ ] **Step 5: Add the subsection to `SETUP.md`** at the end of Step 11 (verbatim)

````markdown
### Policy-list replay (design 2026-12-09)

The list check (`POLICY_LIST_MODE`) is invisible to experiments, because eval never runs the
router. Its gate is `scripts/replay_list_check.py`, which runs the branch's check on:
- every message the router sent to search;
- the 92 eval questions;
- its own synthetic phrasings.

It prints what each catch would get; topic catches run the real search and show each listed
policy's rerank score. It's read-only and never writes the messages anywhere. The pass rules
are in the design doc (`docs/superpowers/specs/2026-12-09-policy-list-design.md`, "Shipping"):
rules 1–4 gate the merge (step 2), and rule 5 gates switching on (step 4), where
`POLICY_LIST_TOPIC_MIN_SCORE` is tuned from the printed scores.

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
````

- [ ] **Step 6: Commit**

```bash
git add scripts/replay_list_check.py tests/unit/test_replay_list_check.py SETUP.md
git commit -m "feat(scripts): replay_list_check — preview the list check on Phoenix history and the eval sets"
```

---

## After Task 7: the gate (the owner, not the implementer)

1. **Final whole-branch review,** per the execution skill.
2. **The owner pushes the branch,** checks it out in `~/rag-eval` on the VM, runs the two commands from Task 7 Step 5 one at a time, and pastes the output.
3. **The spec's replay rules 1–4 are applied to that output.** They gate the classifier and the merge.
   - **On a fail:** change `LIST_CHECK_PROMPT`, keeping `test_no_synthetic_phrasing_appears_in_the_prompt` green, or change the confidence-floor default, and re-run.
   - **On a pass:** the owner merges and deploys with `POLICY_LIST_MODE=watch` for the watch week (spec, "Shipping", step 3).
4. **Before `on`, rule 5:** every policy listed under a topic catch must be related to its subject. Re-run the replay to cover the watch week, and tune `POLICY_LIST_TOPIC_MIN_SCORE` in `.env` from the printed scores (spec, "Shipping", step 4).
