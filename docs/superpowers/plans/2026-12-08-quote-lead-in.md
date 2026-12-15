# Quote Lead-In Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When a cited quote is an item of a list, the reply shows the line that introduces that list before it, so a quote reads as a sentence and not as a fragment.

**Architecture:** A new pure module `rag/quotes.py` parses the sources string the agent was given back into per-source texts (`parse_sources`, the inverse of `format_sources`). It finds the introducing line for each citation's quote (`quote_lead_in`) and attaches it as `citation["lead_in"]` (`add_lead_ins`). `_run_rag` calls `add_lead_ins` after parsing, and `render_answer` prints `lead_in` inside the quote marks. The model, its prompt and the agent input are untouched. The lead-in is computed in code from the exact text the model saw.

**Tech Stack:** Python 3, stdlib `re` only, and pytest.

**Spec:** No separate spec. The evidence is in Background below, from trace `95b46ce7cbe5…` (2026-12-08 11:07) and the first testing phase's 32 answered replies.

## Background

- The question was "How should I report potential risks? How should I report it?". The first citation was Risk Management Policy 4.5, whose source text the model was given is:
  `4.5. Team Members: Team Members are required to:` / `follow this Policy in their day-to-day work;` / `be aware, note, and report potential risks in their respective domains;` / `perform the assigned mitigating actions.`
- The model quoted only the third line, so the reply showed a lowercase fragment ending in `;` with no subject.
- In the first testing phase, 7 of 32 answered replies (7 of 63 citations) carried such a fragment. Once the model wrote the introducing line itself, with "…". So the rendering this plan adds is a form the model already produces sometimes.
- The model is not asked to do this, for three reasons. It would add output tokens, which the cut-off work (`2026-12-04-cut-off-and-tracing.md`) is reducing. It would change the system prompt and so need an A/B evaluation. And it would happen only some of the time.
- Out of scope: the two other causes in that trace. The Risk Management Policy names no reporting channel, and that question is for the policy owner. The retrieval vocabulary of "risks" kept the Whistleblowing clauses out of the 25 candidates, and that is left alone until the policy owner answers.

## Global Constraints

- No new dependencies. `rag/quotes.py` imports only stdlib, so `channels/teams/bot.py` imports it at module top, per CLAUDE.md's "Imports always at the top of the module". It must not import `rag.tools.search_policies` or anything that loads llama-index, because `init_observability()` must run first.
- `SYSTEM_PROMPT` and `format_sources` are not edited. `system_prompt_sha12` and `agent_input_sha12` (`rag/run_identity.py`) must be identical before and after.
- A lead-in is verbatim text from the same source as the quote. The only text code may add is the joiner " …" when list lines are skipped. Never invent or reword policy text.
- When in doubt, there is no lead-in. Every unmatched or malformed case renders exactly as today.
- Teams HTML stays within `<p> <b> <i> <ul>/<li> <hr>`. The renderer's missing HTML escaping is a known, separate issue: the lead-in is policy text like the quote, and this plan doesn't change escaping.
- Unit tests use synthetic policy text only, never text from `policies/` (internal and gitignored).
- Tests touch no network.

## Review Focus

1. A citation whose `source_number` names a different source than the one the quote came from must get no lead-in, never another clause's introducing line. Test: `test_a_quote_from_another_source_gets_no_lead_in`.
2. A quote spanning several list items, joined by `\n`, takes the lead-in of its first quoted line. Test: `test_a_multi_line_quote_uses_its_first_line`.
3. A chunk text containing a blank line (tables, long clauses) must survive `parse_sources` whole, not be cut at the blank line. Test: `test_parse_sources_inverts_format_sources`, whose fixture includes a blank line.
4. A quote the model trimmed at the end, such as a missing trailing `;`, must still be found. Test: `test_a_quote_without_its_trailing_punctuation_is_found`.
5. `source_number` arriving as a string, as 0, or out of range must not crash, and gives no lead-in unless it is a digit string naming a real source. Test: `test_add_lead_ins_tolerates_odd_source_numbers`.

---

### Task 1: `rag/quotes.py`, which parses the sources and finds lead-ins

**Files:**
- Create: `rag/quotes.py`
- Test: `tests/unit/test_quotes.py`

**Interfaces:**
- Consumes: the text layout `rag.tools.search_policies.format_sources` emits. That function isn't changed, and the test imports it only to pin the round trip.
- Produces:
  - `class SourceText(NamedTuple)` with `doc_title: str`, `clause_number: str`, `clause: str`, `text: str`.
  - `parse_sources(sources: str) -> dict[int, SourceText]`, keyed by the N in `[Source N]`.
  - `quote_lead_in(source: SourceText, quote: str) -> str`, where `""` means none.
  - `add_lead_ins(result: dict, sources: str) -> dict`. It mutates and returns `result`, setting `lead_in` only on citations that get one.

**`parse_sources` layout to invert:**
- Sources are separated by `\n\n[Source N] <doc_title>\n`.
- Then come `Section: …`, an optional `Clause Number: …`, an optional `Clause Name: …`, and a `---` line.
- The chunk text follows, up to the next `\n\n[Source ` or the end of the string.
- It returns `{}` for `""` or for any string without a `[Source 1]` header, including the NO_MATCH output.

**`quote_lead_in` rules.** These are the algorithm; the tests below pin each rule.
1. Normalise both texts the same way: curly quotes `‘’“”` become `'` and `"`, and runs of spaces or tabs collapse to one space. Then split the source text into stripped, non-empty `lines`.
2. `q` is the first non-empty line of the quote, stripped of surrounding `'` and `"`, a leading `…` or `...`, and whitespace. If `len(q) < 15`, return `""`.
3. `i` is the first line index with `lines[i].startswith(q)`, or with `q.startswith(lines[i])` and `len(lines[i]) >= 15`. The second case covers a model that joined two list lines with a space; the length guard stops a short line such as `and` from matching. If there is no such line, or `i == 0`, return `""`.
4. `j` is the largest index `< i` whose line ends with `:`. If there is none, return `""`.
5. `stem = lines[j]`. When `j == 0`, strip the leading number with `^\d+(?:\.\d+)*\.?\s*`. Then, if the stem starts with `source.clause`, drop that prefix and any leading ` :.`.
6. Keep only the stem's last sentence, using a split on `(?<=[.;!?])\s+`. If the result is empty, return `""`.
7. If the normalised quote already contains the stem, return `""`.
8. Return `stem` when `i == j + 1`, otherwise `stem + " …"`.

**Test fixture.** It is synthetic and shaped like the 4.5 clause:

```python
STAFF = SourceText(
    doc_title="Sample Risk Policy", clause_number="4.5", clause="Staff",
    text="4.5. Staff: Staff are required to:\nfollow this Policy in daily work;\n"
         "be aware of and report incidents in their area;\nperform the assigned actions.",
)
```

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_quotes.py`:

```python
def test_a_list_item_gets_its_lead_in():
    assert quote_lead_in(STAFF, "be aware of and report incidents in their area;") == "Staff are required to: …"

def test_the_item_right_after_the_lead_in_needs_no_ellipsis():
    assert quote_lead_in(STAFF, "follow this Policy in daily work;") == "Staff are required to:"

def test_a_quote_from_the_first_line_gets_none():
    assert quote_lead_in(STAFF, "4.5. Staff: Staff are required to:") == ""

def test_a_quote_that_already_carries_the_lead_in_gets_none():
    assert quote_lead_in(STAFF, "Staff are required to: … be aware of and report incidents in their area;") == ""

def test_a_paraphrased_quote_gets_none():
    assert quote_lead_in(STAFF, "staff must report incidents they notice") == ""

def test_a_very_short_quote_gets_none():
    assert quote_lead_in(STAFF, "follow this") == ""

def test_a_quote_without_its_trailing_punctuation_is_found():
    assert quote_lead_in(STAFF, "be aware of and report incidents in their area") == "Staff are required to: …"

def test_a_multi_line_quote_uses_its_first_line():
    q = "follow this Policy in daily work;\nbe aware of and report incidents in their area;"
    assert quote_lead_in(STAFF, q) == "Staff are required to:"

def test_text_without_a_colon_line_gets_none():
    src = SourceText("P", "1.1", "Scope", "1.1. Scope: This Policy covers laptops.\nIt also covers phones and tablets.")
    assert quote_lead_in(src, "It also covers phones and tablets.") == ""

def test_a_long_lead_in_is_cut_to_its_last_sentence():
    src = SourceText("P", "6.1", "Contact Person",
        "6.1. Contact Person: The company names a contact. Whoever finds an incident tells them. Contact information:\n"
        "Service Desk: SOC\nemail: soc@example.com")
    assert quote_lead_in(src, "email: soc@example.com") == "Contact information: …"

def test_a_nested_item_takes_the_nearest_lead_in():
    src = SourceText("P", "5.3", "Process.",
        "5.3. Process. The process has these steps:\nAssessment. The assessment covers:\n"
        "Identification: finding the risks;\nTreatment: acting on them.")
    assert quote_lead_in(src, "Identification: finding the risks;") == "The assessment covers:"

def test_matching_ignores_curly_apostrophes_and_spacing():
    src = SourceText("P", "2.1", "Duties", "2.1. Duties: Staff must:\nprotect the Company’s  data at all times;")
    assert quote_lead_in(src, "protect the Company's data at all times;") == "Staff must:"

def test_parse_sources_inverts_format_sources():
    results = [
        {"doc_title": "Policy A", "section": "Scope", "clause_number": "1.2", "clause": "Devices",
         "text": "1.2. Devices: Rules:\nfirst rule;\n\n| table | row |\nsecond rule."},
        {"doc_title": "Policy B", "section": "General", "clause_number": "", "clause": "", "text": "Plain text."},
    ]
    parsed = parse_sources(format_sources(results))
    assert parsed == {
        1: SourceText("Policy A", "1.2", "Devices", results[0]["text"]),
        2: SourceText("Policy B", "", "", "Plain text."),
    }

def test_parse_sources_of_nothing_is_empty():
    assert parse_sources("") == {}
    assert parse_sources(format_sources([])) == {}

def test_add_lead_ins_sets_lead_in_on_the_cited_source():
    sources = format_sources([{"doc_title": STAFF.doc_title, "section": "Roles", "clause_number": "4.5",
                               "clause": "Staff", "text": STAFF.text}])
    result = {"citations": [{"source_number": 1, "quote": "be aware of and report incidents in their area;"}]}
    assert add_lead_ins(result, sources)["citations"][0]["lead_in"] == "Staff are required to: …"

def test_a_quote_from_another_source_gets_no_lead_in():
    sources = format_sources([
        {"doc_title": "Other", "section": "S", "clause_number": "1.1", "clause": "X", "text": "1.1. X: Unrelated text:\nnothing here at all;"},
        {"doc_title": STAFF.doc_title, "section": "Roles", "clause_number": "4.5", "clause": "Staff", "text": STAFF.text},
    ])
    result = {"citations": [{"source_number": 1, "quote": "be aware of and report incidents in their area;"}]}
    assert "lead_in" not in add_lead_ins(result, sources)["citations"][0]

def test_add_lead_ins_tolerates_odd_source_numbers():
    sources = format_sources([{"doc_title": "P", "section": "S", "clause_number": "4.5", "clause": "Staff", "text": STAFF.text}])
    quote = "be aware of and report incidents in their area;"
    result = {"citations": [
        {"source_number": "1", "quote": quote}, {"source_number": 0, "quote": quote},
        {"source_number": 9, "quote": quote}, {"source_number": None, "quote": quote},
        {"source_number": True, "quote": quote},
    ]}
    cits = add_lead_ins(result, sources)["citations"]
    assert cits[0]["lead_in"] == "Staff are required to: …"
    assert all("lead_in" not in c for c in cits[1:])

def test_add_lead_ins_leaves_malformed_results_alone():
    for result in ({}, {"citations": None}, {"citations": "x"}, {"citations": ["x", {"quote": 5}, {}]}):
        assert add_lead_ins(result, "=== RETRIEVED POLICY SOURCES ===") is result
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/unit/test_quotes.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'rag.quotes'`.

- [ ] **Step 3: Implement `rag/quotes.py`**

Add the module docstring. It should say that the lead-in is computed in code from the exact text the agent saw, why it isn't a prompt rule (see Background, one sentence), and that `parse_sources` is the inverse of `format_sources`, pinned by `test_parse_sources_inverts_format_sources`.

Write `SourceText`, `parse_sources`, `quote_lead_in` (rules 1–8 above) and `add_lead_ins`. In `add_lead_ins`:
- skip any citation that isn't a dict or whose `quote` isn't a non-empty str;
- reject `bool` source numbers explicitly, because `True` is an `int`;
- for anything else, try `int()` on `source_number` and skip on `TypeError` or `ValueError`;
- look up the source and call `quote_lead_in`;
- set `lead_in` only when the result is non-empty.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/unit/test_quotes.py -v`
Expected: all pass.

- [ ] **Step 5: Run the whole suite**

Run: `pytest`
Expected: all pass. That includes `tests/unit/test_no_undefined_names.py`.

- [ ] **Step 6: Commit**

```bash
git add rag/quotes.py tests/unit/test_quotes.py
git commit -m "feat(quotes): find the line introducing a list-item quote, from the sources the agent saw"
```

### Task 2: Wire into `_run_rag` and the renderer

**Files:**
- Modify: `channels/teams/bot.py`. Add the top-level import `from rag.quotes import add_lead_ins`. The `_run_rag` tail becomes `return add_lead_ins(parse_agent_response(str(response)), pre.sources)`.
- Modify: `channels/teams/renderer.py::render_answer`. The quote paragraph becomes `"{lead_in} {quote}"` when `c.get("lead_in")` is truthy, otherwise `"{quote}"` as today.
- Modify: `CLAUDE.md`. Add one Architecture line under `rag/`:
  `  quotes.py          # add_lead_ins(): a list-item quote is shown after the line introducing its list (computed from the sources the agent saw)`
- Test: `tests/unit/test_renderer.py` and `tests/unit/test_bot_search_first.py`.

**Interfaces:**
- Consumes: `add_lead_ins(result: dict, sources: str) -> dict` from Task 1.
- Produces: the `citation["lead_in"]: str` key, read by `render_answer`. `eval/` is not changed: the evaluators score citation fields and quotes, and `lead_in` is a separate key.

- [ ] **Step 1: Write the failing tests**

In `tests/unit/test_renderer.py`:

```python
def test_render_answer_puts_the_lead_in_inside_the_quote():
    result = {"answer": "", "citations": [
        {"doc_title": "P", "clause_number": "4.5", "clause": "Staff",
         "lead_in": "Staff are required to: …", "quote": "be aware;"},
    ]}
    assert '<i>"Staff are required to: … be aware;"</i>' in render_answer(result)
```

In `tests/unit/test_bot_search_first.py`, next to `test_the_sources_reach_the_agent` and in the same style, using `sp.format_sources` for the sources:

```python
def test_a_list_item_quote_comes_back_with_its_lead_in(monkeypatch):
    text = "4.5. Staff: Staff are required to:\nfollow this Policy in daily work;\nbe aware of and report incidents in their area;"
    sources = sp.format_sources([{"doc_title": "P", "section": "Roles", "clause_number": "4.5", "clause": "Staff", "text": text}])
    monkeypatch.setattr(sf, "prefetch", lambda q: sf.PrefetchResult("ok", sources))
    reply = ('{"answer": "a", "citations": [{"source_number": 1, "doc_title": "P", "section": "Roles", '
             '"clause": "Staff", "clause_number": "4.5", "quote": "be aware of and report incidents in their area;"}], '
             '"escalation": {"needed": false, "reason": ""}}')

    class _Agent:
        async def run(self, user_msg):
            return reply

    monkeypatch.setattr("rag.agent.build_agent", lambda: _Agent())
    result = bot._run_rag("How do I report incidents?")
    assert result["citations"][0]["lead_in"] == "Staff are required to: …"
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/unit/test_renderer.py::test_render_answer_puts_the_lead_in_inside_the_quote tests/unit/test_bot_search_first.py::test_a_list_item_quote_comes_back_with_its_lead_in -v`
Expected: both FAIL. The renderer assertion fails because the lead-in is not in the HTML, and the bot test raises `KeyError: 'lead_in'`.

- [ ] **Step 3: Implement the two edits and the CLAUDE.md line** listed under Files.

- [ ] **Step 4: Run the tests and verify they pass**

Run: the same command as Step 2.
Expected: both PASS.

- [ ] **Step 5: Verify that the prompt identity didn't move, and run the whole suite**

Run: `PYTHONPATH=. python -c "from rag.run_identity import prompt_identity; print(prompt_identity())"` on `main` and on the branch. Then run `pytest`.
Expected: identical `system_prompt_sha12` and `agent_input_sha12` on both, and the whole suite passes.

- [ ] **Step 6: Commit**

```bash
git add channels/teams/bot.py channels/teams/renderer.py CLAUDE.md tests/unit/test_renderer.py tests/unit/test_bot_search_first.py
git commit -m "feat(reply): show the line introducing a list-item quote before it"
```

### Task 3: Ship and check in Teams. The user runs these steps on the VM, one command at a time.

**Files:** none.

- [ ] **Step 1:** The user merges and pushes `main`.
- [ ] **Step 2:** On the VM, run `cd ~/rag && git pull && git log --oneline -1`.
- [ ] **Step 3:** Run `GIT_COMMIT=$(git describe --always --dirty) docker compose -f docker-compose-remote.yml up -d --build`.
- [ ] **Step 4:** In Teams, ask "How should I report potential risks?".
  Expected: the Risk Management 4.5 citation reads `"Team Members are required to: … be aware, note, and report potential risks in their respective domains;"`.
- [ ] **Step 5:** In Phoenix, the newest `compliance_request` `output.value` contains `Team Members are required to: …`, and the identity values `system_prompt_sha12` and `agent_input_sha12` are unchanged from the previous deploy.
