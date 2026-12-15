# Policy-list questions — design

Status: draft for the owner's review, 2026-12-09. The policies-page link will be supplied later; the design works without it.

**Shipped scope (the owner, 2026-12-10): `where` and `all`.** The `topic` kind is designed below but ships off (`config.POLICY_LIST_TOPICS`): the merge replay caught ordinary questions as topic asks, and no prompt wording fixed that without moving another boundary. See "Settled after the replays".

## Why

**Some employees ask the bot for the policies themselves, not for a rule.**
- In production (2026-09-22 to 2026-12-09), 6 of the 58 distinct questions that reached search were like this. That's 7 unique strings, because one was sent twice with different punctuation.
- The bot handled none of them well:

| Asked | What the bot replied |
|---|---|
| "Where can I find all company policies?" | "no policy answers this" |
| "Where can I get access these policies?" | "no policy answers this" |
| "Where can I find the latest Code of Conduct guidelines?" | "no policy answers this" |
| "Which policies can you share?" | "no policy answers this" |
| "Could you share the main policies that employees are required to follow?" (sent twice, once ending in `&`) | 2 and 4 quoted clauses (Risk Management 4.5, Anti-Bribery 11.2, …): a sample, not a list |
| "what company policies mention communication" (sent twice) | quoted clauses |

**The cause:**
- The router correctly counts these as policy questions.
- Retrieval finds clauses, never documents.
- So the model either declines or quotes a few clauses.

**The owner's starting idea** was a reply with a link to the page where the policies are published. This design covers all three kinds of ask.

## Goals

**Three kinds of list question, each with its own reply.** The owner chose the kinds and the replies on 2026-12-09.

| Kind | Examples | Reply |
|---|---|---|
| `where` | "Where can I find all company policies?", "Where can I find the latest Code of Conduct guidelines?" | the link |
| `all` | "Which policies can you share?", "Could you share the main policies that employees are required to follow?" | the link and every policy the bot has, grouped by topic |
| `topic` | "what company policies mention communication", "Which policies cover personal data?" (an illustration, not a real message) | the link and the policies on that topic |

**The replies, from the sketches the owner approved.** Exact copy is pinned in the plan. One change from the approved sketch: the topic header now reads "most related", because the list is the closest matches, not a complete list. See "Building the replies".

```
📚 Company policies (52)
All are published here: <link>

IT and security: Access Management Policy, Asset Control Policy, …
Personal data and privacy: General Personal Data Protection Policy, …
…
Ask me a specific question and I'll quote the exact clause.
```

```
Policies most related to "personal data":
• General Personal Data Protection Policy
• Privacy Notice for Team Members
• Data Subject Access Request (DSAR) Policy
• Personal Data Deletion Policy
All are published here: <link>
Ask me a specific question and I'll quote the exact clause.
```

## Non-goals

- **Bare policy titles** (real: "Acceptable Use Policy", "Information Security Policy"). These ask about one policy's content. They keep today's behaviour.
- **Summaries or descriptions** of policies. This version lists names only.
- **A link for each policy.** There's one page link.
- **Follow-up questions** that need the previous message, and **non-English messages**.
- **Any change to the router, or to the answering model's prompt.**

## Anti-goals: a failure even if the feature works

1. **A rule question gets a list instead of its quoted answer.** These real questions must keep today's answers:
   - "How often are compliance policies reviewed and updated?"
   - "What should I do if I notice a violation of company policies?"
   - "What is the company's policy on conflicts of interest?"
   - "Do we have a list of sub-processors, including their locations?"
2. **A list names a policy the bot doesn't have, or a name the model wrote.**
3. **Anything changes for greetings, off-topic or unreadable messages, or for the answer to any non-list question.**
4. **Messages that never reach the list check get slower.**

## Constraints

- **Standing rules:**
  - temperature 0;
  - exactly one worker thread;
  - never cache the LLM client;
  - no new dependencies;
  - imports at the top (except `bot.py`'s documented observability-first deferred imports);
  - `init_observability()` first in entry points.
- **The list check is a plain chat call, like the router: no JSON mode, structured output or tools.** Constrained decoding is one of the five conditions of the Ollama crash (CLAUDE.md gotchas).
- **The list check's prompt uses synthetic examples only.** No real message and no eval question may appear in it, or the replay gate below would measure memorisation.
- **Tests are hermetic:**
  - no network and no Spark (172.20.0.22);
  - mock the LLM, Qdrant and Graph the way existing tests do;
  - unit tests and the committed phrasing list use synthetic text;
  - real messages are read from Phoenix at run time.

  This spec quotes a few real questions, as the 2026-12-04 results doc already does.
- **Teams HTML:**
  - `<p> <b> <i> <ul>/<li> <hr> <br> <code>` are already in use.
  - A link needs `<a href>`, which is new here and must be checked in Teams once.
  - New replies HTML-escape every value they insert: titles contain `&`, the topic comes from the model, and the URL goes inside an attribute.
- **CLAUDE.md stays at 150 lines or fewer.**
- **VM commands are run by the user, one at a time. Merges, pushes and deploys are the user's.**

## Approaches considered (the owner picked B, 2026-12-09)

**A. Teach the router a fifth category.**
- ✅ No added latency.
- ❌ It edits `ROUTER_SYSTEM_PROMPT`, which can shift how other messages are sorted. On 2026-12-08 such an edit started refusing a real English question.

**B. A separate list check after the router, only on `in_scope` messages. Chosen.**
- ✅ The router stays byte-for-byte unchanged, so its sorting can't move. A mistake stays inside the new feature.
- ❌ It costs about 0.6 s on each in-scope question while the feature is in `watch` or `on` mode. The router's own call has a median of 626 ms over 120 production calls, and the list check runs right after it with the model already loaded.
- ❌ One more prompt to maintain.

**C. Keyword rules in code.**
- ✅ Fully predictable.
- ❌ It misses "what documents do we have?" and catches "Do our policies allow me to install software?".

## The design

### Flow (`channels/teams/bot.py::_answer`)

```
router (unchanged) ── greeting / out_of_scope / unintelligible → today's replies
        │ in_scope
        ▼
list check (new; only when POLICY_LIST_MODE is watch or on)
        ├─ none, unsure, or failed ─────→ normal search + answer (today)
        └─ where / all / topic ─────────→ build the reply
              ├─ mode watch → record it on the trace; normal search + answer (today)
              └─ mode on    → send it
```

**Special cases in `on` mode:**
- **`where` with no `POLICIES_PAGE_URL`** goes to the normal search and answer, since there's nothing to point to.
- **A topic search that hits a transient backend failure** gives today's unavailable reply.
- **A topic search that finds nothing** gives the "I couldn't find policies on that topic" reply.
- **Any exception while building a reply** is logged and recorded, then the message goes to the normal search and answer. A list failure is never worse than today.

**In `watch` mode the reply is built exactly as in `on` mode, but not sent.** Its policy names are recorded, so the watch week shows real topic lists. Any failure is recorded and never affects the normal answer.

**With `ROUTER_ENABLED=false` the list check doesn't run either.** That kill switch turns off all classification.

### The list check

- **A new module, the same shape as `rag/router.py`.**
  - One temperature-0 call through `get_llm(settings.router_llm_model or None)`: a single attempt under its own 20-second timeout, not `retry_transient` (settled after the final review, below).
  - It returns `{"kind": "none|where|all|topic", "topic": "<subject or empty>", "confidence": 0..1}`.
  - The output is parsed with the router's tolerant extractor (`rag.response._extract_json`).
- **It never raises.** Any failure or unparseable output gives `none`, marked as a fallback, with the reason kept (`list_check.error`). A confidence outside 0..1, or a boolean, counts as unparseable; a numeric string such as `"0.9"` is read as its number, as the router reads it.
- **It resolves to `none` when:**
  - the result is a fallback;
  - confidence is below `POLICY_LIST_CONFIDENCE_FLOOR`;
  - kind is `topic` with an empty topic.
- **The prompt's boundary rules (my calls):**
  - **`where`** asks where or how to find, open, download or get policy documents, all of them or a named one.
  - **`all`** asks which policies exist, or for a list or overview of the policies, with no subject.
  - **`topic`** asks which policies (plural) exist on a subject.
  - **`none`** is everything else, including:
    - what a policy says, requires or allows, or how to do something;
    - a bare policy title;
    - "which policy covers X?", about one policy, because the normal answer cites that policy and quotes the rule;
    - "do we have a policy on X?";
    - questions about policies as a process (review cycles, reporting violations);
    - lists of things other than policies.

    When unsure, the answer is `none`.
- **Identity stamp:** its prompt hash goes on every root span as `identity.list_check_prompt_sha12`, like `identity.router_prompt_sha12`.

### Building the replies (code only; the model never writes a list)

**`all`:**
- **Titles:** the titles are read from the collection on every overview (`rag.vector_store.read_policy_titles()`), never from the per-process cache `policy_titles()` keeps for the rewrite: nothing restarts the bot after an ingest.
- **Catalog:** a checked-in catalog maps each topic group to its policies' file names, which are the `.docx` stems such as `Access Management Policy [Internal]`.
- **Matching:** catalog entries match stored titles case-insensitively, because ingest title-cases file names: `(AI)` is stored as `(Ai)`.
- **Display name:** the catalog's file name minus a trailing ` [Internal]` or ` [Public]` tag.
- **A stored title the catalog doesn't know** is still listed under "Other policies", by its stored title minus the tag, and logged once per process.
- **A catalog entry missing from the collection** is not listed.
- **Header count:** the number of names listed.

**`topic`:**
- **What it searches:** the normal search (`search_policies`) runs on the user's message verbatim, not on the extracted topic. Prefetch records that turning questions into keywords measurably hurts this retrieval stack.
- **How many results it keeps:** every reranked candidate (`RERANKER_CANDIDATES`), not just the top `RERANKER_TOP_N`.
- **What it lists:** the distinct documents among those candidates, best first, at most 8.
- **Why this is enough, measured 2026-12-09 on Phoenix:**
  - Across 55 real searches, the 25 candidates held a median of 12 distinct policies (minimum 3, maximum 21).
  - The list-type questions held 12 to 18.
  - "what company policies mention communication" held 14, and its six best reranked chunks scored 0.93 to 0.98.

  So the list draws on plenty of policies, and no second search path (such as one best chunk per document) is needed. But it's the most related policies, not every policy that touches the subject. The header says so.
- **The score floor:** only candidates whose rerank score is at least `POLICY_LIST_TOPIC_MIN_SCORE` are kept.
  - This is a separate setting, not `RERANKER_MIN_SCORE`. That one is deliberately inert, and it's tuned for answers: tuning topic lists through it would move normal answers, which anti-goal 3 rules out.
  - The search's own floor still decides "nothing on this topic": it checks the top result against `RERANKER_MIN_SCORE`, as for any question.
  - The topic floor applies only to candidates the reranker actually scored. On the reranker's fallback path no candidate carries a score.
  - Reading a missing score as 0 would turn a reranker outage into "no policies on that topic". The answer path's floor has the same guard (CLAUDE.md, "A relevance setting that never fires").
- **Search outcomes:** `NO_RELEVANT_POLICY_FOUND` gives the empty reply, and `POLICY_SEARCH_UNAVAILABLE` gives the unavailable reply.
- **The extracted topic** is used only for the reply's header, truncated to about 60 characters.

**`where`:** the link, plus the "ask me a specific question" line.

**All replies:**
- they end with "Ask me a specific question and I'll quote the exact clause.";
- they include the link line only when `POLICIES_PAGE_URL` is set;
- they escape every value they insert.

**Draft topic groups,** for the owner or Compliance to review. Each of the 52 documents is in exactly one group:

| Group | Policies |
|---|---|
| Using devices, information and AI | Acceptable Use; Artificial Intelligence (AI) Usage; Clear Desk and Clear Screen; Disposal and Destruction; Document Management Procedure; Information Classification; Information Transfer; Mobile Device and Teleworking; Physical Security and Visitors |
| IT and security | Access Management; Asset Control; Backup; Change Management; Default Workstation Configuration Standard; Encryption; External Host Access; Information Security and Privacy; Logging and Monitoring; Open Source (FOSS) Usage; Password; Patch Management; Secure Development; Threat Intelligence; Vulnerability Management |
| Personal data and privacy | Anonymization and Pseudonymization; Data Breach Response and Notification Procedure; Data Retention; Data Subject Access Request (DSAR); General Personal Data Protection; HIPAA Compliance; Personal Data Deletion; Privacy Notice for Team Members |
| Ethics, conduct and reporting concerns | Anti-Bribery and Anti-Corruption; Background Check; Code of Ethics & Conduct; Fraud Response Plan; Sanctions and High-Risk Jurisdictions; Whistleblowing |
| Incidents, risk and business continuity | Business Continuity and Disaster Recovery (BCDR) Plan; Incident Response; Risk Management |
| People, roles and training | Awareness and Training; Organization Roles and Areas of Responsibility; Resource Management and Sustainability |
| Quality, audits, clients and suppliers | Client Satisfaction Survey Procedure; Corrective Action Procedure; Customer Grading Procedure; Internal Audit Procedure; Management System Review Procedure; Quality Policy; Quarterly Retrospective Procedure; Supplier & Client Management and Evaluation |

### Settings (`config.py`, `.env.example`)

| Key | Default | Meaning |
|---|---|---|
| `POLICY_LIST_MODE` | `off` | `off`: the check never runs, and behaviour is exactly today's. `watch`: the check runs and the reply is built and recorded; users get today's reply. `on`: list replies are sent. |
| `POLICY_LIST_CONFIDENCE_FLOOR` | `0.8` | Below this, the result is `none`. Higher than the router's 0.6, because a false positive takes away a real answer. |
| `POLICIES_PAGE_URL` | empty | The page where the policies are published. Empty means no link line, and `where` goes to the normal search. |
| `POLICY_LIST_TOPIC_MIN_SCORE` | `0.2` | The lowest rerank score for which a policy is listed in a topic reply. The starting value only; it's tuned from the replay's scores before `on` (Shipping, step 4). |

**`POLICIES_PAGE_URL` is not the existing `POLICY_BASE_URL`.** That one is read only at ingest:
- it's the base of each document's stored `doc_link`;
- it still holds a placeholder intranet URL;
- it is never shown to users;
- changing it needs a re-ingest.

**Startup warnings:** `config.inert_env_keys()` warns about keys that can't take effect, as it already does for settings that apply on only one branch:
- `POLICY_LIST_CONFIDENCE_FLOOR`, `POLICIES_PAGE_URL` and `POLICY_LIST_TOPIC_MIN_SCORE` set while the list check can't run (mode `off`, or `ROUTER_ENABLED=false`);
- `POLICY_LIST_TOPIC_MIN_SCORE` set while the reranker is off, since there are then no scores;
- `POLICY_LIST_MODE` set while `ROUTER_ENABLED=false`.

### Phoenix

- **A `list_check` span records:**
  - kind, confidence and fallback, and the model's own kind beside the resolved one;
  - topic and mode;
  - the message, in full, as the router's span does;
  - the policy names listed or that would be listed;
  - whether the reply was served;
  - the error: why the check failed (a timeout, or what the unparseable output was), or why building the reply failed.
- **The topic search runs inside a `topic_policies` span** that records the question it searched, so its embed/search/rerank spans are told apart from the answer's.
- **Root metadata** gains `list_kind` and `list_confidence` whenever the check ran.
- **A served list reply** has outcome `policy_list`, status OK, and metadata `policies_listed`. It is not a failed outcome.

### Eval

- **Eval experiments never see the list check, because eval never runs the router.** The labelled datasets can't measure it; the replay gate below is its measurement.
- **The answering model's prompt is unchanged,** so the rule that agent prompt changes must also run the real-questions dataset doesn't apply.

## Shipping: in this order, each step gated

1. **Build with `POLICY_LIST_MODE=off` by default.** The merged and deployed build behaves exactly as today. All new code is covered by hermetic tests.
2. **Replay gate, before the merge.**
   - **The script:** `scripts/replay_list_check.py`, restored from commit `53b55ed`'s `replay_router.py` and adapted. It's read-only, skips `init_observability()` for the reason that script documents, and prints messages without ever writing them to a file.
   - **Inputs:**
     - every unique message the router recorded as `in_scope` (Phoenix `classification` spans), read page by page until none is left (`--limit` is an optional cap, and the output says when it left older spans unread);
     - the 92 questions of the Phoenix datasets `chatbot-test-v2`, `e2e-test-v1` and `role-mismatch-v2`, fetched by name through Phoenix's `/v1/datasets` API;
     - committed synthetic phrasings: about 20 list asks across the three kinds, and 25 rule questions: 10 that mention policies, and 15 about a subject that never mention them (added after the first replay).
   - **Output:**
     - for each source, every catch with its kind, confidence and topic;
     - while topic lists are on, for every `topic` catch, real or synthetic, the policies its reply would list, each with its best rerank score (the topic search runs for real, so this previews actual replies);
     - for each source, the near misses (a list kind the model gave that resolved to `none`), each marked "under the floor", "topic lists off" or "blank topic";
     - for each source, the failed checks (a timeout or unparseable output, after one retry), each with its reason;
     - the `all` overview built from the live collection;
     - counts, ending with "failed checks in all".
   - **The rule, fixed before any run:**
     1. Zero catches among the 92 eval questions.
     2. Every catch among the real messages is a list or location question when read; bare titles are acceptable either way.
     3. At least 6 of the 7 real list strings in "Why" are caught with the expected kind (the first three `where`, the next three `all`, the last `topic`).
     4. At least 80% of the synthetic list asks are caught with the right kind, and no synthetic rule question is caught.

     Rules 1–4 count only when "failed checks in all" is 0: a failed check is no verdict, and counting it as `none` would pass rules 1 and 2 without judging the message. Otherwise run again. If the same message fails again, its error decides: a timeout points at the host, so run again later; unparseable output is a prompt problem, handled like a failed rule.

     **While topic lists are off,** a `topic` verdict is a near miss, not a catch: rule 3 counts the six `where` and `all` strings and needs at least 5 of them, and rule 4 counts the synthetic `where` and `all` asks.

     If any rule fails, the prompt or the confidence floor changes and the replay runs again. The branch doesn't merge until it passes. The model on the shared host isn't reproducible from run to run, so one passing run is the gate and the watch week is the check.

     These rules gate the classifier only. What a topic list contains is judged at step 4: with the mode `off` or `watch` no list is sent, and the topic floor is an `.env` setting, not code.
3. **Watch week.** Deploy with `POLICY_LIST_MODE=watch`. Once a day, read every `list_check` span whose kind isn't `none`, with its message and would-be reply.
   - A rule question caught sends the prompt back to step 2.
   - A would-be topic list naming an unrelated policy is noted for step 4 (once topic lists are on).
   - While topic lists are off, the spans whose model kind is `topic` are the evidence for the change that turns them on.
4. **On.** Before switching, re-run the replay so it covers the watch week's messages. Once topic lists are on, also apply rule 5:
   - **Rule 5:** every policy listed for a real or synthetic `topic` catch is related to its subject when read.
   - **If an unrelated policy is listed:** raise `POLICY_LIST_TOPIC_MIN_SCORE` in `.env` above its score but below the related ones' scores, then re-run.

   Then, with the owner's go and the URL in `POLICIES_PAGE_URL`, set `POLICY_LIST_MODE=on`. Check it once in Teams, including that the link opens.

## Decided, and by whom

- **By the owner:**
  - the three kinds and their replies (the sketches);
  - approach B;
  - the link is a setting to be filled in later;
  - write the spec and the plan now;
  - ship `where` and `all` only, after two failed replays; topic lists come back as their own change (2026-12-10).
- **My calls, open to the owner's correction:**
  - the boundary rules in the list check's prompt, including that "which policy covers X?" and "do we have a policy on X?" keep the normal answer, and that "where is <one policy>" is a `where`;
  - the topic search runs on the user's message, not the extracted topic;
  - the draft groups;
  - display names without the tag;
  - the `off`/`watch`/`on` mode, and that `watch` builds the reply;
  - the floor at 0.8;
  - the router kill switch also disables the list check;
  - `where` without a link goes to the normal search;
  - a failed build goes to the normal search;
  - at most 8 policies per topic;
  - the "Other policies" group;
  - bare titles stay a non-goal;
  - the setting is named `POLICIES_PAGE_URL`.
- **Settled after the builder check on 2026-12-09 (my calls):**
  - **Topic lists are the most related policies, not a complete list.** That's why the header reads "most related". The measured breadth (above) means no grouped search is needed. A complete list would need a second search path that returns one best chunk per document, which could be a later change if wanted.
  - **Topic lists get their own floor,** `POLICY_LIST_TOPIC_MIN_SCORE`, so tuning them never moves normal answers.
  - **Topic-list quality gates the switch to `on`** (rule 5), not the merge.
- **Settled after the final review on 2026-12-10 (the owner: "everything should be perfect"; my calls):**
  - **The list check makes one attempt under a 20-second timeout** (`LIST_CHECK_TIMEOUT_S`), as the query rewrite does. It runs on every in_scope message on the one worker; with the main timeout (300s remote) and `retry_transient`, a hung host could hold a question about 20 minutes in the check alone. A failed check costs only the list reply.
  - **A confidence outside 0..1 is unparseable.** The floor is the only guard against anti-goal 1, and a percentage, `NaN` or `Infinity` passed it.
  - **The overview reads the titles fresh** (anti-goal 2), as above.
  - **The trace:** the `list_check` span keeps the message and the model's own kind; the topic search is labelled; the recorded output text keeps a link's address.
  - **The replay** prints the near misses for every source, names the model's kind on every synthetic miss, and reads the whole history.
- **Settled after the second review on 2026-12-10 (my calls):**
  - **A failed check is no verdict, never a `none`.** The span records why it failed; the replay retries it once, lists those still failing, and rules 1–4 count only at zero failures.
  - **The trace text's link pattern matches only the renderer's own link shape.** A general pattern backtracked on user text that an escalation reply echoes, stalling the one worker for up to a minute on a large paste.
  - **The `topic_policies` span records the question it searched,** so it reads on its own.
- **Settled after the replays on 2026-12-10:**
  - **Run 1, the reviewed prompt (`5b671e1a09b6`), failed rules 1 and 2;** rules 3 and 4 passed (7/7, 20/20), with zero failed checks. Five questions were caught as `topic`: three eval questions and two real ones. All five ask about a subject without mentioning policies, in phrasings like "the Company's approach to …" and "who has access to …". The floor could not separate them: one scored 0.95, as the real topic ask did.
  - **Run 2, a prompt fix (`f88b6ee19495`: a message that mentions no policy is `none`), passed rule 1 but failed rule 2.** It caught "Do we have any rules for user passwords?", and a probe showed it also catching "Is there a policy about working from home?"; the reviewed prompt answers both normally. Two broader wordings tried before it had each lost a list ask. Every wrong catch was a `topic`; `where` and `all` made none in either run.
  - **The owner shipped `where` and `all` only.** Topic lists are off: `config.POLICY_LIST_TOPICS = False`, a code switch rather than a setting, so turning them on is a change gated by the replay. A `topic` verdict resolves to `none` (the normal answer). The prompt keeps the kind, so topic asks land there and not in `all`, and the span still records the model's kind. The prompt is back to the reviewed `5b671e1a09b6`. `POLICY_LIST_TOPIC_MIN_SCORE` does nothing while they are off, and the startup check names it if set.
  - **The synthetic set keeps 15 rule questions that never mention policies** (my call), five of them in the false catches' phrasings on other subjects: the class that failed, kept for the change that turns topic lists on. The reviewed prompt caught 2 of the 15; a unit test keeps at least 15 in the set.

## Left to the builder

- **Names:** module and function names.
- **Copy:** the exact prompt wording and reply copy, within the rules and sketches above. The plan pins both.
- **The search change:** how `search_policies` keeps every reranked candidate and tells which candidates the reranker scored. An optional parameter, defaulting to today's value, is enough, as long as eval's reading of `_last_search_results` stays as it is.
- **Replay output:** the replay script's output format.
- **The catalog's format:** a Python constant, keyed by file name.
