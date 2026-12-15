#!/usr/bin/env python
"""Run the branch's policy-list check on real messages, the eval sets and synthetic phrasings.

The list check (POLICY_LIST_MODE, rag/policy_list.py) is invisible to experiments,
because eval never runs the router. This is its measurement. It reads:
  - every unique message the router recorded as in_scope (Phoenix `classification`
    spans; a message is judged by its newest recording);
  - the questions of the Phoenix datasets named by --datasets (the 92 eval questions);
  - SYNTHETIC_LIST_ASKS and SYNTHETIC_RULE_QUESTIONS below.
For every catch it prints the kind, confidence and topic. While topic lists are on, a
`topic` catch also shows the policies its reply would list, each with its best rerank
score -- the topic search runs for real, so this previews actual replies. They ship off
(config.POLICY_LIST_TOPICS), so a topic verdict is a near miss instead, and rule 4
counts only the kinds served. Under each source it lists the near misses (a list kind
the model gave that resolved to none: under the floor, topic lists off, or a topic
with no subject) and the failed checks (no verdict: a timeout or unparseable output,
after one retry). Then the "all" overview, from the live collection.

The pass rules are in docs/superpowers/specs/2026-12-09-policy-list-design.md,
"Shipping": rules 1-4 gate the merge (step 2); rule 5 gates switching on (step 4) once
topic lists are on, where POLICY_LIST_TOPIC_MIN_SCORE is tuned from the printed scores. The script
applies none of them -- it always exits 0, and the rule is applied by reading.
Rules 1-4 count only when "failed checks in all" is 0: a failed check is no verdict,
and counting it as none would pass rules 1 and 2 without judging the message.

Read-only. It deliberately does NOT call init_observability() -- the documented
exception to CLAUDE.md's "init_observability() first" rule, as in replay_router:
its LLM calls and searches would otherwise be traced into the bot's Phoenix project
beside real traffic. It never calls record_list_check either. Messages are printed,
never written to a file.

Run on the VM (SETUP.md Step 11, "Policy-list replay"), one command at a time:
    cd ~/rag
    LIST="-v /home/sa.ivanov/rag-eval/config.py:/app/config.py \\
          -v /home/sa.ivanov/rag-eval/rag:/app/rag \\
          -v /home/sa.ivanov/rag-eval/scripts:/app/scripts"
    # 1. Assert the branch's code is mounted: prints the list-check prompt hash.
    docker compose -f docker-compose-remote.yml run --rm $LIST --entrypoint python bot \\
      -c "from rag.run_identity import list_check_prompt_sha12; print(list_check_prompt_sha12())"
    # 2. Replay.
    docker compose -f docker-compose-remote.yml run --rm $LIST \\
      -e QDRANT_COLLECTION=compliance_policies_v2 -e BM25_ENABLED=true \\
      --entrypoint python bot scripts/replay_list_check.py
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from rag.policy_catalog import group_titles
from rag.policy_list import check_list, resolve_list, topic_policies
from rag.vector_store import read_policy_titles

_TIMEOUT_S = 60

# Committed phrasings for rule 4. None may appear in LIST_CHECK_PROMPT
# (tests/unit/test_replay_list_check.py), or the rule would measure recall.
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
    # Rule questions that mention policies.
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
    # Questions about a subject that never mention policies: the class behind all five
    # false catches in the first replay (2026-12-10).
    "What are the approved ways to send large files to a client?",
    "What kinds of checks are done before someone joins the company?",
    "What is the company's approach to open-source software?",
    "Who can see the activity logs from my work laptop?",
    "Which details about a new laptop go into the asset register?",
    "Which countries are we not allowed to do business with?",
    "What should I do with paper notes when I leave my desk?",
    "What are the rules for bringing a visitor into the office?",
    "Who approves changes to production systems?",
    "Who keeps the keys to the server room?",
    # The same, in the phrasings those five false catches used, on other subjects.
    "What are the recommended methods for securing a home Wi-Fi network?",
    "What types of records must Team Members keep for each client project?",
    "What is the Company's approach to managing vendor risk?",
    "Who has access to the CCTV recordings?",
    "how do I know which files I can upload to a shared drive?",
)

_PAGE_SIZE = 500  # classification spans per Phoenix request


class Verdict(NamedTuple):
    """One message's list check, as the replay records it."""

    kind: str          # resolved: what the bot would act on
    confidence: float
    topic: str
    model_kind: str    # what the model said; differs when the floor, topic lists being off or a blank topic overrode it
    error: str = ""    # the check failed (timeout, unparseable output): no verdict at all


Check = Callable[[str], Verdict]


def _graphql(phoenix_url: str, query: str) -> dict:
    request = urllib.request.Request(
        f"{phoenix_url.rstrip('/')}/graphql",
        data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
        body = json.load(response)
    if body.get("errors"):
        raise RuntimeError(f"Phoenix GraphQL error: {body['errors']}")
    return body["data"]


def fetch_classifications(phoenix_url: str, project_name: str, limit: int | None = None) -> tuple[list[dict], bool]:
    """Newest-first [{start_time, message, category}] from the project's classification
    spans, page by page until none are left -- or until `limit` spans, and then the bool
    says older ones remain unread (Phoenix's own hasNextPage, so it is exact).
    """
    projects = _graphql(phoenix_url, "{ projects { edges { node { id name } } } }")
    ids = [e["node"]["id"] for e in projects["projects"]["edges"] if e["node"]["name"] == project_name]
    if not ids:
        raise RuntimeError(f"no Phoenix project named {project_name!r}")
    rows: list[dict] = []
    after = None
    while True:
        first = _PAGE_SIZE if limit is None else min(_PAGE_SIZE, limit - len(rows))
        after_arg = f", after: {json.dumps(after)}" if after else ""
        query = (
            "{ node(id: %s) { ... on Project { spans(first: %d%s, sort: {col: startTime, dir: desc}, "
            "filterCondition: \"name == 'classification'\") { pageInfo { hasNextPage endCursor } "
            "edges { node { startTime attributes } } } } } }" % (json.dumps(ids[0]), first, after_arg)
        )
        page = _graphql(phoenix_url, query)["node"]["spans"]
        rows.extend(_classification_row(edge["node"]) for edge in page["edges"])
        more = page["pageInfo"]["hasNextPage"]
        if not more or not page["edges"] or (limit is not None and len(rows) >= limit):
            return rows, more
        after = page["pageInfo"]["endCursor"]


def _classification_row(node: dict) -> dict:
    attributes = node["attributes"]
    if isinstance(attributes, str):
        attributes = json.loads(attributes)
    return {
        "start_time": node["startTime"],
        "message": attributes.get("router_message") or "",
        "category": attributes.get("router_category") or "",
    }


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response:
        return json.load(response)


def fetch_dataset_questions(phoenix_url: str, name: str) -> list[str]:
    """The questions of the Phoenix dataset called `name`; raises when there is none."""
    base = phoenix_url.rstrip("/")
    datasets = _get_json(f"{base}/v1/datasets?limit=100")["data"]
    ids = [d["id"] for d in datasets if d["name"] == name]
    if not ids:
        raise RuntimeError(f"no Phoenix dataset named {name!r}")
    data = _get_json(f"{base}/v1/datasets/{urllib.parse.quote(ids[0], safe='')}/examples")["data"]
    return [e["input"]["question"] for e in data["examples"]]


def in_scope_messages(rows: list[dict]) -> list[str]:
    """Distinct messages whose newest recorded category is in_scope, newest first.

    Rows without a message or a category are skipped, as in replay_router.
    """
    newest: dict[str, dict] = {}
    for row in rows:
        message, category = row.get("message"), row.get("category")
        if not message or not category:
            continue
        kept = newest.get(message)
        if kept is None or row["start_time"] > kept["start_time"]:
            newest[message] = row
    ordered = sorted(newest.values(), key=lambda r: r["start_time"], reverse=True)
    return [r["message"] for r in ordered if r["category"] == "in_scope"]


def _distinct(messages: Iterable[str]) -> Iterable[str]:
    seen = set()
    for message in messages:
        if message not in seen:
            seen.add(message)
            yield message


def find_catches(messages: Iterable[str], check: Check) -> list[tuple[str, str, float, str]]:
    """(message, kind, confidence, topic) for each distinct message not resolved to none.

    In input order, one check() call per distinct message.
    """
    catches = []
    for message in _distinct(messages):
        verdict = check(message)
        if verdict.kind != "none":
            catches.append((message, verdict.kind, verdict.confidence, verdict.topic))
    return catches


def find_near_misses(messages: Iterable[str], check: Check) -> list[tuple[str, str, float, str]]:
    """(message, the model's kind, confidence, topic) for each distinct message the model
    gave a list kind that resolved to none: under the floor, topic lists off, or a topic
    with no subject.

    A list ask here is no prompt problem; a rule question here is how close rules 1 and
    2 came to failing. A failed check is never a near miss: see find_failed.
    """
    near = []
    for message in _distinct(messages):
        verdict = check(message)
        if verdict.kind == "none" and verdict.model_kind != "none":
            near.append((message, verdict.model_kind, verdict.confidence, verdict.topic))
    return near


def find_failed(messages: Iterable[str], check: Check) -> list[tuple[str, str]]:
    """(message, why) for each distinct message whose check failed -- no verdict at all."""
    failed = []
    for message in _distinct(messages):
        error = check(message).error
        if error:
            failed.append((message, error))
    return failed


def synthetic_report(
    asks: Sequence[tuple[str, str]], rules: Sequence[str], check: Check
) -> tuple[int, int, list[str], list[str]]:
    """(asks caught with the right kind, asks, asks missed or mis-kinded, rule questions caught)."""
    right, missed = 0, []
    for message, expected in asks:
        if check(message).kind == expected:
            right += 1
        else:
            missed.append(message)
    caught = [message for message in rules if check(message).kind != "none"]
    return right, len(asks), missed, caught


def _catch_line(message: str, kind: str, confidence: float, topic: str) -> str:
    return f"{kind:<5} {confidence:.2f}  {topic!r:<28} {message[:90]!r}"


def _print_unjudged(messages: Sequence[str], check: Check, floor: float) -> None:
    """The near misses, each with why it resolved to none, then the failed checks."""
    near = find_near_misses(messages, check)
    print(f"near misses (the model said a list kind; resolved to none): {len(near)}")
    for message, model_kind, confidence, topic in near:
        if confidence < floor:
            why = "under the floor"
        elif model_kind == "topic" and not settings.policy_list_topics:
            why = "topic lists off"
        else:
            why = "blank topic"
        print(f"  {_catch_line(message, model_kind, confidence, topic)}  ({why})")
    failed = find_failed(messages, check)
    print(f"failed checks (no verdict, after one retry): {len(failed)} (rule: 0)")
    for message, error in failed:
        print(f"  {message[:90]!r}: {error}")


def _print_topic_preview(message: str) -> None:
    """What the topic reply would list: each policy with its best rerank score."""
    found = topic_policies(message)
    if found.status != "ok":
        print(f"        -> {found.status}")
        return
    for name, score in zip(found.names, found.scores):
        print(f"        - {name} ({'–' if score is None else f'{score:.3f}'})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--phoenix-url", default="http://phoenix:6006")
    parser.add_argument("--limit", type=int, default=None,
                        help="read at most this many classification spans (default: all)")
    parser.add_argument("--floor", type=float, default=settings.policy_list_confidence_floor)
    parser.add_argument("--datasets", default="chatbot-test-v2,e2e-test-v1,role-mismatch-v2")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    # Every input first, so a missing project or dataset fails in seconds, before
    # any LLM call on the shared host.
    rows, older_unread = fetch_classifications(args.phoenix_url, settings.phoenix_project_name, args.limit)
    real = in_scope_messages(rows)
    datasets = [
        (name, fetch_dataset_questions(args.phoenix_url, name))
        for name in (n.strip() for n in args.datasets.split(","))
        if name
    ]

    # One check per distinct message across every source; a failed one is tried once
    # more -- the replay has no worker to protect, and a failure is no verdict.
    results: dict[str, Verdict] = {}

    def check(message: str) -> Verdict:
        if message not in results:
            raw = check_list(message)
            if raw.fallback:
                raw = check_list(message)
            results[message] = Verdict(resolve_list(raw, args.floor).value, raw.confidence, raw.topic,
                                       raw.kind.value, raw.error)
        return results[message]

    topics = settings.policy_list_topics
    print(f"list-check floor: {args.floor}  topic lists: {'on' if topics else 'off'}"
          + (f"  topic floor (POLICY_LIST_TOPIC_MIN_SCORE): {settings.policy_list_topic_min_score}" if topics else ""))

    # 1. Real messages (rules 2 and 3).
    catches = find_catches(real, check)
    print(f"\n== real in_scope messages: {len(real)} unique, {len(catches)} caught")
    if older_unread:
        # Spans come newest first, so the cut is silent otherwise: rules 2 and 3
        # would be judged on a sample that looks complete.
        print(f"note: --limit {args.limit} stopped the read; older classification spans were not read "
              f"-- raise or drop --limit")
    for message, kind, confidence, topic in catches:
        print(_catch_line(message, kind, confidence, topic))
        if kind == "topic":
            _print_topic_preview(message)
    _print_unjudged(real, check, args.floor)

    # 2. Eval datasets (rule 1).
    for name, questions in datasets:
        caught = find_catches(questions, check)
        print(f"\n== dataset {name}: {len(questions)} questions")
        for message, kind, confidence, topic in caught:
            print(_catch_line(message, kind, confidence, topic))
        print(f"eval catches: {len(caught)} (rule: 0)")
        _print_unjudged(questions, check, args.floor)

    # 3. Synthetic phrasings (rule 4), then the topic previews (rule 5). Rule 4 counts the
    # kinds served: while topic lists are off, a topic ask's verdict gets the normal
    # answer and shows among the near misses instead.
    served_asks = tuple((m, k) for m, k in SYNTHETIC_LIST_ASKS if k != "topic" or topics)
    right, total, missed, rules_caught = synthetic_report(served_asks, SYNTHETIC_RULE_QUESTIONS, check)
    expected = dict(SYNTHETIC_LIST_ASKS)
    print("\n== synthetic")
    print(f"synthetic list asks caught with the right kind: {right}/{total} (rule: >= 80%"
          + ("" if topics else "; topic asks are not counted while topic lists are off") + ")")
    for message in missed:
        v = check(message)
        said = f"check failed: {v.error}" if v.error else f"model said {v.model_kind}"
        print(f"  missed (expected {expected[message]}, {said}): "
              f"{_catch_line(message, v.kind, v.confidence, v.topic)}")
    print(f"synthetic rule questions caught: {len(rules_caught)} (rule: 0)")
    for message in rules_caught:
        v = check(message)
        print(f"  caught: {_catch_line(message, v.kind, v.confidence, v.topic)}")
    _print_unjudged([m for m, _ in SYNTHETIC_LIST_ASKS] + list(SYNTHETIC_RULE_QUESTIONS), check, args.floor)
    if topics:
        print("synthetic topic previews:")
        for message, _ in SYNTHETIC_LIST_ASKS:
            v = check(message)
            if v.kind == "topic":
                print(_catch_line(message, v.kind, v.confidence, v.topic))
                _print_topic_preview(message)

    # Every check is done. The gate's total comes before the overview, whose Qdrant
    # read is the last thing that can fail -- and would take the total with it.
    failed_total = sum(1 for verdict in results.values() if verdict.error)
    print(f"\nfailed checks in all: {failed_total} (rules 1-4 count only at 0: rerun until then)")

    # 4. The "all" overview, from the live collection.
    groups = group_titles(read_policy_titles())
    print(f"\n== overview: {sum(len(names) for _, names in groups)} policies")
    for group, names in groups:
        print(f"{group} ({len(names)}): {', '.join(names)}")

    if topics:
        print("\nrule 5 (before on): every policy listed under a topic catch is related to its subject; "
              "else raise POLICY_LIST_TOPIC_MIN_SCORE")
    else:
        print("\nrule 5: topic lists are off, so it waits for the change that turns them on")


if __name__ == "__main__":
    main()
