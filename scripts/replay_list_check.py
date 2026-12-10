#!/usr/bin/env python
"""Run the branch's policy-list check on real messages, the eval sets and synthetic phrasings.

The list check (POLICY_LIST_MODE, rag/policy_list.py) is invisible to experiments,
because eval never runs the router. This is its measurement. It reads:
  - every unique message the router recorded as in_scope (Phoenix `classification`
    spans; a message is judged by its newest recording);
  - the questions of the Phoenix datasets named by --datasets (the 92 eval questions);
  - SYNTHETIC_LIST_ASKS and SYNTHETIC_RULE_QUESTIONS below.
For every catch it prints the kind, confidence and topic, and for a `topic` catch the
policies its reply would list, each with its best rerank score -- the topic search
runs for real, so this previews actual replies. Then the "all" overview, from the
live collection.

The pass rules are in docs/superpowers/specs/2026-12-09-policy-list-design.md,
"Shipping": rules 1-4 gate the merge (step 2); rule 5 gates switching on (step 4),
where POLICY_LIST_TOPIC_MIN_SCORE is tuned from the printed scores. The script
applies none of them -- it always exits 0, and the rule is applied by reading.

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

# message -> (resolved kind, confidence, topic, the model's own kind)
Check = Callable[[str], tuple[str, float, str, str]]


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


def fetch_classifications(phoenix_url: str, project_name: str, limit: int = 1000) -> list[dict]:
    """Newest-first [{start_time, message, category}] from the project's classification spans."""
    projects = _graphql(phoenix_url, "{ projects { edges { node { id name } } } }")
    ids = [e["node"]["id"] for e in projects["projects"]["edges"] if e["node"]["name"] == project_name]
    if not ids:
        raise RuntimeError(f"no Phoenix project named {project_name!r}")
    query = (
        '{ node(id: "%s") { ... on Project { spans(first: %d, sort: {col: startTime, dir: desc}, '
        "filterCondition: \"name == 'classification'\") { edges { node { startTime attributes } } } } } }"
        % (ids[0], limit)
    )
    edges = _graphql(phoenix_url, query)["node"]["spans"]["edges"]
    rows = []
    for edge in edges:
        attributes = edge["node"]["attributes"]
        if isinstance(attributes, str):
            attributes = json.loads(attributes)
        rows.append(
            {
                "start_time": edge["node"]["startTime"],
                "message": attributes.get("router_message") or "",
                "category": attributes.get("router_category") or "",
            }
        )
    return rows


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
        kind, confidence, topic, _ = check(message)
        if kind != "none":
            catches.append((message, kind, confidence, topic))
    return catches


def find_below_floor(messages: Iterable[str], check: Check) -> list[tuple[str, str, float, str]]:
    """(message, the model's kind, confidence, topic) for each distinct message the model
    gave a list kind that resolved to none: under the floor, or a topic with no subject.

    The near misses. A list ask here is a floor problem, not a prompt problem; a rule
    question here is how close rules 1 and 2 came to failing.
    """
    below = []
    for message in _distinct(messages):
        kind, confidence, topic, model_kind = check(message)
        if kind == "none" and model_kind != "none":
            below.append((message, model_kind, confidence, topic))
    return below


def synthetic_report(
    asks: Sequence[tuple[str, str]], rules: Sequence[str], check: Check
) -> tuple[int, int, list[str], list[str]]:
    """(asks caught with the right kind, asks, asks missed or mis-kinded, rule questions caught)."""
    right, missed = 0, []
    for message, expected in asks:
        if check(message)[0] == expected:
            right += 1
        else:
            missed.append(message)
    caught = [message for message in rules if check(message)[0] != "none"]
    return right, len(asks), missed, caught


def _catch_line(message: str, kind: str, confidence: float, topic: str) -> str:
    return f"{kind:<5} {confidence:.2f}  {topic!r:<28} {message[:90]!r}"


def _print_below_floor(messages: Iterable[str], check: Check) -> None:
    below = find_below_floor(messages, check)
    print(f"below the floor (the model's kind, resolved to none): {len(below)}")
    for message, model_kind, confidence, topic in below:
        print(f"  {_catch_line(message, model_kind, confidence, topic)}")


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
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--floor", type=float, default=settings.policy_list_confidence_floor)
    parser.add_argument("--datasets", default="chatbot-test-v2,e2e-test-v1,role-mismatch-v2")
    args = parser.parse_args()

    # Every input first, so a missing project or dataset fails in seconds, before
    # any LLM call on the shared host.
    rows = fetch_classifications(args.phoenix_url, settings.phoenix_project_name, args.limit)
    real = in_scope_messages(rows)
    datasets = [
        (name, fetch_dataset_questions(args.phoenix_url, name))
        for name in (n.strip() for n in args.datasets.split(","))
        if name
    ]

    # One LLM call per distinct message across every source.
    results: dict[str, tuple[str, float, str, str]] = {}

    def check(message: str) -> tuple[str, float, str, str]:
        if message not in results:
            raw = check_list(message)
            results[message] = (resolve_list(raw, args.floor).value, raw.confidence, raw.topic, raw.kind.value)
        return results[message]

    print(f"list-check floor: {args.floor}  topic floor (POLICY_LIST_TOPIC_MIN_SCORE): "
          f"{settings.policy_list_topic_min_score}")

    # 1. Real messages (rules 2 and 3).
    catches = find_catches(real, check)
    print(f"\n== real in_scope messages: {len(real)} unique, {len(catches)} caught")
    if len(rows) >= args.limit:
        # Spans come newest first, so the cut is silent otherwise: rules 2 and 3
        # would be judged on a sample that looks complete.
        print(f"note: read only the newest {args.limit} classification spans; older messages "
              f"were not checked -- raise --limit")
    for message, kind, confidence, topic in catches:
        print(_catch_line(message, kind, confidence, topic))
        if kind == "topic":
            _print_topic_preview(message)
    _print_below_floor(real, check)

    # 2. Eval datasets (rule 1).
    for name, questions in datasets:
        caught = find_catches(questions, check)
        print(f"\n== dataset {name}: {len(questions)} questions")
        for message, kind, confidence, topic in caught:
            print(_catch_line(message, kind, confidence, topic))
        print(f"eval catches: {len(caught)} (rule: 0)")
        _print_below_floor(questions, check)

    # 3. Synthetic phrasings (rule 4), then the topic previews (rule 5).
    right, total, missed, rules_caught = synthetic_report(SYNTHETIC_LIST_ASKS, SYNTHETIC_RULE_QUESTIONS, check)
    expected = dict(SYNTHETIC_LIST_ASKS)
    print("\n== synthetic")
    print(f"synthetic list asks caught with the right kind: {right}/{total} (rule: >= 80%)")
    for message in missed:
        kind, confidence, topic, model_kind = check(message)
        print(f"  missed (expected {expected[message]}, model said {model_kind}): "
              f"{_catch_line(message, kind, confidence, topic)}")
    print(f"synthetic rule questions caught: {len(rules_caught)} (rule: 0)")
    for message in rules_caught:
        kind, confidence, topic, _ = check(message)
        print(f"  caught: {_catch_line(message, kind, confidence, topic)}")
    _print_below_floor(SYNTHETIC_RULE_QUESTIONS, check)
    print("synthetic topic previews:")
    for message, _ in SYNTHETIC_LIST_ASKS:
        kind, confidence, topic, _ = check(message)
        if kind == "topic":
            print(_catch_line(message, kind, confidence, topic))
            _print_topic_preview(message)

    # 4. The "all" overview, from the live collection.
    groups = group_titles(read_policy_titles())
    print(f"\n== overview: {sum(len(names) for _, names in groups)} policies")
    for group, names in groups:
        print(f"{group} ({len(names)}): {', '.join(names)}")

    print("\nrule 5 (before on): every policy listed under a topic catch is related to its subject; "
          "else raise POLICY_LIST_TOPIC_MIN_SCORE")


if __name__ == "__main__":
    main()
