import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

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


def test_the_topic_search_is_labelled_in_the_trace(found, monkeypatch):
    """In watch mode a caught topic question is searched twice. The topic search's
    embed/search/rerank spans nest under topic_policies, so they never read as the
    answer's -- and its rerank span's scores are what rule 5 is tuned from."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(pl, "get_tracer", lambda: tracer)
    found(("Backup Policy [Internal]", 0.9))

    def _prefetch(question, rerank_top_n=None):
        with tracer.start_as_current_span("rerank"):
            return PrefetchResult("ok", "x")

    monkeypatch.setattr(pl, "prefetch", _prefetch)
    topic_policies("which policies cover backups?")

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["rerank"].parent.span_id == spans["topic_policies"].context.span_id
    attributes = spans["topic_policies"].attributes
    assert (attributes["topic_policies.status"], attributes["topic_policies.policy_count"]) == ("ok", 1)
    assert attributes["input.value"] == "which policies cover backups?"  # readable without its parent
