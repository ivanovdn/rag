from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import rag.observability as obs


def test_record_classification_no_raise_when_phoenix_disabled(monkeypatch):
    # phoenix disabled -> get_tracer() returns a no-op tracer; the call must not raise.
    monkeypatch.setattr(obs.settings, "phoenix_enabled", False)
    assert obs.record_classification("greeting", 0.95, False, "hi") is None
    assert obs.record_classification("in_scope", 0.0, True, "anything") is None


def test_record_classification_records_all_attributes_including_message(monkeypatch):
    # Capture the emitted span with an in-memory exporter and assert every attribute
    # lands — including the audited message text.
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "get_tracer", lambda: provider.get_tracer("test"))

    obs.record_classification("out_of_scope", 0.93, False, "order me a pizza")

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "classification"
    assert span.attributes["router_category"] == "out_of_scope"
    assert span.attributes["router_confidence"] == 0.93
    assert span.attributes["router_fallback"] is False
    assert span.attributes["router_message"] == "order me a pizza"  # audit: full message recorded


def test_record_list_check_records_every_attribute(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "get_tracer", lambda: provider.get_tracer("test"))

    obs.record_list_check(kind="topic", model_kind="topic", confidence=0.91, fallback=False, topic="backups", mode="watch",
                          policies=["Backup Policy", "Password Policy"], outcome="policy_list", served=False,
                          message="Which policies cover backups?")
    obs.record_list_check(kind="none", model_kind="none", confidence=0.2, fallback=True, topic="", mode="on",
                          policies=[], outcome="", served=False, message="hi", error="")

    first, second = exporter.get_finished_spans()
    assert first.name == "list_check"
    a = first.attributes
    assert (a["list_check.kind"], a["list_check.confidence"], a["list_check.fallback"]) == ("topic", 0.91, False)
    assert (a["list_check.topic"], a["list_check.mode"]) == ("backups", "watch")
    assert tuple(a["list_check.policies"]) == ("Backup Policy", "Password Policy") and a["list_check.policy_count"] == 2
    assert (a["list_check.outcome"], a["list_check.served"], a["list_check.error"]) == ("policy_list", False, "")
    assert second.attributes["list_check.policy_count"] == 0


def test_record_list_check_keeps_the_models_own_kind_beside_the_resolved_one(monkeypatch):
    """The floor turning a list kind into none must stay visible: it is how a watch-week
    reader tells a floor problem from a prompt problem."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "get_tracer", lambda: provider.get_tracer("test"))

    obs.record_list_check(kind="none", model_kind="all", confidence=0.7, fallback=True, topic="", mode="watch",
                          policies=[], outcome="", served=False, message="Name every policy")

    (span,) = exporter.get_finished_spans()
    assert (span.attributes["list_check.kind"], span.attributes["list_check.model_kind"]) == ("none", "all")


def test_record_list_check_records_the_message_in_full(monkeypatch):
    """As the router's span does (router_message): a list check must be auditable
    against the message that produced it, from the span alone."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(obs, "get_tracer", lambda: provider.get_tracer("test"))

    obs.record_list_check(kind="all", model_kind="all", confidence=0.9, fallback=False, topic="", mode="watch",
                          policies=["Backup Policy"], outcome="policy_list", served=False,
                          message="Got a list of the policies for me?")

    (span,) = exporter.get_finished_spans()
    assert span.attributes["list_check.message"] == "Got a list of the policies for me?"
