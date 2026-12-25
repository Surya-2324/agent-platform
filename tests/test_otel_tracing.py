"""OTel backend: spans keep their nesting, carry OpenInference names, and fan out to JSONL too.

Spans go to an in-memory exporter, so these tests need neither Phoenix nor the network.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agent_platform.observability.tracing import (
    CompositeTracer,
    OtelTracer,
    TracedModel,
    TracedToolbox,
    Tracer,
    otel_attributes,
)
from agent_platform.tools.base import ToolRegistry
from tests.test_agent import CountRows, FakeModel, call, reply


@pytest.fixture
def otel() -> tuple[OtelTracer, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return OtelTracer(provider.get_tracer("test"), provider), exporter


def by_name(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {s.name: s for s in exporter.get_finished_spans()}


def test_nested_spans_link_to_their_parent(
    otel: tuple[OtelTracer, InMemorySpanExporter],
) -> None:
    tracer, exporter = otel
    with tracer.span("agent.run", "agent", question="How many?") as attrs:
        with tracer.span("llm.chat", "llm"):
            pass
        attrs["answer"] = "91"
    spans = by_name(exporter)
    root, child = spans["agent.run"], spans["llm.chat"]
    assert root.context is not None and child.context is not None and child.parent is not None
    assert child.context.trace_id == root.context.trace_id
    assert child.parent.span_id == root.context.span_id and root.parent is None
    assert root.attributes is not None
    assert root.attributes["openinference.span.kind"] == "AGENT"
    assert root.attributes["input.value"] == "How many?"
    assert root.attributes["output.value"] == "91"  # added while the span was open


def test_errors_are_recorded_once_and_re_raised(
    otel: tuple[OtelTracer, InMemorySpanExporter],
) -> None:
    tracer, exporter = otel
    with pytest.raises(ValueError), tracer.span("tool.x", "tool"):
        raise ValueError("boom")
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert [e.name for e in span.events] == ["exception"]  # not recorded twice
    assert span.attributes is not None and "boom" in str(span.attributes["app.error"])


def test_traced_model_and_toolbox_get_openinference_names(
    otel: tuple[OtelTracer, InMemorySpanExporter],
) -> None:
    tracer, exporter = otel
    tools = ToolRegistry()
    tools.register(CountRows())
    model = TracedModel(
        FakeModel([reply(calls=[call("count_rows", '{"table": "customers"}')])]), tracer
    )
    TracedToolbox(tools, tracer).execute("count_rows", '{"table": "customers"}')
    model.chat([{"role": "user", "content": "hi"}])

    spans = by_name(exporter)
    llm, tool = spans["llm.chat"].attributes, spans["tool.count_rows"].attributes
    assert llm is not None and tool is not None
    assert llm["openinference.span.kind"] == "LLM"
    assert llm["llm.token_count.prompt"] == 10
    assert llm["llm.token_count.total"] == llm["llm.token_count.prompt"] + int(
        str(llm["llm.token_count.completion"])
    )
    assert tuple(llm["app.tool_calls"]) == ("count_rows",)  # type: ignore[arg-type]
    assert tool["tool.name"] == "count_rows"
    assert tool["input.value"] == '{"table": "customers"}' and tool["output.value"] == "91"


def test_attributes_are_primitives_and_long_values_are_cut() -> None:
    out = otel_attributes("x", "other", {"rows": [{"a": 1}], "text": "y" * 5_000})
    assert out["openinference.span.kind"] == "CHAIN"
    assert json.loads(out["app.rows"]) == [{"a": 1}]  # non-primitive -> JSON string
    assert len(out["app.text"]) < 400


def test_composite_records_every_span_in_both_backends(
    tmp_path: Path, otel: tuple[OtelTracer, InMemorySpanExporter]
) -> None:
    otel_backend, exporter = otel
    jsonl = Tracer(tmp_path / "t.jsonl")
    tracer = CompositeTracer([jsonl, otel_backend])
    with tracer.span("agent.run", "agent", task="T01") as attrs:
        with tracer.span("llm.chat", "llm"):
            pass
        attrs["tokens"] = 42  # added late: both backends must still see it

    lines: list[dict[str, Any]] = [
        json.loads(line) for line in jsonl.path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["name"] for r in lines] == ["llm.chat", "agent.run"]
    assert lines[1]["attrs"] == {"task": "T01", "tokens": 42}
    root = by_name(exporter)["agent.run"].attributes
    assert root is not None and root["app.tokens"] == 42 and root["app.task"] == "T01"
