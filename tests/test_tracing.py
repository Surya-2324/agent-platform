"""Tracer: spans are written with timing, nesting, errors; the wrappers record what happened."""

import json
from pathlib import Path
from typing import Any

import pytest

from agent_platform.observability.tracing import TracedModel, TracedToolbox, Tracer
from agent_platform.tools.base import ToolRegistry
from tests.test_agent import CountRows, FakeModel, call, reply


def spans(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_nested_spans_share_a_trace_and_link_to_their_parent(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "t.jsonl")
    with tracer.span("agent.run", "agent", task="T01") as attrs:
        with tracer.span("llm.chat", "llm"):
            pass
        attrs["tokens"] = 42
    child, root = spans(tracer.path)  # children finish (and are written) first
    assert child["trace_id"] == root["trace_id"]
    assert child["parent_id"] == root["span_id"] and root["parent_id"] is None
    assert root["attrs"] == {"task": "T01", "tokens": 42}
    assert root["duration_ms"] >= 0


def test_each_root_span_starts_a_new_trace(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "t.jsonl")
    for _ in range(2):
        with tracer.span("agent.run", "agent"):
            pass
    first, second = spans(tracer.path)
    assert first["trace_id"] != second["trace_id"]


def test_errors_are_recorded_and_re_raised(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "t.jsonl")
    with pytest.raises(ValueError), tracer.span("tool.x", "tool"):
        raise ValueError("boom")
    (record,) = spans(tracer.path)
    assert record["status"] == "error" and "boom" in record["attrs"]["error"]


def test_traced_model_and_toolbox_record_calls(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "t.jsonl")
    tools = ToolRegistry()
    tools.register(CountRows())
    model = TracedModel(
        FakeModel([reply(calls=[call("count_rows", '{"table": "customers"}')])]), tracer
    )
    box = TracedToolbox(tools, tracer)

    model.chat([{"role": "user", "content": "hi"}])
    box.execute("count_rows", '{"table": "customers"}')

    llm, tool = spans(tracer.path)
    assert llm["kind"] == "llm" and llm["attrs"]["tool_calls"] == ["count_rows"]
    assert llm["attrs"]["input_tokens"] == 10
    assert tool["name"] == "tool.count_rows" and tool["attrs"]["ok"] is True
    assert tool["attrs"]["output"] == "91"


def test_long_values_are_cut(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "t.jsonl")
    with tracer.span("x", "tool", output="y" * 5_000):
        pass
    (record,) = spans(tracer.path)
    assert len(record["attrs"]["output"]) < 400
