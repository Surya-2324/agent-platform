"""Minimal tracing: every agent run becomes a TRACE made of SPANS (LLM calls, tool calls).

Each finished span is written as one JSON line. This is the same model OpenTelemetry and
Langfuse use - built by hand first so the ideas are clear before adding a vendor.
TracedModel / TracedToolbox wrap the real model and toolbox (decorator pattern), so the
agent code does not change at all.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from agent_platform.llm.client import LLMResponse
from agent_platform.tools.base import Toolbox, ToolResult

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRACES_DIR = PROJECT_ROOT / "logs" / "traces"  # logs/ is already git-ignored
MAX_ATTR_CHARS = 300


def _short(value: Any) -> Any:
    """Keep traces small: long strings (prompts, outputs) are cut."""
    if isinstance(value, str) and len(value) > MAX_ATTR_CHARS:
        return value[:MAX_ATTR_CHARS] + "..."
    return value


class SpanTracer(Protocol):
    """Anything that can open a span: the JSONL Tracer, the OtelTracer, or both."""

    def span(
        self, name: str, kind: str, **attrs: Any
    ) -> AbstractContextManager[dict[str, Any]]: ...


class Tracer:
    """Writes spans to a JSONL file. One agent run at a time (not thread-safe, by design)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or TRACES_DIR / f"trace-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._trace_id: str | None = None
        self._parents: list[str] = []

    @contextmanager
    def span(self, name: str, kind: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        """Time a block of work. The yielded dict lets the caller add attributes as it goes."""
        span_id = uuid.uuid4().hex[:12]
        root = self._trace_id is None
        if root:
            self._trace_id = uuid.uuid4().hex[:16]  # a new trace starts with its first span
        parent = self._parents[-1] if self._parents else None
        self._parents.append(span_id)
        started_at = datetime.now(UTC).isoformat()
        start = time.perf_counter()
        status = "ok"
        try:
            yield attrs
        except Exception as exc:
            status = "error"
            attrs["error"] = f"{type(exc).__name__}: {exc}"
            raise  # tracing records failures, it never hides them
        finally:
            self._parents.pop()
            self._write(
                {
                    "trace_id": self._trace_id,
                    "span_id": span_id,
                    "parent_id": parent,
                    "name": name,
                    "kind": kind,
                    "started_at": started_at,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                    "status": status,
                    "attrs": {k: _short(v) for k, v in attrs.items()},
                }
            )
            if root:
                self._trace_id = None

    def _write(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, default=str) + "\n")


class _Chat(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


class TracedModel:
    """Same chat() as the real client; records one llm.chat span per call."""

    def __init__(self, inner: _Chat, tracer: SpanTracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        with self._tracer.span("llm.chat", "llm", messages=len(messages)) as attrs:
            reply = self._inner.chat(messages, tools, max_tokens=max_tokens)
            attrs.update(
                model=reply.model,
                input_tokens=reply.input_tokens,
                output_tokens=reply.output_tokens,
                tool_calls=[c.name for c in reply.tool_calls],
                content=reply.content or "",
            )
            return reply


class TracedToolbox:
    """Same schemas()/execute() as any Toolbox; records one tool.<name> span per call."""

    def __init__(self, inner: Toolbox, tracer: SpanTracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def schemas(self) -> list[dict[str, Any]]:
        return self._inner.schemas()

    def execute(self, name: str, arguments: str) -> ToolResult:
        with self._tracer.span(f"tool.{name}", "tool", arguments=arguments) as attrs:
            result = self._inner.execute(name, arguments)
            attrs.update(ok=result.ok, output_chars=len(result.content), output=result.content)
            return result


# ---------------- OpenTelemetry backend (Phoenix, Langfuse, ... via OTLP) ----------------

OPENINFERENCE_KIND = {"agent": "AGENT", "llm": "LLM", "tool": "TOOL"}
# 127.0.0.1, not "localhost": on Windows localhost may try IPv6 (::1) first, and Phoenix
# is published on 127.0.0.1 only (docker-compose.yml).
PHOENIX_ENDPOINT = "http://127.0.0.1:6006/v1/traces"


def _otel_value(value: Any) -> str | bool | int | float | list[str]:
    """OTel attributes must be primitives (or lists of them): everything else becomes JSON."""
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return str(_short(value))
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return [str(_short(v)) for v in value]
    return str(_short(json.dumps(value, default=str)))


def otel_attributes(name: str, kind: str, attrs: dict[str, Any]) -> dict[str, Any]:
    """Our attrs -> OpenInference names, so LLM-aware UIs show tokens, models, input/output."""
    out: dict[str, Any] = {"openinference.span.kind": OPENINFERENCE_KIND.get(kind, "CHAIN")}
    out.update({f"app.{k}": _otel_value(v) for k, v in attrs.items()})  # keep everything
    if kind == "llm":
        for ours, theirs in (
            ("model", "llm.model_name"),
            ("input_tokens", "llm.token_count.prompt"),
            ("output_tokens", "llm.token_count.completion"),
            ("content", "output.value"),
        ):
            if ours in attrs:
                out[theirs] = _otel_value(attrs[ours])
        if "input_tokens" in attrs and "output_tokens" in attrs:
            out["llm.token_count.total"] = attrs["input_tokens"] + attrs["output_tokens"]
    elif kind == "tool":
        out["tool.name"] = name.removeprefix("tool.")
        if "arguments" in attrs:
            out["input.value"] = _otel_value(attrs["arguments"])
        if "output" in attrs:
            out["output.value"] = _otel_value(attrs["output"])
    elif kind == "agent":
        if "question" in attrs:
            out["input.value"] = _otel_value(attrs["question"])
        if "answer" in attrs:
            out["output.value"] = _otel_value(attrs["answer"])
    return out


class OtelTracer:
    """Same span() interface as Tracer, but emits OpenTelemetry spans.

    Parent/child links come from OTel's context (the currently active span), so nesting
    works exactly like Part 1. Spans are batched and sent in the background.
    """

    def __init__(self, tracer: Any, provider: Any = None) -> None:
        self._tracer = tracer
        self._provider = provider

    @contextmanager
    def span(self, name: str, kind: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        from opentelemetry.trace import Status, StatusCode

        # The except block below records the error; turn off OTel's own recording so the
        # exception does not appear twice on the span.
        with self._tracer.start_as_current_span(
            name, record_exception=False, set_status_on_exception=False
        ) as otel_span:
            try:
                yield attrs
            except Exception as exc:
                attrs["error"] = f"{type(exc).__name__}: {exc}"
                otel_span.record_exception(exc)
                otel_span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            finally:
                otel_span.set_attributes(otel_attributes(name, kind, attrs))

    def close(self) -> None:
        """Flush queued spans. Without this, the last spans of a run can be lost on exit."""
        if self._provider is not None:
            self._provider.shutdown()


def otel_tracer(endpoint: str = PHOENIX_ENDPOINT, project: str = "agent-platform") -> OtelTracer:
    """Build an OTLP/HTTP tracer. Point `endpoint` elsewhere to switch vendor."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": project, "openinference.project.name": project})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    return OtelTracer(provider.get_tracer("agent_platform"), provider)


class CompositeTracer:
    """Fan-out: every span is recorded by every tracer (e.g. JSONL + Phoenix)."""

    def __init__(self, tracers: Sequence[SpanTracer]) -> None:
        self._tracers = list(tracers)

    @contextmanager
    def span(self, name: str, kind: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        with ExitStack() as stack:
            copies = [stack.enter_context(t.span(name, kind, **attrs)) for t in self._tracers]
            try:
                yield attrs
            finally:
                for copy in copies:  # attributes the caller added while the span was open
                    copy.update(attrs)
