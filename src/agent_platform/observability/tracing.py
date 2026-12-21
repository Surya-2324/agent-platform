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
from collections.abc import Iterator
from contextlib import contextmanager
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

    def __init__(self, inner: _Chat, tracer: Tracer) -> None:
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

    def __init__(self, inner: Toolbox, tracer: Tracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def schemas(self) -> list[dict[str, Any]]:
        return self._inner.schemas()

    def execute(self, name: str, arguments: str) -> ToolResult:
        with self._tracer.span(f"tool.{name}", "tool", arguments=arguments) as attrs:
            result = self._inner.execute(name, arguments)
            attrs.update(ok=result.ok, output_chars=len(result.content), output=result.content)
            return result
