"""The agent loop: ask the model, run the tools it requests, feed results back, repeat.

Guardrails: input validation, duplicate-call detection, consecutive-error limit,
empty-answer nudge, token budget, tool-output truncation, step limit.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agent_platform.agent.prompts import build_system_prompt
from agent_platform.config import get_settings
from agent_platform.llm.client import AllModelsFailedError, LLMResponse, build_client
from agent_platform.observability.tracing import SpanTracer, TracedModel, TracedToolbox
from agent_platform.sandbox.runner import Sandbox
from agent_platform.tools.base import Toolbox, ToolResult
from agent_platform.tools.combined import CombinedToolbox
from agent_platform.tools.mcp_toolbox import (
    MCPToolbox,
    files_server_params,
    python_server_params,
    sql_server_params,
)
from agent_platform.tools.python_tool import RunPython
from agent_platform.tools.sql import Database, build_sql_registry

logger = logging.getLogger(__name__)

StopReason = Literal[
    "final_answer",
    "max_steps",
    "llm_error",
    "token_budget",
    "too_many_errors",
    "empty_answer",
    "rejected_input",
]

MAX_QUESTION_CHARS = 2000
MAX_TOOL_OUTPUT_CHARS = 4000

LLM_DOWN_MESSAGE = "Sorry, the language model is unavailable right now. Please try again."
NUDGE_MESSAGE = "Please give your final answer to the question now, in plain text."
DUPLICATE_CALL_MESSAGE = (
    "You already made this exact call and its result is above. Use that result, "
    "try a different query, or give your final answer."
)


class ChatModel(Protocol):
    """Anything with this chat() method can drive the agent: the real client or a fake."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


class AgentLike(Protocol):
    """Anything that answers a question: the loop Agent or the GraphAgent."""

    def run(self, question: str) -> AgentResult: ...


@dataclass(frozen=True)
class Step:
    """One tool call the agent made, and what came back."""

    tool: str
    arguments: str
    ok: bool
    result: str


@dataclass
class AgentResult:
    """Everything about one run: the answer, how it got there, and what it cost."""

    question: str
    answer: str
    stop_reason: StopReason
    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_latency_ms: float = 0.0
    models_used: list[str] = field(default_factory=list)
    revisions: int = 0
    critic_notes: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def _normalise_args(arguments: str) -> str:
    """Same arguments written differently ({"a":1} vs { "a": 1 }) count as the same call."""
    try:
        return json.dumps(json.loads(arguments or "{}"), sort_keys=True)
    except json.JSONDecodeError:
        return arguments.strip()


def _truncate(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT_CHARS:
        return text
    hidden = len(text) - MAX_TOOL_OUTPUT_CHARS
    return text[:MAX_TOOL_OUTPUT_CHARS] + f"\n... (output truncated: {hidden} more characters)"


class Agent:
    def __init__(
        self,
        model: ChatModel,
        tools: Toolbox,
        *,
        max_steps: int = 8,
        max_total_tokens: int = 40_000,
        max_consecutive_errors: int = 3,
        system_prompt: str | None = None,
    ) -> None:
        self._model = model
        self._tools = tools
        self._max_steps = max_steps
        self._max_total_tokens = max_total_tokens
        self._max_consecutive_errors = max_consecutive_errors
        self._system_prompt = system_prompt if system_prompt is not None else build_system_prompt()

    def run(self, question: str) -> AgentResult:
        # Guardrail: validate input BEFORE spending any tokens
        q = question.strip()
        if not q:
            return AgentResult(question, "Please ask a question.", "rejected_input")
        if len(q) > MAX_QUESTION_CHARS:
            return AgentResult(
                question,
                f"Your question is too long (max {MAX_QUESTION_CHARS} characters).",
                "rejected_input",
            )

        result = AgentResult(question=q, answer="", stop_reason="max_steps")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": q},
        ]
        schemas = self._tools.schemas()
        seen_calls: set[tuple[str, str]] = set()
        consecutive_errors = 0
        nudged = False

        for _ in range(self._max_steps):
            # THINK
            try:
                reply = self._model.chat(messages, tools=schemas)
            except AllModelsFailedError as exc:
                logger.error("LLM unavailable: %s", exc)
                result.answer = LLM_DOWN_MESSAGE
                result.stop_reason = "llm_error"
                return result

            result.llm_calls += 1
            result.input_tokens += reply.input_tokens
            result.output_tokens += reply.output_tokens
            result.llm_latency_ms += reply.latency_ms
            result.models_used.append(reply.model)
            messages.append(reply.as_message())

            # DONE?
            if not reply.tool_calls:
                text = (reply.content or "").strip()
                if text:
                    result.answer = text
                    result.stop_reason = "final_answer"
                    return result
                # Guardrail: empty answer -> one nudge, then give up cleanly
                if not nudged:
                    nudged = True
                    messages.append({"role": "user", "content": NUDGE_MESSAGE})
                    continue
                result.answer = "I wasn't able to produce an answer. Please try rephrasing."
                result.stop_reason = "empty_answer"
                return result

            # Guardrail: token budget (checked before running more tools)
            if result.total_tokens > self._max_total_tokens:
                result.answer = (
                    f"I stopped because this question used over {self._max_total_tokens} "
                    "tokens. Please ask a narrower question."
                )
                result.stop_reason = "token_budget"
                return result

            # ACT + OBSERVE
            for call in reply.tool_calls:
                key = (call.name, _normalise_args(call.arguments))
                if key in seen_calls:
                    # Guardrail: never re-run an identical call
                    outcome = ToolResult(False, DUPLICATE_CALL_MESSAGE)
                else:
                    seen_calls.add(key)
                    outcome = self._tools.execute(call.name, call.arguments)

                content = _truncate(outcome.content)  # Guardrail: protect the context
                result.steps.append(Step(call.name, call.arguments, outcome.ok, content))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
                consecutive_errors = 0 if outcome.ok else consecutive_errors + 1

            # Guardrail: too many failures in a row -> stop
            if consecutive_errors >= self._max_consecutive_errors:
                result.answer = (
                    "I kept running into errors and couldn't answer reliably. "
                    "Please rephrase or simplify the question."
                )
                result.stop_reason = "too_many_errors"
                return result

        result.answer = (
            f"I couldn't finish within {self._max_steps} steps. "
            "Try a simpler or more specific question."
        )
        return result


Engine = Literal["loop", "graph", "critic"]


def _engine_class(engine: Engine) -> Any:
    if engine in ("graph", "critic"):
        from functools import partial

        from agent_platform.agent.graph import GraphAgent  # local: graph.py imports loop.py

        return partial(GraphAgent, critic=(engine == "critic"))
    return Agent


def build_agent(
    max_steps: int = 8,
    *,
    python: bool = True,
    engine: Engine = "loop",
    tracer: SpanTracer | None = None,
) -> AgentLike:
    """The real agent: Groq models + read-only SQL tools (+ run_python in the sandbox)."""
    db = Database(get_settings().agent_database_url)
    registry = build_sql_registry(db)
    if python:
        registry.register(RunPython(db, Sandbox()))
    model: Any = build_client()
    toolbox: Toolbox = registry
    if tracer:
        model, toolbox = TracedModel(model, tracer), TracedToolbox(toolbox, tracer)
    agent: AgentLike = _engine_class(engine)(model, toolbox, max_steps=max_steps)
    return agent


@contextmanager
def mcp_agent(
    max_steps: int = 8, *, engine: Engine = "loop", tracer: SpanTracer | None = None
) -> Iterator[AgentLike]:
    """The agent using tools THROUGH MCP: SQL, company files and the Python sandbox."""
    with ExitStack() as stack:
        sql = stack.enter_context(MCPToolbox(sql_server_params()))
        files = stack.enter_context(MCPToolbox(files_server_params()))
        python = stack.enter_context(MCPToolbox(python_server_params()))
        model: Any = build_client()
        toolbox: Toolbox = CombinedToolbox([sql, files, python])
        if tracer:
            model, toolbox = TracedModel(model, tracer), TracedToolbox(toolbox, tracer)
        agent: AgentLike = _engine_class(engine)(model, toolbox, max_steps=max_steps)
        yield agent
