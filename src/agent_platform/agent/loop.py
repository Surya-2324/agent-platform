"""The agent loop: ask the model, run the tools it requests, feed results back, repeat."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agent_platform.agent.prompts import build_system_prompt
from agent_platform.llm.client import AllModelsFailedError, LLMResponse, build_client
from agent_platform.tools.base import ToolRegistry
from agent_platform.tools.sql import build_sql_registry

logger = logging.getLogger(__name__)

StopReason = Literal["final_answer", "max_steps", "llm_error"]

LLM_DOWN_MESSAGE = "Sorry, the language model is unavailable right now. Please try again."


class ChatModel(Protocol):
    """Anything with this chat() method can drive the agent: the real client or a fake."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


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


class Agent:
    def __init__(
        self,
        model: ChatModel,
        tools: ToolRegistry,
        *,
        max_steps: int = 8,
        system_prompt: str | None = None,
    ) -> None:
        self._model = model
        self._tools = tools
        self._max_steps = max_steps
        # Note the () — we CALL the function to get the prompt text
        self._system_prompt = system_prompt if system_prompt is not None else build_system_prompt()

    def run(self, question: str) -> AgentResult:
        result = AgentResult(question=question, answer="", stop_reason="max_steps")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": question},
        ]
        schemas = self._tools.schemas()

        for _ in range(self._max_steps):
            # THINK: ask the model what to do next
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

            # DONE: no tool calls means this is the final answer
            if not reply.tool_calls:
                result.answer = (reply.content or "").strip()
                result.stop_reason = "final_answer"
                return result

            # ACT + OBSERVE: run each requested tool, send the result back
            for call in reply.tool_calls:
                outcome = self._tools.execute(call.name, call.arguments)
                result.steps.append(Step(call.name, call.arguments, outcome.ok, outcome.content))
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": outcome.content}
                )

        result.answer = (
            f"I couldn't finish within {self._max_steps} steps. "
            "Try a simpler or more specific question."
        )
        return result


def build_agent(max_steps: int = 8) -> Agent:
    """The real agent: Groq models + the read-only SQL tools."""
    return Agent(build_client(), build_sql_registry(), max_steps=max_steps)
