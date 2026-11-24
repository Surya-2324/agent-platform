"""Unit tests for the agent loop using a scripted fake model and a fake tool."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from agent_platform.agent.loop import Agent
from agent_platform.llm.client import AllModelsFailedError, LLMResponse, ToolCall
from agent_platform.tools.base import Tool, ToolRegistry, ToolResult


class CountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str


class CountRows(Tool[CountArgs]):
    """Fake tool: knows only that 'customers' has 91 rows."""

    name = "count_rows"
    description = "Count rows in a table."
    args_model = CountArgs

    def run(self, args: CountArgs) -> ToolResult:
        if args.table == "customers":
            return ToolResult(True, "91")
        return ToolResult(False, f"Table '{args.table}' not found.")


def reply(content: str | None = None, calls: list[ToolCall] | None = None) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=calls or [],
        model="fake-model",
        latency_ms=1.0,
        input_tokens=10,
        output_tokens=5,
    )


def call(name: str, arguments: str, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


class FakeModel:
    """Returns pre-written replies in order, and records every conversation it was sent."""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self._replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        self.seen.append([dict(m) for m in messages])
        return self._replies.pop(0)


class FailingModel:
    """Simulates every model being down."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        raise AllModelsFailedError("all models down")


def make_agent(model: FakeModel | FailingModel, max_steps: int = 5) -> Agent:
    tools = ToolRegistry()
    tools.register(CountRows())
    return Agent(model, tools, max_steps=max_steps, system_prompt="test prompt")


def test_direct_answer_without_tools() -> None:
    result = make_agent(FakeModel([reply("Hello!")])).run("hi")

    assert result.answer == "Hello!"
    assert result.stop_reason == "final_answer"
    assert result.steps == []
    assert result.llm_calls == 1


def test_tool_call_then_answer() -> None:
    model = FakeModel(
        [
            reply(calls=[call("count_rows", '{"table": "customers"}')]),
            reply("There are 91 customers."),
        ]
    )
    result = make_agent(model).run("How many customers?")

    assert result.answer == "There are 91 customers."
    assert [s.tool for s in result.steps] == ["count_rows"]
    assert result.steps[0].ok

    # The 2nd model call must include the tool result, linked by tool_call_id
    second_call = model.seen[1]
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "tool"]
    assert second_call[-1] == {"role": "tool", "tool_call_id": "c1", "content": "91"}

    assert result.llm_calls == 2
    assert result.input_tokens == 20  # tokens add up across calls


def test_tool_error_is_fed_back_and_agent_recovers() -> None:
    model = FakeModel(
        [
            reply(calls=[call("count_rows", '{"table": "custmers"}', "c1")]),  # typo
            reply(calls=[call("count_rows", '{"table": "customers"}', "c2")]),  # fixed
            reply("91 customers."),
        ]
    )
    result = make_agent(model).run("How many customers?")

    assert [s.ok for s in result.steps] == [False, True]
    assert "not found" in model.seen[1][-1]["content"]  # the model SAW the error
    assert result.answer == "91 customers."


def test_stops_at_max_steps() -> None:
    looping = [
        reply(calls=[call("count_rows", '{"table": "customers"}', f"c{i}")]) for i in range(3)
    ]
    result = make_agent(FakeModel(looping), max_steps=3).run("loop forever")

    assert result.stop_reason == "max_steps"
    assert len(result.steps) == 3
    assert result.llm_calls == 3


def test_llm_failure_is_handled() -> None:
    result = make_agent(FailingModel()).run("hi")

    assert result.stop_reason == "llm_error"
    assert "unavailable" in result.answer
