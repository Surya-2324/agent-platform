"""Unit tests for the agent loop using a scripted fake model and fake tools."""

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from agent_platform.agent.graph import GraphAgent
from agent_platform.agent.loop import NUDGE_MESSAGE, Agent
from agent_platform.llm.client import AllModelsFailedError, LLMResponse, ToolCall
from agent_platform.tools.base import Tool, ToolRegistry, ToolResult

# ---------------- fakes and helpers ----------------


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


class BigArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BigOutput(Tool[BigArgs]):
    """Fake tool that returns a huge result."""

    name = "big_output"
    description = "Returns a very long text."
    args_model = BigArgs

    def run(self, args: BigArgs) -> ToolResult:
        return ToolResult(True, "x" * 10_000)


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


ENGINES: dict[str, Any] = {"loop": Agent, "graph": GraphAgent}
_engine: Any = Agent


@pytest.fixture(autouse=True, params=["loop", "graph"])
def engine(request: pytest.FixtureRequest) -> Iterator[str]:
    """Every test in this file runs twice: once per engine. Same tests = proven parity."""
    global _engine
    _engine = ENGINES[request.param]
    yield request.param
    _engine = Agent


def make_agent(model: FakeModel | FailingModel, max_steps: int = 5, **kwargs: Any) -> Any:
    tools = ToolRegistry()
    tools.register(CountRows())
    return _engine(model, tools, max_steps=max_steps, system_prompt="test prompt", **kwargs)


# ---------------- core loop ----------------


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

    second_call = model.seen[1]
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "tool"]
    assert second_call[-1] == {"role": "tool", "tool_call_id": "c1", "content": "91"}

    assert result.llm_calls == 2
    assert result.input_tokens == 20


def test_tool_error_is_fed_back_and_agent_recovers() -> None:
    model = FakeModel(
        [
            reply(calls=[call("count_rows", '{"table": "custmers"}', "c1")]),
            reply(calls=[call("count_rows", '{"table": "customers"}', "c2")]),
            reply("91 customers."),
        ]
    )
    result = make_agent(model).run("How many customers?")

    assert [s.ok for s in result.steps] == [False, True]
    assert "not found" in model.seen[1][-1]["content"]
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


# ---------------- guardrails ----------------


def test_duplicate_call_is_not_executed_twice() -> None:
    model = FakeModel(
        [
            reply(calls=[call("count_rows", '{"table": "customers"}', "c1")]),
            reply(calls=[call("count_rows", '{ "table":"customers" }', "c2")]),
            reply("91 customers."),
        ]
    )
    result = make_agent(model).run("How many customers?")

    assert result.steps[0].ok
    assert not result.steps[1].ok
    assert "already made this exact call" in result.steps[1].result
    assert result.answer == "91 customers."


def test_stops_after_three_consecutive_errors() -> None:
    bad_calls = [
        reply(calls=[call("count_rows", f'{{"table": "missing{i}"}}', f"c{i}")]) for i in range(5)
    ]
    result = make_agent(FakeModel(bad_calls), max_steps=8).run("broken question")

    assert result.stop_reason == "too_many_errors"
    assert len(result.steps) == 3
    assert result.llm_calls == 3


def test_empty_answer_gets_one_nudge() -> None:
    model = FakeModel([reply(""), reply("Here is the answer.")])
    result = make_agent(model).run("hi")

    assert result.answer == "Here is the answer."
    assert result.stop_reason == "final_answer"
    assert model.seen[1][-1] == {"role": "user", "content": NUDGE_MESSAGE}


def test_two_empty_answers_stop_cleanly() -> None:
    result = make_agent(FakeModel([reply(""), reply(None)])).run("hi")
    assert result.stop_reason == "empty_answer"


def test_token_budget_stops_before_running_tools() -> None:
    model = FakeModel([reply(calls=[call("count_rows", '{"table": "customers"}')])])
    result = make_agent(model, max_total_tokens=12).run("How many customers?")

    assert result.stop_reason == "token_budget"
    assert result.steps == []


def test_long_tool_output_is_truncated() -> None:
    tools = ToolRegistry()
    tools.register(BigOutput())
    model = FakeModel([reply(calls=[call("big_output", "{}")]), reply("done")])
    result = _engine(model, tools, system_prompt="test").run("give me everything")

    assert len(result.steps[0].result) < 10_000
    assert "output truncated" in result.steps[0].result


@pytest.mark.parametrize("question", ["", "   ", "x" * 5000])
def test_bad_input_rejected_without_calling_the_model(question: str) -> None:
    result = make_agent(FailingModel()).run(question)
    assert result.stop_reason == "rejected_input"
