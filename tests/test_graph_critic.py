"""GraphAgent with the critic on: it fixes answers, and never loses a good draft (no LLM)."""

from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from agent_platform.agent.graph import GraphAgent
from agent_platform.agent.loop import Engine, _engine_class
from agent_platform.llm.client import AllModelsFailedError, LLMResponse, ToolCall
from agent_platform.tools.base import Tool, ToolRegistry, ToolResult

BIGGEST = "What is our biggest product?"
DRAFT = "It is Côte de Blaye."
FIXED = "I interpreted 'biggest' as highest revenue. It is Côte de Blaye."


class PyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str


class FakePython(Tool[PyArgs]):
    """Fake run_python: 'bad...' fails, anything else saves a chart."""

    name = "run_python"
    description = "fake"
    args_model = PyArgs

    def run(self, args: PyArgs) -> ToolResult:
        if args.code.startswith("bad"):
            return ToolResult(False, "Error")
        return ToolResult(True, "Saved files: revenue.png")


class ScriptedModel:
    """Returns replies in order; an exception in the script is raised instead."""

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        self.seen.append(list(messages))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def say(text: str) -> LLMResponse:
    return LLMResponse(text, [], "fake", 1.0, 10, 5)


def python(*codes: str) -> LLMResponse:
    calls = [ToolCall(id=c, name="run_python", arguments=f'{{"code": "{c}"}}') for c in codes]
    return LLMResponse(None, calls, "fake", 1.0, 10, 5)


def make(model: ScriptedModel, **kwargs: Any) -> GraphAgent:
    tools = ToolRegistry()
    tools.register(FakePython())
    return GraphAgent(model, tools, system_prompt="test", critic=True, **kwargs)


def test_good_answer_costs_no_extra_call() -> None:
    result = make(ScriptedModel([say(FIXED)])).run(BIGGEST)
    assert result.answer == FIXED
    assert (result.llm_calls, result.revisions) == (1, 0)


def test_problem_is_sent_back_and_fixed() -> None:
    model = ScriptedModel([say(DRAFT), say(FIXED)])
    result = make(model).run(BIGGEST)
    assert result.answer == FIXED
    assert result.stop_reason == "final_answer"
    assert result.revisions == 1
    feedback = model.seen[1][-1]
    assert feedback["role"] == "user" and "'biggest'" in feedback["content"]


def test_missing_chart_is_fixed_with_a_tool_call() -> None:
    answer = "Chart saved as revenue.png.\n```sql\nSELECT revenue\n```"
    model = ScriptedModel([say("Here is the trend."), python("plot"), say(answer)])
    result = make(model).run("Plot monthly revenue.")
    assert result.answer == answer
    assert [s.tool for s in result.steps] == ["run_python"]
    assert "approved after 1 revision" in result.critic_notes[-1]


def test_revision_limit_stops_the_loop() -> None:
    result = make(ScriptedModel([say(DRAFT)] * 3)).run(BIGGEST)
    assert result.answer == DRAFT
    assert (result.llm_calls, result.revisions) == (3, 2)
    assert "revision limit" in result.critic_notes[-1]


WORSE = "It is Chai, with 999 sold."  # no interpretation AND an invented number


def test_revision_limit_keeps_the_answer_with_fewest_problems() -> None:
    result = make(ScriptedModel([say(DRAFT), say(WORSE), say(WORSE)])).run(BIGGEST)
    assert result.answer == DRAFT


def test_failed_revision_keeps_the_best_draft_not_the_latest() -> None:
    script: list[LLMResponse | Exception] = [say(DRAFT), say(WORSE), AllModelsFailedError("down")]
    assert make(ScriptedModel(script)).run(BIGGEST).answer == DRAFT


@pytest.mark.parametrize(("engine", "has_critic"), [("graph", False), ("critic", True)])
def test_engine_flag_switches_the_critic(engine: Engine, has_critic: bool) -> None:
    agent = _engine_class(engine)(ScriptedModel([]), ToolRegistry(), system_prompt="test")
    assert ("critic" in agent.mermaid()) is has_critic


@pytest.mark.parametrize(
    ("reason", "revision", "options"),
    [
        ("llm_error", [AllModelsFailedError("down")], {}),
        ("max_steps", [python("a"), python("b")], {"max_steps": 1}),
        ("token_budget", [python("a")], {"max_total_tokens": 20}),
        ("too_many_errors", [python("bad1", "bad2", "bad3")], {}),
        ("empty_answer", [say(""), say("")], {}),
    ],
)
def test_failed_revision_keeps_the_draft(
    reason: str, revision: list[LLMResponse | Exception], options: dict[str, Any]
) -> None:
    result = make(ScriptedModel([say(DRAFT), *revision]), **options).run(BIGGEST)
    assert result.answer == DRAFT
    assert result.stop_reason == "final_answer"
    assert f"({reason})" in result.critic_notes[-1]


def test_failure_before_any_draft_is_still_reported() -> None:
    result = make(ScriptedModel([AllModelsFailedError("down")])).run(BIGGEST)
    assert result.stop_reason == "llm_error"


def test_critic_is_off_by_default() -> None:
    agent = GraphAgent(ScriptedModel([say(DRAFT)]), ToolRegistry(), system_prompt="test")
    assert "critic" not in agent.mermaid()
    assert "critic" in make(ScriptedModel([])).mermaid()
    result = agent.run(BIGGEST)
    assert (result.answer, result.critic_notes) == (DRAFT, [])
