"""GraphAgent: the graph has the nodes we expect, and the critic improves answers safely."""

from agent_platform.agent.graph import GraphAgent
from agent_platform.llm.client import LLMResponse
from agent_platform.tools.base import ToolRegistry
from tests.test_agent import CountRows, FakeModel, call, reply


class SilentModel:
    def chat(self, messages, tools=None, *, max_tokens=2048):  # type: ignore[no-untyped-def]
        return LLMResponse("ok", [], "fake", 1.0, 1, 1)


def test_graph_has_agent_and_tools_nodes() -> None:
    diagram = GraphAgent(SilentModel(), ToolRegistry(), system_prompt="t").mermaid()
    assert "agent" in diagram and "tools" in diagram


def critic_agent(model: FakeModel, max_steps: int = 5) -> GraphAgent:
    tools = ToolRegistry()
    tools.register(CountRows())
    return GraphAgent(model, tools, max_steps=max_steps, system_prompt="t", critic=True)


def test_critic_approves_a_good_answer_without_revising() -> None:
    model = FakeModel([reply("Hello!")])
    result = critic_agent(model).run("hi")
    assert result.answer == "Hello!"
    assert result.revisions == 0
    assert result.llm_calls == 1  # no extra cost on simple questions


def test_critic_sends_back_an_ungrounded_number() -> None:
    model = FakeModel(
        [
            reply(calls=[call("count_rows", '{"table": "customers"}')]),
            reply("There are 95 customers."),  # 95 is invented: the tool said 91
            reply("There are 91 customers.\n```sql\nSELECT count(*) FROM customers\n```"),
        ]
    )
    result = critic_agent(model).run("How many customers?")
    assert result.revisions == 1
    assert "91" in result.answer
    feedback = model.seen[2][-1]
    assert feedback["role"] == "user" and "95" in feedback["content"]


def test_revision_limit_keeps_the_last_answer() -> None:
    model = FakeModel([reply("Plotted!"), reply("Plotted again!"), reply("Still no chart.")])
    result = critic_agent(model, max_steps=8).run("Plot the orders.")
    assert result.revisions == 2
    assert result.answer == "Still no chart."
    assert any("revision limit" in n for n in result.critic_notes)


def test_failed_revision_falls_back_to_the_draft() -> None:
    model = FakeModel([reply("Plotted!"), reply("")])  # the revision produces nothing...
    model._replies.append(reply(None))  # ...twice (nudge, then empty)
    result = critic_agent(model, max_steps=8).run("Plot the orders.")
    assert result.answer == "Plotted!"  # never worse than no critic
    assert result.stop_reason == "final_answer"
