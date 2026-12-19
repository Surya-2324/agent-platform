"""GraphAgent structure: the graph has the nodes and routes we expect."""

from agent_platform.agent.graph import GraphAgent
from agent_platform.llm.client import LLMResponse
from agent_platform.tools.base import ToolRegistry


class SilentModel:
    def chat(self, messages, tools=None, *, max_tokens=2048):  # type: ignore[no-untyped-def]
        return LLMResponse("ok", [], "fake", 1.0, 1, 1)


def test_graph_has_agent_and_tools_nodes() -> None:
    diagram = GraphAgent(SilentModel(), ToolRegistry(), system_prompt="t").mermaid()
    assert "agent" in diagram and "tools" in diagram
