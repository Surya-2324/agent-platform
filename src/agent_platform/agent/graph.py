"""The same agent as loop.py, rebuilt as a LangGraph graph (Phase 4).

agent node  = think (call the model), track metrics, decide: answer / nudge / tools / stop
tools node  = act + observe (run tool calls with the same guardrails)
Routing functions read the state and pick the next node. Behaviour is IDENTICAL to Agent.
"""

from __future__ import annotations

import logging
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent_platform.agent.loop import (
    DUPLICATE_CALL_MESSAGE,
    LLM_DOWN_MESSAGE,
    MAX_QUESTION_CHARS,
    NUDGE_MESSAGE,
    AgentResult,
    ChatModel,
    Step,
    StopReason,
    _normalise_args,
    _truncate,
)
from agent_platform.agent.prompts import build_system_prompt
from agent_platform.llm.client import AllModelsFailedError, ToolCall
from agent_platform.tools.base import Toolbox, ToolResult

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    # APPEND reducers: nodes return only the NEW items
    messages: Annotated[list[dict[str, Any]], operator.add]
    steps: Annotated[list[Step], operator.add]
    models_used: Annotated[list[str], operator.add]
    # OVERWRITE (default): nodes return the new value
    schemas: list[dict[str, Any]]
    pending: list[ToolCall]
    seen_calls: set[tuple[str, str]]
    llm_calls: int
    input_tokens: int
    output_tokens: int
    llm_latency_ms: float
    consecutive_errors: int
    nudged: bool
    answer: str
    stop_reason: StopReason | None


class GraphAgent:
    """Drop-in replacement for Agent: same constructor, same run() -> AgentResult."""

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

        builder = StateGraph(GraphState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", self._after_agent, ["agent", "tools", END])
        builder.add_conditional_edges("tools", self._after_tools, ["agent", END])
        self._graph = builder.compile()

    # ---------------- nodes ----------------
    def _agent_node(self, state: GraphState) -> dict[str, Any]:
        """THINK: one model call, then decide what happens next."""
        if state["llm_calls"] >= self._max_steps:  # same limit as range(max_steps)
            return {
                "answer": f"I couldn't finish within {self._max_steps} steps. "
                "Try a simpler or more specific question.",
                "stop_reason": "max_steps",
            }
        try:
            reply = self._model.chat(state["messages"], tools=state["schemas"])
        except AllModelsFailedError as exc:
            logger.error("LLM unavailable: %s", exc)
            return {"answer": LLM_DOWN_MESSAGE, "stop_reason": "llm_error"}

        update: dict[str, Any] = {
            "llm_calls": state["llm_calls"] + 1,
            "input_tokens": state["input_tokens"] + reply.input_tokens,
            "output_tokens": state["output_tokens"] + reply.output_tokens,
            "llm_latency_ms": state["llm_latency_ms"] + reply.latency_ms,
            "models_used": [reply.model],
            "messages": [reply.as_message()],
            "pending": list(reply.tool_calls),
        }

        if not reply.tool_calls:  # DONE?
            text = (reply.content or "").strip()
            if text:
                return update | {"answer": text, "stop_reason": "final_answer"}
            if not state["nudged"]:  # guardrail: one nudge
                update["messages"] = [
                    reply.as_message(),
                    {"role": "user", "content": NUDGE_MESSAGE},
                ]
                return update | {"nudged": True}
            return update | {
                "answer": "I wasn't able to produce an answer. Please try rephrasing.",
                "stop_reason": "empty_answer",
            }

        total = update["input_tokens"] + update["output_tokens"]
        if total > self._max_total_tokens:  # guardrail: token budget, before running tools
            return update | {
                "pending": [],
                "answer": f"I stopped because this question used over {self._max_total_tokens} "
                "tokens. Please ask a narrower question.",
                "stop_reason": "token_budget",
            }
        return update

    def _tools_node(self, state: GraphState) -> dict[str, Any]:
        """ACT + OBSERVE: run every pending call with the same guardrails as the loop."""
        seen = set(state["seen_calls"])
        errors = state["consecutive_errors"]
        steps: list[Step] = []
        messages: list[dict[str, Any]] = []
        for call in state["pending"]:
            key = (call.name, _normalise_args(call.arguments))
            if key in seen:
                outcome = ToolResult(False, DUPLICATE_CALL_MESSAGE)
            else:
                seen.add(key)
                outcome = self._tools.execute(call.name, call.arguments)
            content = _truncate(outcome.content)
            steps.append(Step(call.name, call.arguments, outcome.ok, content))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            errors = 0 if outcome.ok else errors + 1

        update: dict[str, Any] = {
            "steps": steps,
            "messages": messages,
            "seen_calls": seen,
            "consecutive_errors": errors,
            "pending": [],
        }
        if errors >= self._max_consecutive_errors:
            update |= {
                "answer": "I kept running into errors and couldn't answer reliably. "
                "Please rephrase or simplify the question.",
                "stop_reason": "too_many_errors",
            }
        return update

    # ---------------- routing ----------------
    @staticmethod
    def _after_agent(state: GraphState) -> str:
        if state["stop_reason"]:
            return END
        if state["pending"]:
            return "tools"
        return "agent"  # we just nudged: ask the model again

    @staticmethod
    def _after_tools(state: GraphState) -> str:
        return END if state["stop_reason"] else "agent"

    # ---------------- public API ----------------
    def mermaid(self) -> str:
        """The graph as a Mermaid diagram (paste into Obsidian or docs)."""
        return self._graph.get_graph().draw_mermaid()

    def run(self, question: str) -> AgentResult:
        q = question.strip()
        if not q:
            return AgentResult(question, "Please ask a question.", "rejected_input")
        if len(q) > MAX_QUESTION_CHARS:
            return AgentResult(
                question,
                f"Your question is too long (max {MAX_QUESTION_CHARS} characters).",
                "rejected_input",
            )

        start: GraphState = {
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": q},
            ],
            "steps": [],
            "models_used": [],
            "schemas": self._tools.schemas(),
            "pending": [],
            "seen_calls": set(),
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_latency_ms": 0.0,
            "consecutive_errors": 0,
            "nudged": False,
            "answer": "",
            "stop_reason": None,
        }
        # Each agent+tools round = 2 graph steps; our own max_steps stops us long before this.
        final = self._graph.invoke(start, {"recursion_limit": 2 * self._max_steps + 5})
        return AgentResult(
            question=q,
            answer=final["answer"],
            stop_reason=final["stop_reason"] or "max_steps",
            steps=final["steps"],
            llm_calls=final["llm_calls"],
            input_tokens=final["input_tokens"],
            output_tokens=final["output_tokens"],
            llm_latency_ms=final["llm_latency_ms"],
            models_used=final["models_used"],
        )
