"""Learn LangGraph with a toy: a writer drafts, a critic checks, loop until approved.
No LLM: the point is to see state, nodes, edges, reducers and loops."""

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    question: str
    draft: str
    problems: list[str]  # default reducer: each update OVERWRITES
    notes: Annotated[list[str], operator.add]  # reducer: each update is APPENDED
    revisions: int


def writer(state: State) -> dict[str, Any]:
    """Pretend LLM: the first draft forgets the chart; a revision fixes what the critic said."""
    n = state["revisions"]
    draft = "The largest increase was in 1997-12."
    if state["problems"]:
        draft += " Chart saved: revenue_1997.png."
    return {"draft": draft, "revisions": n + 1, "notes": [f"writer: draft {n + 1}"]}


def critic(state: State) -> dict[str, Any]:
    """A RULE-based check: no LLM, free, instant, never flaky."""
    problems = []
    if "plot" in state["question"].lower() and ".png" not in state["draft"]:
        problems.append("The question asked for a plot, but no chart was saved.")
    return {"problems": problems, "notes": [f"critic: {len(problems)} problem(s)"]}


def route(state: State) -> str:
    """Conditional edge: back to the writer, or finish. The revision cap is a guardrail."""
    if state["problems"] and state["revisions"] < 3:
        return "writer"
    return END


builder = StateGraph(State)
builder.add_node("writer", writer)
builder.add_node("critic", critic)
builder.add_edge(START, "writer")
builder.add_edge("writer", "critic")
builder.add_conditional_edges("critic", route, ["writer", END])
app = builder.compile()


def ask(question: str) -> None:
    start: State = {"question": question, "draft": "", "problems": [], "notes": [], "revisions": 0}
    final = app.invoke(start)
    print(f"\nQ: {question}")
    for note in final["notes"]:
        print("  ", note)
    print("A:", final["draft"])


if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())  # the graph as a Mermaid diagram
    ask("Plot monthly revenue for 1997. Which month had the largest increase?")
    ask("Which month in 1997 had the largest increase?")
