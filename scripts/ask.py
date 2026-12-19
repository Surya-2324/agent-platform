"""Ask the agent a question and watch it work.

Usage:
  uv run python scripts/ask.py "How many customers are in Germany?"
  uv run python scripts/ask.py --mcp "How many customers are in Germany?"   # tools via MCP
"""

import argparse
import logging
import time

from agent_platform.agent.loop import AgentLike, AgentResult, build_agent, mcp_agent


def show(result: AgentResult, wall_s: float, via: str) -> None:
    print(f"\nQ: {result.question}   [tools via {via}]\n")
    for i, step in enumerate(result.steps, 1):
        status = "OK " if step.ok else "ERR"
        print(f"  step {i} [{status}] {step.tool}({step.arguments})")
        print(f"           -> {step.result.replace(chr(10), ' | ')[:160]}")
    print(f"\nA: {result.answer}\n")
    for note in result.critic_notes:
        print(f"  [{note}]")
    print(
        f"stop={result.stop_reason} | llm_calls={result.llm_calls} | "
        f"tool_calls={len(result.steps)} | tokens={result.total_tokens} | "
        f"models={sorted(set(result.models_used))} | time={wall_s:.1f}s"
    )


def ask(agent: AgentLike, question: str, via: str) -> None:
    t0 = time.perf_counter()
    result = agent.run(question)
    show(result, time.perf_counter() - t0, via)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the data analyst agent a question.")
    parser.add_argument("question")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mcp", action="store_true", help="Use tools through the MCP server")
    parser.add_argument("--engine", choices=["loop", "graph", "critic"], default="loop")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.mcp:
        with mcp_agent(max_steps=args.max_steps, engine=args.engine) as agent:
            ask(agent, args.question, "MCP (stdio)")
    else:
        ask(build_agent(max_steps=args.max_steps, engine=args.engine), args.question, "direct")


if __name__ == "__main__":
    main()
