"""Ask the agent a question and watch it work.

Usage:
  uv run python scripts/ask.py "How many customers are in Germany?"
  uv run python scripts/ask.py --mcp "How many customers are in Germany?"   # tools via MCP
  uv run python scripts/ask.py --otel "How many customers are in Germany?"  # also to Phoenix
"""

import argparse
import logging
import time
from contextlib import AbstractContextManager, nullcontext
from typing import Any

from agent_platform.agent.loop import AgentLike, AgentResult, build_agent, mcp_agent
from agent_platform.observability.tracing import CompositeTracer, SpanTracer, Tracer, otel_tracer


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


def ask(agent: AgentLike, question: str, via: str, tracer: SpanTracer | None = None) -> None:
    t0 = time.perf_counter()
    root: AbstractContextManager[dict[str, Any]] = (
        tracer.span("agent.run", "agent", question=question) if tracer else nullcontext({})
    )
    with root as attrs:
        result = agent.run(question)
        attrs.update(
            stop_reason=result.stop_reason, tokens=result.total_tokens, answer=result.answer
        )
    show(result, time.perf_counter() - t0, via)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the data analyst agent a question.")
    parser.add_argument("question")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mcp", action="store_true", help="Use tools through the MCP server")
    parser.add_argument("--engine", choices=["loop", "graph", "critic"], default="loop")
    parser.add_argument("--no-trace", action="store_true", help="Do not write a trace file")
    parser.add_argument("--otel", action="store_true", help="Also send traces to Phoenix (OTLP)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    jsonl = None if args.no_trace else Tracer()
    otel = otel_tracer() if args.otel else None
    backends: list[SpanTracer] = [t for t in (jsonl, otel) if t is not None]
    tracer: SpanTracer | None = CompositeTracer(backends) if backends else None

    try:
        if args.mcp:
            with mcp_agent(max_steps=args.max_steps, engine=args.engine, tracer=tracer) as agent:
                ask(agent, args.question, "MCP (stdio)", tracer)
        else:
            agent = build_agent(max_steps=args.max_steps, engine=args.engine, tracer=tracer)
            ask(agent, args.question, "direct", tracer)
    finally:
        if otel:
            otel.close()  # flush queued spans, even after a crash
    if jsonl:
        print(f"Trace written to {jsonl.path}")
    if otel:
        print("Spans sent to Phoenix: http://127.0.0.1:6006 (project agent-platform)")


if __name__ == "__main__":
    main()
