"""Ask the agent a question and watch it work.

Usage: uv run python scripts/ask.py "How many customers are in Germany?"
"""

import argparse
import logging
import time

from agent_platform.agent.loop import build_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the data analyst agent a question.")
    parser.add_argument("question")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    agent = build_agent(max_steps=args.max_steps)
    t0 = time.perf_counter()
    result = agent.run(args.question)
    wall_s = time.perf_counter() - t0

    print(f"\nQ: {result.question}\n")
    for i, step in enumerate(result.steps, 1):
        status = "OK " if step.ok else "ERR"
        print(f"  step {i} [{status}] {step.tool}({step.arguments})")
        print(f"           -> {step.result.replace(chr(10), ' | ')[:160]}")
    print(f"\nA: {result.answer}\n")
    print(
        f"stop={result.stop_reason} | llm_calls={result.llm_calls} | "
        f"tool_calls={len(result.steps)} | tokens in={result.input_tokens} "
        f"out={result.output_tokens} | models={sorted(set(result.models_used))} | "
        f"time={wall_s:.1f}s"
    )


if __name__ == "__main__":
    main()
