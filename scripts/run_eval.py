"""Run the agent on golden tasks and score it automatically.

Usage:
  uv run python scripts/run_eval.py                  # T01-T05 (default)
  uv run python scripts/run_eval.py --ids T06,T15    # specific tasks
  uv run python scripts/run_eval.py --all            # every task, chart tasks included
  uv run python scripts/run_eval.py --all --no-charts  # the old set without chart tasks
  uv run python scripts/run_eval.py --all --mcp      # same, with tools through the MCP servers
"""

import argparse
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from contextlib import AbstractContextManager, ExitStack, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_platform.agent.loop import AgentLike, build_agent, mcp_agent
from agent_platform.config import get_settings
from agent_platform.evaluation.grading import grade
from agent_platform.observability.tracing import (
    CompositeTracer,
    SpanTracer,
    Tracer,
    otel_tracer,
)
from agent_platform.sandbox.runner import Sandbox, SandboxError
from agent_platform.tools.sql import Database

GOLDEN = Path("evals/tasks/golden_v1.jsonl")
RESULTS_DIR = Path("evals/results")


def load_tasks() -> list[dict[str, Any]]:
    lines = GOLDEN.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select_tasks(
    tasks: list[dict[str, Any]], ids: str | None, all_: bool, charts: bool = True
) -> list[dict[str, Any]]:
    if ids:
        wanted = {i.strip() for i in ids.split(",")}
        return [t for t in tasks if t["id"] in wanted]
    if all_:
        return tasks if charts else [t for t in tasks if not t.get("requires_chart")]
    return tasks[:5]


def preflight(need_sandbox: bool) -> None:
    """Refuse to run if the infrastructure is down: an infra failure is not a quality failure."""
    try:
        Database(get_settings().agent_database_url).fetch("SELECT 1")
    except Exception as exc:
        print(f"\n[ABORT] Database not reachable: {type(exc).__name__}")
        print("Start Docker Desktop, run `docker compose up -d`, wait for (healthy), then retry.")
        sys.exit(1)
    if need_sandbox:
        try:
            Sandbox().check()
        except SandboxError as exc:
            print(f"\n[ABORT] {exc}")
            sys.exit(1)


def crash_row(task: dict[str, Any], exc: Exception, seconds: float) -> dict[str, Any]:
    """A result row for a task that crashed, so the run can continue."""
    return {
        "id": task["id"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "passed": False,
        "reason": f"CRASH: {type(exc).__name__}",
        "stop_reason": "crash",
        "llm_calls": 0,
        "tool_calls": 0,
        "tokens": 0,
        "seconds": round(seconds, 2),
        "models": [],
        "answer": "",
    }


def run_tasks(
    agent: AgentLike, tasks: list[dict[str, Any]], pause: float, tracer: SpanTracer | None = None
) -> list[dict[str, Any]]:
    """Run every task with one agent; a crash on one task never stops the run."""
    rows: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        if i:
            time.sleep(pause)  # let the per-minute token budget reset

        t0 = time.perf_counter()  # start the timer BEFORE the try block
        try:
            root: AbstractContextManager[dict[str, Any]] = (
                tracer.span("agent.run", "agent", task=task["id"], question=task["question"])
                if tracer
                else nullcontext({})
            )
            with root as attrs:
                result = agent.run(task["question"])
                attrs.update(
                    stop_reason=result.stop_reason,
                    revisions=result.revisions,
                    tokens=result.total_tokens,
                    critic_notes=result.critic_notes,
                    answer=result.answer,
                )
        except Exception as exc:  # record the crash and keep going
            logging.exception("Task %s crashed", task["id"])
            rows.append(crash_row(task, exc, time.perf_counter() - t0))
            print(f"CRASH {task['id']}  {task['category']:<12} {type(exc).__name__}")
            continue

        seconds = time.perf_counter() - t0
        charts = sum(
            1 for s in result.steps if s.tool == "run_python" and s.ok and ".png" in s.result
        )
        g = grade(task, result.answer, charts=charts)
        rows.append(
            {
                "id": task["id"],
                "category": task["category"],
                "difficulty": task["difficulty"],
                "passed": g.passed,
                "reason": g.reason,
                "stop_reason": result.stop_reason,
                "llm_calls": result.llm_calls,
                "tool_calls": len(result.steps),
                "charts": charts,
                "revisions": result.revisions,
                "critic_notes": result.critic_notes,
                "tools_used": sorted({s.tool for s in result.steps}),
                "tokens": result.total_tokens,
                "seconds": round(seconds, 2),
                "models": sorted(set(result.models_used)),
                "answer": result.answer,
            }
        )
        mark = "PASS" if g.passed else "FAIL"
        print(
            f"{mark}  {task['id']}  {task['category']:<12} {seconds:5.1f}s "
            f"{result.total_tokens:>6} tok  {g.reason}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the agent on the golden set.")
    parser.add_argument("--ids", help="Comma-separated task IDs, e.g. T06,T15")
    parser.add_argument("--all", action="store_true", help="All tasks, including chart tasks")
    parser.add_argument("--no-charts", action="store_true", help="--all without chart tasks")
    parser.add_argument("--pause", type=float, default=30.0, help="Seconds between tasks")
    parser.add_argument("--mcp", action="store_true", help="Use tools through the MCP servers")
    parser.add_argument("--engine", choices=["loop", "graph", "critic"], default="loop")
    parser.add_argument("--no-trace", action="store_true", help="Do not write a trace file")
    parser.add_argument("--otel", action="store_true", help="Also send traces to Phoenix (OTLP)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    route = f"{'mcp' if args.mcp else 'direct'}-{args.engine}"
    tasks = select_tasks(load_tasks(), args.ids, args.all, charts=not args.no_charts)
    preflight(need_sandbox=any(t.get("requires_chart") for t in tasks))

    jsonl = None if args.no_trace else Tracer()
    otel = otel_tracer() if args.otel else None
    backends: list[SpanTracer] = [t for t in (jsonl, otel) if t is not None]
    tracer: SpanTracer | None = CompositeTracer(backends) if backends else None

    print(f"\nRunning {len(tasks)} task(s), tools via {route}...\n")
    try:
        with ExitStack() as stack:  # MCP servers stay up for the whole run, then close
            agent = (
                stack.enter_context(mcp_agent(engine=args.engine, tracer=tracer))
                if args.mcp
                else build_agent(engine=args.engine, tracer=tracer)
            )
            rows = run_tasks(agent, tasks, args.pause, tracer)
    finally:
        if otel:
            otel.close()  # flush queued spans, even after a crash

    # ---------- summary ----------
    passed = sum(r["passed"] for r in rows)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["passed"])

    print(f"\nSCORE: {passed}/{len(rows)} ({100 * passed / max(len(rows), 1):.0f}%)  [{route}]\n")
    for cat, results in sorted(by_cat.items()):
        print(f"  {cat:<13} {sum(results)}/{len(results)}")
    print(f"\n  stop reasons : {dict(Counter(r['stop_reason'] for r in rows))}")
    print(f"  avg tokens   : {sum(r['tokens'] for r in rows) / max(len(rows), 1):,.0f}")
    print(f"  avg seconds  : {sum(r['seconds'] for r in rows) / max(len(rows), 1):.1f}")
    fallback_model = get_settings().fallback_model
    fallback = sum(fallback_model in r["models"] for r in rows)
    print(f"  used fallback: {fallback} task(s)")

    # ---------- save ----------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"run-{stamp}-{route}.json"
    summary = {
        "route": route,
        "passed": passed,
        "total": len(rows),
        "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in by_cat.items()},
        "trace": jsonl.path.name if jsonl else None,  # file in logs/traces/
    }
    out.write_text(
        json.dumps({"run_at": stamp, "summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nSaved full results to {out}")
    if jsonl:
        print(f"Trace written to {jsonl.path}")
    if otel:
        print("Spans sent to Phoenix: http://127.0.0.1:6006 (project agent-platform)")


if __name__ == "__main__":
    main()
