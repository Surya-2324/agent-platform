"""Print traces as trees: where the time and the tokens went in each agent run.

Usage:
  uv run python scripts/show_trace.py                       # latest trace file
  uv run python scripts/show_trace.py --task T19            # one task only
  uv run python scripts/show_trace.py --file logs/traces/trace-....jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

TRACES_DIR = Path("logs/traces")


def load(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def describe(span: dict[str, Any]) -> str:
    a = span["attrs"]
    if span["kind"] == "llm":
        model = str(a.get("model", "?")).split("/")[-1]
        nxt = ", ".join(a.get("tool_calls") or []) or "answer"
        return f"{model}  in={a.get('input_tokens')} out={a.get('output_tokens')}  -> {nxt}"
    if span["kind"] == "tool":
        return "ok" if a.get("ok") else "ERROR " + str(a.get("output", ""))[:70]
    if span["kind"] == "agent":
        return (
            f"{a.get('task', '')}  stop={a.get('stop_reason')}  "
            f"revisions={a.get('revisions')}  tokens={a.get('tokens')}"
        )
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Show agent traces as trees.")
    parser.add_argument("--file", type=Path, help="Trace file (default: latest)")
    parser.add_argument("--task", help="Only this task id, e.g. T19")
    args = parser.parse_args()

    path = args.file or max(TRACES_DIR.glob("trace-*.jsonl"))
    spans = load(path)
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    roots: list[dict[str, Any]] = []
    for s in spans:
        if s["parent_id"]:
            children[s["parent_id"]].append(s)
        else:
            roots.append(s)

    print(f"Trace file: {path}")
    for root in sorted(roots, key=lambda s: s["started_at"]):
        if args.task and root["attrs"].get("task") != args.task:
            continue
        kids = sorted(children[root["span_id"]], key=lambda s: s["started_at"])
        llm_ms = sum(k["duration_ms"] for k in kids if k["kind"] == "llm")
        tool_ms = sum(k["duration_ms"] for k in kids if k["kind"] == "tool")
        other_ms = root["duration_ms"] - llm_ms - tool_ms
        print(f"\n{root['name']}  {root['duration_ms'] / 1000:.1f}s  {describe(root)}")
        print(
            f"   time: llm {llm_ms / 1000:.1f}s | tools {tool_ms / 1000:.1f}s | "
            f"other {other_ms / 1000:.1f}s"
        )
        for k in kids:
            mark = "x" if k["status"] == "error" else "+"
            print(f"   {mark} {k['name']:<20} {k['duration_ms'] / 1000:6.2f}s  {describe(k)}")
        for note in root["attrs"].get("critic_notes") or []:
            print(f"   [{note}]")


if __name__ == "__main__":
    main()
