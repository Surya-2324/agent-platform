"""Compare two eval runs: what got better, what got worse, and what it cost.

Usage:
  uv run python scripts/compare_runs.py --base evals/results/run-20261129-XXXXXX.json
  uv run python scripts/compare_runs.py --base OLD.json --new NEW.json
  (if --new is left out, the latest run file is used)
"""

import argparse
import json
from pathlib import Path
from typing import Any

from agent_platform.config import get_settings

RESULTS_DIR = Path("evals/results")


def load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def route(run: dict[str, Any]) -> str:
    """Old runs were saved before routes existed: they were all 'direct'."""
    return str(run["summary"].get("route", "direct"))


def stats(run: dict[str, Any]) -> dict[str, float]:
    rows = run["results"]
    n = max(len(rows), 1)
    fallback_model = get_settings().fallback_model
    return {
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "avg tokens": sum(r["tokens"] for r in rows) / n,
        "avg seconds": sum(r["seconds"] for r in rows) / n,
        "avg tool calls": sum(r["tool_calls"] for r in rows) / n,
        "fallback tasks": sum(fallback_model in r["models"] for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two eval runs.")
    parser.add_argument("--base", type=Path, required=True, help="The older run (the baseline)")
    parser.add_argument("--new", type=Path, help="The newer run (default: latest run file)")
    args = parser.parse_args()
    new_path = args.new or max(RESULTS_DIR.glob("run-*.json"))

    base, new = load(args.base), load(new_path)
    print(f"\nBASE: {args.base.name} [{route(base)}]")
    print(f"NEW : {new_path.name} [{route(new)}]\n")

    b, n = stats(base), stats(new)
    print(f"  {'metric':<15}{'base':>10}{'new':>10}{'change':>10}")
    for key in b:
        change = n[key] - b[key]
        print(f"  {key:<15}{b[key]:>10.1f}{n[key]:>10.1f}{change:>+10.1f}")

    base_rows = {r["id"]: r for r in base["results"]}
    new_rows = {r["id"]: r for r in new["results"]}
    common = sorted(base_rows.keys() & new_rows.keys())

    flips = [i for i in common if base_rows[i]["passed"] != new_rows[i]["passed"]]
    no_flips = "\nFLIPS: none - every common task kept its result"
    print(f"\nFLIPS ({len(flips)}):" if flips else no_flips)
    for i in flips:
        before = "PASS" if base_rows[i]["passed"] else "FAIL"
        after = "PASS" if new_rows[i]["passed"] else "FAIL"
        print(f"  {i}: {before} -> {after}   now: {new_rows[i]['reason']}")

    wandered = [i for i in common if "read_file" in new_rows[i].get("tools_used", [])]
    if wandered:
        print(f"\nUsed company files on a database question: {', '.join(wandered)}")

    only = sorted(base_rows.keys() ^ new_rows.keys())
    if only:
        print(f"\nIn only one run (not compared): {', '.join(only)}")


if __name__ == "__main__":
    main()
