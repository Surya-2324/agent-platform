"""Print the agent's answers from an eval results file.

Usage:
  uv run python scripts/show_answers.py                     # latest run, all tasks
  uv run python scripts/show_answers.py --ids T23,T25       # latest run, some tasks
  uv run python scripts/show_answers.py --file evals/results/run-20261128-170529.json
"""

import argparse
import json
from pathlib import Path

RESULTS_DIR = Path("evals/results")


def main() -> None:
    parser = argparse.ArgumentParser(description="Show answers from an eval run.")
    parser.add_argument("--file", help="Results file (default: the latest run)")
    parser.add_argument("--ids", help="Comma-separated task IDs to show")
    args = parser.parse_args()

    path = Path(args.file) if args.file else max(RESULTS_DIR.glob("run-*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    wanted = {i.strip() for i in args.ids.split(",")} if args.ids else None

    print(f"File: {path}\n")
    for row in data["results"]:
        if wanted and row["id"] not in wanted:
            continue
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"=== {row['id']} [{mark}] {row['reason']} | models={row['models']}")
        print(row["answer"])
        print()


if __name__ == "__main__":
    main()
