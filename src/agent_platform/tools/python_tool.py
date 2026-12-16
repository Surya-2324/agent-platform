"""run_python: analyse data and draw charts with pandas/matplotlib inside the sandbox."""

from __future__ import annotations

import csv
import io
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import psycopg
from pydantic import BaseModel, ConfigDict, Field

from agent_platform.sandbox.runner import PROJECT_ROOT, SandboxError, SandboxResult
from agent_platform.tools.base import Tool, ToolResult
from agent_platform.tools.sql import clean_select

MAX_DATA_ROWS = 5_000  # rows copied into data.csv
ERROR_TAIL_CHARS = 2_000  # the useful part of a traceback is at the END


class RowSource(Protocol):
    """Anything that can run a query: the real Database or a test fake."""

    def fetch(
        self, query: str, params: tuple[Any, ...] | None = None, max_rows: int = ...
    ) -> tuple[list[str], list[tuple[Any, ...]], bool]: ...


class CodeRunner(Protocol):
    """Anything that can run code: the real Sandbox or a test fake."""

    def run(self, code: str, files: dict[str, str] | None = None) -> SandboxResult: ...


def to_csv(columns: list[str], rows: list[tuple[Any, ...]]) -> str:
    """Exact decimals, empty cells for NULL, \\n line endings."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(
            "" if v is None else format(v, "f") if isinstance(v, Decimal) else v for v in row
        )
    return buf.getvalue()


def _show(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


class RunPythonArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(
        description=(
            "Python code to run. pandas, numpy and matplotlib are available; there is no "
            "internet. Use print() for anything you need to see. Save charts with "
            "plt.savefig('name.png')."
        )
    )
    sql: str | None = Field(
        default=None,
        description=(
            "Optional read-only SELECT. Its result is saved as /work/in/data.csv - "
            "read it with pd.read_csv('/work/in/data.csv')."
        ),
    )


class RunPython(Tool[RunPythonArgs]):
    name = "run_python"
    description = (
        "Run Python (pandas, numpy, matplotlib) in a secure sandbox with no internet. Use it "
        "for charts and for calculations that are awkward in SQL (growth rates, rolling "
        "averages, statistics). Pass `sql` to load data into /work/in/data.csv first. "
        "Only printed output and saved files come back."
    )
    args_model = RunPythonArgs

    def __init__(self, db: RowSource, sandbox: CodeRunner) -> None:
        self._db = db
        self._sandbox = sandbox

    def run(self, args: RunPythonArgs) -> ToolResult:
        notes: list[str] = []
        files: dict[str, str] = {}

        # 1. Data: the HOST runs the SQL with the read-only login; the box only gets a CSV
        if args.sql:
            try:
                query = clean_select(args.sql)
            except ValueError as exc:
                return ToolResult(False, str(exc))
            try:
                columns, rows, truncated = self._db.fetch(query, max_rows=MAX_DATA_ROWS)
            except psycopg.Error as exc:
                return ToolResult(False, f"SQL error: {exc}".strip())
            files["data.csv"] = to_csv(columns, rows)
            notes.append(f"data.csv: {len(rows)} rows, columns: {', '.join(columns)}")
            if truncated:
                notes.append(f"(only the first {MAX_DATA_ROWS} rows - aggregate in SQL instead)")

        # 2. Run the code in the sandbox
        try:
            result = self._sandbox.run(args.code, files)
        except SandboxError as exc:
            return ToolResult(False, f"The Python sandbox is unavailable: {exc}")

        # 3. Explain the outcome in words the model can act on
        parts = notes[:]
        if result.stdout.strip():
            parts.append("Output:\n" + result.stdout.rstrip())
        if result.timed_out:
            parts.append(
                "Timed out: the code took too long. Make it simpler, or aggregate in SQL first."
            )
        elif result.exit_code == 137:
            parts.append(
                "Killed: the code used too much memory. Load fewer rows (aggregate in SQL)."
            )
        elif not result.ok:
            parts.append("Error:\n" + result.stderr.strip()[-ERROR_TAIL_CHARS:])
        if result.files:
            parts.append("Saved files: " + ", ".join(_show(p) for p in result.files))
        if len(parts) == len(notes):  # nothing new was added
            parts.append("(The code ran but printed nothing. Use print() to see results.)")
        return ToolResult(result.ok, "\n".join(parts), files=result.files)
