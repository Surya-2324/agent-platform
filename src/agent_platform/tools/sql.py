"""Read-only SQL tools for the company (Northwind) database."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import psycopg
from pydantic import BaseModel, ConfigDict, Field

from agent_platform.config import get_settings
from agent_platform.tools.base import Tool, ToolRegistry, ToolResult

MAX_ROWS = 50
STATEMENT_TIMEOUT_MS = 5000


class Database:
    """Runs each query in a short-lived, READ-ONLY connection with a timeout."""

    def __init__(self, url: str) -> None:
        self._url = url

    def fetch(
        self,
        query: str,
        params: tuple[Any, ...] | None = None,
        max_rows: int = MAX_ROWS,
    ) -> tuple[list[str], list[tuple[Any, ...]], bool]:
        """Return (column names, rows, truncated?)."""
        with psycopg.connect(self._url, connect_timeout=5) as conn:
            conn.read_only = True  # the database itself refuses any write
            conn.execute(f"SET statement_timeout = {int(STATEMENT_TIMEOUT_MS)}")
            cur = conn.execute(query, params)
            columns = [c.name for c in cur.description] if cur.description else []
            rows = cur.fetchmany(max_rows + 1)
        return columns, rows[:max_rows], len(rows) > max_rows


# ---------- helpers: top level (0 spaces), NOT inside the Database class ----------
def _fmt(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def format_rows(columns: list[str], rows: list[tuple[Any, ...]], truncated: bool) -> str:
    """Compact text table for the model to read."""
    if not rows:
        return "Query returned 0 rows."
    lines = [" | ".join(columns)]
    lines += [" | ".join(_fmt(v) for v in row) for row in rows]
    if truncated:
        lines.append(f"... (showing first {len(rows)} rows only; aggregate in SQL instead)")
    return "\n".join(lines)


# ---------- list_tables ----------
class ListTablesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListTables(Tool[ListTablesArgs]):
    name = "list_tables"
    description = (
        "List all tables in the company database. Call this first to see what data exists."
    )
    args_model = ListTablesArgs

    def __init__(self, db: Database) -> None:
        self._db = db

    def run(self, args: ListTablesArgs) -> ToolResult:
        _, rows, _ = self._db.fetch(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name",
            max_rows=500,
        )
        return ToolResult(True, "Tables: " + ", ".join(str(r[0]) for r in rows))


# ---------- describe_table ----------
class DescribeTableArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(description="Exact table name, e.g. 'orders' or 'order_details'.")


class DescribeTable(Tool[DescribeTableArgs]):
    name = "describe_table"
    description = (
        "Show the columns and data types of one table. "
        "Use this before writing SQL so you use real column names."
    )
    args_model = DescribeTableArgs

    def __init__(self, db: Database) -> None:
        self._db = db

    def run(self, args: DescribeTableArgs) -> ToolResult:
        _, rows, _ = self._db.fetch(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
            (args.table,),
            max_rows=200,
        )
        if not rows:
            return ToolResult(
                False, f"Table '{args.table}' not found. Call list_tables to see valid names."
            )
        cols = "\n".join(f"- {name} ({dtype})" for name, dtype in rows)
        return ToolResult(True, f"Columns of {args.table}:\n{cols}")


def clean_select(query: str) -> str:
    """Return the query without a trailing ';' - or raise ValueError if it is not
    exactly one read-only SELECT (or WITH ... SELECT) statement."""
    q = query.strip().rstrip(";").strip()
    first_word = q.split(None, 1)[0].lower() if q else ""
    if first_word not in {"select", "with"}:
        raise ValueError(
            "Only read-only SELECT queries are allowed. This database cannot be modified."
        )
    if ";" in q:
        raise ValueError("Send exactly one statement (no semicolons inside the query).")
    return q


# ---------- run_sql ----------
class RunSqlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(
        description=(
            "One read-only PostgreSQL SELECT query (WITH ... SELECT is allowed). "
            "No semicolons and no data changes."
        )
    )


class RunSql(Tool[RunSqlArgs]):
    name = "run_sql"
    description = (
        "Run a read-only SQL query on the company database (PostgreSQL) and return up to "
        f"{MAX_ROWS} rows. Only SELECT is allowed. Use describe_table first to check column "
        "names, and aggregate in SQL (SUM, COUNT, GROUP BY) rather than fetching raw rows."
    )
    args_model = RunSqlArgs

    def __init__(self, db: Database) -> None:
        self._db = db

    def run(self, args: RunSqlArgs) -> ToolResult:
        try:
            query = clean_select(args.query)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        try:
            columns, rows, truncated = self._db.fetch(query)
        except psycopg.Error as exc:
            return ToolResult(False, f"SQL error: {exc}".strip())
        return ToolResult(True, format_rows(columns, rows, truncated))


def build_sql_registry(db: Database | None = None) -> ToolRegistry:
    """Registry with all database tools, connected using settings from .env."""
    db = db or Database(get_settings().agent_database_url)
    registry = ToolRegistry()
    registry.register(ListTables(db))
    registry.register(DescribeTable(db))
    registry.register(RunSql(db))
    return registry
