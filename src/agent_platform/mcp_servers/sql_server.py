"""MCP server exposing the read-only Northwind SQL tools.

Run over stdio:  uv run python -m agent_platform.mcp_servers.sql_server
(It waits silently for a client on stdin; press Ctrl+C to stop.)

This is a thin ADAPTER: all logic and safety live in the existing ToolRegistry.
"""

from __future__ import annotations

import json
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from agent_platform.tools.base import ToolRegistry
from agent_platform.tools.sql import build_sql_registry

# MCPServer creates the Northwind server; `instructions` tells any client
# how to use the tools (like a system prompt that travels with the server).
mcp = MCPServer(
    "northwind-sql",
    instructions=(
        "Read-only access to the Northwind Traders company database"
        "Call list_tables first, describe_table before writing SQL, then run_sql"
    ),
)

_registry: ToolRegistry | None = None


def use_registry(registry: ToolRegistry) -> None:
    """Swap in a different registry(test use fakes, so not database is needed)."""
    global _registry
    _registry = registry


def _tools() -> ToolRegistry:
    """create the real registry on first use(lazy:importing this file needs no db)"""
    global _registry
    if _registry is None:
        _registry = build_sql_registry()
    return _registry


def _run(name: str, args: dict[str, str]) -> str:
    """pass the call to our exisiting, tested tools. errors become MCP tool errors"""

    result = _tools().execute(name, json.dumps(args))
    if not result.ok:
        # ToolError = an EXPECTED error whose message is safe to show the client.
        # Any other exception is masked by the SDK as "Error executing tool ...".
        raise ToolError(result.content)

    return result.content


# @mcp.tool() turns a normal Python function into an MCP tool: the SDK reads the
# function name, then the docstring (description), then the type hints (schema).
@mcp.tool()
def list_tables() -> str:
    """list all tables in the company database. call this first ton see what data exists"""
    return _run("list_tables", {})


"""
Annotated[str,Field(description=_)]
-> it adds the description to an argument which bcomes part of the schema clients see
"""


@mcp.tool()
def describe_table(
    table: Annotated[str, Field(description="Exact table name, eg 'orders' or 'orders_details'.")],
) -> str:
    """show the columns and the data types of one table. use before writing  SQL"""
    return _run("describe_table", {"table": table})


"""
_run() - The adapter, hands call to your existing registry, so validation, read-only access
row limits and timeouts still apply
"""


@mcp.tool()
def run_sql(
    query: Annotated[
        str, Field(description="One read-only PostgreSQL SELECT query. No semicolons.")
    ],
) -> str:
    """Run a read-only SQL query and return up to 50 rows. Aggregate in SQL(SUM,COUNT)."""
    return _run("run_sql", {"query": query})


if __name__ == "__main__":
    import logging
    from pathlib import Path

    log_file = Path(__file__).resolve().parents[3] / "logs" / "sql_server.log"
    log_file.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        force=True,
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger(__name__).info("northwind-sql MCP server starting")
    mcp.run()  # stdio transport by default
