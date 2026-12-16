"""MCP server exposing run_python: pandas/numpy/matplotlib in the locked-down sandbox.

Charts come back as real MCP images, so clients such as Claude Desktop can display them.
Run over stdio:  uv run python -m agent_platform.mcp_servers.python_server
"""

from __future__ import annotations

import json
from typing import Annotated

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from agent_platform.config import get_settings
from agent_platform.sandbox.runner import PROJECT_ROOT, Sandbox
from agent_platform.tools.base import ToolRegistry
from agent_platform.tools.python_tool import RunPython
from agent_platform.tools.sql import Database

mcp = MCPServer(
    "northwind-python",
    instructions=(
        "Run Python (pandas, numpy, matplotlib) on Northwind data in a secure sandbox. "
        "Pass `sql` (one read-only SELECT, ideally already aggregated) to load "
        "/work/in/data.csv. print() the numbers you need; save charts with plt.savefig."
    ),
)

_registry: ToolRegistry | None = None


def use_registry(registry: ToolRegistry) -> None:
    """Swap in a different registry (tests use fakes: no Docker, no database)."""
    global _registry
    _registry = registry


def _tools() -> ToolRegistry:
    """Create the real registry on first use (importing this file needs no Docker or DB)."""
    global _registry
    if _registry is None:
        registry = ToolRegistry()
        registry.register(RunPython(Database(get_settings().agent_database_url), Sandbox()))
        _registry = registry
    return _registry


@mcp.tool()
def run_python(
    code: Annotated[
        str,
        Field(description="Python code. Use print() for results; plt.savefig('x.png') for charts."),
    ],
    sql: Annotated[
        str | None,
        Field(description="Optional read-only SELECT; its result is saved as /work/in/data.csv."),
    ] = None,
) -> list[str | Image]:
    """Run Python (pandas, numpy, matplotlib) in a secure sandbox with no internet.
    Use it for charts and for maths that is awkward in SQL. Returns printed output and charts."""
    args = {"code": code} if sql is None else {"code": code, "sql": sql}
    result = _tools().execute("run_python", json.dumps(args))
    if not result.ok:
        raise ToolError(result.content)  # expected failure: the client sees the real message
    images = [Image(path=p) for p in result.files if p.suffix == ".png"]
    return [result.content, *images]


if __name__ == "__main__":
    import logging

    log_file = PROJECT_ROOT / "logs" / "python_server.log"
    log_file.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger(__name__).info("northwind-python MCP server starting")
    mcp.run()
