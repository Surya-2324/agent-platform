"""MCP client toolbox: lets the synchronous agent use tools from an MCP server.

The MCP client is async; the agent loop is sync. This class runs the async client
on a background event-loop thread and exposes plain sync methods: schemas(), execute()."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import sys
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, TypeVar

from mcp import Client, StdioServerParameters
from mcp.types import TextContent

from agent_platform.tools.base import ToolResult

logger = logging.getLogger(__name__)
T = TypeVar("T")
PROJECT_ROOT = Path(__file__).resolve().parents[3]  # .../agent-platform


def _server_params(module: str) -> StdioServerParameters:
    """How to start one of our MCP servers as a subprocess (same Python, same project)."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", module],
        cwd=str(PROJECT_ROOT),
    )


def sql_server_params() -> StdioServerParameters:
    return _server_params("agent_platform.mcp_servers.sql_server")


def files_server_params() -> StdioServerParameters:
    return _server_params("agent_platform.mcp_servers.files_server")


def python_server_params() -> StdioServerParameters:
    return _server_params("agent_platform.mcp_servers.python_server")


class MCPToolbox:
    """a ToolBox backend by a remote MCP server, connected over stdio"""

    def __init__(self, server: StdioServerParameters, *, timeout_s: float = 30.0) -> None:
        self._server = server
        self._timeout_s = timeout_s
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="mcp-client", daemon=True
        )
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._client: Client | None = None
        self._session_future: concurrent.futures.Future[None] | None = None
        self._schemas: list[dict[str, Any]] = []
        self._names: set[str] = set()

    # ------------Lifecycle----------------
    def __enter__(self) -> MCPToolbox:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        """Start The background loop, launch the server and list all the tools"""

        self._thread.start()
        self._session_future = asyncio.run_coroutine_threadsafe(self._session(), self._loop)
        if not self._ready.wait(self._timeout_s):
            raise TimeoutError("MCP server did not start in time")
        if self._session_future.done():
            self._session_future.result()  # re-reaise any startup error here

    async def _session(self) -> None:
        """ONE task owns the connection for its whole life (open and close in the same task)."""
        self._stop = asyncio.Event()
        try:
            async with Client(self._server) as client:
                self._client = client
                listing = await client.list_tools()
                self._schemas = [
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.input_schema,
                        },
                    }
                    for tool in listing.tools
                ]
                self._names = {tool.name for tool in listing.tools}
                self._ready.set()
                await self._stop.wait()  # stay connected until close()
        finally:
            self._client = None
            self._ready.set()  # unblock start() even if startup failed

    def close(self) -> None:
        """Disconnect cleanly: stops the server process and the background thread."""
        if self._session_future and not self._session_future.done() and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._session_future.result(self._timeout_s)
            except Exception:
                logger.exception("Error while closing the MCP session")
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)

    # ------------------The Toolbox interface----------------------------
    def schemas(self) -> list[dict[str, Any]]:
        return list(self._schemas)

    def execute(self, name: str, arguments: str) -> ToolResult:
        """Same contract as ToolRegistry.execute: never raises, errors become feedback."""
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return ToolResult(
                False,
                f"Arguments for '{name}' were not valid JSON ({exc.msg}). Send a JSON object.",
            )
        if not isinstance(args, dict):
            return ToolResult(False, f"Arguments for '{name}' must be a JSON object.")
        if name not in self._names:
            return ToolResult(
                False, f"Unknown tool '{name}'. Available tools: {', '.join(sorted(self._names))}."
            )
        if self._client is None:
            return ToolResult(False, "The MCP server is not connected.")

        try:
            result = self._run(self._client.call_tool(name, args))
        except Exception as exc:
            logger.exception("MCP call %s failed", name)
            return ToolResult(False, f"Tool '{name}' failed: {type(exc).__name__}")

        text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
        return ToolResult(not result.is_error, text or "(the tool returned no text)")

    def _run(self, coro: Coroutine[Any, Any, T]) -> T:
        """Hand an async call to the background loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self._timeout_s)
