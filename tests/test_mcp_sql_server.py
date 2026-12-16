"""Unit tests for the SQL MCP server, using an in-memory MCP client (no DB, no subprocess)."""

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, ConfigDict

from agent_platform.mcp_servers import sql_server
from agent_platform.tools.base import Tool, ToolRegistry, ToolResult
from agent_platform.tools.sql import Database, RunSql


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FakeListTables(Tool[NoArgs]):
    name = "list_tables"
    description = "fake"
    args_model = NoArgs

    def run(self, args: NoArgs) -> ToolResult:
        return ToolResult(True, "Tables: customers, orders")


def fake_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(FakeListTables())
    # RunSql with a fake address: it rejects writes BEFORE trying to connect
    registry.register(RunSql(Database("postgresql://never-used")))
    return registry


def first_text(result: CallToolResult) -> str:
    """MCP content can be text, images, audio... Narrow the type to text first."""
    item = result.content[0]
    assert isinstance(item, TextContent), f"expected text, got {type(item).__name__}"
    return item.text


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def use_fakes() -> None:
    sql_server.use_registry(fake_registry())


@pytest.mark.anyio
async def test_server_offers_three_tools() -> None:
    async with Client(sql_server.mcp) as client:
        result = await client.list_tools()
    assert sorted(t.name for t in result.tools) == ["describe_table", "list_tables", "run_sql"]


@pytest.mark.anyio
async def test_list_tables_through_mcp() -> None:
    async with Client(sql_server.mcp) as client:
        result = await client.call_tool("list_tables", {})
    assert not result.is_error
    assert "customers" in first_text(result)


@pytest.mark.anyio
async def test_writes_rejected_through_mcp() -> None:
    async with Client(sql_server.mcp) as client:
        result = await client.call_tool("run_sql", {"query": "DELETE FROM orders"})
    assert result.is_error
    assert "read-only" in first_text(result)
