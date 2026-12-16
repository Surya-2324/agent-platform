"""Tests for MCPToolbox.

Integration tests start the REAL server as a subprocess over stdio (slower, need .env).
They need no Docker: listing tools and rejecting writes never touch the database.
"""

from pathlib import Path

import pytest

from agent_platform.tools.mcp_toolbox import MCPToolbox, sql_server_params

needs_env = pytest.mark.skipif(not Path(".env").exists(), reason="integration test: needs .env")


def test_bad_json_is_caught_before_reaching_the_server() -> None:
    toolbox = MCPToolbox(sql_server_params())  # never started: no subprocess needed
    result = toolbox.execute("run_sql", '{"query": ')
    assert not result.ok
    assert "not valid JSON" in result.content


@needs_env
def test_lists_the_three_tools_over_stdio() -> None:
    with MCPToolbox(sql_server_params()) as toolbox:
        names = sorted(s["function"]["name"] for s in toolbox.schemas())
    assert names == ["describe_table", "list_tables", "run_sql"]


@needs_env
def test_writes_rejected_over_stdio() -> None:
    with MCPToolbox(sql_server_params()) as toolbox:
        result = toolbox.execute("run_sql", '{"query": "DELETE FROM orders"}')
    assert not result.ok
    assert "read-only" in result.content


@needs_env
def test_unknown_tool_lists_real_names() -> None:
    with MCPToolbox(sql_server_params()) as toolbox:
        result = toolbox.execute("drop_database", "{}")
    assert not result.ok
    assert "run_sql" in result.content
