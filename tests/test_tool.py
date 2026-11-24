"""Unit tests for the tool framework and SQL safety checks (no database needed)."""

import pytest
from pydantic import BaseModel, ConfigDict, Field

from agent_platform.tools.base import Tool, ToolRegistry, ToolResult
from agent_platform.tools.sql import Database, RunSql, RunSqlArgs


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Text to echo back")


class Echo(Tool[EchoArgs]):
    """A tiny fake tool for testing the registry."""

    name = "echo"
    description = "Echo the text back."
    args_model = EchoArgs

    def run(self, args: EchoArgs) -> ToolResult:
        if args.text == "boom":
            raise RuntimeError("exploded")
        return ToolResult(True, args.text)


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Echo())
    return registry


def test_schema_shape() -> None:
    fn = Echo().schema()["function"]
    params = fn["parameters"]
    assert fn["name"] == "echo"
    assert params["required"] == ["text"]
    assert params["additionalProperties"] is False
    assert params["properties"]["text"]["description"] == "Text to echo back"


def test_success() -> None:
    assert make_registry().execute("echo", '{"text": "hi"}') == ToolResult(True, "hi")


def test_unknown_tool() -> None:
    result = make_registry().execute("drop_database", "{}")
    assert not result.ok
    assert "Available tools: echo" in result.content


def test_invalid_json() -> None:
    result = make_registry().execute("echo", '{"text": "hi"')
    assert not result.ok
    assert "not valid JSON" in result.content


def test_missing_argument() -> None:
    result = make_registry().execute("echo", "{}")
    assert not result.ok
    assert "text" in result.content


def test_invented_argument_rejected() -> None:
    result = make_registry().execute("echo", '{"text": "hi", "admin": true}')
    assert not result.ok


def test_tool_crash_becomes_feedback() -> None:
    result = make_registry().execute("echo", '{"text": "boom"}')
    assert not result.ok
    assert "RuntimeError" in result.content


def test_duplicate_registration_rejected() -> None:
    registry = make_registry()
    with pytest.raises(ValueError):
        registry.register(Echo())


@pytest.mark.parametrize(  # run one test with several inputs
    "query",
    ["DELETE FROM orders", "drop table customers", "UPDATE products SET unit_price = 0"],
)
def test_run_sql_rejects_writes(query: str) -> None:
    tool = RunSql(Database("postgresql://never-used"))  # rejected before connecting
    result = tool.run(RunSqlArgs(query=query))
    assert not result.ok
    assert "read-only" in result.content


def test_run_sql_rejects_multiple_statements() -> None:
    tool = RunSql(Database("postgresql://never-used"))
    result = tool.run(RunSqlArgs(query="SELECT 1; DROP TABLE orders"))
    assert not result.ok
