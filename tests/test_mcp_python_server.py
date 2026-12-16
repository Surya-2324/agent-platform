"""The run_python MCP server: text + real image content, errors as tool errors (no Docker)."""

from pathlib import Path

import pytest
from mcp import Client
from mcp.types import ImageContent, TextContent
from pydantic import BaseModel, ConfigDict

from agent_platform.mcp_servers import python_server
from agent_platform.tools.base import Tool, ToolRegistry, ToolResult


class FakeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    sql: str | None = None


class FakeRunPython(Tool[FakeArgs]):
    name = "run_python"
    description = "fake"
    args_model = FakeArgs

    def __init__(self, png: Path) -> None:
        self.png = png

    def run(self, args: FakeArgs) -> ToolResult:
        if "boom" in args.code:
            return ToolResult(False, "Error:\nZeroDivisionError: division by zero")
        return ToolResult(True, "Output:\n42\nSaved files: chart.png", files=(self.png,))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_tools(tmp_path: Path) -> None:
    png = tmp_path / "chart.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake image bytes")  # PNG signature + filler
    registry = ToolRegistry()
    registry.register(FakeRunPython(png))
    python_server.use_registry(registry)


@pytest.mark.anyio
async def test_server_offers_run_python() -> None:
    async with Client(python_server.mcp) as client:
        result = await client.list_tools()
    assert [t.name for t in result.tools] == ["run_python"]


@pytest.mark.anyio
async def test_returns_text_and_a_real_image() -> None:
    async with Client(python_server.mcp) as client:
        result = await client.call_tool("run_python", {"code": "print(42)"})
    assert not result.is_error
    texts = [c for c in result.content if isinstance(c, TextContent)]
    images = [c for c in result.content if isinstance(c, ImageContent)]
    assert "42" in texts[0].text
    assert len(images) == 1 and images[0].mime_type == "image/png"


@pytest.mark.anyio
async def test_code_error_is_a_tool_error() -> None:
    async with Client(python_server.mcp) as client:
        result = await client.call_tool("run_python", {"code": "boom"})
    assert result.is_error
    texts = [c for c in result.content if isinstance(c, TextContent)]
    assert "ZeroDivisionError" in texts[0].text
