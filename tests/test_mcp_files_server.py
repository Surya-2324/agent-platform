"""Tests for the company-files MCP server, with a temporary folder and an in-memory client."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent

from agent_platform.mcp_servers import files_server


def first_text(result: CallToolResult) -> str:
    item = result.content[0]
    assert isinstance(item, TextContent), f"expected text, got {type(item).__name__}"
    return item.text


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def root(tmp_path: Path) -> Iterator[Path]:
    """A fake company folder, plus a 'secret' file just OUTSIDE it."""
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
    files = tmp_path / "files"
    files.mkdir()
    (files / "targets.csv").write_text("employee,target\nAda,100\n", encoding="utf-8")
    (files / "policy.md").write_text("# Policy\nBe nice.\n", encoding="utf-8")
    (files / ".env").write_text("PASSWORD=hunter2", encoding="utf-8")
    (files / "big.txt").write_text("x" * (files_server.MAX_CHARS + 500), encoding="utf-8")
    files_server.use_root(files)
    yield files
    files_server.use_root(files_server.DEFAULT_ROOT)  # restore for other tests


async def call(tool: str, args: dict[str, str]) -> CallToolResult:
    async with Client(files_server.mcp) as client:
        return await client.call_tool(tool, args)


@pytest.mark.anyio
async def test_server_offers_two_tools() -> None:
    async with Client(files_server.mcp) as client:
        result = await client.list_tools()
    assert sorted(t.name for t in result.tools) == ["list_files", "read_file"]


@pytest.mark.anyio
async def test_list_files_shows_only_allowed_types(root: Path) -> None:
    text = first_text(await call("list_files", {}))
    assert "targets.csv" in text and "policy.md" in text
    assert ".env" not in text


@pytest.mark.anyio
async def test_read_file_returns_contents(root: Path) -> None:
    result = await call("read_file", {"name": "targets.csv"})
    assert not result.is_error
    assert "Ada,100" in first_text(result)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("../secret.txt", "Access denied"),  # escape with ../
        ("..\\secret.txt", "Access denied"),  # Windows-style escape
        (".env", "Only these file types"),  # inside root, but wrong type
        ("missing.csv", "not found"),
        ("   ", "Give a file name"),
    ],
)
async def test_read_file_rejects_bad_names(root: Path, name: str, expected: str) -> None:
    result = await call("read_file", {"name": name})
    assert result.is_error
    text = first_text(result)
    assert expected in text
    assert "TOP SECRET" not in text and "hunter2" not in text


@pytest.mark.anyio
async def test_absolute_path_outside_root_is_denied(root: Path) -> None:
    outside = root.parent / "secret.txt"
    result = await call("read_file", {"name": str(outside)})
    assert result.is_error
    assert "Access denied" in first_text(result)


@pytest.mark.anyio
async def test_big_file_is_truncated(root: Path) -> None:
    text = first_text(await call("read_file", {"name": "big.txt"}))
    assert "truncated" in text
    assert len(text) < files_server.MAX_CHARS + 200
