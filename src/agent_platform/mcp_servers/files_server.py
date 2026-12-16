from __future__ import annotations

from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = PROJECT_ROOT / "company_files"
ALLOWED_SUFFIXES = {".csv", ".md", ".txt"}
MAX_CHARS = 20_000  # cap output so one big file can't blow the token budget


mcp = MCPServer(
    "company-files",
    instructions=(
        "Read-only access to company documents such as sales targets and policies"
        "Call list_files first, then read_file with an exact file name"
    ),
)

_root: Path = DEFAULT_ROOT


def use_root(root: Path) -> None:
    """Point the server at another folder (test use a temorary folder with fake files)"""
    global _root
    _root = root


def _allowed(path: Path) -> bool:
    """Only allow files in the root folder, and only certain suffixes"""
    return path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES


def _safe_path(name: str) -> Path:
    """Turn a file name from the model into a path that is guranteed to be inside the root folder"""
    root = _root.resolve()
    if not name.strip():
        raise ToolError("Give a file name. Call list_files to see valid names")

    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ToolError("Access denied: only files inside the company files folder can be read")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ToolError(
            f"Only these file types can be read: {', '.join(sorted(ALLOWED_SUFFIXES))}."
        )
    if not path.is_file():
        raise ToolError(f"File '{name}' not found. Call list_files to see valid names")

    return path


@mcp.tool()
def list_files() -> str:
    """list the company files you can read, with their sizes. Call this first"""
    root = _root.resolve()
    files = sorted(p for p in root.iterdir() if _allowed(p))
    if not files:
        return "No files available."
    return "\n".join(f"{p.name} ({p.stat().st_size} bytes)" for p in files)


@mcp.tool()
def read_file(name: Annotated[str, Field(description="The name of the file to read")]) -> str:
    """Read the contents of a company file"""
    text = _safe_path(name).read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_CHARS:
        return text[:MAX_CHARS] + f"\n...(truncated: file has {len(text)} characters)"
    return text


if __name__ == "__main__":
    import logging

    log_file = PROJECT_ROOT / "logs" / "files_server.log"
    log_file.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger(__name__).info("company-files MCP server starting")
    mcp.run()
