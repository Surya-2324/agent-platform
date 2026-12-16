"""CombinedToolbox: merges schemas, routes calls, rejects duplicate names."""

from typing import Any

import pytest

from agent_platform.tools.base import ToolResult
from agent_platform.tools.combined import CombinedToolbox


class FakeToolbox:
    """A tiny Tool that answers every call with its own label"""

    def __init__(self, label: str, names: list[str]) -> None:
        self.label = label
        self.names = names
        self.calls: list[str] = []

    def schemas(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": n}} for n in self.names]

    def execute(self, name: str, arguments: str) -> ToolResult:
        self.calls.append(name)
        return ToolResult(True, f"{self.label}:{name}")


def test_schmeas_from_all_toolboxes() -> None:
    combined = CombinedToolbox(
        [FakeToolbox("sql", ["run_sql"]), FakeToolbox("files", ["read_file"])]
    )
    assert sorted(s["function"]["name"] for s in combined.schemas()) == ["read_file", "run_sql"]


def test_calls_go_to_the_owner() -> None:
    sql, files = FakeToolbox("sql", ["run_sql"]), FakeToolbox("files", ["read_file"])
    combined = CombinedToolbox([sql, files])
    assert combined.execute("read_file", "{}").content == "files:read_file"


def test_unknown_tool_is_feedback_not_crash() -> None:
    combined = CombinedToolbox([FakeToolbox("sql", ["run_sql"])])
    result = combined.execute("drop_database", "{}")
    assert not result.ok
    assert "Unknown tool" in result.content and "run_sql" in result.content


def test_duplicate_tool_names_rejected() -> None:
    with pytest.raises(ValueError, match="more than one toolbox"):
        CombinedToolbox([FakeToolbox("a", ["read_file"]), FakeToolbox("b", ["read_file"])])
