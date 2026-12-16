"""CombinedToolbox: several toolboxes (e.g. several MCP servers) behaving as one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agent_platform.tools.base import Toolbox, ToolResult


class CombinedToolbox:
    """Merges the tools of several toolboxes and routes each call to its owner."""

    def __init__(self, toolboxes: Sequence[Toolbox]) -> None:
        self._schemas: list[dict[str, Any]] = []
        self._owner: dict[str, Toolbox] = {}
        for toolbox in toolboxes:
            for schema in toolbox.schemas():
                name = schema["function"]["name"]
                if name in self._owner:
                    # Two servers with the same tool name: refuse to guess.
                    raise ValueError(f"Tool name '{name}' is offered by more than one toolbox")
                self._owner[name] = toolbox
                self._schemas.append(schema)

    def schemas(self) -> list[dict[str, Any]]:
        return list(self._schemas)

    def execute(self, name: str, arguments: str) -> ToolResult:
        """Same contract as every Toolbox: never raises."""
        owner = self._owner.get(name)
        if owner is None:
            return ToolResult(
                False, f"Unknown tool '{name}'. Available tools: {', '.join(sorted(self._owner))}."
            )
        return owner.execute(name, arguments)
