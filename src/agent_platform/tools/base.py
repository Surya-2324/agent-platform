"""Tool framework: Tool, ToolResult and ToolRegistry (no database knowledge here)."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolResult:
    """What a tool returns: success or not, the text the model will read, and any files made."""

    ok: bool
    content: str
    files: tuple[Path, ...] = ()


class Tool[ArgsT: BaseModel](ABC):
    """Template for every tool: name, description, typed args and a run() method.

    `[ArgsT: BaseModel]` (Python 3.12 syntax): each tool works with its own
    argument type, which must be a Pydantic model.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    args_model: type[ArgsT]

    # @abstractmethod: every real tool MUST define run(). If one forgets,
    # Python refuses to create that tool object (error at creation, not later).
    @abstractmethod
    def run(self, args: ArgsT) -> ToolResult: ...

    def schema(self) -> dict[str, Any]:
        """The tool as the model sees it (OpenAI-style function schema)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                # model_json_schema(): Pydantic generates the JSON Schema the model sees
                "parameters": self.args_model.model_json_schema(),
            },
        }


class Toolbox(Protocol):
    """Anything that can list tool schemas and execute calls: a local ToolRegistry
    or a remote MCP server. The agent only depends on this."""

    def schemas(self) -> list[dict[str, Any]]: ...

    def execute(self, name: str, arguments: str) -> ToolResult: ...


class ToolRegistry:
    """Lists all tools for the model and checks every request before running it."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool  # the object passed in, not the Tool class

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: str) -> ToolResult:
        """Run a tool call from the model. Never raises: every problem becomes feedback."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                False, f"Unknown tool '{name}'. Available tools: {', '.join(self.names)}."
            )

        try:
            raw = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return ToolResult(
                False,
                f"Arguments for '{name}' were not valid JSON ({exc.msg}). Send a JSON object.",
            )

        try:
            # model_validate(): Pydantic checks the model's arguments against the same schema
            args = tool.args_model.model_validate(raw)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in exc.errors()
            )
            return ToolResult(False, f"Invalid arguments for '{name}': {problems}")

        try:
            return tool.run(args)
        except Exception as exc:
            logger.exception("Tool %s crashed", name)
            return ToolResult(False, f"Tool '{name}' failed: {type(exc).__name__}: {exc}")
