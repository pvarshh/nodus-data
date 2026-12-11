"""Native Model Context Protocol (MCP) tool bridge."""

from __future__ import annotations

import copy
import json
from typing import Any

from mcp import types as mcp_types

from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action


class MCPToolBridge:
    """Exposes any EnvRunner's WorldSpec tools through standard MCP types (ListToolsResult / CallToolResult)."""

    def __init__(self, runner: EnvRunner, *, include_submit_tool: bool = True) -> None:
        self._runner = runner
        self._include_submit = include_submit_tool

    @property
    def runner(self) -> EnvRunner:
        return self._runner

    def list_tools(self) -> mcp_types.ListToolsResult:
        tools: list[mcp_types.Tool] = []
        existing_names: set[str] = set()
        for spec in self._runner.world_spec.tools:
            existing_names.add(spec.name)
            tools.append(
                mcp_types.Tool(
                    name=spec.name,
                    description=spec.description,
                    inputSchema=copy.deepcopy(spec.input_schema),
                    outputSchema=copy.deepcopy(spec.output_schema),
                )
            )
        if self._include_submit and "submit" not in existing_names:
            tools.append(
                mcp_types.Tool(
                    name="submit",
                    description="Mark the current task as complete and trigger deterministic verification.",
                    inputSchema={"type": "object", "properties": {}, "required": []},
                )
            )
        return mcp_types.ListToolsResult(tools=tools)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> mcp_types.CallToolResult:
        if not isinstance(name, str) or not name.strip() or any(ord(c) < 32 or ord(c) == 127 for c in name):
            raise ValueError("Tool name must be a non-empty printable string without control characters.")
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object (dict) or None.")

        is_terminal = (
            name == "submit"
            and self._include_submit
            and "submit" not in self._runner.world_spec.tool_map()
        )
        step_result = self._runner.step(
            Action(tool=name, arguments=copy.deepcopy(arguments or {}), is_terminal=is_terminal)
        )
        payload = {
            "observation": step_result.observation.model_dump(),
            "reward": step_result.reward,
            "terminated": step_result.terminated,
            "truncated": step_result.truncated,
            "verification": step_result.verification.model_dump()
            if step_result.verification
            else None,
        }
        return mcp_types.CallToolResult(
            content=[
                mcp_types.TextContent(
                    type="text",
                    text=json.dumps(payload, sort_keys=True, default=str, allow_nan=False),
                )
            ],
            structured_content=payload,
            is_error=step_result.observation.error is not None,
        )


def __getattr__(name: str) -> Any:
    """Backwards-compatible lazy re-export of create_openenv_app without circular imports."""
    if name == "create_openenv_app":
        from env_factory.adapters.openenv_adapter import create_openenv_app

        return create_openenv_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MCPToolBridge", "create_openenv_app"]
