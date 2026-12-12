"""Native Model Context Protocol (MCP) tool bridge."""

from __future__ import annotations

import copy
import json
from typing import Any

from mcp import types as mcp_types

from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action


_TOOL_USES_SNAKE_FIELDS = "input_schema" in getattr(mcp_types.Tool, "model_fields", {})
_RESULT_USES_SNAKE_FIELDS = "is_error" in getattr(mcp_types.CallToolResult, "model_fields", {})


def _wrap_mcp_output_schema(tool_output_schema: dict[str, Any]) -> dict[str, Any]:
    """Wrap a ToolSpec.output_schema (which describes observation.tool_result) into the
    exact structuredContent envelope schema returned by MCPToolBridge.call_tool()."""
    return {
        "type": "object",
        "properties": {
            "observation": {
                "type": "object",
                "properties": {
                    "step_index": {"type": "integer"},
                    "message": {"type": "string"},
                    "tool_result": {
                        "anyOf": [copy.deepcopy(tool_output_schema), {"type": "null"}]
                    },
                    "visible_state": {"type": "object"},
                    "available_tools": {"type": "array", "items": {"type": "string"}},
                    "done": {"type": "boolean"},
                    "error": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": [
                    "step_index",
                    "message",
                    "visible_state",
                    "available_tools",
                    "done",
                ],
            },
            "reward": {"type": "number"},
            "terminated": {"type": "boolean"},
            "truncated": {"type": "boolean"},
            "verification": {"anyOf": [{"type": "object"}, {"type": "null"}]},
        },
        "required": ["observation", "reward", "terminated", "truncated"],
    }


def _make_mcp_tool(
    *,
    name: str,
    description: str,
    input_schema: dict[str, Any],
    output_schema: dict[str, Any] | None = None,
) -> mcp_types.Tool:
    if _TOOL_USES_SNAKE_FIELDS:
        return mcp_types.Tool(
            name=name,
            description=description,
            input_schema=input_schema,
            output_schema=output_schema,
        )
    return mcp_types.Tool(
        name=name,
        description=description,
        inputSchema=input_schema,
        outputSchema=output_schema,
    )


class _CompatCallToolResult(mcp_types.CallToolResult):
    """MCP 1.x CallToolResult subclass exposing MCP 2.x snake_case attribute aliases."""

    @property
    def is_error(self) -> bool:
        return bool(self.isError)

    @property
    def structured_content(self) -> dict[str, Any] | None:
        return self.structuredContent


def _make_mcp_call_result(
    *,
    content: list[Any],
    structured_content: dict[str, Any],
    is_error: bool,
) -> mcp_types.CallToolResult:
    if _RESULT_USES_SNAKE_FIELDS:
        return mcp_types.CallToolResult(
            content=content,
            structured_content=structured_content,
            is_error=is_error,
        )
    return _CompatCallToolResult(
        content=content,
        structuredContent=structured_content,
        isError=is_error,
    )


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
            wrapped_output_schema = (
                _wrap_mcp_output_schema(spec.output_schema)
                if spec.output_schema is not None
                else None
            )
            tools.append(
                _make_mcp_tool(
                    name=spec.name,
                    description=spec.description,
                    input_schema=copy.deepcopy(spec.input_schema),
                    output_schema=wrapped_output_schema,
                )
            )
        if self._include_submit and "submit" not in existing_names:
            tools.append(
                _make_mcp_tool(
                    name="submit",
                    description="Mark the current task as complete and trigger deterministic verification.",
                    input_schema={
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False,
                    },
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
        return _make_mcp_call_result(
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
