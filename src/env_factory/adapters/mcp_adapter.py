"""Native Model Context Protocol (MCP) tool bridge and OpenEnv-compatible FastAPI server."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from mcp import types as mcp_types
from pydantic import BaseModel

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, Snapshot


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
        for spec in self._runner.world_spec.tools:
            tools.append(
                mcp_types.Tool(
                    name=spec.name,
                    description=spec.description,
                    inputSchema=spec.input_schema,
                    outputSchema=spec.output_schema,
                )
            )
        if self._include_submit:
            tools.append(
                mcp_types.Tool(
                    name="submit",
                    description="Mark the current task as complete and trigger deterministic verification.",
                    inputSchema={"type": "object", "properties": {}, "required": []},
                )
            )
        return mcp_types.ListToolsResult(tools=tools)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> mcp_types.CallToolResult:
        is_terminal = name == "submit"
        step_result = self._runner.step(
            Action(tool=name, arguments=arguments or {}, is_terminal=is_terminal)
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
            content=[mcp_types.TextContent(type="text", text=json.dumps(payload, sort_keys=True))],
            structured_content=payload,
            is_error=step_result.observation.error is not None,
        )


class _ResetRequest(BaseModel):
    seed: int = 0
    difficulty: int = 1


class _StepRequest(BaseModel):
    tool: str
    arguments: dict[str, Any] = {}
    thought: str | None = None
    is_terminal: bool = False


class _MCPCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = {}


def create_openenv_app(plugin: VerticalPlugin) -> FastAPI:
    """Create an OpenEnv-style FastAPI service exposing reset/step/state/verify/snapshot and /mcp."""
    runner = EnvRunner(plugin)
    bridge = MCPToolBridge(runner)
    spec = plugin.world_spec()
    app = FastAPI(title=f"EnvFactory OpenEnv Server: {spec.domain}", version=spec.version)

    @app.get("/spec")
    def get_spec() -> dict[str, Any]:
        return spec.model_dump()

    @app.post("/reset")
    def post_reset(req: _ResetRequest) -> dict[str, Any]:
        obs = runner.reset(req.seed, difficulty=req.difficulty)
        return {
            "observation": obs.model_dump(),
            "task_id": runner.current_task.task_id,
            "state_hash": runner.current_world.state_hash,
        }

    @app.post("/step")
    def post_step(req: _StepRequest) -> dict[str, Any]:
        try:
            res = runner.step(
                Action(
                    tool=req.tool,
                    arguments=req.arguments,
                    thought=req.thought,
                    is_terminal=req.is_terminal,
                )
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res.model_dump()

    @app.get("/state")
    def get_state() -> dict[str, Any]:
        try:
            snap = runner.snapshot()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return snap.model_dump()

    @app.post("/verify")
    def post_verify() -> dict[str, Any]:
        try:
            return runner.verify().model_dump()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/snapshot")
    def post_snapshot() -> dict[str, Any]:
        try:
            return runner.snapshot().model_dump()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/restore")
    def post_restore(snapshot: Snapshot) -> dict[str, Any]:
        try:
            obs = runner.restore(snapshot)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"observation": obs.model_dump()}

    @app.get("/mcp/tools")
    def mcp_list_tools() -> dict[str, Any]:
        return bridge.list_tools().model_dump(mode="json")

    @app.post("/mcp/call")
    def mcp_call_tool(req: _MCPCallRequest) -> dict[str, Any]:
        try:
            res = bridge.call_tool(req.name, req.arguments)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return res.model_dump(mode="json")

    return app
