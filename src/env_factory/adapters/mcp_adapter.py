"""Native Model Context Protocol (MCP) tool bridge and OpenEnv-compatible FastAPI server."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from mcp import types as mcp_types
from pydantic import BaseModel, Field, ValidationError, field_validator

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


class _ResetRequest(BaseModel):
    seed: int = 0
    difficulty: int = 1

    @field_validator("seed", "difficulty", mode="before")
    @classmethod
    def _reject_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("seed and difficulty must be integers, not bool")
        return v


class _StepRequest(BaseModel):
    tool: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought: str | None = None
    is_terminal: bool = False


class _MCPCallRequest(BaseModel):
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] | None = None


@dataclass
class _SessionSlot:
    runner: EnvRunner
    bridge: MCPToolBridge
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_accessed: float = field(default_factory=time.monotonic)


def create_openenv_app(
    plugin: VerticalPlugin,
    *,
    max_sessions: int = 1024,
    session_ttl_seconds: float | None = 3600.0,
    max_payload_bytes: int = 1_048_576,
) -> FastAPI:
    """Create a thread-safe, bounded-memory, multi-session OpenEnv-style FastAPI service.

    Clients may isolate concurrent episodes via `X-Session-Id` header, `?session_id=...`
    query parameter, or `POST /sessions`. Omitting a session id uses the `"default"`
    session for backwards-compatible single-session usage.

    Enforces bounded session capacity (LRU eviction + TTL expiration), rejects oversized
    request payloads with HTTP 413, and never allocates phantom session slots on unknown
    session lookups.
    """
    if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
        raise ValueError("max_sessions must be an int >= 1")
    if session_ttl_seconds is not None:
        if (
            isinstance(session_ttl_seconds, bool)
            or not isinstance(session_ttl_seconds, (int, float))
            or not math.isfinite(session_ttl_seconds)
            or session_ttl_seconds <= 0
        ):
            raise ValueError("session_ttl_seconds must be a finite positive float or None")
    if isinstance(max_payload_bytes, bool) or not isinstance(max_payload_bytes, int) or max_payload_bytes < 1024:
        raise ValueError("max_payload_bytes must be an int >= 1024")

    spec = plugin.world_spec()
    static_mcp_tools = MCPToolBridge(EnvRunner(plugin)).list_tools().model_dump(mode="json")
    app = FastAPI(title=f"EnvFactory OpenEnv Server: {spec.domain}", version=spec.version)

    registry_lock = threading.Lock()
    sessions: OrderedDict[str, _SessionSlot] = OrderedDict()

    @app.middleware("http")
    async def _enforce_payload_limit(request: Request, call_next: Any) -> Any:
        cl_header = request.headers.get("content-length")
        if cl_header is not None:
            try:
                cl_val = int(cl_header)
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
            if cl_val < 0:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
            if cl_val > max_payload_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request payload exceeds limit of {max_payload_bytes} bytes."},
                )
        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            total_bytes += len(chunk)
            if total_bytes > max_payload_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request payload exceeds limit of {max_payload_bytes} bytes."},
                )
            chunks.append(chunk)
        request._body = b"".join(chunks)
        return await call_next(request)

    def _resolve_session_id(
        header_sid: str | None,
        query_sid: str | None,
    ) -> str:
        raw = header_sid if header_sid is not None else query_sid
        if raw is None:
            return "default"
        sid = raw.strip()
        if not sid or len(sid) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in sid):
            raise HTTPException(
                status_code=400,
                detail="session_id must be a printable non-empty string (<= 128 chars).",
            )
        return sid

    def _prune_expired_locked(now: float) -> None:
        if session_ttl_seconds is None:
            return
        expired = [
            k for k, slot in sessions.items() if (now - slot.last_accessed) > session_ttl_seconds
        ]
        for k in expired:
            sessions.pop(k, None)

    def _get_or_create_slot(sid: str) -> tuple[_SessionSlot, bool]:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is not None:
                slot.last_accessed = now
                sessions.move_to_end(sid)
                return slot, False
            while len(sessions) >= max_sessions:
                sessions.popitem(last=False)
            runner = EnvRunner(plugin)
            bridge = MCPToolBridge(runner)
            slot = _SessionSlot(runner=runner, bridge=bridge, last_accessed=now)
            sessions[sid] = slot
            return slot, True

    def _require_existing_slot(sid: str) -> _SessionSlot:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is None:
                if sid == "default":
                    raise HTTPException(
                        status_code=400,
                        detail="Default session has not been reset yet; call POST /reset first.",
                    )
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown or expired session '{sid}'.",
                )
            slot.last_accessed = now
            sessions.move_to_end(sid)
            return slot

    @app.get("/spec")
    def get_spec() -> dict[str, Any]:
        return spec.model_dump()

    @app.get("/sessions")
    def get_sessions_info() -> dict[str, Any]:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            active = len(sessions)
        return {
            "active_sessions": active,
            "max_sessions": max_sessions,
            "session_ttl_seconds": session_ttl_seconds,
        }

    @app.post("/sessions")
    def create_session() -> dict[str, str]:
        sid = uuid.uuid4().hex
        _get_or_create_slot(sid)
        return {"session_id": sid}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, Any]:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            removed = sessions.pop(session_id, None)
        if removed is None:
            raise HTTPException(status_code=404, detail=f"Unknown session '{session_id}'.")
        return {"deleted": True, "session_id": session_id}

    @app.post("/reset")
    def post_reset(
        req: _ResetRequest,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        min_d, max_d = spec.difficulty_range
        if not (min_d <= req.difficulty <= max_d):
            raise HTTPException(
                status_code=400,
                detail=f"difficulty={req.difficulty} out of WorldSpec range [{min_d}, {max_d}]",
            )
        slot, created = _get_or_create_slot(sid)
        with slot.lock:
            try:
                obs = slot.runner.reset(req.seed, difficulty=req.difficulty)
            except (RuntimeError, ValueError, TypeError, ValidationError) as exc:
                if created:
                    with registry_lock:
                        if sessions.get(sid) is slot:
                            sessions.pop(sid, None)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "session_id": sid,
                "observation": obs.model_dump(),
                "task_id": slot.runner.current_task.task_id,
                "state_hash": slot.runner.current_world.state_hash,
            }

    @app.post("/step")
    def post_step(
        req: _StepRequest,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _require_existing_slot(sid)
        with slot.lock:
            try:
                res = slot.runner.step(
                    Action(
                        tool=req.tool,
                        arguments=req.arguments,
                        thought=req.thought,
                        is_terminal=req.is_terminal,
                    )
                )
            except (RuntimeError, ValueError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return res.model_dump()

    @app.get("/state")
    def get_state(
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _require_existing_slot(sid)
        with slot.lock:
            try:
                snap = slot.runner.snapshot()
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return snap.model_dump()

    @app.post("/verify")
    def post_verify(
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _require_existing_slot(sid)
        with slot.lock:
            try:
                return slot.runner.verify().model_dump()
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/snapshot")
    def post_snapshot(
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _require_existing_slot(sid)
        with slot.lock:
            try:
                return slot.runner.snapshot().model_dump()
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/restore")
    def post_restore(
        snapshot: Snapshot,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _require_existing_slot(sid)
        with slot.lock:
            try:
                obs = slot.runner.restore(snapshot)
            except (RuntimeError, ValueError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {"observation": obs.model_dump()}

    @app.get("/mcp/tools")
    def mcp_list_tools(
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is not None:
                slot.last_accessed = now
                sessions.move_to_end(sid)
        if slot is None:
            return copy.deepcopy(static_mcp_tools)
        with slot.lock:
            return slot.bridge.list_tools().model_dump(mode="json")

    @app.post("/mcp/call")
    def mcp_call_tool(
        req: _MCPCallRequest,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _require_existing_slot(sid)
        with slot.lock:
            try:
                res = slot.bridge.call_tool(req.name, req.arguments)
            except (RuntimeError, ValueError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return res.model_dump(mode="json")

    return app
