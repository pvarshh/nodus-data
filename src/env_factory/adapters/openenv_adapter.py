"""Wire-compatible OpenEnv (Meta / PyTorch openenv-core) HTTP and WebSocket server adapter."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from env_factory.adapters.mcp_adapter import MCPToolBridge
from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, Observation, Snapshot, StepResult


# ---------------------------------------------------------------------------
# OpenEnv Wire-Protocol Models (compatible with openenv-core 0.2.x / 0.3.x)
# ---------------------------------------------------------------------------


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is disallowed.")


class OpenEnvHealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["healthy", "unhealthy", "degraded"] = "healthy"


class OpenEnvMetadataResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    readme_content: str | None = None
    version: str | None = None
    author: str | None = None
    documentation_url: str | None = None


class OpenEnvSchemaResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: dict[str, Any]
    observation: dict[str, Any]
    state: dict[str, Any]


class OpenEnvToolAction(BaseModel):
    """Canonical tool-calling action accepted by EnvFactory OpenEnv servers."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(..., min_length=1, description="Name of the domain tool to invoke, or 'submit'.")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Tool arguments matching its JSON schema.")
    thought: str | None = Field(default=None, description="Optional agent reasoning trace.")
    is_terminal: bool | None = Field(
        default=None,
        description="Whether this action terminates the episode. Defaults to True for synthetic 'submit'.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional OpenEnv Action metadata.",
    )

    @field_validator("arguments", mode="before")
    @classmethod
    def _default_none_arguments(cls, v: Any) -> Any:
        return {} if v is None else v

    @field_validator("is_terminal", mode="before")
    @classmethod
    def _validate_is_terminal(cls, v: Any) -> Any:
        if v is not None and not isinstance(v, bool):
            raise ValueError("is_terminal must be a boolean or null")
        return v


class OpenEnvListToolsAction(BaseModel):
    """OpenEnv MCP ListToolsAction (RFC 003)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["list_tools"] = "list_tools"
    metadata: dict[str, Any] = Field(default_factory=dict)


class OpenEnvCallToolAction(BaseModel):
    """OpenEnv MCP CallToolAction (RFC 003)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["call_tool"] = "call_tool"
    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments", mode="before")
    @classmethod
    def _default_none_arguments(cls, v: Any) -> Any:
        return {} if v is None else v


class OpenEnvObservationSchema(BaseModel):
    """JSON-schema model describing observation payloads returned by EnvFactory."""

    model_config = ConfigDict(extra="allow")

    step_index: int = Field(default=0, ge=0)
    message: str = ""
    tool_result: dict[str, Any] | None = None
    visible_state: dict[str, Any] = Field(default_factory=dict)
    available_tools: list[str] = Field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class OpenEnvStateSchema(BaseModel):
    """JSON-schema model matching openenv-core State (episode_id, step_count, plus snapshot fields)."""

    model_config = ConfigDict(extra="allow")

    episode_id: str | None = None
    step_count: int = Field(default=0, ge=0)
    domain: str | None = None
    task_id: str | None = None
    seed: int | None = None
    step_index: int | None = None
    state: dict[str, Any] | None = None
    state_hash: str | None = None
    trace_length: int | None = None
    terminated: bool | None = None
    truncated: bool | None = None
    initial_state_hash: str | None = None


class OpenEnvResetRequest(BaseModel):
    """OpenEnv-compatible ResetRequest (accepts seed, episode_id, difficulty, and extra kwargs)."""

    model_config = ConfigDict(extra="allow")

    seed: int | None = None
    episode_id: str | None = Field(default=None, max_length=255)
    difficulty: int | None = None

    @field_validator("seed", "difficulty", mode="before")
    @classmethod
    def _reject_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("seed and difficulty must be integers, not bool")
        return v


class OpenEnvResetResponse(BaseModel):
    """Strict openenv-core ResetResponse ({observation, reward, done})."""

    model_config = ConfigDict(extra="forbid")

    observation: dict[str, Any]
    reward: float | None = None
    done: bool = False


class OpenEnvStepRequest(BaseModel):
    """OpenEnv-compatible StepRequest.

    Accepts canonical OpenEnv envelope `{"action": {...}, "timeout_s": ..., "request_id": ...}`
    as well as legacy flat tool-call payloads `{"tool": "...", "arguments": {...}}`.
    """

    model_config = ConfigDict(extra="allow")

    action: dict[str, Any]
    timeout_s: float | None = Field(default=None, gt=0)
    request_id: str | None = Field(default=None, max_length=255)

    @field_validator("timeout_s", mode="before")
    @classmethod
    def _reject_bool_timeout(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("timeout_s must be a positive number, not bool")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("timeout_s must be finite")
        return v

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_flat_action(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "action" not in data and ("tool" in data or "type" in data):
            action_keys = {"tool", "arguments", "thought", "is_terminal", "metadata", "type", "tool_name"}
            action_payload = {k: v for k, v in data.items() if k in action_keys}
            envelope = {k: v for k, v in data.items() if k not in action_keys}
            envelope["action"] = action_payload
            return envelope
        return data

    @model_validator(mode="after")
    def _validate_inner_action(self) -> OpenEnvStepRequest:
        _parse_openenv_action(self.action)
        return self


class OpenEnvStepResponse(BaseModel):
    """Strict openenv-core StepResponse ({observation, reward, done})."""

    model_config = ConfigDict(extra="forbid")

    observation: dict[str, Any]
    reward: float | None = None
    done: bool = False


class _WSResetMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["reset"] = "reset"
    data: dict[str, Any] = Field(default_factory=dict)


class _WSStepMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["step"] = "step"
    data: dict[str, Any]


class _WSStateMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["state"] = "state"


class _WSCloseMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["close"] = "close"


class _WSMCPMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["mcp"] = "mcp"
    data: dict[str, Any]


class _JsonRpcRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"]
    method: str = Field(..., min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    id: str | int | None = None


class _MCPCallRequest(BaseModel):
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] | None = None


class _SessionCapacityError(Exception):
    def __init__(self, active_sessions: int, max_sessions: int) -> None:
        self.active_sessions = active_sessions
        self.max_sessions = max_sessions
        super().__init__(
            f"Server at capacity: {active_sessions}/{max_sessions} sessions active. "
            f"Cannot accept new connections."
        )


@dataclass
class _SessionSlot:
    runner: EnvRunner
    bridge: MCPToolBridge
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_accessed: float = field(default_factory=time.monotonic)
    episode_id: str | None = None
    has_reset: bool = False
    pinned: bool = False


# ---------------------------------------------------------------------------
# Protocol Helpers
# ---------------------------------------------------------------------------


def _parse_openenv_action(
    payload: Any,
) -> OpenEnvToolAction | OpenEnvListToolsAction | OpenEnvCallToolAction:
    if not isinstance(payload, dict):
        raise ValueError("Action payload must be a JSON object.")
    action_type = payload.get("type")
    if action_type == "list_tools":
        return OpenEnvListToolsAction.model_validate(payload)
    if action_type == "call_tool":
        return OpenEnvCallToolAction.model_validate(payload)
    return OpenEnvToolAction.model_validate(payload)


def _jsonrpc_success(result: Any, request_id: str | int | None = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _jsonrpc_error(
    code: int,
    message: str,
    *,
    request_id: str | int | None = None,
    data: Any = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": err}


def _ws_error_frame(
    message: str,
    code: str,
    **extra: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {"message": message, "code": code}
    data.update(extra)
    return {"type": "error", "data": data}


def _serialize_reset_response(
    obs: Observation,
    *,
    session_id: str,
    episode_id: str,
    task_id: str,
    state_hash: str,
    seed: int,
    difficulty: int,
) -> dict[str, Any]:
    obs_dict = obs.model_dump(mode="json", exclude={"done"})
    obs_dict["metadata"] = {
        "session_id": session_id,
        "episode_id": episode_id,
        "task_id": task_id,
        "state_hash": state_hash,
        "seed": seed,
        "difficulty": difficulty,
    }
    return {
        "observation": obs_dict,
        "reward": None,
        "done": bool(obs.done),
    }


def _serialize_step_response(
    res: StepResult,
    *,
    session_id: str,
    episode_id: str | None,
) -> dict[str, Any]:
    obs_dict = res.observation.model_dump(mode="json", exclude={"done"})
    obs_dict["metadata"] = {
        "session_id": session_id,
        "episode_id": episode_id,
        "terminated": res.terminated,
        "truncated": res.truncated,
        "info": res.info,
        "verification": res.verification.model_dump(mode="json")
        if res.verification is not None
        else None,
    }
    return {
        "observation": obs_dict,
        "reward": float(res.reward),
        "done": bool(res.terminated or res.truncated),
    }


def _build_state_payload(slot: _SessionSlot, domain: str) -> dict[str, Any]:
    if not slot.has_reset:
        return {
            "episode_id": slot.episode_id,
            "step_count": 0,
            "domain": domain,
            "reset": False,
        }
    snap = slot.runner.snapshot().model_dump(mode="json")
    return {
        "episode_id": slot.episode_id,
        "step_count": snap["step_index"],
        **snap,
    }


def _format_openenv_tools(static_mcp_tools: dict[str, Any]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for tool in static_mcp_tools.get("tools", []):
        formatted.append(
            {
                "name": tool.get("name", ""),
                "description": tool.get("description") or "",
                "input_schema": copy.deepcopy(tool.get("inputSchema") or {}),
            }
        )
    return formatted


# ---------------------------------------------------------------------------
# FastAPI OpenEnv Server Factory
# ---------------------------------------------------------------------------


def create_openenv_app(
    plugin: VerticalPlugin,
    *,
    max_sessions: int = 1024,
    session_ttl_seconds: float | None = 3600.0,
    max_payload_bytes: int = 1_048_576,
    mode: Literal["simulation", "production"] = "simulation",
) -> FastAPI:
    """Create a thread-safe, bounded-memory, OpenEnv wire-compatible FastAPI service.

    Implements the full Meta/HuggingFace ``openenv-core`` wire protocol:
    - WebSocket ``/ws`` for persistent per-connection sessions (``reset``, ``step``,
      ``state``, ``close``, ``mcp`` messages, including ``ListToolsAction`` /
      ``CallToolAction`` for ``MCPToolClient``).
    - HTTP ``/health``, ``/metadata``, ``/schema``, ``/reset``, ``/step``, ``/state``
      (in ``simulation`` mode; ``/reset``, ``/step``, ``/state`` omitted in
      ``production`` mode per OpenEnv mode contract).
    - JSON-RPC 2.0 MCP endpoints on both ``POST /mcp`` and ``WS /mcp`` (supporting
      ``tools/list``, ``tools/call``, ``openenv/session/create``, ``openenv/session/close``).
    - EnvFactory extensions: ``/spec``, ``/sessions``, ``/verify``, ``/snapshot``,
      ``/restore``, ``/mcp/tools``, ``/mcp/call`` with multi-session isolation via
      ``X-Session-Id`` / ``?session_id=``, LRU eviction, TTL expiry, and payload limits.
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
    if mode not in ("simulation", "production"):
        raise ValueError(f"Invalid mode: '{mode}'. Must be 'simulation' or 'production'.")

    spec = plugin.world_spec()
    min_difficulty, max_difficulty = spec.difficulty_range
    tool_map = spec.tool_map()
    static_mcp_tools = MCPToolBridge(EnvRunner(plugin)).list_tools().model_dump(mode="json")
    static_openenv_tools = _format_openenv_tools(static_mcp_tools)
    valid_mcp_tool_names = {t["name"] for t in static_mcp_tools.get("tools", [])}

    app = FastAPI(
        title=f"EnvFactory OpenEnv Server: {spec.domain}",
        version="1.0.0",
        description=spec.description,
    )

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
            k
            for k, slot in sessions.items()
            if (not slot.pinned) and (now - slot.last_accessed) > session_ttl_seconds
        ]
        for k in expired:
            sessions.pop(k, None)

    def _evict_one_unpinned_locked() -> bool:
        for k, slot in sessions.items():
            if not slot.pinned:
                sessions.pop(k, None)
                return True
        return False

    def _get_or_create_slot(sid: str, *, pinned: bool = False) -> tuple[_SessionSlot, bool]:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is not None:
                slot.last_accessed = now
                sessions.move_to_end(sid)
                return slot, False
            while len(sessions) >= max_sessions:
                if not _evict_one_unpinned_locked():
                    raise _SessionCapacityError(len(sessions), max_sessions)
            runner = EnvRunner(plugin)
            bridge = MCPToolBridge(runner)
            slot = _SessionSlot(runner=runner, bridge=bridge, last_accessed=now, pinned=pinned)
            sessions[sid] = slot
            return slot, True

    def _create_ws_slot() -> tuple[str, _SessionSlot]:
        sid = uuid.uuid4().hex
        slot, _ = _get_or_create_slot(sid, pinned=True)
        return sid, slot

    def _destroy_slot(sid: str) -> None:
        with registry_lock:
            sessions.pop(sid, None)

    def _lookup_slot_optional(sid: str) -> _SessionSlot | None:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is not None:
                slot.last_accessed = now
                sessions.move_to_end(sid)
            return slot

    def _require_existing_slot(sid: str) -> _SessionSlot:
        slot = _lookup_slot_optional(sid)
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
        return slot

    def _execute_reset_on_slot(
        sid: str,
        slot: _SessionSlot,
        req: OpenEnvResetRequest,
        *,
        created: bool = False,
    ) -> dict[str, Any]:
        seed = 0 if req.seed is None else req.seed
        difficulty = min_difficulty if req.difficulty is None else req.difficulty
        if not (min_difficulty <= difficulty <= max_difficulty):
            raise ValueError(
                f"difficulty={difficulty} out of WorldSpec range [{min_difficulty}, {max_difficulty}]"
            )
        episode_id = req.episode_id if req.episode_id is not None else uuid.uuid4().hex
        with slot.lock:
            try:
                obs = slot.runner.reset(seed, difficulty=difficulty)
            except (RuntimeError, ValueError, TypeError, ValidationError):
                if created:
                    with registry_lock:
                        if sessions.get(sid) is slot:
                            sessions.pop(sid, None)
                raise
            slot.episode_id = episode_id
            slot.has_reset = True
            return _serialize_reset_response(
                obs,
                session_id=sid,
                episode_id=episode_id,
                task_id=slot.runner.current_task.task_id,
                state_hash=slot.runner.current_world.state_hash,
                seed=seed,
                difficulty=difficulty,
            )

    def _execute_step_on_slot(
        sid: str,
        slot: _SessionSlot,
        action_obj: OpenEnvToolAction | OpenEnvListToolsAction | OpenEnvCallToolAction,
    ) -> dict[str, Any]:
        if isinstance(action_obj, OpenEnvListToolsAction):
            return {
                "observation": {
                    "tools": copy.deepcopy(static_openenv_tools),
                    "metadata": {
                        "session_id": sid,
                        "episode_id": slot.episode_id,
                    },
                },
                "reward": None,
                "done": False,
            }

        if isinstance(action_obj, OpenEnvCallToolAction):
            tool_name = action_obj.tool_name
            if tool_name not in valid_mcp_tool_names:
                return {
                    "observation": {
                        "tool_name": tool_name,
                        "result": None,
                        "error": {
                            "error_type": "tool_not_found",
                            "message": f"Unknown tool '{tool_name}'. Available: {sorted(valid_mcp_tool_names)}",
                        },
                        "metadata": {
                            "session_id": sid,
                            "episode_id": slot.episode_id,
                        },
                    },
                    "reward": 0.0,
                    "done": False,
                }
            is_terminal = tool_name == "submit" and "submit" not in tool_map
            with slot.lock:
                res = slot.runner.step(
                    Action(
                        tool=tool_name,
                        arguments=copy.deepcopy(action_obj.arguments),
                        is_terminal=is_terminal,
                    )
                )
                payload = {
                    "observation": res.observation.model_dump(mode="json"),
                    "reward": float(res.reward),
                    "terminated": res.terminated,
                    "truncated": res.truncated,
                    "verification": res.verification.model_dump(mode="json")
                    if res.verification is not None
                    else None,
                }
                return {
                    "observation": {
                        "tool_name": tool_name,
                        "result": payload,
                        "error": None,
                        "metadata": {
                            "session_id": sid,
                            "episode_id": slot.episode_id,
                            "terminated": res.terminated,
                            "truncated": res.truncated,
                            "info": res.info,
                            "verification": payload["verification"],
                        },
                    },
                    "reward": float(res.reward),
                    "done": bool(res.terminated or res.truncated),
                }

        # Standard OpenEnvToolAction
        is_terminal = (
            action_obj.is_terminal
            if action_obj.is_terminal is not None
            else (action_obj.tool == "submit" and "submit" not in tool_map)
        )
        with slot.lock:
            res = slot.runner.step(
                Action(
                    tool=action_obj.tool,
                    arguments=copy.deepcopy(action_obj.arguments),
                    thought=action_obj.thought,
                    is_terminal=is_terminal,
                )
            )
            return _serialize_step_response(res, session_id=sid, episode_id=slot.episode_id)

    def _handle_jsonrpc_mcp(
        rpc_req: _JsonRpcRequest,
        *,
        ws_session_id: str | None = None,
        ws_slot: _SessionSlot | None = None,
    ) -> dict[str, Any]:
        method = rpc_req.method
        req_id = rpc_req.id
        params = rpc_req.params

        if method == "openenv/session/create":
            if ws_slot is not None and ws_session_id is not None:
                return _jsonrpc_success({"session_id": ws_session_id}, req_id)
            seed_param = params.get("seed")
            diff_param = params.get("difficulty")
            ep_param = params.get("episode_id")
            if seed_param is not None or diff_param is not None or ep_param is not None:
                try:
                    reset_req = OpenEnvResetRequest(
                        seed=seed_param,
                        difficulty=diff_param,
                        episode_id=ep_param,
                    )
                except ValidationError as exc:
                    return _jsonrpc_error(-32602, f"Invalid params: {exc}", request_id=req_id)
            else:
                reset_req = None

            sid = uuid.uuid4().hex
            try:
                slot, created = _get_or_create_slot(sid)
            except _SessionCapacityError as exc:
                return _jsonrpc_error(
                    -32000,
                    str(exc),
                    request_id=req_id,
                    data={
                        "active_sessions": exc.active_sessions,
                        "max_sessions": exc.max_sessions,
                    },
                )
            if reset_req is not None:
                try:
                    _execute_reset_on_slot(sid, slot, reset_req, created=created)
                except (ValueError, TypeError, RuntimeError, ValidationError) as exc:
                    return _jsonrpc_error(-32602, str(exc), request_id=req_id)
            return _jsonrpc_success({"session_id": sid}, req_id)

        if method == "openenv/session/close":
            target_sid = params.get("session_id")
            if not isinstance(target_sid, str) or not target_sid.strip():
                return _jsonrpc_error(
                    -32602,
                    "Invalid params - 'session_id' is required",
                    request_id=req_id,
                )
            if ws_session_id is not None and target_sid == ws_session_id:
                return _jsonrpc_error(
                    -32600,
                    "Cannot close active WebSocket-managed session via MCP method",
                    request_id=req_id,
                )
            now = time.monotonic()
            with registry_lock:
                _prune_expired_locked(now)
                target_slot = sessions.get(target_sid)
                if target_slot is None:
                    return _jsonrpc_error(
                        -32602,
                        f"Unknown session_id: {target_sid}",
                        request_id=req_id,
                    )
                if target_slot.pinned:
                    return _jsonrpc_error(
                        -32600,
                        "Cannot close active WebSocket-managed session via MCP method",
                        request_id=req_id,
                    )
                sessions.pop(target_sid, None)
            return _jsonrpc_success({"session_id": target_sid, "closed": True}, req_id)

        requested_sid = params.get("session_id")
        if ws_slot is not None:
            active_slot: _SessionSlot | None = ws_slot
            active_sid: str | None = ws_session_id
            ephemeral = False
        elif requested_sid is not None:
            if not isinstance(requested_sid, str) or not requested_sid.strip():
                return _jsonrpc_error(-32602, "Invalid session_id", request_id=req_id)
            active_slot = _lookup_slot_optional(requested_sid)
            if active_slot is None:
                return _jsonrpc_error(
                    -32602,
                    f"Unknown session_id: {requested_sid}",
                    request_id=req_id,
                )
            active_sid = requested_sid
            ephemeral = False
        else:
            active_slot = None
            active_sid = None
            ephemeral = True

        if method == "tools/list":
            return _jsonrpc_success({"tools": copy.deepcopy(static_mcp_tools.get("tools", []))}, req_id)

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(-32602, "Missing 'name' in params", request_id=req_id)
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _jsonrpc_error(-32602, "'arguments' must be an object", request_id=req_id)
            if tool_name not in valid_mcp_tool_names:
                return _jsonrpc_error(-32602, f"Tool not found: {tool_name}", request_id=req_id)

            if ephemeral:
                runner = EnvRunner(plugin)
                runner.reset(0, difficulty=min_difficulty)
                bridge = MCPToolBridge(runner)
                try:
                    call_res = bridge.call_tool(tool_name, arguments)
                except (RuntimeError, ValueError, ValidationError) as exc:
                    return _jsonrpc_error(-32603, str(exc), request_id=req_id)
                res_dump = call_res.model_dump(mode="json")
                res_dump["data"] = res_dump.get("structured_content")
                return _jsonrpc_success(res_dump, req_id)

            assert active_slot is not None and active_sid is not None
            with active_slot.lock:
                if not active_slot.has_reset:
                    active_slot.runner.reset(0, difficulty=min_difficulty)
                    active_slot.episode_id = active_slot.episode_id or uuid.uuid4().hex
                    active_slot.has_reset = True
                try:
                    call_res = active_slot.bridge.call_tool(tool_name, arguments)
                except (RuntimeError, ValueError, ValidationError) as exc:
                    return _jsonrpc_error(-32603, str(exc), request_id=req_id)
                res_dump = call_res.model_dump(mode="json")
                res_dump["data"] = res_dump.get("structured_content")
                return _jsonrpc_success(res_dump, req_id)

        return _jsonrpc_error(-32601, f"Method not found: {method}", request_id=req_id)

    # -----------------------------------------------------------------------
    # Standard OpenEnv Info / Discovery Endpoints (available in all modes)
    # -----------------------------------------------------------------------

    @app.get("/health", response_model=OpenEnvHealthResponse, tags=["Health"])
    def get_health() -> OpenEnvHealthResponse:
        return OpenEnvHealthResponse(status="healthy")

    @app.get("/metadata", response_model=OpenEnvMetadataResponse, tags=["Environment Info"])
    def get_metadata() -> OpenEnvMetadataResponse:
        return OpenEnvMetadataResponse(
            name=spec.domain,
            description=spec.description,
            version=spec.version,
        )

    @app.get("/schema", response_model=OpenEnvSchemaResponse, tags=["Schema"])
    def get_schema() -> OpenEnvSchemaResponse:
        return OpenEnvSchemaResponse(
            action=OpenEnvToolAction.model_json_schema(),
            observation=OpenEnvObservationSchema.model_json_schema(),
            state=OpenEnvStateSchema.model_json_schema(),
        )

    # -----------------------------------------------------------------------
    # Standard OpenEnv Simulation Control HTTP Endpoints
    # -----------------------------------------------------------------------

    if mode == "simulation":

        @app.post("/reset", response_model=OpenEnvResetResponse, tags=["Environment Control"])
        def post_reset(
            req: OpenEnvResetRequest = Body(default_factory=OpenEnvResetRequest),
            x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
            session_id: str | None = Query(default=None),
        ) -> dict[str, Any]:
            sid = _resolve_session_id(x_session_id, session_id)
            difficulty = min_difficulty if req.difficulty is None else req.difficulty
            if not (min_difficulty <= difficulty <= max_difficulty):
                raise HTTPException(
                    status_code=400,
                    detail=f"difficulty={difficulty} out of WorldSpec range [{min_difficulty}, {max_difficulty}]",
                )
            try:
                slot, created = _get_or_create_slot(sid)
            except _SessionCapacityError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            try:
                return _execute_reset_on_slot(sid, slot, req, created=created)
            except (RuntimeError, ValueError, TypeError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.post("/step", response_model=OpenEnvStepResponse, tags=["Environment Control"])
        def post_step(
            req: OpenEnvStepRequest,
            x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
            session_id: str | None = Query(default=None),
        ) -> dict[str, Any]:
            sid = _resolve_session_id(x_session_id, session_id)
            try:
                action_obj = _parse_openenv_action(req.action)
            except (ValueError, ValidationError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            if isinstance(action_obj, OpenEnvListToolsAction) and sid == "default":
                slot = _lookup_slot_optional(sid)
                if slot is None:
                    return {
                        "observation": {
                            "tools": copy.deepcopy(static_openenv_tools),
                            "metadata": {"session_id": sid, "episode_id": None},
                        },
                        "reward": None,
                        "done": False,
                    }

            slot = _require_existing_slot(sid)
            try:
                return _execute_step_on_slot(sid, slot, action_obj)
            except (RuntimeError, ValueError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.get("/state", tags=["State Management"])
        def get_state(
            x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
            session_id: str | None = Query(default=None),
        ) -> dict[str, Any]:
            sid = _resolve_session_id(x_session_id, session_id)
            slot = _lookup_slot_optional(sid)
            if slot is None:
                if sid == "default":
                    return {
                        "episode_id": None,
                        "step_count": 0,
                        "domain": spec.domain,
                        "reset": False,
                    }
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown or expired session '{sid}'.",
                )
            with slot.lock:
                try:
                    return _build_state_payload(slot, spec.domain)
                except RuntimeError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -----------------------------------------------------------------------
    # Standard OpenEnv MCP JSON-RPC 2.0 Endpoints (HTTP POST /mcp + WS /mcp)
    # -----------------------------------------------------------------------

    @app.post("/mcp", tags=["MCP"])
    async def post_mcp(request_raw: Request) -> dict[str, Any]:
        try:
            body = await request_raw.body()
            request_dict = json.loads(body, parse_constant=_reject_nonfinite_json)
            if not isinstance(request_dict, dict):
                return _jsonrpc_error(-32600, "Invalid Request: body must be a JSON object")
            rpc_req = _JsonRpcRequest.model_validate(request_dict)
        except (json.JSONDecodeError, ValueError):
            return _jsonrpc_error(-32700, "Parse error")
        except ValidationError as exc:
            return _jsonrpc_error(-32600, f"Invalid request: {exc}")

        return await asyncio.to_thread(_handle_jsonrpc_mcp, rpc_req)

    @app.websocket("/mcp")
    async def mcp_websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        ws_sid: str | None = None
        ws_slot: _SessionSlot | None = None
        try:
            ws_sid, ws_slot = _create_ws_slot()
            while True:
                raw_message = await websocket.receive_text()
                if len(raw_message.encode("utf-8")) > max_payload_bytes:
                    err = _jsonrpc_error(
                        -32600,
                        f"Message exceeds limit of {max_payload_bytes} bytes.",
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue
                try:
                    request_dict = json.loads(raw_message, parse_constant=_reject_nonfinite_json)
                    if not isinstance(request_dict, dict):
                        raise ValueError("JSON-RPC payload must be an object.")
                    rpc_req = _JsonRpcRequest.model_validate(request_dict)
                except (json.JSONDecodeError, ValueError) as exc:
                    err = _jsonrpc_error(-32700, f"Parse error: {exc}")
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue
                except ValidationError as exc:
                    err = _jsonrpc_error(-32600, f"Invalid request: {exc}")
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue

                resp = await asyncio.to_thread(
                    _handle_jsonrpc_mcp,
                    rpc_req,
                    ws_session_id=ws_sid,
                    ws_slot=ws_slot,
                )
                await websocket.send_text(json.dumps(resp, allow_nan=False))
        except WebSocketDisconnect:
            pass
        except _SessionCapacityError as exc:
            err = _jsonrpc_error(
                -32000,
                str(exc),
                data={
                    "active_sessions": exc.active_sessions,
                    "max_sessions": exc.max_sessions,
                },
            )
            await websocket.send_text(json.dumps(err, allow_nan=False))
        except Exception as exc:
            err = _jsonrpc_error(-32000, str(exc))
            try:
                await websocket.send_text(json.dumps(err, allow_nan=False))
            except Exception:
                pass
        finally:
            if ws_sid is not None:
                _destroy_slot(ws_sid)
            try:
                await websocket.close()
            except RuntimeError:
                pass

    # -----------------------------------------------------------------------
    # Standard OpenEnv WebSocket /ws Endpoint (EnvClient / GenericEnvClient / MCPToolClient)
    # -----------------------------------------------------------------------

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        ws_sid: str | None = None
        ws_slot: _SessionSlot | None = None
        try:
            ws_sid, ws_slot = _create_ws_slot()
            while True:
                raw_message = await websocket.receive_text()
                if len(raw_message.encode("utf-8")) > max_payload_bytes:
                    err = _ws_error_frame(
                        f"Message exceeds limit of {max_payload_bytes} bytes.",
                        "VALIDATION_ERROR",
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue

                try:
                    message_dict = json.loads(raw_message, parse_constant=_reject_nonfinite_json)
                except (json.JSONDecodeError, ValueError) as exc:
                    err = _ws_error_frame(f"Invalid JSON: {exc}", "INVALID_JSON")
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue

                if not isinstance(message_dict, dict):
                    err = _ws_error_frame("Message must be a JSON object.", "VALIDATION_ERROR")
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue

                msg_type = message_dict.get("type", "")
                ws_slot.last_accessed = time.monotonic()

                try:
                    if msg_type == "reset":
                        ws_msg = _WSResetMessage.model_validate(message_dict)
                        reset_req = OpenEnvResetRequest.model_validate(ws_msg.data)
                        data = await asyncio.to_thread(
                            _execute_reset_on_slot, ws_sid, ws_slot, reset_req
                        )
                        response: dict[str, Any] = {"type": "observation", "data": data}

                    elif msg_type == "step":
                        ws_msg_step = _WSStepMessage.model_validate(message_dict)
                        action_obj = _parse_openenv_action(ws_msg_step.data)
                        data = await asyncio.to_thread(
                            _execute_step_on_slot, ws_sid, ws_slot, action_obj
                        )
                        response = {"type": "observation", "data": data}

                    elif msg_type == "state":
                        _WSStateMessage.model_validate(message_dict)

                        def _read_state() -> dict[str, Any]:
                            assert ws_slot is not None
                            with ws_slot.lock:
                                return _build_state_payload(ws_slot, spec.domain)

                        state_data = await asyncio.to_thread(_read_state)
                        response = {"type": "state", "data": state_data}

                    elif msg_type == "close":
                        _WSCloseMessage.model_validate(message_dict)
                        break

                    elif msg_type == "mcp":
                        ws_msg_mcp = _WSMCPMessage.model_validate(message_dict)
                        try:
                            rpc_req = _JsonRpcRequest.model_validate(ws_msg_mcp.data)
                        except ValidationError as exc:
                            rpc_resp = _jsonrpc_error(-32600, f"Invalid request: {exc}")
                        else:
                            rpc_resp = await asyncio.to_thread(
                                _handle_jsonrpc_mcp,
                                rpc_req,
                                ws_session_id=ws_sid,
                                ws_slot=ws_slot,
                            )
                        response = {"type": "mcp", "data": rpc_resp}

                    else:
                        response = _ws_error_frame(
                            f"Unknown message type: {msg_type}",
                            "UNKNOWN_TYPE",
                        )

                    await websocket.send_text(json.dumps(response, allow_nan=False))

                except ValidationError as exc:
                    err = _ws_error_frame(
                        "Invalid message",
                        "VALIDATION_ERROR",
                        errors=exc.errors(),
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                except Exception as exc:
                    err = _ws_error_frame(str(exc), "EXECUTION_ERROR")
                    await websocket.send_text(json.dumps(err, allow_nan=False))

        except WebSocketDisconnect:
            pass
        except _SessionCapacityError as exc:
            err = _ws_error_frame(
                str(exc),
                "CAPACITY_REACHED",
                active_sessions=exc.active_sessions,
                max_sessions=exc.max_sessions,
            )
            await websocket.send_text(json.dumps(err, allow_nan=False))
        except Exception as exc:
            err = _ws_error_frame(str(exc), "SESSION_ERROR")
            try:
                await websocket.send_text(json.dumps(err, allow_nan=False))
            except Exception:
                pass
        finally:
            if ws_sid is not None:
                _destroy_slot(ws_sid)
            try:
                await websocket.close()
            except RuntimeError:
                pass

    # -----------------------------------------------------------------------
    # EnvFactory Extended Endpoints (spec, sessions, verify, snapshot/restore, MCP REST)
    # -----------------------------------------------------------------------

    @app.get("/spec", tags=["EnvFactory"])
    def get_spec() -> dict[str, Any]:
        return spec.model_dump()

    @app.get("/sessions", tags=["EnvFactory"])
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

    @app.post("/sessions", tags=["EnvFactory"])
    def create_session() -> dict[str, str]:
        sid = uuid.uuid4().hex
        try:
            _get_or_create_slot(sid)
        except _SessionCapacityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"session_id": sid}

    @app.delete("/sessions/{session_id}", tags=["EnvFactory"])
    def delete_session(session_id: str) -> dict[str, Any]:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(session_id)
            if slot is None:
                raise HTTPException(status_code=404, detail=f"Unknown session '{session_id}'.")
            if slot.pinned:
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot delete active WebSocket-managed session '{session_id}'.",
                )
            sessions.pop(session_id, None)
        return {"deleted": True, "session_id": session_id}

    if mode == "simulation":

        @app.post("/verify", tags=["EnvFactory"])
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

        @app.post("/snapshot", tags=["EnvFactory"])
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

        @app.post("/restore", tags=["EnvFactory"])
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

    @app.get("/mcp/tools", tags=["MCP"])
    def mcp_list_tools(
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        sid = _resolve_session_id(x_session_id, session_id)
        slot = _lookup_slot_optional(sid)
        if slot is None:
            return copy.deepcopy(static_mcp_tools)
        with slot.lock:
            return slot.bridge.list_tools().model_dump(mode="json")

    @app.post("/mcp/call", tags=["MCP"])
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
