"""Wire-compatible OpenEnv (Meta / PyTorch openenv-core) HTTP and WebSocket server adapter."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import copy
import ctypes
import functools
import json
import math
import re
import os
import pickle
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from env_factory.adapters.mcp_adapter import MCPToolBridge
from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, Observation, Snapshot, StepResult


# ---------------------------------------------------------------------------
# OpenEnv Wire-Protocol Models (compatible with openenv-core 0.2.x / 0.3.x)
# ---------------------------------------------------------------------------


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_MAX_JSON_DEPTH = 128


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is disallowed.")


def _validate_json_value(value: Any, *, max_depth: int = _MAX_JSON_DEPTH) -> Any:
    """Iteratively validate nesting depth and reject lone UTF-16 surrogates."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"JSON nesting depth exceeds maximum of {max_depth}")
        if isinstance(node, str):
            if _SURROGATE_RE.search(node):
                raise ValueError("JSON string contains invalid lone UTF-16 surrogate")
        elif isinstance(node, dict):
            next_depth = depth + 1
            for k, v in node.items():
                if isinstance(k, str) and _SURROGATE_RE.search(k):
                    raise ValueError("JSON key contains invalid lone UTF-16 surrogate")
                stack.append((v, next_depth))
        elif isinstance(node, list):
            next_depth = depth + 1
            for item in node:
                stack.append((item, next_depth))
    return value


def _parse_strict_json(raw: str | bytes, *, max_depth: int = _MAX_JSON_DEPTH) -> Any:
    """Parse RFC 8259 strict JSON (no NaN/Infinity, bounded depth, no lone surrogates)."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    parsed = json.loads(text, parse_constant=_reject_nonfinite_json)
    return _validate_json_value(parsed, max_depth=max_depth)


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
    timeout_s: float | None = Field(default=None, gt=0)

    @field_validator("timeout_s", mode="before")
    @classmethod
    def _reject_bool_or_nonfinite_timeout(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("timeout_s must be a positive number, not bool")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("timeout_s must be finite")
        return v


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

    @field_validator("params", mode="before")
    @classmethod
    def _default_none_params(cls, v: Any) -> Any:
        return {} if v is None else v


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


class _StepTimeoutInterrupt(BaseException):
    """Internal asynchronous exception injected into a timed-out step worker thread."""


class _StepTimeoutError(TimeoutError):
    """Raised when synchronous step execution exceeds the requested timeout_s."""

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        super().__init__(f"Step execution timed out after {timeout_s}s.")


class _SessionConflictError(RuntimeError):
    """Raised when session state is modified concurrently during an isolated timed step."""


def _validate_timeout_s(timeout_s: float | None) -> float | None:
    if timeout_s is None:
        return None
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a finite positive float or None")
    return float(timeout_s)


def _interrupt_worker_thread(tid: int) -> None:
    """Best-effort CPython async exception injection to abort a timed-out Python step thread."""
    try:
        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(tid),
            ctypes.py_object(_StepTimeoutInterrupt),
        )
        if res > 1:
            # Per CPython C-API contract, roll back if multiple thread states were matched.
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), None)
    except Exception:
        pass


try:
    import cloudpickle as _step_serializer
except ImportError:  # pragma: no cover
    _step_serializer = pickle  # type: ignore[assignment]


_STEP_WORKER_SCRIPT = r"""
import os, pickle, struct, sys

# Isolate binary IPC stdout from any print() calls inside user plugins.
_ipc_out_fd = os.dup(1)
os.dup2(2, 1)
_ipc_in_fd = 0

try:
    import cloudpickle as _ser
except ImportError:
    _ser = pickle

# Warm core imports once before signalling readiness so step timeouts are exact.
import env_factory.core.runner  # noqa: F401


def _read_exact(fd: int, count: int) -> bytes | None:
    chunks = []
    got = 0
    while got < count:
        chunk = os.read(fd, count - got)
        if not chunk:
            return None
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise BrokenPipeError("IPC pipe closed")
        written += n


_write_all(_ipc_out_fd, b"RDY!")
while True:
    hdr = _read_exact(_ipc_in_fd, 4)
    if hdr is None:
        break
    (length,) = struct.unpack(">I", hdr)
    payload = _read_exact(_ipc_in_fd, length)
    if payload is None:
        break
    try:
        runner, action = _ser.loads(payload)
        res = runner.step(action)
        out = _ser.dumps(("ok", runner, res))
    except BaseException as exc:
        try:
            out = _ser.dumps(("err", exc))
        except Exception:
            out = _ser.dumps(("err", RuntimeError(f"{type(exc).__name__}: {exc}")))
    _write_all(_ipc_out_fd, struct.pack(">I", len(out)) + out)
"""


def _read_exact_fd_with_deadline(fd: int, count: int, deadline: float, timeout_s: float) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _StepTimeoutError(timeout_s)
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            raise _StepTimeoutError(timeout_s)
        try:
            chunk = os.read(fd, count - got)
        except BlockingIOError:
            continue
        if not chunk:
            raise EOFError("Step worker process terminated unexpectedly.")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _write_all_fd_with_deadline(fd: int, data: bytes, deadline: float, timeout_s: float) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _StepTimeoutError(timeout_s)
        _, ready, _ = select.select([], [fd], [], remaining)
        if not ready:
            raise _StepTimeoutError(timeout_s)
        try:
            n = os.write(fd, view[written:])
        except BlockingIOError:
            continue
        if n <= 0:
            raise BrokenPipeError("Step worker stdin closed.")
        written += n


class _SubprocessStepWorker:
    """Single OS-isolated worker subprocess that can be SIGKILLed cleanly on timeout_s."""

    def __init__(self) -> None:
        # H4: do not copy the full host os.environ (API keys/tokens) into the plugin-executing
        # worker subprocess; pass through only what Python itself needs to start and import.
        py_paths = [p for p in sys.path if p]
        existing_pp = os.environ.get("PYTHONPATH", "")
        if existing_pp:
            py_paths.append(existing_pp)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": os.pathsep.join(dict.fromkeys(py_paths)),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "0"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        }
        home = os.environ.get("HOME")
        if home:
            env["HOME"] = home
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _STEP_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            close_fds=True,
            start_new_session=(os.name == "posix"),
            env=env,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if hasattr(os, "set_blocking"):
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
        self._closed = False
        boot_deadline = time.monotonic() + 15.0
        try:
            rdy = _read_exact_fd_with_deadline(self.proc.stdout.fileno(), 4, boot_deadline, 15.0)
            if rdy != b"RDY!":
                raise RuntimeError("Step worker failed readiness handshake.")
        except BaseException:
            self.kill_and_close()
            raise

    def is_alive(self) -> bool:
        return (not self._closed) and (self.proc.poll() is None)

    def execute(self, payload: bytes, *, timeout_s: float) -> tuple[EnvRunner, StepResult]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        deadline = time.monotonic() + timeout_s
        in_fd = self.proc.stdin.fileno()
        out_fd = self.proc.stdout.fileno()
        _write_all_fd_with_deadline(in_fd, struct.pack(">I", len(payload)) + payload, deadline, timeout_s)
        hdr = _read_exact_fd_with_deadline(out_fd, 4, deadline, timeout_s)
        (resp_len,) = struct.unpack(">I", hdr)
        raw_resp = _read_exact_fd_with_deadline(out_fd, resp_len, deadline, timeout_s)
        decoded = _step_serializer.loads(raw_resp)
        if decoded[0] == "err":
            raise decoded[1]
        return decoded[1], decoded[2]

    def kill_and_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except OSError:
                        self.proc.kill()
                else:
                    self.proc.kill()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass


class _SubprocessStepWorkerPool:
    """Bounded pool of reusable OS-isolated step workers with automatic shutdown reaping."""

    def __init__(self, max_idle: int = 4) -> None:
        self._max_idle = max_idle
        self._lock = threading.Lock()
        self._idle: list[_SubprocessStepWorker] = []

    def acquire(self) -> _SubprocessStepWorker:
        with self._lock:
            while self._idle:
                w = self._idle.pop()
                if w.is_alive():
                    return w
                w.kill_and_close()
        return _SubprocessStepWorker()

    def release(self, worker: _SubprocessStepWorker) -> None:
        if not worker.is_alive():
            worker.kill_and_close()
            return
        with self._lock:
            if len(self._idle) < self._max_idle:
                self._idle.append(worker)
                return
        worker.kill_and_close()

    def close_all(self) -> None:
        with self._lock:
            workers = list(self._idle)
            self._idle.clear()
        for w in workers:
            w.kill_and_close()


_STEP_WORKER_POOL = _SubprocessStepWorkerPool(max_idle=4)
atexit.register(_STEP_WORKER_POOL.close_all)


def _run_step_on_thread_with_deadline(
    worker_runner: EnvRunner,
    env_action: Action,
    *,
    deadline: float,
    timeout_s: float,
) -> tuple[EnvRunner, StepResult]:
    """Fallback thread worker when a custom plugin instance is not serializable."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _StepTimeoutError(timeout_s)

    started_evt = threading.Event()
    done_evt = threading.Event()
    result_box: list[StepResult] = []
    error_box: list[BaseException] = []
    tid_box: list[int] = []

    def _target() -> None:
        tid_box.append(threading.get_ident())
        started_evt.set()
        try:
            result_box.append(worker_runner.step(env_action))
        except _StepTimeoutInterrupt:
            pass
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done_evt.set()

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()

    remaining = deadline - time.monotonic()
    if remaining > 0:
        started_evt.wait(timeout=remaining)
    remaining = deadline - time.monotonic()
    if remaining > 0:
        done_evt.wait(timeout=remaining)

    if not done_evt.is_set():
        if tid_box:
            _interrupt_worker_thread(tid_box[0])
        raise _StepTimeoutError(timeout_s)

    if error_box:
        raise error_box[0]
    if not result_box:
        raise _StepTimeoutError(timeout_s)
    return worker_runner, result_box[0]


def _run_step_on_worker_with_deadline(
    worker_runner: EnvRunner,
    env_action: Action,
    *,
    deadline: float,
    timeout_s: float,
) -> tuple[EnvRunner, StepResult]:
    """Execute worker_runner.step(env_action) with strict OS-level timeout isolation.

    Uses an isolated subprocess worker (reaped via SIGKILL + wait() on timeout) whenever the
    runner and action are serializable, preventing thread/FD/zombie/memory leaks even for
    C-blocking calls like time.sleep(). Falls back to an interruptible daemon thread only for
    genuinely unserializable in-process backends.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _StepTimeoutError(timeout_s)

    try:
        from env_factory.core.sandbox import _dumps_by_value

        payload = _dumps_by_value((worker_runner, env_action))
    except Exception:
        return _run_step_on_thread_with_deadline(
            worker_runner,
            env_action,
            deadline=deadline,
            timeout_s=timeout_s,
        )

    worker = _STEP_WORKER_POOL.acquire()
    try:
        updated_runner, res = worker.execute(payload, timeout_s=remaining)
    except _StepTimeoutError:
        worker.kill_and_close()
        raise
    except (EOFError, BrokenPipeError, OSError):
        worker.kill_and_close()
        raise _StepTimeoutError(timeout_s)
    except BaseException:
        # Plugin raised a normal Python exception inside the worker; worker itself is still healthy.
        _STEP_WORKER_POOL.release(worker)
        raise
    _STEP_WORKER_POOL.release(worker)
    return updated_runner, res


@dataclass
class _SessionSlot:
    runner: EnvRunner
    bridge: MCPToolBridge
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_accessed: float = field(default_factory=time.monotonic)
    episode_id: str | None = None
    has_reset: bool = False
    pinned: bool = False
    externally_owned: bool = False
    generation: int = 0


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
                "input_schema": copy.deepcopy(
                    tool.get("inputSchema") or tool.get("input_schema") or {}
                ),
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
    enable_web_interface: bool | None = None,
    gradio_builder: Callable[..., Any] | None = None,
    title_override: str | None = None,
    ws_idle_timeout_s: float | None = None,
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
    if ws_idle_timeout_s is not None:
        if (
            isinstance(ws_idle_timeout_s, bool)
            or not isinstance(ws_idle_timeout_s, (int, float))
            or not math.isfinite(ws_idle_timeout_s)
            or ws_idle_timeout_s <= 0
        ):
            raise ValueError("ws_idle_timeout_s must be a finite positive float or None")
    # H5: idle WebSocket connections pin a session slot forever (_prune_expired_locked skips
    # pinned slots), permanently locking out capacity once max_sessions idle sockets connect.
    # Default the idle timeout to session_ttl_seconds when set, else a bounded fallback.
    resolved_ws_idle_timeout_s = (
        ws_idle_timeout_s if ws_idle_timeout_s is not None else (session_ttl_seconds or 3600.0)
    )
    if mode not in ("simulation", "production"):
        raise ValueError(f"Invalid mode: '{mode}'. Must be 'simulation' or 'production'.")
    if enable_web_interface is not None and not isinstance(enable_web_interface, bool):
        raise ValueError("enable_web_interface must be a bool or None")
    resolved_web_ui = (
        enable_web_interface
        if enable_web_interface is not None
        else os.getenv("ENABLE_WEB_INTERFACE", "false").strip().lower() in ("true", "1", "yes")
    )
    if resolved_web_ui and mode != "simulation":
        raise ValueError("enable_web_interface=True is only supported in mode='simulation'.")

    spec = plugin.world_spec()
    min_difficulty, max_difficulty = spec.difficulty_range
    tool_map = spec.tool_map()
    static_mcp_tools = MCPToolBridge(EnvRunner(plugin)).list_tools().model_dump(mode="json", by_alias=True, exclude_none=True)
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
        path = request.url.path
        if resolved_web_ui and (
            path == "/web"
            or (
                path.startswith("/web/")
                and path not in ("/web/reset", "/web/step", "/web/state", "/web/metadata")
            )
        ):
            # Preserve intact ASGI receive stream for the mounted Gradio sub-application.
            return await call_next(request)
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
        body_bytes = b"".join(chunks)
        request._body = body_bytes

        # Enforce strict RFC 8259 JSON (no NaN/Infinity, bounded nesting) on JSON HTTP bodies
        # outside /mcp (which emits JSON-RPC -32700 parse errors itself).
        content_type = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if body_bytes and path != "/mcp" and (content_type == "application/json" or content_type.endswith("+json")):
            try:
                _parse_strict_json(body_bytes)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
                return JSONResponse(
                    status_code=422,
                    content={"detail": f"Invalid JSON payload: {exc}"},
                )

        return await call_next(request)

    def _sanitize_for_json(val: Any, *, _depth: int = 0, _max_depth: int = 32) -> Any:
        if _depth >= _max_depth:
            return "<max depth exceeded>"
        if val is None or isinstance(val, (bool, int)):
            return val
        if isinstance(val, str):
            return val.encode("utf-8", errors="replace").decode("utf-8") if _SURROGATE_RE.search(val) else val
        if isinstance(val, float):
            return val if math.isfinite(val) else str(val)
        if isinstance(val, (bytes, bytearray)):
            return val.decode("utf-8", errors="replace")
        if isinstance(val, dict):
            return {
                _sanitize_for_json(str(k), _depth=_depth + 1, _max_depth=_max_depth): _sanitize_for_json(
                    v, _depth=_depth + 1, _max_depth=_max_depth
                )
                for k, v in val.items()
            }
        if isinstance(val, (list, tuple, set, frozenset)):
            return [_sanitize_for_json(v, _depth=_depth + 1, _max_depth=_max_depth) for v in val]
        if isinstance(val, BaseException):
            s = str(val)
            return s.encode("utf-8", errors="replace").decode("utf-8") if _SURROGATE_RE.search(s) else s
        s = str(val)
        return s.encode("utf-8", errors="replace").decode("utf-8") if _SURROGATE_RE.search(s) else s

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _sanitize_for_json(exc.errors())})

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

    def _evict_one_unpinned_locked(now: float) -> bool:
        # H5: only evict a session that is both unpinned AND already past its own TTL (i.e.
        # genuinely idle/abandoned); never silently drop a recently active in-progress rollout
        # just because the server happens to be at max_sessions capacity.
        if session_ttl_seconds is None:
            return False
        for k, slot in sessions.items():
            if not slot.pinned and (now - slot.last_accessed) > session_ttl_seconds:
                sessions.pop(k, None)
                return True
        return False

    def _get_or_create_slot(
        sid: str,
        *,
        pinned: bool = False,
        externally_owned: bool = False,
    ) -> tuple[_SessionSlot, bool]:
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is not None:
                slot.last_accessed = now
                sessions.move_to_end(sid)
                return slot, False
            while len(sessions) >= max_sessions:
                if not _evict_one_unpinned_locked(now):
                    raise _SessionCapacityError(len(sessions), max_sessions)
            runner = EnvRunner(plugin)
            bridge = MCPToolBridge(runner)
            slot = _SessionSlot(
                runner=runner,
                bridge=bridge,
                last_accessed=now,
                pinned=pinned,
                externally_owned=externally_owned,
            )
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
        if mode == "production" and (req.seed is not None or req.difficulty is not None):
            # H5: production mode never allows a caller-chosen seed/difficulty, including via
            # WebSocket /ws or MCP openenv/session/create (the HTTP /reset route is already
            # unregistered entirely in production mode; this closes the matching /ws + MCP gap).
            raise ValueError(
                "mode='production' does not allow caller-supplied seed/difficulty on reset."
            )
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
            slot.generation += 1
            return _serialize_reset_response(
                obs,
                session_id=sid,
                episode_id=episode_id,
                task_id=slot.runner.current_task.task_id,
                state_hash=slot.runner.current_world.state_hash,
                seed=seed,
                difficulty=difficulty,
            )

    def _run_env_action_on_slot(
        slot: _SessionSlot,
        env_action: Action,
        *,
        timeout_s: float | None = None,
    ) -> tuple[StepResult, str | None]:
        validated_timeout = _validate_timeout_s(timeout_s)
        if validated_timeout is None:
            with slot.lock:
                res = slot.runner.step(env_action)
                slot.generation += 1
                return res, slot.episode_id

        deadline = time.monotonic() + validated_timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not slot.lock.acquire(timeout=remaining):
            raise _StepTimeoutError(validated_timeout)
        try:
            if not slot.has_reset:
                raise RuntimeError("EnvRunner.reset() must be called before step().")
            if slot.runner.is_done:
                raise RuntimeError("Episode is already done; call reset() or restore().")
            worker_runner = slot.runner.clone()
            expected_gen = slot.generation
            ep_id = slot.episode_id
        finally:
            slot.lock.release()

        updated_runner, res = _run_step_on_worker_with_deadline(
            worker_runner,
            env_action,
            deadline=deadline,
            timeout_s=validated_timeout,
        )

        if not slot.lock.acquire(timeout=max(0.05, validated_timeout)):
            raise _StepTimeoutError(validated_timeout)
        try:
            if slot.generation != expected_gen:
                raise _SessionConflictError(
                    "Session state changed concurrently while timed step was executing."
                )
            slot.runner = updated_runner
            slot.bridge = MCPToolBridge(updated_runner)
            slot.generation += 1
            return res, ep_id
        finally:
            slot.lock.release()

    def _execute_step_on_slot(
        sid: str,
        slot: _SessionSlot,
        action_obj: OpenEnvToolAction | OpenEnvListToolsAction | OpenEnvCallToolAction,
        *,
        timeout_s: float | None = None,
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
            res, ep_id = _run_env_action_on_slot(
                slot,
                Action(
                    tool=tool_name,
                    arguments=copy.deepcopy(action_obj.arguments),
                    is_terminal=is_terminal,
                ),
                timeout_s=timeout_s,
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
                        "episode_id": ep_id,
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
        res, ep_id = _run_env_action_on_slot(
            slot,
            Action(
                tool=action_obj.tool,
                arguments=copy.deepcopy(action_obj.arguments),
                thought=action_obj.thought,
                is_terminal=is_terminal,
            ),
            timeout_s=timeout_s,
        )
        return _serialize_step_response(res, session_id=sid, episode_id=ep_id)

    _SUPPORTED_MCP_PROTOCOL_VERSIONS = (
        "2024-11-05",
        "2025-03-26",
        "2025-06-18",
        "2025-11-25",
        "2026-07-28",
    )

    def _serialize_mcp_call_result(call_res: Any) -> dict[str, Any]:
        res_dump = call_res.model_dump(mode="json", by_alias=True, exclude_none=True)
        res_dump["data"] = res_dump.get("structuredContent", res_dump.get("structured_content"))
        return res_dump

    def _handle_jsonrpc_mcp(
        rpc_req: _JsonRpcRequest,
        *,
        ws_session_id: str | None = None,
        ws_slot: _SessionSlot | None = None,
        http_session_id: str | None = None,
        bound_session_id: str | None = None,
    ) -> tuple[dict[str, Any] | None, str | None, int]:
        """Handle one MCP JSON-RPC 2.0 request/notification.

        Returns:
            (response_payload_or_None_for_notifications, issued_session_id_or_None, http_status)
        """
        method = rpc_req.method
        req_id = rpc_req.id
        params = rpc_req.params
        is_notification = ("id" not in rpc_req.model_fields_set) or (
            req_id is None and method.startswith("notifications/")
        )

        if is_notification and method.startswith("notifications/"):
            if ws_slot is None and http_session_id is not None:
                if not isinstance(http_session_id, str) or not http_session_id.strip():
                    return _jsonrpc_error(-32602, "Invalid Mcp-Session-Id header", request_id=req_id), None, 400
                if _lookup_slot_optional(http_session_id) is None:
                    return (
                        _jsonrpc_error(
                            -32001,
                            f"Unknown or expired MCP session: {http_session_id}",
                            request_id=req_id,
                        ),
                        None,
                        404,
                    )
            return None, None, 202

        if method == "ping":
            return _jsonrpc_success({}, req_id), None, 200

        if method == "initialize":
            client_version = params.get("protocolVersion")
            if isinstance(client_version, str) and client_version in _SUPPORTED_MCP_PROTOCOL_VERSIONS:
                negotiated_version = client_version
            else:
                negotiated_version = "2025-06-18"
            issued_sid: str | None = None
            if ws_slot is None:
                if http_session_id is not None and _lookup_slot_optional(http_session_id) is not None:
                    issued_sid = http_session_id
                elif bound_session_id is not None:
                    try:
                        _get_or_create_slot(bound_session_id, externally_owned=True)
                    except _SessionCapacityError as exc:
                        return (
                            _jsonrpc_error(
                                -32000,
                                str(exc),
                                request_id=req_id,
                                data={
                                    "active_sessions": exc.active_sessions,
                                    "max_sessions": exc.max_sessions,
                                },
                            ),
                            None,
                            503,
                        )
                    issued_sid = bound_session_id
                else:
                    sid = uuid.uuid4().hex
                    try:
                        _get_or_create_slot(sid)
                    except _SessionCapacityError as exc:
                        return (
                            _jsonrpc_error(
                                -32000,
                                str(exc),
                                request_id=req_id,
                                data={
                                    "active_sessions": exc.active_sessions,
                                    "max_sessions": exc.max_sessions,
                                },
                            ),
                            None,
                            503,
                        )
                    issued_sid = sid
            init_result = {
                "protocolVersion": negotiated_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": spec.domain,
                    "version": spec.version,
                },
            }
            return _jsonrpc_success(init_result, req_id), issued_sid, 200

        if method == "openenv/session/create":
            if ws_slot is not None and ws_session_id is not None:
                return _jsonrpc_success({"session_id": ws_session_id}, req_id), None, 200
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
                    return _jsonrpc_error(-32602, f"Invalid params: {exc}", request_id=req_id), None, 200
            else:
                reset_req = None

            sid = uuid.uuid4().hex
            try:
                slot, created = _get_or_create_slot(sid)
            except _SessionCapacityError as exc:
                return (
                    _jsonrpc_error(
                        -32000,
                        str(exc),
                        request_id=req_id,
                        data={
                            "active_sessions": exc.active_sessions,
                            "max_sessions": exc.max_sessions,
                        },
                    ),
                    None,
                    200,
                )
            if reset_req is not None:
                try:
                    _execute_reset_on_slot(sid, slot, reset_req, created=created)
                except (ValueError, TypeError, RuntimeError, ValidationError) as exc:
                    return _jsonrpc_error(-32602, str(exc), request_id=req_id), None, 200
            return _jsonrpc_success({"session_id": sid}, req_id), sid, 200

        if method == "openenv/session/close":
            target_sid = params.get("session_id")
            if not isinstance(target_sid, str) or not target_sid.strip():
                return (
                    _jsonrpc_error(
                        -32602,
                        "Invalid params - 'session_id' is required",
                        request_id=req_id,
                    ),
                    None,
                    200,
                )
            if ws_session_id is not None and target_sid == ws_session_id:
                return (
                    _jsonrpc_error(
                        -32600,
                        "Cannot close active WebSocket-managed session via MCP method",
                        request_id=req_id,
                    ),
                    None,
                    200,
                )
            now = time.monotonic()
            with registry_lock:
                _prune_expired_locked(now)
                target_slot = sessions.get(target_sid)
                if target_slot is None:
                    return (
                        _jsonrpc_error(
                            -32602,
                            f"Unknown session_id: {target_sid}",
                            request_id=req_id,
                        ),
                        None,
                        200,
                    )
                if target_slot.pinned:
                    return (
                        _jsonrpc_error(
                            -32600,
                            "Cannot close active WebSocket-managed session via MCP method",
                            request_id=req_id,
                        ),
                        None,
                        200,
                    )
                sessions.pop(target_sid, None)
            return _jsonrpc_success({"session_id": target_sid, "closed": True}, req_id), None, 200

        requested_sid = params.get("session_id")
        if ws_slot is not None:
            active_slot: _SessionSlot | None = ws_slot
            active_sid: str | None = ws_session_id
            ephemeral = False
        elif requested_sid is not None:
            if not isinstance(requested_sid, str) or not requested_sid.strip():
                return _jsonrpc_error(-32602, "Invalid session_id", request_id=req_id), None, 200
            active_slot = _lookup_slot_optional(requested_sid)
            if active_slot is None:
                return (
                    _jsonrpc_error(
                        -32602,
                        f"Unknown session_id: {requested_sid}",
                        request_id=req_id,
                    ),
                    None,
                    200,
                )
            active_sid = requested_sid
            ephemeral = False
        elif http_session_id is not None or bound_session_id is not None:
            resolved_http_sid = http_session_id if http_session_id is not None else bound_session_id
            if not isinstance(resolved_http_sid, str) or not resolved_http_sid.strip():
                return _jsonrpc_error(-32602, "Invalid Mcp-Session-Id header", request_id=req_id), None, 400
            active_slot = _lookup_slot_optional(resolved_http_sid)
            if active_slot is None:
                return (
                    _jsonrpc_error(
                        -32001,
                        f"Unknown or expired MCP session: {resolved_http_sid}",
                        request_id=req_id,
                    ),
                    None,
                    404,
                )
            active_sid = resolved_http_sid
            ephemeral = False
        else:
            active_slot = None
            active_sid = None
            ephemeral = True

        if method == "tools/list":
            return _jsonrpc_success({"tools": copy.deepcopy(static_mcp_tools.get("tools", []))}, req_id), None, 200

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(-32602, "Missing 'name' in params", request_id=req_id), None, 200
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _jsonrpc_error(-32602, "'arguments' must be an object", request_id=req_id), None, 200
            if tool_name not in valid_mcp_tool_names:
                return _jsonrpc_error(-32602, f"Tool not found: {tool_name}", request_id=req_id), None, 200

            if ephemeral:
                runner = EnvRunner(plugin)
                runner.reset(0, difficulty=min_difficulty)
                bridge = MCPToolBridge(runner)
                try:
                    call_res = bridge.call_tool(tool_name, arguments)
                except (RuntimeError, ValueError, ValidationError) as exc:
                    return _jsonrpc_error(-32603, str(exc), request_id=req_id), None, 200
                except Exception as exc:
                    # H4: never let a plugin-execution failure escape as an unhandled exception.
                    return (
                        _jsonrpc_error(-32603, f"Unexpected error: {type(exc).__name__}: {exc}", request_id=req_id),
                        None,
                        200,
                    )
                return _jsonrpc_success(_serialize_mcp_call_result(call_res), req_id), None, 200

            assert active_slot is not None and active_sid is not None
            with active_slot.lock:
                if not active_slot.has_reset:
                    active_slot.runner.reset(0, difficulty=min_difficulty)
                    active_slot.episode_id = active_slot.episode_id or uuid.uuid4().hex
                    active_slot.has_reset = True
                    active_slot.generation += 1
                try:
                    call_res = active_slot.bridge.call_tool(tool_name, arguments)
                except (RuntimeError, ValueError, ValidationError) as exc:
                    return _jsonrpc_error(-32603, str(exc), request_id=req_id), None, 200
                except Exception as exc:
                    # H4: never let a plugin-execution failure escape as an unhandled exception.
                    return (
                        _jsonrpc_error(-32603, f"Unexpected error: {type(exc).__name__}: {exc}", request_id=req_id),
                        None,
                        200,
                    )
                active_slot.generation += 1
                return _jsonrpc_success(_serialize_mcp_call_result(call_res), req_id), None, 200

        if is_notification:
            return None, None, 202
        return _jsonrpc_error(-32601, f"Method not found: {method}", request_id=req_id), None, 200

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
        # M6: expose the domain's actual per-tool input schemas (plus the RFC 003 ListToolsAction
        # / CallToolAction variants) alongside the generic wrapper schema, so a client building a
        # constrained-decoding grammar from /schema can see valid tool names and their argument
        # shapes instead of only {"tool": string, "arguments": object}.
        tool_schemas = [
            {
                "title": f"{t.name}Action",
                "type": "object",
                "properties": {
                    "tool": {"const": t.name},
                    "arguments": copy.deepcopy(t.input_schema),
                    "thought": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "is_terminal": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                },
                "required": ["tool"],
            }
            for t in spec.tools
        ]
        submit_schema = {
            "title": "SubmitAction",
            "type": "object",
            "properties": {"tool": {"const": "submit"}, "is_terminal": {"const": True}},
            "required": ["tool"],
        }
        action_schema = {
            "oneOf": [
                *tool_schemas,
                submit_schema,
                OpenEnvListToolsAction.model_json_schema(),
                OpenEnvCallToolAction.model_json_schema(),
                OpenEnvToolAction.model_json_schema(),
            ],
            "description": (
                "A domain tool call (exact 'tool' name + JSON-schema-validated 'arguments' for one "
                f"of {sorted(t.name for t in spec.tools)}), the synthetic 'submit' action, an MCP "
                "ListToolsAction/CallToolAction (RFC 003), or the generic OpenEnvToolAction wrapper."
            ),
        }
        return OpenEnvSchemaResponse(
            action=action_schema,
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
                slot, created = _get_or_create_slot(sid, externally_owned=True)
            except _SessionCapacityError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            try:
                return _execute_reset_on_slot(sid, slot, req, created=created)
            except (RuntimeError, ValueError, TypeError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.post("/step", response_model=OpenEnvStepResponse, tags=["Environment Control"])
        async def post_step(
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
                return await asyncio.to_thread(
                    _execute_step_on_slot,
                    sid,
                    slot,
                    action_obj,
                    timeout_s=req.timeout_s,
                )
            except _StepTimeoutError as exc:
                raise HTTPException(status_code=504, detail=str(exc)) from exc
            except _SessionConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (RuntimeError, ValueError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                # H4: never let a plugin-execution/deserialization failure (e.g. a dynamically
                # loaded plugin module, or an exception type outside the specific cases above)
                # escape as an unhandled exception; always return a clean structured JSON error.
                raise HTTPException(
                    status_code=502,
                    detail=f"Unexpected error executing step: {type(exc).__name__}: {exc}",
                ) from exc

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

    @app.get("/mcp", tags=["MCP"])
    def get_mcp() -> Response:
        # Per MCP Streamable HTTP spec, return 405 when server does not open unsolicited SSE streams.
        return Response(status_code=405, headers={"Allow": "POST, DELETE"})

    @app.delete("/mcp", tags=["MCP"])
    def delete_mcp(
        mcp_session_id: str | None = Header(default=None, alias="Mcp-Session-Id"),
    ) -> Response:
        if not mcp_session_id or not mcp_session_id.strip():
            raise HTTPException(status_code=400, detail="Missing Mcp-Session-Id header.")
        sid = mcp_session_id.strip()
        now = time.monotonic()
        with registry_lock:
            _prune_expired_locked(now)
            slot = sessions.get(sid)
            if slot is None:
                raise HTTPException(status_code=404, detail=f"Unknown or expired MCP session '{sid}'.")
            if slot.pinned:
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot close active WebSocket-managed session '{sid}'.",
                )
            # Externally owned sessions (pre-created via /reset, /sessions, or ?session_id=
            # binding) survive MCP client disconnect so eval harnesses can call /verify or
            # reconnect across tool calls; destroy them explicitly via DELETE /sessions/{id}.
            if not slot.externally_owned:
                sessions.pop(sid, None)
        return Response(status_code=204)

    @app.post("/mcp", tags=["MCP"])
    async def post_mcp(
        request_raw: Request,
        mcp_session_id: str | None = Header(default=None, alias="Mcp-Session-Id"),
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
        session_id: str | None = Query(default=None),
    ) -> Response:
        bound_sid: str | None = None
        if x_session_id is not None or session_id is not None:
            bound_sid = _resolve_session_id(x_session_id, session_id)
        try:
            body = await request_raw.body()
            request_dict = _parse_strict_json(body)
            if not isinstance(request_dict, dict):
                return JSONResponse(
                    content=_jsonrpc_error(-32600, "Invalid Request: body must be a JSON object")
                )
            rpc_req = _JsonRpcRequest.model_validate(request_dict)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            return JSONResponse(content=_jsonrpc_error(-32700, "Parse error"))
        except ValidationError as exc:
            return JSONResponse(content=_jsonrpc_error(-32600, f"Invalid request: {exc}"))

        resp_payload, issued_sid, status_code = await asyncio.to_thread(
            _handle_jsonrpc_mcp,
            rpc_req,
            http_session_id=mcp_session_id,
            bound_session_id=bound_sid,
        )
        headers: dict[str, str] = {}
        if issued_sid is not None:
            headers["Mcp-Session-Id"] = issued_sid
        if resp_payload is None:
            return Response(status_code=status_code, headers=headers)
        return JSONResponse(content=resp_payload, status_code=status_code, headers=headers)

    @app.websocket("/mcp")
    async def mcp_websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        ws_sid: str | None = None
        ws_slot: _SessionSlot | None = None
        try:
            ws_sid, ws_slot = _create_ws_slot()
            while True:
                # H5: close idle connections instead of holding a pinned session slot forever.
                try:
                    ws_event = await asyncio.wait_for(
                        websocket.receive(), timeout=resolved_ws_idle_timeout_s
                    )
                except asyncio.TimeoutError:
                    err = _jsonrpc_error(-32000, f"Idle timeout after {resolved_ws_idle_timeout_s}s.")
                    with contextlib.suppress(Exception):
                        await websocket.send_text(json.dumps(err, allow_nan=False))
                    break
                if ws_event.get("type") == "websocket.disconnect":
                    break
                raw_message = ws_event.get("text")
                if raw_message is None:
                    err = _jsonrpc_error(
                        -32600,
                        "Binary WebSocket frames are not supported; send UTF-8 JSON text.",
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue
                if len(raw_message.encode("utf-8")) > max_payload_bytes:
                    err = _jsonrpc_error(
                        -32600,
                        f"Message exceeds limit of {max_payload_bytes} bytes.",
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue
                try:
                    request_dict = _parse_strict_json(raw_message)
                    if not isinstance(request_dict, dict):
                        raise ValueError("JSON-RPC payload must be an object.")
                    rpc_req = _JsonRpcRequest.model_validate(request_dict)
                except (json.JSONDecodeError, ValueError, RecursionError) as exc:
                    err = _jsonrpc_error(-32700, f"Parse error: {exc}")
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue
                except ValidationError as exc:
                    err = _jsonrpc_error(-32600, f"Invalid request: {exc}")
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue

                ws_slot.last_accessed = time.monotonic()
                resp, _, _ = await asyncio.to_thread(
                    _handle_jsonrpc_mcp,
                    rpc_req,
                    ws_session_id=ws_sid,
                    ws_slot=ws_slot,
                )
                if resp is not None:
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
            except (RuntimeError, WebSocketDisconnect):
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
                # H5: close idle connections instead of holding a pinned session slot forever.
                try:
                    ws_event = await asyncio.wait_for(
                        websocket.receive(), timeout=resolved_ws_idle_timeout_s
                    )
                except asyncio.TimeoutError:
                    err = _ws_error_frame(
                        f"Idle timeout after {resolved_ws_idle_timeout_s}s.", "IDLE_TIMEOUT"
                    )
                    with contextlib.suppress(Exception):
                        await websocket.send_text(json.dumps(err, allow_nan=False))
                    break
                if ws_event.get("type") == "websocket.disconnect":
                    break
                raw_message = ws_event.get("text")
                if raw_message is None:
                    err = _ws_error_frame(
                        "Binary WebSocket frames are not supported; send UTF-8 JSON text.",
                        "VALIDATION_ERROR",
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue
                if len(raw_message.encode("utf-8")) > max_payload_bytes:
                    err = _ws_error_frame(
                        f"Message exceeds limit of {max_payload_bytes} bytes.",
                        "VALIDATION_ERROR",
                    )
                    await websocket.send_text(json.dumps(err, allow_nan=False))
                    continue

                try:
                    message_dict = _parse_strict_json(raw_message)
                except (json.JSONDecodeError, ValueError, RecursionError) as exc:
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
                            _execute_step_on_slot,
                            ws_sid,
                            ws_slot,
                            action_obj,
                            timeout_s=ws_msg_step.timeout_s,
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
                            rpc_resp, _, _ = await asyncio.to_thread(
                                _handle_jsonrpc_mcp,
                                rpc_req,
                                ws_session_id=ws_sid,
                                ws_slot=ws_slot,
                            )
                            if rpc_resp is None:
                                continue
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
            except (RuntimeError, WebSocketDisconnect):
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
            _get_or_create_slot(sid, externally_owned=True)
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
                slot.generation += 1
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
            return slot.bridge.list_tools().model_dump(mode="json", by_alias=True, exclude_none=True)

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
            except Exception as exc:
                # H4: never let a plugin-execution failure escape as an unhandled exception.
                raise HTTPException(
                    status_code=502,
                    detail=f"Unexpected error executing tool call: {type(exc).__name__}: {exc}",
                ) from exc
            slot.generation += 1
            dumped = res.model_dump(mode="json")
            if "is_error" not in dumped and "isError" in dumped:
                dumped["is_error"] = dumped["isError"]
            if "structured_content" not in dumped and "structuredContent" in dumped:
                dumped["structured_content"] = dumped["structuredContent"]
            return dumped

    if resolved_web_ui:
        app = _mount_gradio_web_interface(
            app,
            plugin,
            gradio_builder=gradio_builder,
            title_override=title_override,
        )

    return app


# ---------------------------------------------------------------------------
# Native openenv-core Environment Subclass & Optional Gradio /web Interface
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _load_openenv_core_classes() -> tuple[type[Any], type[Any], type[Any], type[Any]]:
    """Lazily import openenv-core and construct native Environment/Action/Observation/State classes."""
    try:
        from openenv.core.env_server.interfaces import Environment as OEEnvironment
        from openenv.core.env_server.mcp_types import (
            CallToolAction,
            CallToolObservation,
            ListToolsAction,
            ListToolsObservation,
            Tool,
            ToolError,
            ToolErrorType,
        )
        from openenv.core.env_server.types import (
            Action as OEAction,
            EnvironmentMetadata,
            Observation as OEObservation,
            State as OEState,
        )
    except ImportError as exc:
        raise ImportError(
            "openenv-core is required for native OpenEnv Environment subclasses and the "
            "Gradio /web interface. Install with: pip install 'env-factory[openenv]'"
        ) from exc

    class EnvFactoryAction(OEAction):
        """Native openenv-core Action model for EnvFactory vertical plugins."""

        tool: str = Field(
            ...,
            min_length=1,
            description="Name of the domain tool to invoke, or 'submit'.",
        )
        arguments: dict[str, Any] = Field(
            default_factory=dict,
            description="JSON object of arguments matching the tool's input schema.",
        )
        thought: str | None = Field(
            default=None,
            description="Optional agent reasoning trace.",
        )
        is_terminal: bool = Field(
            default=False,
            description="Whether this action terminates the episode.",
        )

        @field_validator("arguments", mode="before")
        @classmethod
        def _parse_arguments(cls, v: Any) -> Any:
            if v is None:
                return {}
            if isinstance(v, str):
                text = v.strip()
                if not text:
                    return {}
                parsed = _parse_strict_json(text)
                if not isinstance(parsed, dict):
                    raise ValueError("arguments JSON string must decode to a JSON object")
                return parsed
            return v

        @field_validator("is_terminal", mode="before")
        @classmethod
        def _validate_terminal_flag(cls, v: Any) -> Any:
            if v is None:
                return False
            if not isinstance(v, bool):
                raise ValueError("is_terminal must be a boolean")
            return v

    class EnvFactoryObservation(OEObservation):
        """Native openenv-core Observation model for EnvFactory vertical plugins."""

        step_index: int = Field(default=0, ge=0)
        message: str = ""
        tool_result: dict[str, Any] | None = None
        visible_state: dict[str, Any] = Field(default_factory=dict)
        available_tools: list[str] = Field(default_factory=list)
        error: str | None = None

    class EnvFactoryState(OEState):
        """Native openenv-core State model carrying EnvFactory snapshot metadata."""

        model_config = ConfigDict(extra="allow", validate_assignment=True, arbitrary_types_allowed=True)

    class EnvFactoryOpenEnvEnvironment(OEEnvironment):
        """Concrete openenv.core.env_server.Environment wrapping any EnvFactory VerticalPlugin."""

        SUPPORTS_CONCURRENT_SESSIONS = True
        action_cls = EnvFactoryAction
        observation_cls = EnvFactoryObservation
        state_cls = EnvFactoryState

        def __init__(
            self,
            plugin: VerticalPlugin,
            *,
            default_difficulty: int | None = None,
            default_seed: int = 0,
        ) -> None:
            super().__init__()
            if isinstance(default_seed, bool) or not isinstance(default_seed, int):
                raise TypeError("default_seed must be an int")
            spec = plugin.world_spec()
            min_d, max_d = spec.difficulty_range
            resolved_diff = min_d if default_difficulty is None else default_difficulty
            if isinstance(resolved_diff, bool) or not isinstance(resolved_diff, int):
                raise TypeError("default_difficulty must be an int or None")
            if not (min_d <= resolved_diff <= max_d):
                raise ValueError(
                    f"default_difficulty={resolved_diff} out of WorldSpec range [{min_d}, {max_d}]"
                )
            self._plugin = plugin
            self._spec = spec
            self._tool_map = spec.tool_map()
            self._default_seed = default_seed
            self._default_difficulty = resolved_diff
            self._runner = EnvRunner(plugin)
            self._static_mcp_tools = MCPToolBridge(self._runner).list_tools().model_dump(mode="json", by_alias=True, exclude_none=True)
            self._valid_tool_names = {t["name"] for t in self._static_mcp_tools.get("tools", [])}
            self._lock = threading.RLock()
            self._episode_id: str | None = None
            self._has_reset: bool = False
            self._generation: int = 0

        def reset(
            self,
            seed: int | None = None,
            episode_id: str | None = None,
            difficulty: int | None = None,
            **kwargs: Any,
        ) -> Any:
            resolved_seed = self._default_seed if seed is None else seed
            resolved_diff = self._default_difficulty if difficulty is None else difficulty
            if isinstance(resolved_seed, bool) or not isinstance(resolved_seed, int):
                raise ValueError("seed must be an integer, not bool")
            if isinstance(resolved_diff, bool) or not isinstance(resolved_diff, int):
                raise ValueError("difficulty must be an integer, not bool")
            ep_id = episode_id if episode_id is not None else uuid.uuid4().hex
            with self._lock:
                obs = self._runner.reset(resolved_seed, difficulty=resolved_diff)
                self._episode_id = ep_id
                self._has_reset = True
                self._generation += 1
                meta = {
                    "episode_id": ep_id,
                    "task_id": self._runner.current_task.task_id,
                    "state_hash": self._runner.current_world.state_hash,
                    "seed": resolved_seed,
                    "difficulty": resolved_diff,
                }
                return EnvFactoryObservation(
                    step_index=obs.step_index,
                    message=obs.message,
                    tool_result=copy.deepcopy(obs.tool_result),
                    visible_state=copy.deepcopy(obs.visible_state),
                    available_tools=list(obs.available_tools),
                    error=obs.error,
                    done=bool(obs.done),
                    reward=None,
                    metadata=meta,
                )

        def _execute_action(
            self,
            env_action: Action,
            timeout_s: float | None,
        ) -> tuple[StepResult, str | None]:
            validated_timeout = _validate_timeout_s(timeout_s)
            if validated_timeout is None:
                with self._lock:
                    res = self._runner.step(env_action)
                    self._generation += 1
                    return res, self._episode_id

            deadline = time.monotonic() + validated_timeout
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._lock.acquire(timeout=remaining):
                raise _StepTimeoutError(validated_timeout)
            try:
                if not self._has_reset:
                    raise RuntimeError("EnvRunner.reset() must be called before step().")
                if self._runner.is_done:
                    raise RuntimeError("Episode is already done; call reset() or restore().")
                worker_runner = self._runner.clone()
                expected_gen = self._generation
                ep_id = self._episode_id
            finally:
                self._lock.release()

            updated_runner, res = _run_step_on_worker_with_deadline(
                worker_runner,
                env_action,
                deadline=deadline,
                timeout_s=validated_timeout,
            )

            if not self._lock.acquire(timeout=max(0.05, validated_timeout)):
                raise _StepTimeoutError(validated_timeout)
            try:
                if self._generation != expected_gen:
                    raise _SessionConflictError(
                        "Environment state changed concurrently while timed step was executing."
                    )
                self._runner = updated_runner
                self._generation += 1
                return res, ep_id
            finally:
                self._lock.release()

        def step(
            self,
            action: Any,
            timeout_s: float | None = None,
            **kwargs: Any,
        ) -> Any:
            if isinstance(action, ListToolsAction):
                tools = [
                    Tool(
                        name=t.get("name", ""),
                        description=t.get("description") or "",
                        input_schema=copy.deepcopy(t.get("inputSchema") or t.get("input_schema") or {}),
                    )
                    for t in self._static_mcp_tools.get("tools", [])
                ]
                return ListToolsObservation(
                    tools=tools,
                    done=False,
                    reward=None,
                    metadata={"episode_id": self._episode_id},
                )

            if isinstance(action, CallToolAction):
                tool_name = action.tool_name
                if tool_name not in self._valid_tool_names:
                    return CallToolObservation(
                        tool_name=tool_name,
                        result=None,
                        error=ToolError(
                            error_type=ToolErrorType.TOOL_NOT_FOUND,
                            message=(
                                f"Unknown tool '{tool_name}'. "
                                f"Available: {sorted(self._valid_tool_names)}"
                            ),
                        ),
                        done=False,
                        reward=0.0,
                        metadata={"episode_id": self._episode_id},
                    )
                is_terminal = tool_name == "submit" and "submit" not in self._tool_map
                res, ep_id = self._execute_action(
                    Action(
                        tool=tool_name,
                        arguments=copy.deepcopy(action.arguments),
                        is_terminal=is_terminal,
                    ),
                    timeout_s=timeout_s,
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
                return CallToolObservation(
                    tool_name=tool_name,
                    result=payload,
                    error=None,
                    done=bool(res.terminated or res.truncated),
                    reward=float(res.reward),
                    metadata={
                        "episode_id": ep_id,
                        "terminated": res.terminated,
                        "truncated": res.truncated,
                        "info": res.info,
                        "verification": payload["verification"],
                    },
                )

            parsed = (
                action
                if isinstance(action, EnvFactoryAction)
                else EnvFactoryAction.model_validate(action)
            )
            if "is_terminal" in parsed.model_fields_set:
                is_terminal = parsed.is_terminal
            else:
                is_terminal = parsed.tool == "submit" and "submit" not in self._tool_map

            res, ep_id = self._execute_action(
                Action(
                    tool=parsed.tool,
                    arguments=copy.deepcopy(parsed.arguments),
                    thought=parsed.thought,
                    is_terminal=is_terminal,
                ),
                timeout_s=timeout_s,
            )
            return EnvFactoryObservation(
                step_index=res.observation.step_index,
                message=res.observation.message,
                tool_result=copy.deepcopy(res.observation.tool_result),
                visible_state=copy.deepcopy(res.observation.visible_state),
                available_tools=list(res.observation.available_tools),
                error=res.observation.error,
                done=bool(res.terminated or res.truncated),
                reward=float(res.reward),
                metadata={
                    "episode_id": ep_id,
                    "terminated": res.terminated,
                    "truncated": res.truncated,
                    "info": res.info,
                    "verification": res.verification.model_dump(mode="json")
                    if res.verification is not None
                    else None,
                },
            )

        @property
        def state(self) -> Any:
            with self._lock:
                if not self._has_reset:
                    return EnvFactoryState(
                        episode_id=self._episode_id,
                        step_count=0,
                        domain=self._spec.domain,
                        reset=False,
                    )
                snap = self._runner.snapshot().model_dump(mode="json")
                return EnvFactoryState(
                    episode_id=self._episode_id,
                    step_count=snap["step_index"],
                    **snap,
                )

        def get_metadata(self) -> Any:
            return EnvironmentMetadata(
                name=self._spec.domain,
                description=self._spec.description,
                version=self._spec.version,
            )

        def close(self) -> None:
            with self._lock:
                self._has_reset = False
                self._episode_id = None
                self._generation += 1

    return EnvFactoryOpenEnvEnvironment, EnvFactoryAction, EnvFactoryObservation, EnvFactoryState


def create_openenv_environment(
    plugin: VerticalPlugin,
    *,
    default_difficulty: int | None = None,
    default_seed: int = 0,
) -> Any:
    """Create a native openenv.core.env_server.Environment subclass instance for a plugin.

    Requires the optional openenv-core dependency (pip install 'env-factory[openenv]').
    The returned instance can be used directly with openenv-core's HTTPEnvServer,
    create_app, create_web_interface_app, or any OpenEnv/TRL runner expecting an
    openenv.core.env_server.Environment subclass.
    """
    env_cls, _, _, _ = _load_openenv_core_classes()
    return env_cls(
        plugin,
        default_difficulty=default_difficulty,
        default_seed=default_seed,
    )


def create_openenv_environment_factory(
    plugin: VerticalPlugin,
    *,
    default_difficulty: int | None = None,
    default_seed: int = 0,
) -> tuple[Callable[[], Any], type[Any], type[Any]]:
    """Return (env_factory, action_cls, observation_cls) for openenv-core's create_app.

    Validates configuration eagerly so invalid default_seed or default_difficulty
    raises immediately rather than lazily on the first session.
    """
    env_cls, action_cls, observation_cls, _ = _load_openenv_core_classes()
    probe = env_cls(
        plugin,
        default_difficulty=default_difficulty,
        default_seed=default_seed,
    )
    probe.close()

    def _factory() -> Any:
        return env_cls(
            plugin,
            default_difficulty=default_difficulty,
            default_seed=default_seed,
        )

    return _factory, action_cls, observation_cls


def _mount_gradio_web_interface(
    app: FastAPI,
    plugin: VerticalPlugin,
    *,
    gradio_builder: Callable[..., Any] | None = None,
    title_override: str | None = None,
) -> FastAPI:
    """Mount openenv-core's interactive Gradio /web UI and /web/* API routes onto app."""
    try:
        import gradio as gr
        from openenv.core.env_server.gradio_theme import OPENENV_GRADIO_CSS, OPENENV_GRADIO_THEME
        from openenv.core.env_server.gradio_ui import build_gradio_app, get_gradio_display_title
        from openenv.core.env_server.web_interface import (
            WebInterfaceManager,
            _extract_action_fields,
            _is_chat_env,
            get_quick_start_markdown,
            load_environment_metadata,
        )
    except ImportError as exc:
        raise ImportError(
            "openenv-core (with gradio) is required for enable_web_interface=True. "
            "Install with: pip install 'env-factory[openenv]'"
        ) from exc

    env_factory, action_cls, observation_cls = create_openenv_environment_factory(plugin)
    spec = plugin.world_spec()
    metadata = load_environment_metadata(env_factory, spec.domain)
    web_manager = WebInterfaceManager(env_factory, action_cls, observation_cls, metadata)

    @app.get("/", include_in_schema=False)
    async def web_root() -> RedirectResponse:
        return RedirectResponse(url="/web/")

    @app.get("/web", include_in_schema=False)
    async def web_root_no_slash() -> RedirectResponse:
        return RedirectResponse(url="/web/")

    @app.get("/web/metadata", tags=["Web Interface"])
    async def web_metadata() -> dict[str, Any]:
        return web_manager.metadata.model_dump()

    @app.websocket("/ws/ui")
    async def websocket_ui_endpoint(websocket: WebSocket) -> None:
        await web_manager.connect_websocket(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await web_manager.disconnect_websocket(websocket)

    @app.post("/web/reset", tags=["Web Interface"])
    async def web_reset(request: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        return await web_manager.reset_environment(request)

    @app.post("/web/step", tags=["Web Interface"])
    async def web_step(request: dict[str, Any]) -> dict[str, Any]:
        action_data = request.get("action", {}) if isinstance(request, dict) else {}
        return await web_manager.step_environment(action_data)

    @app.get("/web/state", tags=["Web Interface"])
    async def web_state() -> dict[str, Any]:
        try:
            return web_manager.get_state()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    action_fields = _extract_action_fields(action_cls)
    is_chat_env = _is_chat_env(action_cls)
    quick_start_md = get_quick_start_markdown(metadata, action_cls, observation_cls)
    display_title = title_override or get_gradio_display_title(metadata)
    default_blocks = build_gradio_app(
        web_manager,
        action_fields,
        metadata,
        is_chat_env,
        title=metadata.name,
        quick_start_md=quick_start_md,
    )
    default_blocks.title = display_title
    if gradio_builder is not None:
        custom_blocks = gradio_builder(
            web_manager,
            action_fields,
            metadata,
            is_chat_env,
            display_title,
            quick_start_md,
        )
        if not isinstance(custom_blocks, gr.Blocks):
            raise TypeError(
                f"gradio_builder must return a gr.Blocks instance, got {type(custom_blocks).__name__}"
            )
        gradio_blocks = gr.TabbedInterface(
            [default_blocks, custom_blocks],
            tab_names=["Playground", "Custom"],
            title=display_title,
        )
    else:
        gradio_blocks = default_blocks

    return gr.mount_gradio_app(
        app,
        gradio_blocks,
        path="/web",
        theme=OPENENV_GRADIO_THEME,
        css=OPENENV_GRADIO_CSS,
    )
