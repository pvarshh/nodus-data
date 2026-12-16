"""Standalone runtime templates for the isolated Harbor tool-execution daemon and client CLI."""

from __future__ import annotations


def render_harbor_tool_cli() -> str:
    """Return the thin agent-side CLI (`harbor-tool`) installed in the agent container.

    Contains zero task data, zero hidden state, zero backend code, and zero verifier code.
    """
    return '''#!/usr/bin/env python3
"""Thin CLI client for executing tools against an isolated Harbor tool-execution daemon."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sys
from typing import Any
from urllib.parse import urlparse


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {token}")


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _resolve_transport(args: argparse.Namespace) -> tuple[str, str]:
    sock_path = (args.socket or os.environ.get("HARBOR_TOOL_DAEMON_SOCKET", "")).strip()
    if sock_path:
        return "unix", sock_path
    url = (args.url or os.environ.get("HARBOR_TOOL_DAEMON_URL", "")).strip()
    if url:
        return "http", url
    if os.path.exists("/run/harbor/tool.sock"):
        return "unix", "/run/harbor/tool.sock"
    return "http", "http://127.0.0.1:8765"


def _request(
    transport: str,
    target: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    token: str = "",
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload: bytes | None = None
    if body is not None:
        payload = json.dumps(body, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(payload))

    if transport == "unix":
        conn: http.client.HTTPConnection = _UnixHTTPConnection(target, timeout=timeout)
        req_path = path
    else:
        parsed = urlparse(target)
        scheme = parsed.scheme or "http"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        req_path = f"{base_path}{path}"
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)

    try:
        conn.request(method, req_path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        status = int(resp.status)
    finally:
        conn.close()

    try:
        data = json.loads(raw, parse_constant=_reject_nonfinite) if raw.strip() else {}
    except Exception:
        data = {"ok": False, "error": f"Non-JSON response from daemon (HTTP {status}): {raw[:200]}"}
    if not isinstance(data, dict):
        data = {"ok": False, "error": f"Unexpected JSON payload type: {type(data).__name__}"}
    return status, data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harbor-tool",
        description="Execute tools against the live isolated Harbor EnvBackend daemon.",
    )
    parser.add_argument("--url", default="", help="Daemon HTTP URL (or HARBOR_TOOL_DAEMON_URL).")
    parser.add_argument("--socket", default="", help="Daemon Unix socket path (or HARBOR_TOOL_DAEMON_SOCKET).")
    parser.add_argument("--token", default="", help="Optional bearer token (or HARBOR_DAEMON_TOKEN).")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Check tool daemon health and episode status.")
    sub.add_parser("list", help="List available tools and their JSON schemas.")
    sub.add_parser("state", help="Read current agent-visible state from the daemon.")
    sub.add_parser("submit", help="Submit and terminate the current episode.")

    p_call = sub.add_parser("call", help="Execute a tool with JSON arguments.")
    p_call.add_argument("tool", help="Tool name to invoke.")
    p_call.add_argument(
        "arguments",
        nargs="?",
        default="{}",
        help="JSON object of tool arguments (or '-' to read JSON from stdin).",
    )
    p_call.add_argument("--terminal", action="store_true", help="Mark this tool call as terminal.")
    p_call.add_argument("--thought", default=None, help="Optional agent thought recorded with the step.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    transport, target = _resolve_transport(args)
    token = (args.token or os.environ.get("HARBOR_DAEMON_TOKEN", "")).strip()

    try:
        if args.command == "health":
            status, data = _request(transport, target, "GET", "/health", token=token, timeout=args.timeout)
        elif args.command == "list":
            status, data = _request(transport, target, "GET", "/tools", token=token, timeout=args.timeout)
        elif args.command == "state":
            status, data = _request(transport, target, "GET", "/state", token=token, timeout=args.timeout)
        elif args.command == "submit":
            status, data = _request(transport, target, "POST", "/submit", body={}, token=token, timeout=args.timeout)
        elif args.command == "call":
            raw_args = sys.stdin.read() if args.arguments == "-" else args.arguments
            try:
                parsed_args = json.loads(raw_args, parse_constant=_reject_nonfinite)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc}"}), file=sys.stderr)
                return 2
            if not isinstance(parsed_args, dict):
                print(json.dumps({"ok": False, "error": "Tool arguments must be a JSON object."}), file=sys.stderr)
                return 2
            body: dict[str, Any] = {
                "tool": args.tool,
                "arguments": parsed_args,
                "is_terminal": bool(args.terminal),
            }
            if args.thought is not None:
                body["thought"] = args.thought
            status, data = _request(transport, target, "POST", "/call", body=body, token=token, timeout=args.timeout)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Daemon connection error: {exc}"}), file=sys.stderr)
        return 2

    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    if status >= 400:
        return 2
    if data.get("error") is not None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_tool_daemon() -> str:
    """Return the isolated live EnvBackend tool-execution daemon (`daemon/tool_daemon.py`)."""
    return '''#!/usr/bin/env python3
"""Isolated live EnvBackend tool-execution daemon for exported Harbor task bundles.

Runs outside the agent container/workspace. Holds ground-truth state and the serialized
EnvBackend, enforces JSON Schema and backend preconditions, returns ONLY visible_state()
and tool responses to agents, and atomically persists authoritative final_state.json and
.harbor_trace.json to its private artifact directory for the separate verifier container.
"""

from __future__ import annotations

import argparse
import copy
import hmac
import http.server
import json
import os
import signal
import socketserver
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_MAX_BODY_BYTES = 4 * 1024 * 1024


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {token}")


def _ensure_runtime_on_path(daemon_dir: Path) -> None:
    try:
        import env_factory.core.state  # noqa: F401
        return
    except ImportError:
        pass
    bundled = daemon_dir / "_runtime_bundle"
    if bundled.is_dir():
        bundled_str = str(bundled)
        if bundled_str not in sys.path:
            sys.path.insert(0, bundled_str)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class _LiveToolSession:
    """Single-episode isolated EnvBackend runtime with automatic trace and artifact persistence."""

    def __init__(self, daemon_dir: Path, artifact_dir: Path) -> None:
        _ensure_runtime_on_path(daemon_dir)
        import cloudpickle
        import jsonschema
        from env_factory.core.state import StateStore
        from env_factory.core.types import Action, Observation, StepRecord, TaskSpec, WorldSpec

        self._Action = Action
        self._Observation = Observation
        self._StepRecord = StepRecord
        self._artifact_dir = artifact_dir
        self._lock = threading.Lock()

        initial_state = json.loads(
            (daemon_dir / "initial_state.json").read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite,
        )
        if not isinstance(initial_state, dict):
            raise ValueError("daemon/initial_state.json must be a JSON object.")

        self._world_spec = WorldSpec.model_validate(
            json.loads(
                (daemon_dir / "world_spec.json").read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite,
            )
        )
        self._task = TaskSpec.model_validate(
            json.loads(
                (daemon_dir / "task_spec.json").read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite,
            )
        )
        self._backend = cloudpickle.loads((daemon_dir / "backend_bundle.pkl").read_bytes())
        self._store = StateStore(copy.deepcopy(initial_state))
        self._tool_map = self._world_spec.tool_map()
        self._validators: dict[str, Any] = {}
        for name, tspec in self._tool_map.items():
            v_cls = jsonschema.validators.validator_for(tspec.input_schema)
            v_cls.check_schema(tspec.input_schema)
            self._validators[name] = v_cls(tspec.input_schema)

        self._max_steps = min(self._task.max_steps, self._world_spec.max_steps)
        self._step_index = 0
        self._terminated = False
        self._truncated = False
        self._trace: list[Any] = []

        # Persist initial ground-truth state + empty trace immediately so nop/zero-step runs
        # have deterministic artifacts ready for verification.
        self.flush_artifacts()

    @property
    def is_done(self) -> bool:
        return self._terminated or self._truncated

    def _is_synthetic_submit(self, action: Any) -> bool:
        return (
            action.tool == "submit"
            and action.is_terminal
            and "submit" not in self._tool_map
            and not action.arguments
        )

    def _validate_action(self, action: Any) -> str | None:
        if self._is_synthetic_submit(action):
            return None
        if action.tool not in self._tool_map:
            return f"Unknown tool '{action.tool}'. Available: {sorted(self._tool_map)}"
        validator = self._validators[action.tool]
        err = next(validator.iter_errors(action.arguments), None)
        if err is not None:
            return f"Invalid arguments for tool '{action.tool}': {err.message}"
        return None

    def _persist_locked(self) -> None:
        _atomic_write_json(self._artifact_dir / "final_state.json", self._store.read())
        _atomic_write_json(
            self._artifact_dir / ".harbor_trace.json",
            {"steps": [rec.model_dump(mode="json") for rec in self._trace]},
        )

    def flush_artifacts(self) -> None:
        with self._lock:
            self._persist_locked()

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "task_id": self._task.task_id,
                "domain": self._world_spec.domain,
                "step_index": self._step_index,
                "max_steps": self._max_steps,
                "done": self.is_done,
                "terminated": self._terminated,
                "truncated": self._truncated,
            }

    def list_tools(self) -> dict[str, Any]:
        return {
            "ok": True,
            "tools": [t.model_dump(mode="json") for t in self._world_spec.tools],
        }

    def visible_state(self) -> dict[str, Any]:
        with self._lock:
            visible = copy.deepcopy(self._backend.visible_state(self._store.read(), self._task))
            return {
                "ok": True,
                "step_index": self._step_index,
                "max_steps": self._max_steps,
                "done": self.is_done,
                "terminated": self._terminated,
                "truncated": self._truncated,
                "visible_state": visible,
            }

    def execute_call(
        self,
        *,
        tool: str,
        arguments: dict[str, Any],
        is_terminal: bool = False,
        thought: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            return self._execute_call_locked(
                tool=tool,
                arguments=arguments,
                is_terminal=is_terminal,
                thought=thought,
            )

    def _execute_call_locked(
        self,
        *,
        tool: str,
        arguments: dict[str, Any],
        is_terminal: bool = False,
        thought: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        if True:
            if self.is_done:
                return 409, {
                    "ok": False,
                    "error": "Episode is already done.",
                    "done": True,
                    "terminated": self._terminated,
                    "truncated": self._truncated,
                    "step_index": self._step_index,
                    "max_steps": self._max_steps,
                }

            action = self._Action(
                tool=tool,
                arguments=copy.deepcopy(arguments),
                thought=thought,
                is_terminal=bool(is_terminal),
            )
            hash_before = self._store.hash()
            validation_error = self._validate_action(action)
            terminated = False
            tool_error: str | None = None
            tool_payload: dict[str, Any] | None = None

            if validation_error is not None:
                tool_error = validation_error
                tool_payload = {"ok": False, "error": validation_error}
            elif self._is_synthetic_submit(action):
                terminated = True
                tool_payload = {"ok": True, "submitted": True}
            else:
                new_state, tool_payload, backend_done, tool_error = self._backend.execute_tool(
                    self._store.read(), action, self._task
                )
                if not isinstance(new_state, dict):
                    raise RuntimeError(
                        f"Backend.execute_tool must return a dict state, got {type(new_state).__name__}"
                    )
                self._store.replace(new_state)
                terminated = bool(backend_done or action.is_terminal)

            hash_after = self._store.hash()
            self._step_index += 1
            truncated = (not terminated) and (self._step_index >= self._max_steps)
            self._terminated = terminated
            self._truncated = truncated

            visible = copy.deepcopy(self._backend.visible_state(self._store.read(), self._task))
            tool_payload_copy = copy.deepcopy(tool_payload)
            msg = (
                f"Tool '{action.tool}' failed: {tool_error}"
                if tool_error
                else f"Tool '{action.tool}' executed."
            )
            obs = self._Observation(
                step_index=self._step_index,
                message=msg,
                tool_result=tool_payload_copy,
                visible_state=visible,
                available_tools=tuple(t.name for t in self._world_spec.tools),
                done=self.is_done,
                error=tool_error,
            )
            rec = self._StepRecord(
                step_index=self._step_index,
                action=action,
                observation=obs,
                reward=0.0,
                terminated=terminated,
                truncated=truncated,
                state_hash_before=hash_before,
                state_hash_after=hash_after,
                tool_error=tool_error,
            )
            self._trace.append(rec)
            self._persist_locked()

            return 200, {
                "ok": tool_error is None,
                "step_index": self._step_index,
                "max_steps": self._max_steps,
                "tool": action.tool,
                "tool_result": tool_payload_copy,
                "visible_state": visible,
                "done": self.is_done,
                "terminated": self._terminated,
                "truncated": self._truncated,
                "error": tool_error,
                "message": msg,
            }

    def submit(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if self.is_done:
                self._persist_locked()
                visible = copy.deepcopy(self._backend.visible_state(self._store.read(), self._task))
                return 200, {
                    "ok": True,
                    "already_done": True,
                    "done": True,
                    "terminated": self._terminated,
                    "truncated": self._truncated,
                    "step_index": self._step_index,
                    "max_steps": self._max_steps,
                    "visible_state": visible,
                    "error": None,
                }
            return self._execute_call_locked(tool="submit", arguments={}, is_terminal=True, thought=None)


def _make_handler(session: _LiveToolSession, token: str) -> type[http.server.BaseHTTPRequestHandler]:
    class _DaemonHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            if not token:
                return True
            hdr = self.headers.get("Authorization", "")
            expected = f"Bearer {token}"
            return hmac.compare_digest(hdr, expected)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
            if self.headers.get("Transfer-Encoding"):
                return None, (400, {"ok": False, "error": "Transfer-Encoding is not supported; send Content-Length."})
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return {}, None
            try:
                length = int(raw_len)
            except ValueError:
                return None, (400, {"ok": False, "error": "Invalid Content-Length header."})
            if length < 0:
                return None, (400, {"ok": False, "error": "Negative Content-Length header."})
            if length > _MAX_BODY_BYTES:
                return None, (413, {"ok": False, "error": "Request body exceeds 4 MiB limit."})
            if length == 0:
                return {}, None
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
            except Exception as exc:
                return None, (400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
            if not isinstance(data, dict):
                return None, (400, {"ok": False, "error": "JSON body must be an object."})
            return data, None

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(200, session.health())
                return
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized."})
                return
            if path == "/tools":
                self._send_json(200, session.list_tools())
                return
            if path == "/state":
                self._send_json(200, session.visible_state())
                return
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized."})
                return
            if path in ("/call", "/tool"):
                body, err = self._read_json_body()
                if err is not None:
                    self._send_json(*err)
                    return
                assert body is not None
                tool = body.get("tool")
                arguments = body.get("arguments", {})
                is_terminal = body.get("is_terminal", False)
                thought = body.get("thought")
                if not isinstance(tool, str) or not tool.strip():
                    self._send_json(400, {"ok": False, "error": "'tool' must be a non-empty string."})
                    return
                if not isinstance(arguments, dict):
                    self._send_json(400, {"ok": False, "error": "'arguments' must be a JSON object."})
                    return
                if not isinstance(is_terminal, bool):
                    self._send_json(400, {"ok": False, "error": "'is_terminal' must be a boolean."})
                    return
                if thought is not None and not isinstance(thought, str):
                    self._send_json(400, {"ok": False, "error": "'thought' must be a string or null."})
                    return
                try:
                    status, resp = session.execute_call(
                        tool=tool,
                        arguments=arguments,
                        is_terminal=is_terminal,
                        thought=thought,
                    )
                except Exception:
                    self._send_json(500, {"ok": False, "error": "Internal tool execution error."})
                    return
                self._send_json(status, resp)
                return
            if path == "/submit":
                _, err = self._read_json_body()
                if err is not None:
                    self._send_json(*err)
                    return
                try:
                    status, resp = session.submit()
                except Exception:
                    self._send_json(500, {"ok": False, "error": "Internal submit error."})
                    return
                self._send_json(status, resp)
                return
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})

    return _DaemonHandler


class _ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        super().server_bind()
        self.server_name = "localhost"
        self.server_port = 0


def main(argv: list[str] | None = None) -> int:
    daemon_dir = Path(__file__).resolve().parent
    default_artifact = os.environ.get("HARBOR_DAEMON_ARTIFACT_DIR", "").strip()
    if not default_artifact:
        default_artifact = "/artifacts" if os.path.isdir("/artifacts") else str(daemon_dir / ".artifacts")

    parser = argparse.ArgumentParser(description="Isolated Harbor EnvBackend tool-execution daemon.")
    parser.add_argument("--host", default=os.environ.get("HARBOR_DAEMON_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("HARBOR_DAEMON_PORT", "8765")))
    parser.add_argument("--socket", default=os.environ.get("HARBOR_DAEMON_SOCKET", ""))
    parser.add_argument("--artifact-dir", default=default_artifact)
    parser.add_argument("--ready-file", default=os.environ.get("HARBOR_DAEMON_READY_FILE", ""))
    parser.add_argument("--token", default=os.environ.get("HARBOR_DAEMON_TOKEN", ""))
    args = parser.parse_args(argv)

    artifact_dir = Path(args.artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    session = _LiveToolSession(daemon_dir, artifact_dir)
    handler_cls = _make_handler(session, args.token.strip())

    sock_path = args.socket.strip()
    if sock_path:
        sock_file = Path(sock_path)
        sock_file.parent.mkdir(parents=True, exist_ok=True)
        if sock_file.exists():
            sock_file.unlink()
        server: http.server.HTTPServer | _ThreadingUnixHTTPServer = _ThreadingUnixHTTPServer(
            str(sock_file), handler_cls
        )
        os.chmod(sock_file, 0o666)
        ready_info: dict[str, Any] = {
            "ready": True,
            "transport": "unix",
            "socket": str(sock_file),
            "artifact_dir": str(artifact_dir),
            "pid": os.getpid(),
        }
    else:
        server = http.server.ThreadingHTTPServer((args.host, args.port), handler_cls)
        bound_host, bound_port = server.server_address[:2]
        ready_info = {
            "ready": True,
            "transport": "http",
            "host": str(bound_host),
            "port": int(bound_port),
            "url": f"http://{bound_host}:{bound_port}",
            "artifact_dir": str(artifact_dir),
            "pid": os.getpid(),
        }

    def _handle_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if args.ready_file.strip():
        _atomic_write_json(Path(args.ready_file.strip()), ready_info)
    print(json.dumps(ready_info, sort_keys=True), flush=True)

    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        session.flush_artifacts()
        server.server_close()
        if sock_path:
            try:
                Path(sock_path).unlink(missing_ok=True)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_solve_sh() -> str:
    """Return solution/solve.sh supporting live daemon replay and offline oracle fallback."""
    return r"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_PATH="${1:-${HARBOR_FINAL_STATE:-/workspace/final_state.json}}"

# Live isolated tool-execution daemon mode: replay oracle.json step-by-step through
# harbor-tool against the live EnvBackend daemon so preconditions, state transitions,
# and trace recording execute at runtime.
if [ -n "${HARBOR_TOOL_DAEMON_URL:-}" ] || [ -n "${HARBOR_TOOL_DAEMON_SOCKET:-}" ]; then
  if [ ! -f "$SCRIPT_DIR/oracle.json" ]; then
    echo "Missing oracle.json in $SCRIPT_DIR" >&2
    exit 1
  fi
  python3 - "$SCRIPT_DIR/oracle.json" "$SCRIPT_DIR/../environment/harbor_tool.py" <<'PY'
import json
import os
import shutil
import subprocess
import sys

oracle_path, fallback_cli = sys.argv[1], sys.argv[2]
harbor_tool = (
    os.environ.get("HARBOR_TOOL_BIN")
    or shutil.which("harbor-tool")
    or ("/usr/local/bin/harbor-tool" if os.path.exists("/usr/local/bin/harbor-tool") else None)
    or (fallback_cli if os.path.exists(fallback_cli) else None)
)
if not harbor_tool:
    sys.stderr.write("Could not locate harbor-tool CLI for live daemon replay.\n")
    sys.exit(2)
base_cmd = [sys.executable, harbor_tool] if harbor_tool.endswith(".py") else [harbor_tool]

actions = json.loads(open(oracle_path, "r", encoding="utf-8").read())
for idx, act in enumerate(actions, start=1):
    cmd = base_cmd + [
        "call",
        str(act["tool"]),
        json.dumps(act.get("arguments") or {}, allow_nan=False),
    ]
    if act.get("is_terminal"):
        cmd.append("--terminal")
    if act.get("thought"):
        cmd.extend(["--thought", str(act["thought"])])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(f"Oracle step {idx} ({act.get('tool')}) failed (rc={proc.returncode}):\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout + "\n")
        if proc.stderr:
            sys.stderr.write(proc.stderr + "\n")
        sys.exit(proc.returncode or 1)
PY
  exit 0
fi

mkdir -p "$(dirname "$OUT_PATH")" 2>/dev/null || true
if [ -f "$SCRIPT_DIR/oracle_final_state.json" ]; then
  cp "$SCRIPT_DIR/oracle_final_state.json" "$OUT_PATH"
  # C2: also publish the oracle's real action trace at the default trace location so test.sh's
  # ActionTraceCheck evaluation has real evidence for the reference solution, instead of either
  # silently skipping it (the old vacuous-pass bug) or failing closed on a legitimate solve.
  if [ -f "$SCRIPT_DIR/oracle_trace.json" ]; then
    cp "$SCRIPT_DIR/oracle_trace.json" "${HARBOR_TRACE_FILE:-$(dirname "$OUT_PATH")/.harbor_trace.json}" 2>/dev/null || true
  fi
  exit 0
fi
echo "Missing oracle_final_state.json in $SCRIPT_DIR" >&2
exit 1
"""
