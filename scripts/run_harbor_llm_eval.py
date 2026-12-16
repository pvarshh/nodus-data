#!/usr/bin/env python3
"""Live-LLM & Deterministic Mock-LLM Harbor Container Eval Runner.

Runs a blind LLM agent loop (`scripts/harbor_llm_agent.py`) strictly inside the built
Harbor agent container (`environment/Dockerfile`) using ONLY `harbor-tool` against an
isolated `daemon` container (`daemon/Dockerfile`), then scores the daemon's authoritative
`/artifacts` in a separate `--network none` verifier container (`verify.py`).

Supports:
  - Live OpenAI / Anthropic / OpenRouter / OpenAI-compatible endpoints via standard API key env vars.
  - Deterministic `--mock-llm` container mode (zero API keys) for end-to-end PR CI verification
    of the entire path: agent container -> LLM HTTP endpoint -> harbor-tool -> daemon container -> verify.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import secrets
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

from env_factory import (
    EnterpriseToolUsePlugin,
    EnvRunner,
    ProdIncidentResponsePlugin,
    TreasuryClearingOpsPlugin,
    VerticalPlugin,
    export_harbor_bundle,
)

FRONTIER_PLUGINS: dict[str, type[VerticalPlugin]] = {
    "enterprise_tool_use": EnterpriseToolUsePlugin,
    "prod_incident_response": ProdIncidentResponsePlugin,
    "treasury_clearing_ops": TreasuryClearingOpsPlugin,
}

PROVIDER_API_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("HARBOR_LLM_API_KEY", "OPENAI_API_KEY"),
    "openrouter": ("HARBOR_LLM_API_KEY", "OPENROUTER_API_KEY"),
    "anthropic": ("HARBOR_LLM_API_KEY", "ANTHROPIC_API_KEY"),
    "openai_compat": ("HARBOR_LLM_API_KEY", "OPENAI_API_KEY"),
}

AGENT_SCRIPT_PATH = Path(__file__).resolve().parent / "harbor_llm_agent.py"


def render_mock_llm_server_script() -> str:
    """Return a standalone stdlib-only mock OpenAI + Anthropic HTTP server for container E2E tests."""
    return textwrap.dedent(
        '''#!/usr/bin/env python3
"""Deterministic mock OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) HTTP server."""

from __future__ import annotations

import argparse
import http.server
import json
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _make_handler(actions: list[dict[str, Any]]) -> type[http.server.BaseHTTPRequestHandler]:
    lock = threading.Lock()
    state = {"cursor": 0, "requests": 0}

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(200, {"ok": True, "requests": state["requests"], "cursor": state["cursor"]})
                return
            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            with lock:
                state["requests"] += 1
                idx = state["cursor"]
                state["cursor"] += 1

            if idx < len(actions):
                act = actions[idx]
                tool_name = str(act["tool"])
                tool_args = act.get("arguments") or {}
            elif idx == len(actions):
                tool_name = "submit"
                tool_args = {}
            else:
                tool_name = ""
                tool_args = {}

            model = str(body.get("model") or "mock-model")

            if path.endswith("/chat/completions"):
                if tool_name:
                    resp = {
                        "id": f"chatcmpl-mock-{idx}",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"call_mock_{idx}",
                                            "type": "function",
                                            "function": {
                                                "name": tool_name,
                                                "arguments": json.dumps(tool_args),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                    }
                else:
                    resp = {
                        "id": f"chatcmpl-mock-{idx}",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Done."},
                            }
                        ],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 10, "total_tokens": 90},
                    }
                self._send_json(200, resp)
                return

            if path.endswith("/messages"):
                if tool_name:
                    resp = {
                        "id": f"msg_mock_{idx}",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": f"toolu_mock_{idx}",
                                "name": tool_name,
                                "input": tool_args,
                            }
                        ],
                        "usage": {"input_tokens": 120, "output_tokens": 30},
                    }
                else:
                    resp = {
                        "id": f"msg_mock_{idx}",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "Done."}],
                        "usage": {"input_tokens": 80, "output_tokens": 10},
                    }
                self._send_json(200, resp)
                return

            self._send_json(404, {"error": f"Unsupported endpoint: {path}"})

    return _Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock OpenAI/Anthropic HTTP server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--plan", required=True, help="Path to JSON list of {tool, arguments} actions.")
    args = parser.parse_args()

    actions = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    server = http.server.ThreadingHTTPServer((args.host, args.port), _make_handler(actions))
    print(json.dumps({"ready": True, "host": args.host, "port": args.port, "actions": len(actions)}), flush=True)
    server.serve_forever(poll_interval=0.2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    )


def _run(cmd: list[str], *, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess[str]:
    if not quiet:
        print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _wait_container_http_health(container_name: str, port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        hc = _run(
            [
                "docker",
                "exec",
                container_name,
                "python3",
                "-c",
                f"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{port}/health', timeout=2)",
            ],
            check=False,
            quiet=True,
        )
        if hc.returncode == 0:
            return
        time.sleep(0.2)
    logs = _run(["docker", "logs", container_name], check=False, quiet=True)
    raise RuntimeError(
        f"Container {container_name} failed health check on port {port} within {timeout_s}s.\n"
        f"LOGS:\n{logs.stdout}\n{logs.stderr}"
    )


def _resolve_live_api_key(provider: str, explicit_env: str = "") -> tuple[str, str]:
    if explicit_env.strip():
        val = os.environ.get(explicit_env.strip(), "").strip()
        if val:
            return explicit_env.strip(), val
        raise RuntimeError(f"Required API key environment variable {explicit_env!r} is not set.")
    candidates = PROVIDER_API_KEY_ENVS.get(provider, ("HARBOR_LLM_API_KEY",))
    for name in candidates:
        val = os.environ.get(name, "").strip()
        if val:
            return name, val
    raise RuntimeError(
        f"Missing API key for provider {provider!r}. Set one of {list(candidates)} or pass --mock-llm."
    )


def run_single_container_llm_eval(
    domain: str,
    *,
    provider: str,
    model: str,
    seed: int = 42,
    difficulty: int = 4,
    base_url: str = "",
    api_key_env: str = "",
    mock_llm: bool = False,
    mock_mode: str = "oracle",
    max_turns: int | None = None,
    keep_images: bool = False,
) -> dict[str, Any]:
    if domain not in FRONTIER_PLUGINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {sorted(FRONTIER_PLUGINS)}")

    plugin = FRONTIER_PLUGINS[domain]()
    ref_runner = EnvRunner(plugin)
    ref_runner.reset(seed=seed, difficulty=difficulty)
    task = ref_runner.current_task

    api_key_var = "HARBOR_LLM_API_KEY"
    api_key_val = "mock-key"
    if not mock_llm:
        api_key_var, api_key_val = _resolve_live_api_key(provider, api_key_env)

    run_nonce = secrets.token_hex(4)
    daemon_img = f"harbor-llm-{domain.replace('_', '-')}-daemon:{run_nonce}"
    agent_img = f"harbor-llm-{domain.replace('_', '-')}-agent:{run_nonce}"
    daemon_net = f"harbor-llm-daemon-net-{run_nonce}"
    llm_net = f"harbor-llm-api-net-{run_nonce}"
    daemon_name = f"harbor-llm-daemon-{run_nonce}"
    mock_name = f"harbor-llm-mock-{run_nonce}"
    agent_name = f"harbor-llm-agent-{run_nonce}"
    daemon_token = f"harbor-llm-tok-{run_nonce}"

    with tempfile.TemporaryDirectory(prefix=f"harbor_llm_{domain}_") as td:
        root = Path(td)
        bundle = export_harbor_bundle(plugin, root / "export", seed=seed, difficulty=difficulty)
        artifacts_dir = root / "artifacts"
        artifacts_dir.mkdir()
        agent_out_dir = root / "agent_out"
        agent_out_dir.mkdir()
        logs_dir = root / "verifier_logs"
        logs_dir.mkdir()

        print(f"\n=== [{domain}] Building daemon & agent Docker images (LLM eval) ===", flush=True)
        _run(["docker", "build", "-t", daemon_img, str(bundle / "daemon")])
        _run(["docker", "build", "-t", agent_img, str(bundle / "environment")])
        _run(["docker", "network", "create", "--internal", daemon_net], quiet=True)
        if mock_llm:
            _run(["docker", "network", "create", "--internal", llm_net], quiet=True)

        try:
            # 1. Start isolated daemon container on daemon_net ONLY
            _run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    daemon_name,
                    "--network",
                    daemon_net,
                    "-v",
                    f"{artifacts_dir}:/artifacts",
                    "-e",
                    f"HARBOR_DAEMON_TOKEN={daemon_token}",
                    daemon_img,
                ],
                quiet=True,
            )
            _wait_container_http_health(daemon_name, 8765)

            # 2. Optionally start deterministic mock LLM server on llm_net ONLY
            resolved_base_url = base_url
            if mock_llm:
                mock_script = root / "mock_llm_server.py"
                mock_script.write_text(render_mock_llm_server_script(), encoding="utf-8")
                if mock_mode == "oracle":
                    plan_actions = [a.model_dump(mode="json") for a in task.oracle_actions]
                elif mock_mode == "adversarial":
                    first_probe = next(iter(sorted(task.shortcut_probes.items())), None)
                    plan_actions = (
                        [a.model_dump(mode="json") for a in first_probe[1]]
                        if first_probe is not None
                        else [{"tool": "nonexistent_exploit_tool", "arguments": {}}]
                    )
                elif mock_mode == "noop":
                    plan_actions = []
                else:
                    raise ValueError(f"Unsupported mock_mode: {mock_mode!r}")

                plan_file = root / "mock_plan.json"
                plan_file.write_text(json.dumps(plan_actions), encoding="utf-8")

                _run(
                    [
                        "docker",
                        "run",
                        "-d",
                        "--name",
                        mock_name,
                        "--network",
                        llm_net,
                        "-v",
                        f"{mock_script}:/mock/server.py:ro",
                        "-v",
                        f"{plan_file}:/mock/plan.json:ro",
                        agent_img,
                        "python3",
                        "/mock/server.py",
                        "--host",
                        "0.0.0.0",
                        "--port",
                        "8080",
                        "--plan",
                        "/mock/plan.json",
                    ],
                    quiet=True,
                )
                _wait_container_http_health(mock_name, 8080)
                resolved_base_url = f"http://{mock_name}:8080/v1"

            # 3. Create & run blind LLM agent container on daemon_net + (llm_net or bridge)
            agent_cmd = [
                "python3",
                "/agent/harbor_llm_agent.py",
                "--provider",
                provider,
                "--model",
                model,
                "--instruction-file",
                "/agent/instruction.md",
                "--output-json",
                "/agent_out/transcript.json",
            ]
            if resolved_base_url:
                agent_cmd.extend(["--base-url", resolved_base_url])
            if max_turns is not None:
                agent_cmd.extend(["--max-turns", str(max_turns)])

            create_cmd = [
                "docker",
                "create",
                "--name",
                agent_name,
                "--network",
                daemon_net,
                "-v",
                f"{AGENT_SCRIPT_PATH}:/agent/harbor_llm_agent.py:ro",
                "-v",
                f"{bundle / 'instruction.md'}:/agent/instruction.md:ro",
                "-v",
                f"{agent_out_dir}:/agent_out",
                "-e",
                f"HARBOR_TOOL_DAEMON_URL=http://{daemon_name}:8765",
                "-e",
                f"HARBOR_DAEMON_TOKEN={daemon_token}",
                "-e",
                f"HARBOR_LLM_API_KEY_ENV={api_key_var}",
                "-e",
                f"{api_key_var}={api_key_val}",
                agent_img,
                *agent_cmd,
            ]
            _run(create_cmd, quiet=True)
            second_net = llm_net if mock_llm else "bridge"
            _run(["docker", "network", "connect", second_net, agent_name], quiet=True)
            agent_proc = _run(["docker", "start", "-a", agent_name], check=False, quiet=True)

            transcript_path = agent_out_dir / "transcript.json"
            transcript: dict[str, Any] = {}
            if transcript_path.is_file():
                transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            else:
                transcript = {
                    "api_error": f"Agent container exited rc={agent_proc.returncode} without transcript: {agent_proc.stderr[:400]}",
                }
        finally:
            _run(["docker", "rm", "-f", agent_name], check=False, quiet=True)
            _run(["docker", "rm", "-f", daemon_name], check=False, quiet=True)
            if mock_llm:
                _run(["docker", "rm", "-f", mock_name], check=False, quiet=True)
                _run(["docker", "network", "rm", llm_net], check=False, quiet=True)
            _run(["docker", "network", "rm", daemon_net], check=False, quiet=True)

        # 4. Score daemon's authoritative /artifacts in separate --network none verifier container
        try:
            ver_proc = _run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-v",
                    f"{bundle / 'tests'}:/tests:ro",
                    "-v",
                    f"{artifacts_dir}:/artifacts:ro",
                    "-v",
                    f"{logs_dir}:/logs/verifier",
                    "-e",
                    "HARBOR_FINAL_STATE=/artifacts/final_state.json",
                    agent_img,
                    "bash",
                    "/tests/test.sh",
                ],
                check=False,
                quiet=True,
            )
            reward_file = logs_dir / "reward.json"
            reward = (
                float(json.loads(reward_file.read_text(encoding="utf-8"))["reward"])
                if reward_file.is_file()
                else 0.0
            )
            passed = ver_proc.returncode == 0 and reward == 1.0 and "VERIFIED" in ver_proc.stdout
            verifier_summary = (ver_proc.stdout if passed else ver_proc.stderr).strip()[:500]
        finally:
            if not keep_images:
                _run(["docker", "rmi", "-f", daemon_img, agent_img], check=False, quiet=True)

    result = {
        "domain": domain,
        "task_id": task.task_id,
        "seed": seed,
        "difficulty": difficulty,
        "provider": provider,
        "model": model,
        "mock_llm": mock_llm,
        "mock_mode": mock_mode if mock_llm else None,
        "passed": passed,
        "reward": reward,
        "llm_calls": int(transcript.get("llm_calls", 0)),
        "tool_calls": int(transcript.get("tool_calls", 0)),
        "tool_errors": int(transcript.get("tool_errors", 0)),
        "total_tokens": int(transcript.get("total_tokens", 0)),
        "latency_s": float(transcript.get("latency_s", 0.0)),
        "api_error": transcript.get("api_error"),
        "verifier_summary": verifier_summary,
    }
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] [{domain}] provider={provider} model={model} "
        f"reward={reward} llm_calls={result['llm_calls']} tool_calls={result['tool_calls']}",
        flush=True,
    )
    return result


def render_eval_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Harbor Container LLM Eval Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Provider / Model**: `{report['provider']}:{report['model']}`",
        f"- **Mode**: `{'mock:' + str(report['mock_mode']) if report['mock_llm'] else 'live'}`",
        f"- **Pass Rate**: `{report['passed_count']}/{report['total_count']}` ({report['pass_rate'] * 100:.1f}%)",
        "",
        "| Domain | Task ID | Diff | Reward | Passed | LLM Calls | Tool Calls | Tool Errors | Tokens | Latency (s) |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["episodes"]:
        lines.append(
            f"| `{row['domain']}` | `{row['task_id']}` | {row['difficulty']} | "
            f"{row['reward']:.2f} | {'YES' if row['passed'] else 'NO'} | "
            f"{row['llm_calls']} | {row['tool_calls']} | {row['tool_errors']} | "
            f"{row['total_tokens']} | {row['latency_s']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run blind LLM or deterministic mock-LLM eval inside isolated Harbor Docker containers."
    )
    parser.add_argument(
        "--domains",
        default="enterprise_tool_use,prod_incident_response,treasury_clearing_ops",
        help="Comma-separated list of frontier domains.",
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "openrouter", "anthropic", "openai_compat"),
        default="openai",
    )
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic mock LLM container (no API key).")
    parser.add_argument("--mock-mode", choices=("oracle", "adversarial", "noop"), default="oracle")
    parser.add_argument(
        "--expect-reward",
        type=float,
        default=None,
        help="If set, fail non-zero unless every episode achieves this exact reward.",
    )
    parser.add_argument("--report-json", default="", help="Optional path to write JSON eval report.")
    parser.add_argument("--report-md", default="", help="Optional path to write Markdown eval report.")
    parser.add_argument("--keep-images", action="store_true")
    args = parser.parse_args(argv)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    episodes = [
        run_single_container_llm_eval(
            d,
            provider=args.provider,
            model=args.model,
            seed=args.seed,
            difficulty=args.difficulty,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            mock_llm=args.mock_llm,
            mock_mode=args.mock_mode,
            max_turns=args.max_turns,
            keep_images=args.keep_images,
        )
        for d in domains
    ]
    passed_count = sum(1 for e in episodes if e["passed"])
    report = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "mock_llm": args.mock_llm,
        "mock_mode": args.mock_mode if args.mock_llm else None,
        "seed": args.seed,
        "difficulty": args.difficulty,
        "total_count": len(episodes),
        "passed_count": passed_count,
        "pass_rate": round(passed_count / len(episodes), 4) if episodes else 0.0,
        "episodes": episodes,
    }
    md = render_eval_markdown(report)

    if args.report_json:
        p = Path(args.report_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.report_md:
        p = Path(args.report_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    print("\n" + md, flush=True)

    if args.expect_reward is not None:
        mismatches = [e for e in episodes if e["reward"] != args.expect_reward]
        if mismatches:
            print(
                f"ERROR: Expected reward={args.expect_reward} for all episodes, "
                f"mismatches: {[(e['domain'], e['reward'], e['api_error']) for e in mismatches]}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
