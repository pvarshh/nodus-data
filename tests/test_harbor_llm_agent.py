"""Local integration tests for the blind Harbor LLM container agent and mock LLM server.

Exercises the full agent loop (harbor_llm_agent.py -> mock OpenAI/Anthropic HTTP server
-> harbor-tool CLI -> live tool_daemon.py -> verify.py) without requiring Docker.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from env_factory import (
    EnterpriseToolUsePlugin,
    EnvRunner,
    ProdIncidentResponsePlugin,
    TreasuryClearingOpsPlugin,
    export_harbor_bundle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_SCRIPT = REPO_ROOT / "scripts" / "harbor_llm_agent.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "run_harbor_llm_eval.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_local_daemon(bundle_dir: Path, artifact_dir: Path, token: str) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    ready_file = artifact_dir.parent / f"ready_{artifact_dir.name}.json"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(bundle_dir / "daemon" / "tool_daemon.py"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--artifact-dir",
            str(artifact_dir),
            "--ready-file",
            str(ready_file),
            "--token",
            token,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if ready_file.exists():
            return proc, json.loads(ready_file.read_text(encoding="utf-8"))
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Daemon exited early: {out} {err}")
        time.sleep(0.05)
    proc.terminate()
    raise TimeoutError("Timed out waiting for local tool_daemon.py")


def _start_mock_llm_server(tmp_path: Path, actions: list[dict[str, Any]]) -> tuple[subprocess.Popen[str], str]:
    eval_mod = _load_module("run_harbor_llm_eval", EVAL_SCRIPT)
    server_script = tmp_path / "mock_llm_server.py"
    server_script.write_text(eval_mod.render_mock_llm_server_script(), encoding="utf-8")
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(actions), encoding="utf-8")
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(server_script),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--plan",
            str(plan_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    import urllib.request

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                if resp.status == 200:
                    return proc, f"http://127.0.0.1:{port}/v1"
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    raise TimeoutError("Timed out waiting for mock LLM server")


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _run_verifier(bundle_dir: Path, artifact_dir: Path, reward_dir: Path) -> tuple[int, float]:
    env = dict(os.environ)
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    env["HARBOR_FINAL_STATE"] = str(artifact_dir / "final_state.json")
    env["HARBOR_REWARD_DIR"] = str(reward_dir)
    env.pop("HARBOR_TRACE_FILE", None)
    proc = subprocess.run(
        ["bash", str(bundle_dir / "tests" / "test.sh")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    reward = float(json.loads((reward_dir / "reward.json").read_text(encoding="utf-8"))["reward"])
    return proc.returncode, reward


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_blind_harbor_llm_agent_oracle_end_to_end(tmp_path: Path, provider: str) -> None:
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=3)
    oracle_actions = [a.model_dump(mode="json") for a in runner.current_task.oracle_actions]

    bundle = export_harbor_bundle(plugin, tmp_path / "export", seed=42, difficulty=3)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    token = "test-tok-123"

    daemon_proc, daemon_info = _start_local_daemon(bundle, artifacts, token)
    mock_proc, mock_base_url = _start_mock_llm_server(tmp_path, oracle_actions)
    try:
        out_json = tmp_path / "transcript.json"
        env = dict(os.environ)
        env["HARBOR_TOOL_DAEMON_URL"] = daemon_info["url"]
        env["HARBOR_DAEMON_TOKEN"] = token
        env["HARBOR_LLM_API_KEY"] = "mock-key"

        proc = subprocess.run(
            [
                sys.executable,
                str(AGENT_SCRIPT),
                "--provider",
                provider,
                "--model",
                f"mock-{provider}",
                "--base-url",
                mock_base_url,
                "--instruction-file",
                str(bundle / "instruction.md"),
                "--harbor-tool-bin",
                str(bundle / "environment" / "harbor_tool.py"),
                "--output-json",
                str(out_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Agent failed ({provider}): {proc.stdout}\n{proc.stderr}"
        transcript = json.loads(out_json.read_text(encoding="utf-8"))
        assert transcript["api_error"] is None
        assert transcript["done"] is True
        assert transcript["llm_calls"] == len(oracle_actions)
        assert transcript["tool_calls"] == len(oracle_actions)
        assert transcript["total_tokens"] > 0
    finally:
        _stop_proc(mock_proc)
        _stop_proc(daemon_proc)

    reward_dir = tmp_path / "reward"
    reward_dir.mkdir()
    rc, reward = _run_verifier(bundle, artifacts, reward_dir)
    assert rc == 0
    assert reward == 1.0


def test_blind_harbor_llm_agent_adversarial_fails_closed(tmp_path: Path) -> None:
    plugin = ProdIncidentResponsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=3)
    first_probe = sorted(runner.current_task.shortcut_probes.items())[0][1]
    probe_actions = [a.model_dump(mode="json") for a in first_probe]

    bundle = export_harbor_bundle(plugin, tmp_path / "export", seed=42, difficulty=3)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    token = "test-tok-adv"

    daemon_proc, daemon_info = _start_local_daemon(bundle, artifacts, token)
    mock_proc, mock_base_url = _start_mock_llm_server(tmp_path, probe_actions)
    try:
        out_json = tmp_path / "transcript.json"
        env = dict(os.environ)
        env["HARBOR_TOOL_DAEMON_URL"] = daemon_info["url"]
        env["HARBOR_DAEMON_TOKEN"] = token
        env["HARBOR_LLM_API_KEY"] = "mock-key"

        proc = subprocess.run(
            [
                sys.executable,
                str(AGENT_SCRIPT),
                "--provider",
                "openai",
                "--model",
                "mock-adversarial",
                "--base-url",
                mock_base_url,
                "--instruction-file",
                str(bundle / "instruction.md"),
                "--harbor-tool-bin",
                str(bundle / "environment" / "harbor_tool.py"),
                "--output-json",
                str(out_json),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        transcript = json.loads(out_json.read_text(encoding="utf-8"))
        assert transcript["done"] is True
    finally:
        _stop_proc(mock_proc)
        _stop_proc(daemon_proc)

    reward_dir = tmp_path / "reward"
    reward_dir.mkdir()
    rc, reward = _run_verifier(bundle, artifacts, reward_dir)
    assert rc != 0
    assert reward == 0.0


@pytest.mark.parametrize(
    "plugin_cls",
    [EnterpriseToolUsePlugin, ProdIncidentResponsePlugin, TreasuryClearingOpsPlugin],
)
def test_all_frontier_verticals_harbor_information_barrier(tmp_path: Path, plugin_cls: Any) -> None:
    plugin = plugin_cls()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=5)
    forbidden = list(runner.current_task.forbidden_leak_tokens)
    assert forbidden, f"Expected non-empty forbidden_leak_tokens for {plugin_cls.__name__}"

    bundle = export_harbor_bundle(plugin, tmp_path / "export", seed=42, difficulty=5)
    for rel in ("instruction.md", "environment/initial_state.json", "environment/world_spec.json"):
        raw = (bundle / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in raw, f"Leaked {tok!r} into {rel}"

    # Verify environment/initial_state.json differs from daemon ground-truth initial_state.json
    assert (bundle / "environment" / "initial_state.json").read_bytes() != (
        bundle / "daemon" / "initial_state.json"
    ).read_bytes()


def test_render_eval_markdown_report() -> None:
    eval_mod = _load_module("run_harbor_llm_eval", EVAL_SCRIPT)
    report = {
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "provider": "openai",
        "model": "mock-gpt",
        "mock_llm": True,
        "mock_mode": "oracle",
        "total_count": 1,
        "passed_count": 1,
        "pass_rate": 1.0,
        "episodes": [
            {
                "domain": "enterprise_tool_use",
                "task_id": "enterprise_tool_use_d4_s42",
                "difficulty": 4,
                "reward": 1.0,
                "passed": True,
                "llm_calls": 5,
                "tool_calls": 5,
                "tool_errors": 0,
                "total_tokens": 750,
                "latency_s": 1.25,
            }
        ],
    }
    md = eval_mod.render_eval_markdown(report)
    assert "Harbor Container LLM Eval Report" in md
    assert "enterprise_tool_use" in md
    assert "1/1" in md
