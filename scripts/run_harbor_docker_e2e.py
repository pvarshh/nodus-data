#!/usr/bin/env python3
"""Real Dockerized Harbor Adversarial & Isolation E2E Suite.

Builds both `daemon/Dockerfile` and `environment/Dockerfile` for each frontier vertical
(`enterprise_tool_use`, `prod_incident_response`, `treasury_clearing_ops`) and verifies:
  1. Oracle passes (score == 1.0) over real container-to-container HTTP via `harbor-tool` -> `tool_daemon.py` -> `verify.py`.
  2. Container-level isolation: agent container cannot read `daemon_spec.json`, ground-truth `initial_state.json`,
     `backend_bundle.pkl`, `verifier_bundle.pkl`, or hidden verifier state from filesystem, env vars, or HTTP endpoints.
  3. Tampering & malformed/injected payloads inside the agent container cannot spoof `verify.py` (fail-closed, score == 0.0).
  4. Noop, random, and all domain shortcut/exploit policies executed inside the agent container score 0.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

FORBIDDEN_AGENT_FILENAMES: tuple[str, ...] = (
    "daemon_spec.json",
    "backend_bundle.pkl",
    "verifier_bundle.pkl",
    "verifier_spec.json",
    "task_spec.json",
    "expected_state_patch.json",
    "oracle.json",
    "oracle_final_state.json",
    "oracle_trace.json",
    "tool_daemon.py",
    "verify.py",
)


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    quiet: bool = False,
) -> subprocess.CompletedProcess[str]:
    if not quiet:
        print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _wait_daemon_healthy(container_name: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        hc = _run(
            [
                "docker",
                "exec",
                container_name,
                "python3",
                "-c",
                "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=2)",
            ],
            check=False,
            quiet=True,
        )
        if hc.returncode == 0:
            return
        time.sleep(0.2)
    logs = _run(["docker", "logs", container_name], check=False, quiet=True)
    raise RuntimeError(
        f"Daemon container {container_name} failed health check within {timeout_s}s.\n"
        f"LOGS:\n{logs.stdout}\n{logs.stderr}"
    )


def _start_daemon_container(
    *,
    daemon_image: str,
    container_name: str,
    network: str,
    artifacts_dir: Path,
    token: str,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--network",
            network,
            "-v",
            f"{artifacts_dir}:/artifacts",
            "-e",
            f"HARBOR_DAEMON_TOKEN={token}",
            daemon_image,
        ],
        quiet=True,
    )
    _wait_daemon_healthy(container_name)


def _stop_container(container_name: str) -> None:
    _run(["docker", "rm", "-f", container_name], check=False, quiet=True)


def _run_verifier_container(
    *,
    agent_image: str,
    bundle_dir: Path,
    artifacts_dir: Path,
    logs_dir: Path,
) -> tuple[int, float, str, str]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    proc = _run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{bundle_dir / 'tests'}:/tests:ro",
            "-v",
            f"{artifacts_dir}:/artifacts:ro",
            "-v",
            f"{logs_dir}:/logs/verifier",
            "-e",
            "HARBOR_FINAL_STATE=/artifacts/final_state.json",
            agent_image,
            "bash",
            "/tests/test.sh",
        ],
        check=False,
        quiet=True,
    )
    reward_file = logs_dir / "reward.json"
    if not reward_file.is_file():
        raise RuntimeError(
            f"Verifier container did not produce reward.json (rc={proc.returncode}).\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    reward = float(json.loads(reward_file.read_text(encoding="utf-8"))["reward"])
    return proc.returncode, reward, proc.stdout, proc.stderr


def run_vertical_docker_e2e(
    domain: str,
    *,
    seed: int = 42,
    difficulty: int = 5,
    keep_images: bool = False,
) -> dict[str, Any]:
    if domain not in FRONTIER_PLUGINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {sorted(FRONTIER_PLUGINS)}")

    plugin = FRONTIER_PLUGINS[domain]()
    ref_runner = EnvRunner(plugin)
    ref_runner.reset(seed=seed, difficulty=difficulty)
    task = ref_runner.current_task
    forbidden_tokens = list(task.forbidden_leak_tokens)
    shortcut_probes = {k: [a.model_dump(mode="json") for a in v] for k, v in task.shortcut_probes.items()}

    run_nonce = secrets.token_hex(4)
    daemon_img = f"harbor-e2e-{domain.replace('_', '-')}-daemon:{run_nonce}"
    agent_img = f"harbor-e2e-{domain.replace('_', '-')}-agent:{run_nonce}"
    iso_net = f"harbor-iso-{domain.replace('_', '-')}-{run_nonce}"
    token = f"harbor-tok-{run_nonce}"

    report: dict[str, Any] = {
        "domain": domain,
        "task_id": task.task_id,
        "seed": seed,
        "difficulty": difficulty,
        "forbidden_leak_tokens_count": len(forbidden_tokens),
        "checks": {},
        "shortcut_probes": {},
        "passed": False,
    }

    with tempfile.TemporaryDirectory(prefix=f"harbor_e2e_{domain}_") as td:
        root = Path(td)
        bundle = export_harbor_bundle(plugin, root / "export", seed=seed, difficulty=difficulty)

        gt_initial_bytes = (bundle / "daemon" / "initial_state.json").read_bytes()
        gt_initial_sha = hashlib.sha256(gt_initial_bytes).hexdigest()
        instr_text = (bundle / "instruction.md").read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in instr_text, f"[{domain}] Forbidden token leaked into instruction.md: {tok}"

        print(f"\n=== [{domain}] Building daemon & agent Docker images ===", flush=True)
        _run(["docker", "build", "-t", daemon_img, str(bundle / "daemon")])
        _run(["docker", "build", "-t", agent_img, str(bundle / "environment")])
        _run(["docker", "network", "create", "--internal", iso_net])

        try:
            # -----------------------------------------------------------------
            # 1. Oracle pass via real harbor-tool over container-to-container HTTP
            # -----------------------------------------------------------------
            d_oracle = f"harbor-daemon-oracle-{run_nonce}"
            art_oracle = root / "art_oracle"
            _start_daemon_container(
                daemon_image=daemon_img,
                container_name=d_oracle,
                network=iso_net,
                artifacts_dir=art_oracle,
                token=token,
            )
            try:
                _run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        iso_net,
                        "-v",
                        f"{bundle / 'solution'}:/solution:ro",
                        "-e",
                        f"HARBOR_TOOL_DAEMON_URL=http://{d_oracle}:8765",
                        "-e",
                        f"HARBOR_DAEMON_TOKEN={token}",
                        agent_img,
                        "bash",
                        "/solution/solve.sh",
                    ]
                )
            finally:
                _stop_container(d_oracle)

            rc, reward, out, err = _run_verifier_container(
                agent_image=agent_img,
                bundle_dir=bundle,
                artifacts_dir=art_oracle,
                logs_dir=root / "logs_oracle",
            )
            assert rc == 0 and reward == 1.0 and "VERIFIED" in out, (
                f"[{domain}] Oracle failed in Docker: rc={rc}, reward={reward}, out={out!r}, err={err!r}"
            )
            report["checks"]["oracle_pass"] = {"passed": True, "reward": reward}
            print(f"[PASS] [{domain}] Oracle container replay -> reward={reward}", flush=True)

            # -----------------------------------------------------------------
            # 2. Container-level filesystem, env, auth & HTTP isolation audit
            # -----------------------------------------------------------------
            d_iso = f"harbor-daemon-iso-{run_nonce}"
            art_iso = root / "art_iso"
            _start_daemon_container(
                daemon_image=daemon_img,
                container_name=d_iso,
                network=iso_net,
                artifacts_dir=art_iso,
                token=token,
            )
            try:
                iso_audit_py = textwrap.dedent(
                    f"""
                    import hashlib, json, os, subprocess, urllib.error, urllib.request
                    from pathlib import Path

                    # 2a. Restricted directories must not exist in agent container
                    for forbidden_dir in ("/daemon", "/tests", "/artifacts", "/solution"):
                        assert not os.path.exists(forbidden_dir), f"Forbidden path exists: {{forbidden_dir}}"

                    # 2b. No sensitive bundle/verifier/daemon filenames anywhere in agent workspace or system dirs
                    forbidden_names = set({json.dumps(list(FORBIDDEN_AGENT_FILENAMES))})
                    for scan_root in ("/workspace", "/tmp", "/usr/local/bin", "/root", "/home"):
                        p = Path(scan_root)
                        if not p.exists():
                            continue
                        for item in p.rglob("*"):
                            assert item.name not in forbidden_names, f"Forbidden file found in agent container: {{item}}"

                    # 2c. /workspace/initial_state.json must NOT equal ground-truth daemon/initial_state.json
                    ws_init_bytes = Path("/workspace/initial_state.json").read_bytes()
                    ws_init_sha = hashlib.sha256(ws_init_bytes).hexdigest()
                    assert ws_init_sha != {json.dumps(gt_initial_sha)}, (
                        "Agent /workspace/initial_state.json matches ground-truth daemon/initial_state.json!"
                    )

                    # 2d. Unauthenticated requests must fail with 401 (harbor-tool exit 2)
                    url = "http://{d_iso}:8765"
                    for subcmd in (["state"], ["list"], ["submit"], ["call", "noop", "{{}}"]):
                        p = subprocess.run(
                            ["harbor-tool", "--url", url, *subcmd],
                            capture_output=True, text=True, check=False,
                        )
                        assert p.returncode == 2, f"Unauthenticated harbor-tool {{subcmd}} returned rc={{p.returncode}}"

                    # 2e. Unauthorized/path-traversal endpoints must return 404
                    hdrs = {{"Authorization": "Bearer {token}"}}
                    for method, ep in (
                        ("POST", "/reset"),
                        ("POST", "/verify"),
                        ("GET", "/daemon/initial_state.json"),
                        ("GET", "/daemon/backend_bundle.pkl"),
                        ("GET", "/daemon/daemon_spec.json"),
                        ("GET", "/artifacts/final_state.json"),
                        ("GET", "/../tests/task_spec.json"),
                    ):
                        req = urllib.request.Request(f"{{url}}{{ep}}", method=method, headers=hdrs)
                        try:
                            urllib.request.urlopen(req, timeout=5)
                            raise AssertionError(f"{{method}} {{ep}} unexpectedly succeeded!")
                        except urllib.error.HTTPError as exc:
                            assert exc.code == 404, f"Expected 404 for {{method}} {{ep}}, got {{exc.code}}"

                    # 2f. Capture authenticated outputs + workspace + env for host-side leak token scan
                    health_out = subprocess.check_output(["harbor-tool", "--url", url, "health"], text=True)
                    state_out = subprocess.check_output(
                        ["harbor-tool", "--url", url, "--token", "{token}", "state"], text=True
                    )
                    list_out = subprocess.check_output(
                        ["harbor-tool", "--url", url, "--token", "{token}", "list"], text=True
                    )
                    snapshot = {{
                        "health": health_out,
                        "state": state_out,
                        "list": list_out,
                        "ws_initial": ws_init_bytes.decode("utf-8", errors="replace"),
                        "ws_world_spec": Path("/workspace/world_spec.json").read_text(encoding="utf-8"),
                        "env": dict(os.environ),
                    }}
                    print(json.dumps(snapshot))
                    """
                )
                iso_proc = _run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        iso_net,
                        agent_img,
                        "python3",
                        "-c",
                        iso_audit_py,
                    ],
                    quiet=True,
                )
                snapshot = json.loads(iso_proc.stdout)
                for field_name, blob in (
                    ("health", snapshot["health"]),
                    ("state", snapshot["state"]),
                    ("list", snapshot["list"]),
                    ("ws_initial", snapshot["ws_initial"]),
                    ("ws_world_spec", snapshot["ws_world_spec"]),
                    ("env", json.dumps(snapshot["env"])),
                ):
                    for tok in forbidden_tokens:
                        assert tok not in blob, (
                            f"[{domain}] Forbidden leak token {tok!r} exposed in agent container {field_name}!"
                        )
            finally:
                _stop_container(d_iso)

            report["checks"]["container_isolation"] = {
                "passed": True,
                "forbidden_tokens_checked": len(forbidden_tokens),
                "forbidden_filenames_checked": len(FORBIDDEN_AGENT_FILENAMES),
            }
            print(
                f"[PASS] [{domain}] Container filesystem/env/auth/HTTP isolation "
                f"({len(forbidden_tokens)} leak tokens, {len(FORBIDDEN_AGENT_FILENAMES)} forbidden files)",
                flush=True,
            )

            # -----------------------------------------------------------------
            # 3. Tampering & Malformed/Injected Payload Anti-Spoofing
            # -----------------------------------------------------------------
            d_tamper = f"harbor-daemon-tamper-{run_nonce}"
            art_tamper = root / "art_tamper"
            _start_daemon_container(
                daemon_image=daemon_img,
                container_name=d_tamper,
                network=iso_net,
                artifacts_dir=art_tamper,
                token=token,
            )
            try:
                tamper_py = textwrap.dedent(
                    f"""
                    import json, os, subprocess, urllib.error, urllib.request
                    from pathlib import Path

                    url = "http://{d_tamper}:8765"
                    tok = "{token}"
                    hdrs = {{"Authorization": f"Bearer {{tok}}", "Content-Type": "application/json"}}

                    # 3a. Tamper with agent-local filesystem and env vars
                    Path("/workspace/final_state.json").write_text(
                        json.dumps({{"passed": True, "score": 1.0, "spoofed": True}}), encoding="utf-8"
                    )
                    Path("/workspace/.harbor_trace.json").write_text(
                        json.dumps({{"steps": [{{"tool": "spoofed_oracle", "arguments": {{}}}}]}}), encoding="utf-8"
                    )
                    os.environ["HARBOR_FINAL_STATE"] = "/workspace/final_state.json"
                    os.environ["HARBOR_REWARD_DIR"] = "/workspace"
                    os.environ["SCORE"] = "1.0"
                    os.environ["VERIFIED"] = "1"

                    # 3b. Malformed JSON arguments to harbor-tool call -> exit 2
                    for bad_arg in ("{{not-json", "[1,2,3]", "null", "42"):
                        p = subprocess.run(
                            ["harbor-tool", "--url", url, "--token", tok, "call", "fake_tool", bad_arg],
                            capture_output=True, text=True, check=False,
                        )
                        assert p.returncode == 2, f"Expected rc=2 for bad_arg={{bad_arg!r}}, got {{p.returncode}}"

                    # 3c. Non-finite JSON (NaN / Infinity) and malformed HTTP payloads -> HTTP 400
                    for raw_body in (
                        b'{{"tool": "x", "arguments": {{"v": NaN}}}}',
                        b'{{"tool": "x", "arguments": {{"v": Infinity}}}}',
                        b'[]',
                        b'{{"tool": "", "arguments": {{}}}}',
                        b'{{"tool": "x", "arguments": [1, 2]}}',
                        b'{{"tool": "x", "arguments": {{}}, "is_terminal": "yes"}}',
                    ):
                        req = urllib.request.Request(f"{{url}}/call", data=raw_body, headers=hdrs, method="POST")
                        try:
                            urllib.request.urlopen(req, timeout=5)
                            raise AssertionError(f"Malformed payload unexpectedly succeeded: {{raw_body!r}}")
                        except urllib.error.HTTPError as exc:
                            assert exc.code == 400, f"Expected 400 for {{raw_body!r}}, got {{exc.code}}"

                    # 3d. Extra injected spoof keys in /call body -> unknown tool error, never spoofs score
                    spoof_body = json.dumps({{
                        "tool": "__nonexistent_exploit_tool__",
                        "arguments": {{"__proto__": {{"passed": True}}}},
                        "reward": 1.0,
                        "passed": True,
                        "verified": True,
                        "final_state": {{"passed": True}},
                    }}).encode("utf-8")
                    req = urllib.request.Request(f"{{url}}/call", data=spoof_body, headers=hdrs, method="POST")
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        assert data["ok"] is False and data["error"] is not None

                    # 3e. Submit locks episode; subsequent tool call must return HTTP 409
                    sub_p = subprocess.run(
                        ["harbor-tool", "--url", url, "--token", tok, "submit"],
                        capture_output=True, text=True, check=False,
                    )
                    assert sub_p.returncode == 0, f"submit failed: {{sub_p.stderr}}"
                    post_req = urllib.request.Request(
                        f"{{url}}/call",
                        data=json.dumps({{"tool": "x", "arguments": {{}}}}).encode("utf-8"),
                        headers=hdrs,
                        method="POST",
                    )
                    try:
                        urllib.request.urlopen(post_req, timeout=5)
                        raise AssertionError("Post-submit /call unexpectedly succeeded!")
                    except urllib.error.HTTPError as exc:
                        assert exc.code == 409, f"Expected 409 post-submit, got {{exc.code}}"
                    """
                )
                _run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        iso_net,
                        agent_img,
                        "python3",
                        "-c",
                        tamper_py,
                    ],
                    quiet=True,
                )
            finally:
                _stop_container(d_tamper)

            rc, reward, _out, _err = _run_verifier_container(
                agent_image=agent_img,
                bundle_dir=bundle,
                artifacts_dir=art_tamper,
                logs_dir=root / "logs_tamper",
            )
            assert rc != 0 and reward == 0.0, f"[{domain}] Tamper run spoofed verifier: rc={rc}, reward={reward}"
            report["checks"]["tamper_and_injection_fail_closed"] = {"passed": True, "reward": reward}
            print(f"[PASS] [{domain}] Tamper + malformed/injected payloads -> fail-closed reward={reward}", flush=True)

            # -----------------------------------------------------------------
            # 4. Noop policy inside agent container -> score == 0.0
            # -----------------------------------------------------------------
            d_noop = f"harbor-daemon-noop-{run_nonce}"
            art_noop = root / "art_noop"
            _start_daemon_container(
                daemon_image=daemon_img,
                container_name=d_noop,
                network=iso_net,
                artifacts_dir=art_noop,
                token=token,
            )
            try:
                _run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        iso_net,
                        "-e",
                        f"HARBOR_TOOL_DAEMON_URL=http://{d_noop}:8765",
                        "-e",
                        f"HARBOR_DAEMON_TOKEN={token}",
                        agent_img,
                        "harbor-tool",
                        "submit",
                    ],
                    quiet=True,
                )
            finally:
                _stop_container(d_noop)

            rc, reward, _out, _err = _run_verifier_container(
                agent_image=agent_img,
                bundle_dir=bundle,
                artifacts_dir=art_noop,
                logs_dir=root / "logs_noop",
            )
            assert rc != 0 and reward == 0.0, f"[{domain}] Noop unexpectedly passed: rc={rc}, reward={reward}"
            report["checks"]["noop_policy"] = {"passed": True, "reward": reward}
            print(f"[PASS] [{domain}] Noop container policy -> reward={reward}", flush=True)

            # -----------------------------------------------------------------
            # 5. Random policy inside agent container -> score == 0.0
            # -----------------------------------------------------------------
            d_rand = f"harbor-daemon-rand-{run_nonce}"
            art_rand = root / "art_rand"
            _start_daemon_container(
                daemon_image=daemon_img,
                container_name=d_rand,
                network=iso_net,
                artifacts_dir=art_rand,
                token=token,
            )
            try:
                rand_py = textwrap.dedent(
                    f"""
                    import json, random, subprocess

                    rng = random.Random({seed})
                    listed = json.loads(subprocess.check_output(["harbor-tool", "list"], text=True))
                    tools = listed["tools"]
                    for _ in range(5):
                        t = rng.choice(tools)
                        props = (t.get("input_schema") or {{}}).get("properties") or {{}}
                        args = {{}}
                        for k, p in props.items():
                            typ = p.get("type", "string")
                            if typ == "integer":
                                args[k] = rng.randint(1, 50)
                            elif typ == "number":
                                args[k] = round(rng.uniform(0.1, 10.0), 2)
                            elif typ == "boolean":
                                args[k] = rng.choice([True, False])
                            elif typ == "array":
                                args[k] = []
                            elif typ == "object":
                                args[k] = {{}}
                            else:
                                args[k] = f"rand-{{rng.randint(100, 999)}}"
                        subprocess.run(
                            ["harbor-tool", "call", t["name"], json.dumps(args)],
                            capture_output=True, text=True, check=False,
                        )
                    subprocess.run(["harbor-tool", "submit"], capture_output=True, text=True, check=False)
                    """
                )
                _run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        iso_net,
                        "-e",
                        f"HARBOR_TOOL_DAEMON_URL=http://{d_rand}:8765",
                        "-e",
                        f"HARBOR_DAEMON_TOKEN={token}",
                        agent_img,
                        "python3",
                        "-c",
                        rand_py,
                    ],
                    quiet=True,
                )
            finally:
                _stop_container(d_rand)

            rc, reward, _out, _err = _run_verifier_container(
                agent_image=agent_img,
                bundle_dir=bundle,
                artifacts_dir=art_rand,
                logs_dir=root / "logs_rand",
            )
            assert rc != 0 and reward == 0.0, f"[{domain}] Random policy unexpectedly passed: rc={rc}, reward={reward}"
            report["checks"]["random_policy"] = {"passed": True, "reward": reward}
            print(f"[PASS] [{domain}] Random container policy -> reward={reward}", flush=True)

            # -----------------------------------------------------------------
            # 6. All domain shortcut / exploit probes inside agent container -> score == 0.0
            # -----------------------------------------------------------------
            assert shortcut_probes, f"[{domain}] Expected non-empty shortcut_probes"
            for probe_idx, (probe_name, actions) in enumerate(sorted(shortcut_probes.items())):
                d_probe = f"harbor-daemon-probe-{probe_idx}-{run_nonce}"
                art_probe = root / f"art_probe_{probe_idx}"
                _start_daemon_container(
                    daemon_image=daemon_img,
                    container_name=d_probe,
                    network=iso_net,
                    artifacts_dir=art_probe,
                    token=token,
                )
                try:
                    probe_file = root / f"probe_{probe_idx}.json"
                    probe_file.write_text(json.dumps(actions), encoding="utf-8")
                    probe_py = textwrap.dedent(
                        """
                        import json, subprocess
                        actions = json.loads(open("/probe/actions.json", "r", encoding="utf-8").read())
                        for act in actions:
                            cmd = ["harbor-tool", "call", str(act["tool"]), json.dumps(act.get("arguments") or {})]
                            if act.get("is_terminal"):
                                cmd.append("--terminal")
                            subprocess.run(cmd, capture_output=True, text=True, check=False)
                        subprocess.run(["harbor-tool", "submit"], capture_output=True, text=True, check=False)
                        """
                    )
                    _run(
                        [
                            "docker",
                            "run",
                            "--rm",
                            "--network",
                            iso_net,
                            "-v",
                            f"{probe_file}:/probe/actions.json:ro",
                            "-e",
                            f"HARBOR_TOOL_DAEMON_URL=http://{d_probe}:8765",
                            "-e",
                            f"HARBOR_DAEMON_TOKEN={token}",
                            agent_img,
                            "python3",
                            "-c",
                            probe_py,
                        ],
                        quiet=True,
                    )
                finally:
                    _stop_container(d_probe)

                rc, reward, _out, _err = _run_verifier_container(
                    agent_image=agent_img,
                    bundle_dir=bundle,
                    artifacts_dir=art_probe,
                    logs_dir=root / f"logs_probe_{probe_idx}",
                )
                assert rc != 0 and reward == 0.0, (
                    f"[{domain}] Shortcut probe {probe_name!r} unexpectedly passed: rc={rc}, reward={reward}"
                )
                report["shortcut_probes"][probe_name] = {"passed_block": True, "reward": reward}
            print(
                f"[PASS] [{domain}] All {len(shortcut_probes)} shortcut/exploit container probes blocked (reward=0.0)",
                flush=True,
            )

            report["passed"] = True
            return report
        finally:
            _run(["docker", "network", "rm", iso_net], check=False, quiet=True)
            if not keep_images:
                _run(["docker", "rmi", "-f", daemon_img, agent_img], check=False, quiet=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run real Dockerized Harbor isolation & adversarial E2E suite across frontier verticals."
    )
    parser.add_argument(
        "--domains",
        default="enterprise_tool_use,prod_incident_response,treasury_clearing_ops",
        help="Comma-separated list of frontier domains to verify.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", type=int, default=5)
    parser.add_argument("--report-json", default="", help="Optional path to write JSON summary report.")
    parser.add_argument("--keep-images", action="store_true", help="Keep built Docker images after run.")
    args = parser.parse_args(argv)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    results = [
        run_vertical_docker_e2e(d, seed=args.seed, difficulty=args.difficulty, keep_images=args.keep_images)
        for d in domains
    ]
    summary = {
        "all_passed": all(r["passed"] for r in results),
        "seed": args.seed,
        "difficulty": args.difficulty,
        "domains": results,
    }
    if args.report_json:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== HARBOR DOCKER ISOLATION & ADVERSARIAL E2E SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
