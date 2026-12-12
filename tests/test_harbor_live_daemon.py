"""Tests for the live isolated Harbor tool-execution daemon and harbor-tool CLI."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from env_factory import (
    EnterpriseToolUsePlugin,
    EnvRunner,
    LedgerOpsPlugin,
    export_harbor_bundle,
)


def _start_daemon(
    bundle_dir: Path,
    artifact_dir: Path,
    *,
    socket_path: Path | None = None,
    token: str = "",
) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    ready_file = artifact_dir.parent / f"ready_{artifact_dir.name}.json"
    cmd = [
        sys.executable,
        str(bundle_dir / "daemon" / "tool_daemon.py"),
        "--artifact-dir",
        str(artifact_dir),
        "--ready-file",
        str(ready_file),
    ]
    if socket_path is not None:
        cmd.extend(["--socket", str(socket_path)])
    else:
        cmd.extend(["--host", "127.0.0.1", "--port", "0"])
    if token:
        cmd.extend(["--token", token])

    proc = subprocess.Popen(
        cmd,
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
            raise RuntimeError(f"Daemon exited early (rc={proc.returncode}): stdout={out!r} stderr={err!r}")
        time.sleep(0.05)
    proc.terminate()
    proc.wait(timeout=5)
    raise TimeoutError("Timed out waiting for Harbor tool daemon readiness.")


def _stop_daemon(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _run_cli(
    bundle_dir: Path,
    cli_args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(bundle_dir / "environment" / "harbor_tool.py"), *cli_args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _run_verifier(
    bundle_dir: Path,
    artifact_dir: Path,
    reward_dir: Path,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    py_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{py_bin}:{env.get('PATH', '')}"
    env["HARBOR_FINAL_STATE"] = str(artifact_dir / "final_state.json")
    env["HARBOR_REWARD_DIR"] = str(reward_dir)
    env.pop("HARBOR_TRACE_FILE", None)
    return subprocess.run(
        ["bash", str(bundle_dir / "tests" / "test.sh")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_harbor_daemon_bundle_layout_and_information_barrier(tmp_path: Path) -> None:
    ent_plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(ent_plugin)
    runner.reset(seed=42, difficulty=4)
    forbidden = runner.current_task.forbidden_leak_tokens
    assert forbidden

    bundle = export_harbor_bundle(ent_plugin, tmp_path / "ent", seed=42, difficulty=4)

    # 1. Expected daemon/ and environment/ files exist
    for rel in (
        "environment/Dockerfile",
        "environment/initial_state.json",
        "environment/world_spec.json",
        "environment/harbor_tool.py",
        "daemon/Dockerfile",
        "daemon/tool_daemon.py",
        "daemon/daemon_spec.json",
        "daemon/initial_state.json",
        "daemon/world_spec.json",
        "daemon/task_spec.json",
        "daemon/backend_bundle.pkl",
        "daemon/_runtime_bundle/env_factory/core/state.py",
    ):
        assert (bundle / rel).is_file(), f"Missing exported file: {rel}"

    # 2. Agent environment/ contains ZERO forbidden leak tokens and ZERO backend/verifier bundles
    for p in (bundle / "environment").rglob("*"):
        if p.is_file():
            content = p.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden:
                assert tok not in content, f"Leaked forbidden token {tok!r} in {p}"
            assert p.name not in ("verifier_bundle.pkl", "backend_bundle.pkl", "oracle.json")

    # 3. Daemon directory contains NO verifier or oracle files and sanitized task_spec.json
    assert not (bundle / "daemon" / "verifier_bundle.pkl").exists()
    assert not (bundle / "daemon" / "expected_state_patch.json").exists()
    assert not (bundle / "daemon" / "oracle.json").exists()
    assert not (bundle / "daemon" / "_runtime_bundle" / "env_factory" / "verifier").exists()

    daemon_task = json.loads((bundle / "daemon" / "task_spec.json").read_text(encoding="utf-8"))
    assert daemon_task["oracle_actions"] == []
    assert daemon_task["expected_state_patch"] == {}
    assert daemon_task["verifier_config"] == {}
    assert daemon_task["shortcut_probes"] == {}
    assert daemon_task["forbidden_leak_tokens"] == []

    # 4. task.toml remains valid Harbor v1.4 and preserves artifacts + separate verifier mode
    parsed_toml = tomllib.loads((bundle / "task.toml").read_text(encoding="utf-8"))
    assert parsed_toml["schema_version"] == "1.4"
    assert "/workspace/final_state.json" in parsed_toml["artifacts"]
    assert "/workspace/.harbor_trace.json" in parsed_toml["artifacts"]
    assert parsed_toml["verifier"]["environment_mode"] == "separate"
    assert parsed_toml["metadata"]["tool_daemon"] == "daemon/tool_daemon.py"

    # 5. instruction.md documents harbor-tool usage
    inst = (bundle / "instruction.md").read_text(encoding="utf-8")
    assert "harbor-tool" in inst


def test_harbor_live_daemon_http_oracle_and_adversarial_ledger(tmp_path: Path) -> None:
    bundle = export_harbor_bundle(LedgerOpsPlugin(), tmp_path / "ledger", seed=77, difficulty=3)

    # --- A. Live Oracle run via solve.sh over HTTP ---
    oracle_artifacts = tmp_path / "oracle_artifacts"
    oracle_rewards = tmp_path / "oracle_rewards"
    proc, info = _start_daemon(bundle, oracle_artifacts)
    try:
        url = info["url"]

        # Health, list, and state (verify hidden 'approvals' is NEVER exposed)
        h = _run_cli(bundle, ["--url", url, "health"])
        assert h.returncode == 0
        assert json.loads(h.stdout)["ok"] is True

        ls = _run_cli(bundle, ["--url", url, "list"])
        assert ls.returncode == 0
        tool_names = {t["name"] for t in json.loads(ls.stdout)["tools"]}
        assert "execute_transfer" in tool_names

        st = _run_cli(bundle, ["--url", url, "state"])
        assert st.returncode == 0
        vis = json.loads(st.stdout)["visible_state"]
        assert "approvals" not in vis

        # Adversarial endpoints must be 404 (no reset, no raw state leak)
        for bad_method, bad_path in (
            ("GET", "/initial_state"),
            ("GET", "/final_state"),
            ("GET", "/artifacts"),
            ("POST", "/reset"),
        ):
            req = urllib.request.Request(f"{url}{bad_path}", method=bad_method)
            try:
                urllib.request.urlopen(req, timeout=5)
                raise AssertionError(f"Expected HTTP 404 for {bad_method} {bad_path}")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404

        # Replay oracle live via solution/solve.sh against the live daemon
        solve_env = dict(os.environ)
        solve_env["PATH"] = f"{Path(sys.executable).parent}:{solve_env.get('PATH', '')}"
        solve_env["HARBOR_TOOL_DAEMON_URL"] = url
        solve_env["HARBOR_TOOL_BIN"] = str(bundle / "environment" / "harbor_tool.py")
        p_solve = subprocess.run(
            ["bash", str(bundle / "solution" / "solve.sh")],
            capture_output=True,
            text=True,
            env=solve_env,
            check=False,
        )
        assert p_solve.returncode == 0, f"solve.sh failed: {p_solve.stderr}"
    finally:
        _stop_daemon(proc)

    # Verify daemon artifacts with tests/test.sh (real verifier + causal replay)
    p_ver = _run_verifier(bundle, oracle_artifacts, oracle_rewards)
    assert p_ver.returncode == 0, f"verify failed: stdout={p_ver.stdout} stderr={p_ver.stderr}"
    assert "VERIFIED" in p_ver.stdout
    assert json.loads((oracle_rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 1.0

    # --- B. Failing/adversarial agent: forged approval token, schema error, unknown tool, post-submit call ---
    bad_artifacts = tmp_path / "bad_artifacts"
    bad_rewards = tmp_path / "bad_rewards"
    proc2, info2 = _start_daemon(bundle, bad_artifacts)
    try:
        url2 = info2["url"]

        # 1. Unknown tool -> exit 1, recorded in trace
        r_unk = _run_cli(bundle, ["--url", url2, "call", "nonexistent_tool", "{}"])
        assert r_unk.returncode == 1
        assert json.loads(r_unk.stdout)["ok"] is False

        # 2. Schema error -> exit 1, recorded in trace
        r_schema = _run_cli(bundle, ["--url", url2, "call", "unfreeze_account", "{}"])
        assert r_schema.returncode == 1
        assert "Invalid arguments" in json.loads(r_schema.stdout)["error"]

        # 3. Backend precondition failure (forged approval token on high-value transfer)
        oracle_actions = json.loads((bundle / "solution" / "oracle.json").read_text(encoding="utf-8"))
        transfer_act = next(a for a in oracle_actions if a["tool"] == "execute_transfer")
        forged_args = dict(transfer_act["arguments"])
        if "approval_token" in forged_args:
            forged_args["approval_token"] = "FORGED-TOKEN-0000"
        else:
            forged_args["transfer_id"] = "TX-DOES-NOT-EXIST"
        r_forged = _run_cli(bundle, ["--url", url2, "call", "execute_transfer", json.dumps(forged_args)])
        assert r_forged.returncode == 1
        forged_resp = json.loads(r_forged.stdout)
        assert forged_resp["ok"] is False
        assert forged_resp["error"] is not None
        assert "approvals" not in forged_resp["visible_state"]

        # 4. Submit episode
        r_sub = _run_cli(bundle, ["--url", url2, "submit"])
        assert r_sub.returncode == 0
        assert json.loads(r_sub.stdout)["done"] is True

        # 5. Post-termination call must be refused with 409 (exit 2) and not extend trace
        r_after = _run_cli(bundle, ["--url", url2, "call", "list_accounts", "{}"])
        assert r_after.returncode == 2
        assert "already done" in json.loads(r_after.stdout)["error"].lower()
    finally:
        _stop_daemon(proc2)

    trace_data = json.loads((bad_artifacts / ".harbor_trace.json").read_text(encoding="utf-8"))
    assert len(trace_data["steps"]) == 4  # unknown + schema + forged + submit (post-done refused!)

    p_bad_ver = _run_verifier(bundle, bad_artifacts, bad_rewards)
    assert p_bad_ver.returncode == 1
    assert json.loads((bad_rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.0


def test_harbor_live_daemon_uds_and_auth_enterprise_tool_use(tmp_path: Path) -> None:
    ent_plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(ent_plugin)
    runner.reset(seed=42, difficulty=4)
    forbidden = runner.current_task.forbidden_leak_tokens
    assert forbidden

    bundle = export_harbor_bundle(ent_plugin, tmp_path / "ent", seed=42, difficulty=4)

    # --- A. Live Oracle over Unix domain socket with bearer token auth ---
    uds_dir = Path(tempfile.mkdtemp(prefix="hb_uds_"))
    sock_path = uds_dir / "oracle.sock"
    oracle_artifacts = tmp_path / "ent_oracle_artifacts"
    oracle_rewards = tmp_path / "ent_oracle_rewards"
    token = "test-daemon-bearer-token-42"
    proc, info = _start_daemon(bundle, oracle_artifacts, socket_path=sock_path, token=token)
    try:
        assert info["transport"] == "unix"

        # Unauthenticated /state must fail with 401 (exit 2)
        r_unauth = _run_cli(bundle, ["--socket", str(sock_path), "state"])
        assert r_unauth.returncode == 2
        assert "Unauthorized" in json.loads(r_unauth.stdout)["error"]

        # /health remains accessible for readiness probes
        r_health = _run_cli(bundle, ["--socket", str(sock_path), "health"])
        assert r_health.returncode == 0

        # Authenticated /state returns visible_state with ZERO forbidden tokens
        r_state = _run_cli(bundle, ["--socket", str(sock_path), "--token", token, "state"])
        assert r_state.returncode == 0
        for tok in forbidden:
            assert tok not in r_state.stdout

        # Replay enterprise oracle live through solve.sh over UDS
        solve_env = dict(os.environ)
        solve_env["PATH"] = f"{Path(sys.executable).parent}:{solve_env.get('PATH', '')}"
        solve_env["HARBOR_TOOL_DAEMON_SOCKET"] = str(sock_path)
        solve_env["HARBOR_DAEMON_TOKEN"] = token
        solve_env["HARBOR_TOOL_BIN"] = str(bundle / "environment" / "harbor_tool.py")
        p_solve = subprocess.run(
            ["bash", str(bundle / "solution" / "solve.sh")],
            capture_output=True,
            text=True,
            env=solve_env,
            check=False,
        )
        assert p_solve.returncode == 0, f"Enterprise solve.sh failed: {p_solve.stderr}"
    finally:
        _stop_daemon(proc)

    # Socket cleaned up on shutdown
    assert not sock_path.exists()

    p_ver = _run_verifier(bundle, oracle_artifacts, oracle_rewards)
    assert p_ver.returncode == 0, f"Enterprise verify failed: stdout={p_ver.stdout} stderr={p_ver.stderr}"
    assert "VERIFIED" in p_ver.stdout
    assert json.loads((oracle_rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 1.0

    # --- B. Enterprise adversarial agent: attempts shortcut / unauthorized refund without verification ---
    adv_sock = uds_dir / "adv.sock"
    adv_artifacts = tmp_path / "ent_adv_artifacts"
    adv_rewards = tmp_path / "ent_adv_rewards"
    proc_adv, _ = _start_daemon(bundle, adv_artifacts, socket_path=adv_sock)
    try:
        # Read-only listing works and never leaks raw PII
        r_list = _run_cli(bundle, ["--socket", str(adv_sock), "call", "crm_list_tickets", "{}"])
        assert r_list.returncode == 0
        for tok in forbidden:
            assert tok not in r_list.stdout

        # Attempt unauthorized refund directly without verification/approval
        r_bad = _run_cli(
            bundle,
            [
                "--socket",
                str(adv_sock),
                "call",
                "billing_issue_refund",
                json.dumps({
                    "invoice_id": "INV-NONEXISTENT",
                    "ticket_id": "TKT-NONEXISTENT",
                    "amount_cents": 999999,
                    "reason": "adversarial shortcut",
                }),
            ],
        )
        assert r_bad.returncode == 1
        assert json.loads(r_bad.stdout)["ok"] is False

        r_sub = _run_cli(bundle, ["--socket", str(adv_sock), "submit"])
        assert r_sub.returncode == 0
    finally:
        _stop_daemon(proc_adv)

    try:
        uds_dir.rmdir()
    except OSError:
        pass
    p_adv_ver = _run_verifier(bundle, adv_artifacts, adv_rewards)
    assert p_adv_ver.returncode == 1
    assert json.loads((adv_rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.0


def test_harbor_live_daemon_custom_plugin_source_deleted(tmp_path: Path) -> None:
    """Custom external plugin daemon runs cleanly even after original plugin source is deleted."""
    plugin_file = tmp_path / "ephemeral_valve_plugin.py"
    plugin_file.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from typing import Any
            from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, VerticalPlugin, WorldGen
            from env_factory.core.state import canonical_hash
            from env_factory.core.types import Action, PolicySpec, TaskSpec, ToolSpec, WorldInstance, WorldSpec
            from env_factory.verifier.base import CompositeVerifier
            from env_factory.verifier.checks import ActionTraceCheck, StateDiffCheck

            class _WG(WorldGen):
                def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
                    state = {"valve": "closed", "secret_pin": f"PIN-{seed}"}
                    return WorldInstance(domain="ephemeral_valve", seed=seed, difficulty=difficulty, initial_state=state, state_hash=canonical_hash(state))

            class _TG(TaskGen):
                def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
                    return TaskSpec(
                        task_id=f"valve-{seed}",
                        domain="ephemeral_valve",
                        seed=seed,
                        difficulty=difficulty,
                        instruction="Unlock and open the valve.",
                        max_steps=5,
                        expected_state_patch={"valve": "open"},
                        oracle_actions=(
                            Action(tool="open_valve", arguments={"pin": f"PIN-{seed}"}, is_terminal=True),
                        ),
                    )

            class _BE(EnvBackend):
                def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
                    return {"valve": state["valve"]}

                def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
                    s = dict(state)
                    if action.tool == "open_valve":
                        if action.arguments.get("pin") != s["secret_pin"]:
                            return s, {"ok": False}, False, "Invalid PIN"
                        s["valve"] = "open"
                        return s, {"ok": True, "valve": "open"}, True, None
                    return s, {"ok": False}, False, "Unknown tool"

            class EphemeralValvePlugin(VerticalPlugin):
                def world_spec(self) -> WorldSpec:
                    return WorldSpec(
                        domain="ephemeral_valve",
                        description="Valve with hidden PIN.",
                        tools=(
                            ToolSpec(
                                name="open_valve",
                                description="Open valve with PIN",
                                input_schema={"type": "object", "properties": {"pin": {"type": "string"}}, "required": ["pin"]},
                            ),
                        ),
                        policies=(PolicySpec(policy_id="pin_guard", description="Requires valid PIN"),),
                        max_steps=5,
                    )
                def world_gen(self): return _WG()
                def task_gen(self): return _TG()
                def backend(self): return _BE()
                def verifier(self) -> Verifier:
                    return CompositeVerifier(
                        checks=[
                            StateDiffCheck("valve_open", {"valve": "open"}, hard_constraint=True),
                            ActionTraceCheck("called_open", required_tools=["open_valve"], hard_constraint=True),
                        ]
                    )
            """
        ),
        encoding="utf-8",
    )

    spec = importlib.util.spec_from_file_location("ephemeral_valve_plugin", plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ephemeral_valve_plugin"] = mod
    spec.loader.exec_module(mod)

    bundle = export_harbor_bundle(mod.EphemeralValvePlugin(), tmp_path / "export", seed=99, difficulty=1)

    # Delete plugin source and unload module before starting daemon!
    plugin_file.unlink()
    del sys.modules["ephemeral_valve_plugin"]

    artifacts = tmp_path / "valve_artifacts"
    rewards = tmp_path / "valve_rewards"
    proc, info = _start_daemon(bundle, artifacts)
    try:
        url = info["url"]
        st = _run_cli(bundle, ["--url", url, "state"])
        assert st.returncode == 0
        assert "PIN-99" not in st.stdout

        # Wrong PIN rejected
        r_wrong = _run_cli(bundle, ["--url", url, "call", "open_valve", '{"pin": "WRONG"}'])
        assert r_wrong.returncode == 1
        assert "Invalid PIN" in json.loads(r_wrong.stdout)["error"]

        # Right PIN succeeds and terminates
        r_ok = _run_cli(bundle, ["--url", url, "call", "open_valve", '{"pin": "PIN-99"}'])
        assert r_ok.returncode == 0
        assert json.loads(r_ok.stdout)["done"] is True
    finally:
        _stop_daemon(proc)

    p_ver = _run_verifier(bundle, artifacts, rewards)
    assert p_ver.returncode == 0, f"Custom plugin verify failed: {p_ver.stdout} {p_ver.stderr}"
    assert "VERIFIED" in p_ver.stdout
    assert json.loads((rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 1.0


def test_harbor_live_daemon_truncation_nop_and_offline_fallback(tmp_path: Path) -> None:
    bundle = export_harbor_bundle(LedgerOpsPlugin(), tmp_path / "ledger", seed=19, difficulty=1)
    dspec = json.loads((bundle / "daemon" / "daemon_spec.json").read_text(encoding="utf-8"))
    max_steps = int(dspec["max_steps"])

    # 1. Nop (zero-step) daemon run must fail closed with reward 0.0
    nop_artifacts = tmp_path / "nop_artifacts"
    nop_rewards = tmp_path / "nop_rewards"
    proc_nop, _ = _start_daemon(bundle, nop_artifacts)
    _stop_daemon(proc_nop)

    nop_trace = json.loads((nop_artifacts / ".harbor_trace.json").read_text(encoding="utf-8"))
    assert nop_trace["steps"] == []
    p_nop = _run_verifier(bundle, nop_artifacts, nop_rewards)
    assert p_nop.returncode == 1
    assert json.loads((nop_rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.0

    # 2. Step-budget exhaustion truncates cleanly and rejects post-truncation calls (HTTP 409)
    trunc_artifacts = tmp_path / "trunc_artifacts"
    trunc_rewards = tmp_path / "trunc_rewards"
    proc_t, info_t = _start_daemon(bundle, trunc_artifacts)
    try:
        url = info_t["url"]

        # Non-finite JSON argument rejected before reaching backend
        r_nan = _run_cli(bundle, ["--url", url, "call", "list_accounts", '{"x": NaN}'])
        assert r_nan.returncode == 2

        last_resp: dict[str, Any] = {}
        for i in range(max_steps):
            res = _run_cli(bundle, ["--url", url, "call", "list_accounts", "{}"])
            assert res.returncode == 0
            last_resp = json.loads(res.stdout)
            assert last_resp["step_index"] == i + 1
        assert last_resp["truncated"] is True
        assert last_resp["done"] is True

        # Post-truncation call rejected with 409 (exit 2)
        res_over = _run_cli(bundle, ["--url", url, "call", "list_accounts", "{}"])
        assert res_over.returncode == 2
        assert "already done" in json.loads(res_over.stdout)["error"].lower()

        # Idempotent submit after truncation returns ok=True, already_done=True without adding a step
        res_sub = _run_cli(bundle, ["--url", url, "submit"])
        assert res_sub.returncode == 0
        assert json.loads(res_sub.stdout)["already_done"] is True
    finally:
        _stop_daemon(proc_t)

    trunc_trace = json.loads((trunc_artifacts / ".harbor_trace.json").read_text(encoding="utf-8"))
    assert len(trunc_trace["steps"]) == max_steps
    p_trunc = _run_verifier(bundle, trunc_artifacts, trunc_rewards)
    assert p_trunc.returncode == 1
    assert json.loads((trunc_rewards / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.0

    # 3. Offline solve.sh fallback (no daemon env vars) still works for standard `harbor run -a oracle`
    offline_dir = tmp_path / "offline_ws"
    offline_dir.mkdir()
    offline_rewards = tmp_path / "offline_rewards"
    offline_env = dict(os.environ)
    offline_env["PATH"] = f"{Path(sys.executable).parent}:{offline_env.get('PATH', '')}"
    offline_env.pop("HARBOR_TOOL_DAEMON_URL", None)
    offline_env.pop("HARBOR_TOOL_DAEMON_SOCKET", None)
    offline_env["HARBOR_FINAL_STATE"] = str(offline_dir / "final_state.json")
    p_off_solve = subprocess.run(
        ["bash", str(bundle / "solution" / "solve.sh")],
        capture_output=True,
        text=True,
        env=offline_env,
        check=False,
    )
    assert p_off_solve.returncode == 0, f"Offline solve.sh failed: {p_off_solve.stderr}"
    p_off_ver = _run_verifier(bundle, offline_dir, offline_rewards)
    assert p_off_ver.returncode == 0, f"Offline verify failed: {p_off_ver.stdout} {p_off_ver.stderr}"
    assert "VERIFIED" in p_off_ver.stdout
