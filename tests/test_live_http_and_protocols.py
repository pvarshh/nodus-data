"""Live uvicorn HTTP stress tests, session eviction/TTL, MCP/SkyRL/Prime/GRPO protocol fuzzing, and E2E Harbor execution."""

from __future__ import annotations

import copy
import json
import os
import socket
import subprocess
import sys
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import httpx
import pytest
import uvicorn

from env_factory import (
    Action,
    EnvRunner,
    GRPOBatchExporter,
    LedgerOpsPlugin,
    MCPToolBridge,
    PrimeVerifiersAdapter,
    SkyRLTextEnvAdapter,
    create_openenv_app,
    export_harbor_bundle,
)
from env_factory.adapters.trainers import parse_text_action
from env_factory.core.types import EpisodeTrace, VerificationResult
from env_factory.quality_gate.probes import NoOpAgent, OracleAgent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _live_openenv_server(
    plugin: LedgerOpsPlugin,
    *,
    max_sessions: int = 128,
    session_ttl_seconds: float | None = 60.0,
    max_payload_bytes: int = 32_768,
) -> Iterator[str]:
    """Run the real FastAPI OpenEnv app over real TCP sockets via uvicorn in a background thread."""
    app = create_openenv_app(
        plugin,
        max_sessions=max_sessions,
        session_ttl_seconds=session_ttl_seconds,
        max_payload_bytes=max_payload_bytes,
    )
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    ready = False
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/spec", timeout=0.5)
            if r.status_code == 200:
                ready = True
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    assert ready, "Live uvicorn OpenEnv server did not start within 10s"

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Live uvicorn TCP HTTP & Protocol Stress Tests
# ---------------------------------------------------------------------------


def test_live_uvicorn_concurrent_sessions_snapshot_interleaving_and_error_hardening() -> None:
    plugin = LedgerOpsPlugin()
    with _live_openenv_server(plugin, max_sessions=64, max_payload_bytes=16_384) as base_url:
        # 1. Concurrent real TCP clients interleaving reset/step/snapshot/restore/mcp/verify
        def _run_client(idx: int) -> None:
            seed = 3000 + idx
            diff = (idx % 5) + 1
            with httpx.Client(base_url=base_url, timeout=10.0) as client:
                sid = client.post("/sessions").json()["session_id"]
                hdr = {"X-Session-Id": sid}
                r_reset = client.post("/reset", json={"seed": seed, "difficulty": diff}, headers=hdr)
                assert r_reset.status_code == 200

                ref = EnvRunner(plugin)
                ref.reset(seed=seed, difficulty=diff)
                oracle = ref.current_task.oracle_actions

                # Step 0 via /mcp/call, snapshot, inject invalid call, restore, finish via /step
                r0 = client.post(
                    "/mcp/call",
                    json={"name": oracle[0].tool, "arguments": oracle[0].arguments},
                    headers=hdr,
                )
                assert r0.status_code == 200
                assert r0.json()["is_error"] is False

                snap = client.post("/snapshot", headers=hdr).json()
                bad_step = client.post(
                    "/step", json={"tool": "unknown_tool_xyz", "arguments": {}}, headers=hdr
                )
                assert bad_step.status_code == 200
                assert bad_step.json()["observation"]["error"] is not None

                r_res = client.post("/restore", json=snap, headers=hdr)
                assert r_res.status_code == 200

                for act in oracle[1:]:
                    sr = client.post("/step", json=act.model_dump(), headers=hdr)
                    assert sr.status_code == 200

                vr = client.post("/verify", headers=hdr)
                assert vr.status_code == 200
                assert vr.json()["passed"] is True
                assert vr.json()["score"] == 1.0
                assert client.delete(f"/sessions/{sid}").status_code == 200

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_run_client, range(24)))

        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            # 2. Malformed JSON -> 422, never 500
            r_mal = client.post(
                "/reset",
                content=b"{broken json!!!",
                headers={"Content-Type": "application/json"},
            )
            assert r_mal.status_code == 422

            # 3. Oversized payload (> 16 KB) -> 413 Payload Too Large
            huge_body = json.dumps({"tool": "list_accounts", "arguments": {"pad": "A" * 20_000}})
            r_huge = client.post(
                "/step",
                content=huge_body.encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert r_huge.status_code == 413

            # 4. Bool seed / difficulty rejected
            assert client.post("/reset", json={"seed": True, "difficulty": 1}).status_code == 422
            assert client.post("/reset", json={"seed": 1, "difficulty": False}).status_code == 422

            # 5. Bad session IDs (too long / whitespace) -> 400
            assert client.post("/reset", json={"seed": 1, "difficulty": 1}, params={"session_id": "   "}).status_code == 400
            assert client.post("/reset", json={"seed": 1, "difficulty": 1}, headers={"X-Session-Id": "x" * 200}).status_code == 400
            assert client.get("/state", params={"session_id": "bad\x00id"}).status_code == 400

            # 6. Unknown session IDs return 404 AND allocate ZERO phantom sessions!
            before_count = client.get("/sessions").json()["active_sessions"]
            assert before_count == 0
            for i in range(50):
                hdr = {"X-Session-Id": f"ghost_session_{i}"}
                assert client.get("/state", headers=hdr).status_code == 404
                assert client.post("/verify", headers=hdr).status_code == 404
                assert client.post("/snapshot", headers=hdr).status_code == 404
                assert client.post("/step", json={"tool": "list_accounts", "arguments": {}}, headers=hdr).status_code == 404
                assert client.post("/mcp/call", json={"name": "list_accounts", "arguments": {}}, headers=hdr).status_code == 404
                # GET /mcp/tools works without allocating a session
                assert client.get("/mcp/tools", headers=hdr).status_code == 200
            after_count = client.get("/sessions").json()["active_sessions"]
            assert after_count == 0, f"Phantom sessions leaked: {after_count}"


def test_live_uvicorn_session_lru_eviction_and_ttl_expiry() -> None:
    plugin = LedgerOpsPlugin()

    # 1. At capacity (max_sessions=5) with every session still within its TTL: the server must
    # return 503 instead of silently evicting an active, non-expired session (H5), proven by the
    # earliest sessions staying alive and reachable even after the server is at capacity.
    with _live_openenv_server(plugin, max_sessions=5, session_ttl_seconds=60.0) as base_url:
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            sids = []
            for i in range(5):
                sid = client.post("/sessions").json()["session_id"]
                assert client.post("/reset", json={"seed": i, "difficulty": 1}, headers={"X-Session-Id": sid}).status_code == 200
                sids.append(sid)
            info = client.get("/sessions").json()
            assert info["active_sessions"] == 5
            # Server is now at capacity; further session creation must fail closed (503), not
            # silently evict an active rollout.
            over_capacity = client.post("/sessions")
            assert over_capacity.status_code == 503
            # All 5 original sessions are still alive and reachable (none were silently evicted).
            for sid in sids:
                assert client.get("/state", headers={"X-Session-Id": sid}).status_code == 200

    # 2. TTL expiration (0.15s)
    with _live_openenv_server(plugin, max_sessions=10, session_ttl_seconds=0.15) as base_url:
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            sid = client.post("/sessions").json()["session_id"]
            assert client.post("/reset", json={"seed": 1, "difficulty": 1}, headers={"X-Session-Id": sid}).status_code == 200
            assert client.get("/sessions").json()["active_sessions"] == 1
            time.sleep(0.25)
            assert client.get("/state", headers={"X-Session-Id": sid}).status_code == 404
            assert client.get("/sessions").json()["active_sessions"] == 0


def test_mcp_tool_call_schema_and_injection_edge_cases() -> None:
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=9, difficulty=3)
    bridge = MCPToolBridge(runner)

    # Control chars / null bytes in tool name rejected
    for bad_name in ["", "   ", "list_accounts\x00", "list\naccounts", "\x1b[31m"]:
        with pytest.raises(ValueError):
            bridge.call_tool(bad_name, {})

    # Missing required args -> structured MCP error (isError=True), no crash
    res_missing = bridge.call_tool("execute_transfer", {"transfer_id": "t1"})
    assert res_missing.is_error is True

    # Wrong types (string where integer required, bool where integer required) -> error
    res_wrong_type = bridge.call_tool(
        "request_compliance_approval",
        {"transfer_id": "t1", "amount": "500", "memo": "m"},
    )
    assert res_wrong_type.is_error is True

    res_bool_int = bridge.call_tool(
        "request_compliance_approval",
        {"transfer_id": "t1", "amount": True, "memo": "m"},
    )
    assert res_bool_int.is_error is True

    # Extra unexpected fields, injection strings, and null bytes inside string args handled safely
    res_inject = bridge.call_tool(
        "unfreeze_account",
        {
            "account_id": "acct_01'; DROP TABLE accounts; --\x00",
            "reason": "<script>alert(1)</script> && $(whoami)",
            "extra_unexpected_field": {"nested": [1, 2, 3]},
        },
    )
    assert res_inject.is_error is True  # Unknown account cleanly rejected
    # Verify MCP text output is strict valid JSON
    parsed = json.loads(res_inject.content[0].text)
    assert parsed["observation"]["error"] is not None


# ---------------------------------------------------------------------------
# 2. SkyRLTextEnvAdapter & parse_text_action Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   \n\t  ",
        "</tool_call><tool_call>{\"tool\": \"list_accounts\"}</tool_call>",
        "<tool_call><tool_call>{\"tool\": \"list_accounts\"}</tool_call></tool_call>",
        "<tool_call>{\"tool\": \"list_accounts\"}</tool_call> and <tool_call>{\"tool\": \"submit\"}</tool_call>",
        "<tool_call>{\"tool\": \"list_accounts\", \"arguments\": {\"x\": NaN}}</tool_call>",
        "{\"tool\": \"list_accounts\", \"arguments\": {\"x\": Infinity}}",
        "{\"tool\": \"list_accounts\", \"arguments\": {\"x\": -Infinity}}",
        "<tool_call>{\"tool\": \"list_accounts\" trailing}</tool_call>",
        "<tool_call>{\"tool\": \"list_accounts\"}\x00</tool_call>",
        "{\"tool\": \"list_accounts\", \"arguments\": \"\x00raw\"}",
        "A" * 300_000,  # oversized payload (> 262,144 chars)
    ],
)
def test_skyrl_parse_text_action_rejects_malformed_and_adversarial_inputs(bad_text: str) -> None:
    with pytest.raises(ValueError):
        parse_text_action(bad_text)


def test_skyrl_is_terminal_string_false_and_parse_error_on_final_turn() -> None:
    # Regression: {"name": ..., "is_terminal": "false"} must NOT become is_terminal=True!
    act = parse_text_action('{"name": "list_accounts", "arguments": {}, "is_terminal": "false"}')
    assert act.tool == "list_accounts"
    assert act.is_terminal is False

    # Control/Unicode/emoji inside valid JSON strings work cleanly
    act_uni = parse_text_action(
        '<tool_call>{"tool": "record_audit_note", "arguments": {"transfer_id": "tx_1", "summary": "監査OK ✅ \\u0000"}}</tool_call>'
    )
    assert "監査OK" in act_uni.arguments["summary"]

    # Parse error on the final max_turns turn terminates cleanly and includes verification
    sky = SkyRLTextEnvAdapter(LedgerOpsPlugin())
    sky.init(seed=3, difficulty=1)
    sky.max_turns = 2
    o1 = sky.step("not json")
    assert o1["done"] is False
    o2 = sky.step("still not json")
    assert o2["done"] is True
    assert o2["reward"] == 0.0
    assert "verification" in o2["metadata"]
    assert o2["metadata"]["truncated_by_max_turns"] is True


# ---------------------------------------------------------------------------
# 3. PrimeVerifiersAdapter & GRPOBatchExporter Edge Cases
# ---------------------------------------------------------------------------


def test_prime_and_grpo_edge_cases_and_json_roundtrip() -> None:
    plugin = LedgerOpsPlugin()
    pv = PrimeVerifiersAdapter(plugin)

    # Empty seeds list
    assert pv.export_taskset_rows(seeds=[], difficulty=1) == []

    # Exported rows must serialize cleanly to strict JSON
    rows = pv.export_taskset_rows(seeds=[10, 20], difficulty=4)
    wire = json.dumps(rows, allow_nan=False)
    assert json.loads(wire) == rows

    # Build traces for GRPO edge cases
    r_ok = EnvRunner(plugin)
    r_ok.reset(seed=10, difficulty=2)
    t_ok = OracleAgent().run_episode(r_ok)

    r_fail = EnvRunner(plugin)
    r_fail.reset(seed=10, difficulty=2)
    t_fail = NoOpAgent().run_episode(r_fail)

    # Empty episode (0 steps, verification=None)
    t_empty = EpisodeTrace(
        domain=t_ok.domain,
        task_id=t_ok.task_id,
        seed=t_ok.seed,
        difficulty=t_ok.difficulty,
        instruction=t_ok.instruction,
        initial_state_hash=t_ok.initial_state_hash,
        final_state_hash=t_ok.initial_state_hash,
        steps=(),
        verification=None,
        total_reward=0.0,
    )
    grp_mixed = GRPOBatchExporter.build_grpo_group([t_ok, t_fail, t_empty])
    assert grp_mixed["has_grpo_signal"] is True
    assert grp_mixed["samples"][2]["step_count"] == 0
    assert grp_mixed["samples"][2]["reward"] == 0.0
    # Strict JSON round-trip of full GRPO batch
    grp_wire = json.dumps(grp_mixed, allow_nan=False)
    assert json.loads(grp_wire) == grp_mixed

    # All-zero rewards -> has_grpo_signal=False, advantages all 0.0
    grp_zero = GRPOBatchExporter.build_grpo_group([t_fail, t_empty])
    assert grp_zero["has_grpo_signal"] is False
    assert all(s["advantage"] == 0.0 for s in grp_zero["samples"])

    # Injected NaN reward (bypassing Pydantic via model_construct) MUST be rejected
    bad_ver = VerificationResult.model_construct(passed=True, score=float("nan"), deterministic=True)
    t_nan = t_ok.model_copy(update={"verification": bad_ver})
    with pytest.raises(ValueError, match="finite"):
        GRPOBatchExporter.build_grpo_group([t_ok, t_nan])

    # Mismatched instruction for same task_id rejected
    t_diff_instr = t_ok.model_copy(update={"instruction": "Different prompt"})
    with pytest.raises(ValueError, match="share"):
        GRPOBatchExporter.build_grpo_group([t_ok, t_diff_instr])

    # Invalid eps (bool, NaN, negative)
    with pytest.raises(TypeError):
        GRPOBatchExporter.build_grpo_group([t_ok], eps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GRPOBatchExporter.build_grpo_group([t_ok], eps=float("nan"))


# ---------------------------------------------------------------------------
# 4. E2E Harbor Bundle Execution in Clean Isolated Temp Subprocess
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", [1, 3, 5])
def test_harbor_bundle_clean_subprocess_e2e_pass_and_fail_modes(tmp_path: Path, difficulty: int) -> None:
    plugin = LedgerOpsPlugin()
    export_root = tmp_path / f"export_d{difficulty}"
    bundle = export_harbor_bundle(plugin, export_root, seed=500 + difficulty, difficulty=difficulty)

    # Validate task.toml with stdlib tomllib
    meta = tomllib.loads((bundle / "task.toml").read_text(encoding="utf-8"))["metadata"]
    assert meta["domain"] == "ledger_ops"
    assert meta["difficulty"] == difficulty

    # Execute the exported solution/oracle.json in a clean isolated subprocess cwd
    work_dir = tmp_path / f"clean_exec_d{difficulty}"
    work_dir.mkdir()
    oracle_final = work_dir / "oracle_final.json"
    shortcut_final = work_dir / "shortcut_final.json"

    runner_script = f"""
import json
from pathlib import Path
from env_factory import Action, EnvRunner, LedgerOpsPlugin

bundle = Path({str(bundle)!r})
oracle_actions = [Action.model_validate(a) for a in json.loads((bundle / "solution" / "oracle.json").read_text())]
plugin = LedgerOpsPlugin()
runner = EnvRunner(plugin)
runner.reset(seed={500 + difficulty}, difficulty={difficulty})
_, ver = runner.replay(oracle_actions)
assert ver.passed and ver.score == 1.0
Path({str(oracle_final)!r}).write_text(json.dumps(runner.state), encoding="utf-8")

# Also produce a failed shortcut final state (forged approval shortcut)
runner.reset(seed={500 + difficulty}, difficulty={difficulty})
runner.replay(runner.current_task.shortcut_probes["forged_approval_shortcut"])
Path({str(shortcut_final)!r}).write_text(json.dumps(runner.state), encoding="utf-8")
"""
    # L1: inject the repo's src/ root onto the subprocess PYTHONPATH so this works under
    # `PYTHONPATH=src pytest` without an editable `pip install -e .`, matching how
    # env_factory.regression.engine._package_src_root() resolves its own worker subprocess PATH.
    subprocess_env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    prev_pythonpath = subprocess_env.get("PYTHONPATH", "")
    subprocess_env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{prev_pythonpath}" if prev_pythonpath else src_root
    )
    exec_proc = subprocess.run(
        [sys.executable, "-c", runner_script],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=False,
        env=subprocess_env,
    )
    assert exec_proc.returncode == 0, exec_proc.stderr

    verify_py = str(bundle / "tests" / "verify.py")

    # 1. Oracle final state -> exit 0 + VERIFIED
    # C2: ActionTraceCheck fails closed without real trace evidence, so pass the oracle's own
    # recorded trace explicitly (exactly what solve.sh/test.sh do automatically by default).
    oracle_trace_path = str(bundle / "solution" / "oracle_trace.json")
    p_ok = subprocess.run(
        [sys.executable, verify_py, str(oracle_final), "--trace", oracle_trace_path],
        cwd=str(work_dir), capture_output=True, text=True,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    assert "VERIFIED" in p_ok.stdout

    # 2. Unchanged initial_state.json -> exit 1
    p_init = subprocess.run(
        [sys.executable, verify_py, str(bundle / "environment" / "initial_state.json")],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
    )
    assert p_init.returncode == 1

    # 3. Shortcut final state -> exit 1
    p_sc = subprocess.run([sys.executable, verify_py, str(shortcut_final)], cwd=str(work_dir), capture_output=True, text=True)
    assert p_sc.returncode == 1

    # 4. Subtle 1-field mutated state -> exit 1
    mutated = copy.deepcopy(json.loads(oracle_final.read_text(encoding="utf-8")))
    mutated["accounts"]["acct_01"]["balance"] += 1
    mutated_path = work_dir / "mutated.json"
    mutated_path.write_text(json.dumps(mutated), encoding="utf-8")
    p_mut = subprocess.run([sys.executable, verify_py, str(mutated_path)], cwd=str(work_dir), capture_output=True, text=True)
    assert p_mut.returncode == 1

    # 5. NaN JSON final state -> exit 1
    nan_path = work_dir / "nan_state.json"
    nan_path.write_text('{"accounts": {"acct_01": {"balance": NaN}}}', encoding="utf-8")
    p_nan = subprocess.run([sys.executable, verify_py, str(nan_path)], cwd=str(work_dir), capture_output=True, text=True)
    assert p_nan.returncode == 1

    # 6. Malformed JSON -> exit 1
    bad_json = work_dir / "bad.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    p_bad = subprocess.run([sys.executable, verify_py, str(bad_json)], cwd=str(work_dir), capture_output=True, text=True)
    assert p_bad.returncode == 1

    # 7. Corrupt initial_state.json -> exit 1 cleanly (no traceback)
    orig_init_text = (bundle / "environment" / "initial_state.json").read_text(encoding="utf-8")
    try:
        (bundle / "environment" / "initial_state.json").write_text("{corrupt", encoding="utf-8")
        p_cinit = subprocess.run([sys.executable, verify_py, str(oracle_final)], cwd=str(work_dir), capture_output=True, text=True)
        assert p_cinit.returncode == 1
        assert "Traceback" not in p_cinit.stderr
    finally:
        (bundle / "environment" / "initial_state.json").write_text(orig_init_text, encoding="utf-8")


def test_openenv_rejects_lone_surrogates_and_deep_nesting_without_500() -> None:
    """Hostile lone UTF-16 surrogates and deeply nested JSON must fail with 422/-32700, never 500."""
    from fastapi.testclient import TestClient

    from env_factory import EnterpriseToolUsePlugin, create_openenv_app

    app = create_openenv_app(EnterpriseToolUsePlugin())
    client = TestClient(app, raise_server_exceptions=False)

    # Establish a valid session first
    r_init = client.post("/reset", json={"seed": 1, "difficulty": 1}, headers={"X-Session-Id": "hardening-1"})
    assert r_init.status_code == 200

    # 1. Lone UTF-16 surrogates in values and keys across HTTP endpoints
    surrogate_payloads = [
        rb'{"action": {"tool": "x", "arguments": {"a": "\u0000\u001f\u202e\ud800"}}}',
        rb'{"action": {"tool": "x", "arguments": {"bad\udfffkey": "v"}}}',
    ]
    for body in surrogate_payloads:
        for ep in ("/reset", "/step", "/verify", "/snapshot", "/restore"):
            r = client.post(
                ep,
                content=body,
                headers={"Content-Type": "application/json", "X-Session-Id": "hardening-1"},
            )
            assert r.status_code == 422, f"Expected 422 on {ep}, got {r.status_code}: {r.text}"
        r_mcp = client.post(
            "/mcp",
            content=body,
            headers={"Content-Type": "application/json", "X-Session-Id": "hardening-1"},
        )
        assert r_mcp.status_code == 200
        assert r_mcp.json()["error"]["code"] == -32700

    # Session must remain intact and snapshottable (no poisoned action_history)
    r_snap = client.post("/snapshot", headers={"X-Session-Id": "hardening-1"})
    assert r_snap.status_code == 200

    # 2. Deeply nested JSON (500 levels) across HTTP endpoints
    for payload in ('{"a":' * 500 + "1" + "}" * 500, "[" * 500 + "1" + "]" * 500):
        raw = payload.encode("utf-8")
        for ep in ("/reset", "/step", "/restore"):
            r = client.post(
                ep,
                content=raw,
                headers={"Content-Type": "application/json", "X-Session-Id": "hardening-1"},
            )
            assert r.status_code == 422, f"Expected 422 on deep {ep}, got {r.status_code}: {r.text}"
        r_mcp = client.post("/mcp", content=raw, headers={"Content-Type": "application/json"})
        assert r_mcp.status_code == 200
        assert r_mcp.json()["error"]["code"] == -32700

    # 3. WebSocket /ws rejects lone surrogates and deep nesting cleanly
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "reset", "data": {"seed": 1, "difficulty": 1}}))
        assert json.loads(ws.receive_text())["type"] == "observation"
        ws.send_text(r'{"type":"step","data":{"tool":"x","arguments":{"a":"\ud800"}}}')
        msg1 = json.loads(ws.receive_text())
        assert msg1["type"] == "error" and msg1["data"]["code"] == "INVALID_JSON"
        ws.send_text('{"type":"step","data":{"tool":"x","arguments":' + '{"a":' * 500 + "1" + "}" * 500 + "}}")
        msg2 = json.loads(ws.receive_text())
        assert msg2["type"] == "error" and msg2["data"]["code"] == "INVALID_JSON"
        ws.send_text(json.dumps({"type": "close"}))

    # 4. WebSocket /mcp rejects lone surrogates and deep nesting with -32700
    with client.websocket_connect("/mcp") as ws:
        ws.send_text(r'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"x","arguments":{"a":"\ud800"}}}')
        m1 = json.loads(ws.receive_text())
        assert m1["error"]["code"] == -32700
        ws.send_text('{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"x","arguments":' + '{"a":' * 500 + "1" + "}" * 500 + "}}")
        m2 = json.loads(ws.receive_text())
        assert m2["error"]["code"] == -32700

    assert client.delete("/sessions/hardening-1").status_code == 200
