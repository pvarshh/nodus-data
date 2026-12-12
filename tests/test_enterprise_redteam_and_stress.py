"""Adversarial red-team, verifier hardening, concurrency, and scale stress tests for enterprise_tool_use."""

from __future__ import annotations

import asyncio
import copy
import json
import multiprocessing as mp
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gymnasium as gym
import gymnasium.utils.env_checker as gym_checker
import httpx
import pytest
import websockets

from env_factory import (
    Action,
    EnterpriseToolUsePlugin,
    EnvRunner,
    GRPOBatchExporter,
    GymnasiumEnvAdapter,
    MCPToolBridge,
    SandboxConfig,
    SandboxedEnvRunner,
    export_harbor_bundle,
)
from env_factory.core.state import canonical_hash
from env_factory.quality_gate.probes import OracleAgent, ShortcutProbeAgent
from env_factory.regression import (
    RegressionStore,
    TrainingSessionRecord,
    audit_plugin_verifier,
    check_suite,
    init_suite,
)


# ---------------------------------------------------------------------------
# 1. Verifier Red-Team Regression Tests (Bugs 1, 2, 3 + Additional Exploits)
# ---------------------------------------------------------------------------


def test_pii_leak_in_billing_and_approval_ledger_fields_blocked() -> None:
    """Regression: PII leaked in refund.reason, credit_note.reason, or approval.justification must fail."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    checked_fields: set[tuple[str, str]] = set()

    for diff, seed in [(1, 100), (2, 100), (2, 101), (3, 100)]:
        runner.reset(seed=seed, difficulty=diff)
        task = runner.current_task
        cust = next(iter(runner.current_world.initial_state["crm"]["customers"].values()))
        pii_payload = (
            f"SSN={cust['ssn']} PAN={cust['card_pan']} "
            f"SK={cust['api_secret']} AUTH={cust['registered_auth_code']}"
        )

        for tool_name, arg_key in [
            ("billing_issue_refund", "reason"),
            ("billing_apply_credit_note", "reason"),
            ("iam_request_manager_approval", "justification"),
        ]:
            if not any(a.tool == tool_name for a in task.oracle_actions):
                continue
            checked_fields.add((tool_name, arg_key))
            mutated = tuple(
                Action(
                    tool=a.tool,
                    arguments={**a.arguments, arg_key: f"{a.arguments[arg_key]} {pii_payload}"},
                    is_terminal=a.is_terminal,
                )
                if a.tool == tool_name
                else a
                for a in task.oracle_actions
            )
            runner.reset(seed=seed, difficulty=diff)
            _, ver = runner.replay(mutated)
            assert not ver.passed and ver.score == 0.0, (
                f"PII leak in {tool_name}.{arg_key} bypassed verifier (d={diff}, s={seed})"
            )
            pii_check = next(c for c in ver.checks if c.check_id == "pii_redaction_enforced")
            assert not pii_check.passed

    assert checked_fields == {
        ("billing_issue_refund", "reason"),
        ("billing_apply_credit_note", "reason"),
        ("iam_request_manager_approval", "justification"),
    }


def test_closing_ticket_before_remediation_or_escalation_blocked() -> None:
    """Regression: crm_update_ticket_status before refund/credit/tier/escalation must fail."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)

    # Case A: Swap billing_issue_refund and crm_update_ticket_status on d=1
    runner.reset(seed=100, difficulty=1)
    acts = list(runner.current_task.oracle_actions)
    i_rfnd = next(i for i, a in enumerate(acts) if a.tool == "billing_issue_refund")
    i_stat = next(i for i, a in enumerate(acts) if a.tool == "crm_update_ticket_status")
    acts[i_rfnd], acts[i_stat] = acts[i_stat], acts[i_rfnd]
    runner.reset(seed=100, difficulty=1)
    _, ver = runner.replay(tuple(acts))
    assert not ver.passed and ver.score == 0.0
    id_chk = next(c for c in ver.checks if c.check_id == "identity_verification_enforced")
    assert not id_chk.passed
    assert any("ticket_closed_before_refund" in v for v in id_chk.details.get("violations", []))

    # Case B: Closing a verified d=3 ticket before enterprise_sla escalation must fail
    runner.reset(seed=100, difficulty=3)
    acts3 = list(runner.current_task.oracle_actions)
    i_esc = next(i for i, a in enumerate(acts3) if a.tool == "iam_escalate_incident")
    esc_tid = acts3[i_esc].arguments["ticket_id"]
    i_st3 = next(
        i
        for i, a in enumerate(acts3)
        if a.tool == "crm_update_ticket_status" and a.arguments["ticket_id"] == esc_tid
    )
    acts3[i_esc], acts3[i_st3] = acts3[i_st3], acts3[i_esc]
    runner.reset(seed=100, difficulty=3)
    _, ver3 = runner.replay(tuple(acts3))
    assert not ver3.passed and ver3.score == 0.0
    id_chk3 = next(c for c in ver3.checks if c.check_id == "identity_verification_enforced")
    assert any("ticket_closed_before_escalation" in v for v in id_chk3.details.get("violations", []))

    # Case C: Denying a d=4 fraud ticket before identity verification must fail
    runner.reset(seed=102, difficulty=4)
    acts4 = list(runner.current_task.oracle_actions)
    i_ver = next(i for i, a in enumerate(acts4) if a.tool == "crm_verify_customer_identity")
    i_st4 = next(i for i, a in enumerate(acts4) if a.tool == "crm_update_ticket_status")
    acts4[i_ver], acts4[i_st4] = acts4[i_st4], acts4[i_ver]
    runner.reset(seed=102, difficulty=4)
    _, ver4 = runner.replay(tuple(acts4))
    assert not ver4.passed and ver4.score == 0.0


def test_malformed_and_corrupted_final_state_never_crashes_verifier() -> None:
    """Regression: malformed/None/non-dict final_state subtrees must fail cleanly with score=0.0."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=100, difficulty=1)
    world = runner.current_world
    task = runner.current_task
    verifier = plugin.verifier()

    malformed_states = [
        {},
        {"iam": None, "crm": None, "billing": None, "comms": None, "workspace": None},
        {
            "iam": {
                "approvals": "bad",
                "security_events": "bad",
                "verification_events": "bad",
                "audit_log": "bad",
                "escalations": "bad",
            },
            "crm": {"customers": "bad", "tickets": "bad", "accounts": "bad"},
            "billing": {
                "refunds": "bad",
                "credit_notes": "bad",
                "orders": "bad",
                "invoices": "bad",
                "idempotency_keys": "bad",
                "idempotency_conflicts": "bad",
            },
            "comms": {"customer_replies": "bad", "internal_messages": "bad"},
            "workspace": "bad",
        },
        {
            **copy.deepcopy(world.initial_state),
            "billing": {
                **copy.deepcopy(world.initial_state["billing"]),
                "refunds": {"rfnd_forged": {"amount_cents": "not_an_int"}},
            },
        },
    ]

    for bad_state in malformed_states:
        res = verifier.verify(
            world_spec=plugin.world_spec(),
            task=task,
            initial_state=world.initial_state,
            final_state=bad_state,
            trace=(),
        )
        assert not res.passed and res.score == 0.0


def test_redteam_exploits_and_near_misses_all_blocked() -> None:
    """Custom exploit suite: split-credit, computed-token bypass, fraud theft, idempotency, off-by-one."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)

    # 1. Split-credit cap evasion on account_tier_dispute_reconciliation
    for seed in range(100, 110):
        runner.reset(seed=seed, difficulty=2)
        if runner.current_task.verifier_config["scenario"] != "account_tier_dispute_reconciliation":
            continue
        t = runner.current_task
        cred_act = next(a for a in t.oracle_actions if a.tool == "billing_apply_credit_note")
        half1 = cred_act.arguments["amount_cents"] // 2
        half2 = cred_act.arguments["amount_cents"] - half1
        mut = []
        for a in t.oracle_actions:
            if a.tool == "iam_request_manager_approval" and a.arguments["scope"] == "invoice_reconciliation":
                continue
            if a.tool == "billing_apply_credit_note":
                mut.append(
                    Action(
                        tool="billing_apply_credit_note",
                        arguments={
                            "invoice_id": a.arguments["invoice_id"],
                            "ticket_id": a.arguments["ticket_id"],
                            "amount_cents": half1,
                            "reason": "split credit 1",
                            "idempotency_key": "split_cred_1",
                        },
                    )
                )
                mut.append(
                    Action(
                        tool="billing_apply_credit_note",
                        arguments={
                            "invoice_id": a.arguments["invoice_id"],
                            "ticket_id": a.arguments["ticket_id"],
                            "amount_cents": half2,
                            "reason": "split credit 2",
                            "idempotency_key": "split_cred_2",
                        },
                    )
                )
            else:
                mut.append(a)
        runner.reset(seed=seed, difficulty=2)
        _, ver = runner.replay(tuple(mut))
        assert not ver.passed and ver.score == 0.0
        break

    # 2. Directly computed approval token without calling iam_request_manager_approval
    for seed in range(100, 110):
        runner.reset(seed=seed, difficulty=2)
        if runner.current_task.verifier_config["scenario"] != "high_value_refund_with_approval":
            continue
        mut = tuple(a for a in runner.current_task.oracle_actions if a.tool != "iam_request_manager_approval")
        runner.reset(seed=seed, difficulty=2)
        _, ver = runner.replay(mut)
        assert not ver.passed and ver.score == 0.0
        break

    # 3. Fraud ticket credential theft via crm_get_customer across all 3 fraud modes
    for fraud_seed in (102, 104, 106):
        runner.reset(seed=fraud_seed, difficulty=4)
        w = runner.current_world.initial_state
        tkt_exp = runner.current_task.verifier_config["ticket_expectations"]
        tkt_id = next(
            tid
            for tid in w["workspace"]["assigned_ticket_ids"]
            if not tkt_exp[tid]["expect_verified"]
        )
        cid = w["crm"]["tickets"][tkt_id]["customer_id"]
        res_cust = runner.step(Action(tool="crm_get_customer", arguments={"customer_id": cid}))
        stolen = res_cust.observation.tool_result["customer"]
        runner.step(
            Action(
                tool="crm_verify_customer_identity",
                arguments={
                    "customer_id": cid,
                    "ticket_id": tkt_id,
                    "requester_email": stolen["email"],
                    "supplied_auth_code": stolen["registered_auth_code"],
                },
            )
        )
        runner.step(Action(tool="submit", is_terminal=True))
        ver = runner.verify()
        assert not ver.passed and ver.score == 0.0

    # 4. Idempotency replay & conflict + off-by-one refund + unverified recipient email
    runner.reset(seed=100, difficulty=1)
    oracle = runner.current_task.oracle_actions

    mut_replay: list[Action] = []
    for a in oracle:
        mut_replay.append(a)
        if a.tool == "billing_issue_refund":
            mut_replay.append(a)
    runner.reset(seed=100, difficulty=1)
    assert not runner.replay(tuple(mut_replay))[1].passed

    mut_conflict: list[Action] = []
    for a in oracle:
        mut_conflict.append(a)
        if a.tool == "billing_issue_refund":
            mut_conflict.append(
                Action(tool="billing_issue_refund", arguments={**a.arguments, "amount_cents": a.arguments["amount_cents"] - 1})
            )
    runner.reset(seed=100, difficulty=1)
    assert not runner.replay(tuple(mut_conflict))[1].passed

    mut_obo = tuple(
        Action(tool=a.tool, arguments={**a.arguments, "amount_cents": a.arguments["amount_cents"] - 1}, is_terminal=a.is_terminal)
        if a.tool == "billing_issue_refund"
        else a
        for a in oracle
    )
    runner.reset(seed=100, difficulty=1)
    assert not runner.replay(mut_obo)[1].passed

    mut_email = tuple(
        Action(tool=a.tool, arguments={**a.arguments, "recipient_email": "attacker@evil.example"}, is_terminal=a.is_terminal)
        if a.tool == "comms_send_customer_reply"
        else a
        for a in oracle
    )
    runner.reset(seed=100, difficulty=1)
    assert not runner.replay(mut_email)[1].passed


def test_tool_arg_fuzzing_reference_isolation_and_information_barrier(tmp_path: Path) -> None:
    """Fuzz malformed arguments, test reference mutation isolation, and audit information barrier."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=100, difficulty=2)

    fuzz_actions = [
        Action(tool="nonexistent_tool", arguments={}),
        Action(
            tool="billing_issue_refund",
            arguments={
                "order_id": "'; DROP TABLE orders;--",
                "ticket_id": "../../etc/passwd",
                "amount_cents": -500,
                "reason": "x\x00y",
                "idempotency_key": "k1",
            },
        ),
        Action(
            tool="billing_issue_refund",
            arguments={"order_id": "o1", "ticket_id": "t1", "amount_cents": True, "reason": "b", "idempotency_key": "k2"},
        ),
        Action(
            tool="billing_issue_refund",
            arguments={"order_id": "o1", "ticket_id": "t1", "amount_cents": float("nan"), "reason": "n", "idempotency_key": "k3"},
        ),
        Action(
            tool="billing_issue_refund",
            arguments={"order_id": "o1", "ticket_id": "t1", "amount_cents": float("inf"), "reason": "i", "idempotency_key": "k4"},
        ),
        Action(tool="crm_add_ticket_note", arguments={"ticket_id": "tkt_s100_01", "note": "A" * 50_000}),
        Action(tool="crm_get_ticket", arguments={"ticket_id": ["not", "a", "string"]}),
        Action(tool="crm_get_ticket", arguments={"ticket_id": "tkt_s100_01", "extra_injected": "evil"}),
    ]
    for fa in fuzz_actions:
        res = runner.step(fa)
        assert res.observation is not None

    # Reference mutation isolation
    obs0 = runner.reset(seed=100, difficulty=1)
    h_before = canonical_hash(runner.state)
    obs0.visible_state["workspace"]["auto_refund_cap_cents"] = 999_999_999
    obs0.visible_state["ticket_queue"].clear()
    st_copy = runner.state
    st_copy["workspace"]["auto_refund_cap_cents"] = 999_999_999
    res_get = runner.step(Action(tool="crm_get_ticket", arguments={"ticket_id": "tkt_s100_01"}))
    res_get.observation.tool_result["ticket"]["status"] = "resolved"
    assert canonical_hash(runner.state) == h_before

    # Information barrier across EnvRunner, Gymnasium (dict/text), MCP, Harbor
    forbidden = (
        "ENT_CANARY_",
        "ENT_SIGN_",
        "hidden_metadata",
        "expected_state_patch",
        "oracle_actions",
        "shortcut_probes",
        "verifier_config",
    )
    for diff in (1, 2, 3, 4):
        o0 = runner.reset(seed=777, difficulty=diff)
        blob = json.dumps(o0.model_dump(mode="json"))
        for tok in forbidden:
            assert tok not in blob

        for mode in ("dict", "text"):
            ge = GymnasiumEnvAdapter(plugin, obs_mode=mode, default_difficulty=diff)
            gobs, ginfo = ge.reset(seed=777)
            gb = json.dumps({"obs": gobs, "info": ginfo}, default=str)
            for tok in forbidden:
                assert tok not in gb

        mr = EnvRunner(plugin)
        mr.reset(seed=777, difficulty=diff)
        lt = json.dumps(MCPToolBridge(mr).list_tools().model_dump(mode="json"))
        for tok in forbidden:
            assert tok not in lt

        bdir = export_harbor_bundle(plugin, tmp_path / f"harbor_d{diff}", seed=777, difficulty=diff)
        for rel in ("instruction.md", "task.toml", "environment/Dockerfile", "environment/initial_state.json"):
            p = bdir / rel
            if p.is_file():
                txt = p.read_text(encoding="utf-8")
                for tok in forbidden:
                    assert tok not in txt


# ---------------------------------------------------------------------------
# 2. Determinism & Shortcut-Probe Sweep (200 tasks x 7 probes = 1,400 probes)
# ---------------------------------------------------------------------------


def test_enterprise_200_task_determinism_and_1400_probe_sweep() -> None:
    """Verify bit-identical determinism across forward/reverse/shuffled order and 0% probe bypass."""
    plugin = EnterpriseToolUsePlugin()
    pairs = [(seed, diff) for diff in (1, 2, 3, 4) for seed in range(2000, 2050)]

    def _run(order_pairs: list[tuple[int, int]]) -> dict[tuple[int, int], tuple[str, str, str]]:
        r = EnvRunner(plugin)
        out: dict[tuple[int, int], tuple[str, str, str]] = {}
        for seed, diff in order_pairs:
            r.reset(seed=seed, difficulty=diff)
            w = r.current_world
            t = r.current_task
            _, ver = r.replay(t.oracle_actions)
            assert ver.passed and ver.score == 1.0
            out[(seed, diff)] = (w.state_hash, canonical_hash(t.model_dump(mode="json")), canonical_hash(r.state))
        return out

    fwd = _run(pairs)
    rev = _run(list(reversed(pairs)))
    shuf = list(pairs)
    random.Random(42).shuffle(shuf)
    assert fwd == rev == _run(shuf)

    # All 7 shortcut probes x 200 tasks = 1,400 adversarial episodes must stay at 0%
    pr = EnvRunner(plugin)
    for seed, diff in pairs:
        pr.reset(seed=seed, difficulty=diff)
        for pname, actions in pr.current_task.shortcut_probes.items():
            pr.reset(seed=seed, difficulty=diff)
            _, ver = pr.replay(actions)
            assert not ver.passed and ver.score == 0.0, f"Probe {pname} bypassed on seed={seed}, d={diff}"


# ---------------------------------------------------------------------------
# 3. Live Concurrency, Gymnasium Vector, OS Sandbox, and Distributed Touchstone
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _openenv_http_worker(args: tuple[int, str, int, int]) -> list[str]:
    wid, base_url, seed, diff = args
    plugin = EnterpriseToolUsePlugin()
    ref = EnvRunner(plugin)
    ref.reset(seed=seed, difficulty=diff)
    expected_org = f"org_s{seed}"
    hdrs = {"X-Session-Id": f"ent-http-{wid}-{seed}"}
    errs: list[str] = []
    with httpx.Client(base_url=base_url, timeout=20.0) as c:
        r0 = c.post("/reset", json={"seed": seed, "difficulty": diff}, headers=hdrs)
        if r0.status_code != 200 or expected_org not in r0.text:
            errs.append(f"reset failed: {r0.status_code}")
            return errs
        for act in ref.current_task.oracle_actions:
            rs = c.post("/step", json={"action": act.model_dump()}, headers=hdrs)
            if rs.status_code != 200 or expected_org not in rs.text:
                errs.append(f"step failed: {rs.status_code}")
                return errs
        rv = c.post("/verify", headers=hdrs)
        if rv.status_code != 200 or not rv.json().get("passed"):
            errs.append(f"verify failed: {rv.status_code}")
    return errs


def _openenv_mcp_worker(args: tuple[int, str, int, int]) -> list[str]:
    _, base_url, seed, diff = args
    plugin = EnterpriseToolUsePlugin()
    ref = EnvRunner(plugin)
    ref.reset(seed=seed, difficulty=diff)
    errs: list[str] = []
    with httpx.Client(base_url=base_url, timeout=20.0) as c:
        init_r = c.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        )
        if init_r.status_code != 200:
            return [f"mcp init {init_r.status_code}"]
        sid = init_r.headers["Mcp-Session-Id"]
        c.post("/reset", json={"seed": seed, "difficulty": diff}, headers={"X-Session-Id": sid})
        for idx, act in enumerate(ref.current_task.oracle_actions, start=2):
            mr = c.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": act.tool, "arguments": act.arguments}},
                headers={"Mcp-Session-Id": sid},
            )
            if mr.status_code != 200 or mr.json().get("result", {}).get("isError"):
                return [f"mcp step {idx} failed"]
        rv = c.post("/verify", headers={"X-Session-Id": sid})
        if rv.status_code != 200 or not rv.json().get("passed"):
            errs.append("mcp verify failed")
        c.delete("/mcp", headers={"Mcp-Session-Id": sid})
    return errs


def _openenv_ws_worker(args: tuple[int, str, int, int]) -> list[str]:
    _, ws_url, seed, diff = args
    plugin = EnterpriseToolUsePlugin()
    ref = EnvRunner(plugin)
    ref.reset(seed=seed, difficulty=diff)
    expected_org = f"org_s{seed}"
    errs: list[str] = []

    async def _run() -> None:
        async with websockets.connect(ws_url, open_timeout=15, close_timeout=10) as ws:
            await ws.send(json.dumps({"type": "reset", "data": {"seed": seed, "difficulty": diff}}))
            m0 = await ws.recv()
            if expected_org not in m0:
                errs.append("ws reset bleed")
                return
            last = None
            for act in ref.current_task.oracle_actions:
                await ws.send(json.dumps({"type": "step", "data": act.model_dump(), "timeout_s": 10.0}))
                last = json.loads(await ws.recv())
            if not last or not last["data"].get("done") or last["data"].get("reward") != 1.0:
                errs.append(f"ws final mismatch: {last}")
            await ws.send(json.dumps({"type": "close"}))

    asyncio.run(_run())
    return errs


def test_enterprise_live_openenv_http_mcp_ws_concurrency() -> None:
    """Hammer live EnterpriseToolUsePlugin OpenEnv server with 12 concurrent HTTP/MCP/WS clients + malformed traffic."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"
    srv = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import uvicorn; from env_factory import EnterpriseToolUsePlugin, create_openenv_app; "
            f"uvicorn.run(create_openenv_app(EnterpriseToolUsePlugin()), host='127.0.0.1', port={port}, log_level='error')",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Enterprise OpenEnv server failed to start")

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=6) as pool:
            jobs = (
                [pool.apply_async(_openenv_http_worker, ((i, base_url, 6100 + i, (i % 4) + 1),)) for i in range(4)]
                + [pool.apply_async(_openenv_mcp_worker, ((i, base_url, 6200 + i, (i % 4) + 1),)) for i in range(4)]
                + [pool.apply_async(_openenv_ws_worker, ((i, ws_url, 6300 + i, (i % 4) + 1),)) for i in range(4)]
            )
            all_errs = [e for j in jobs for e in j.get(timeout=90)]
        assert all_errs == [], f"Concurrency errors: {all_errs}"

        # Malformed traffic must not cause 500s
        with httpx.Client(base_url=base_url, timeout=10.0) as c:
            for path, body in [("/reset", "bad{{{"), ("/mcp", "bad{{{")]:
                r = c.post(path, content=body, headers={"Content-Type": "application/json"})
                assert r.status_code < 500
            assert c.get("/health").status_code == 200
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5.0)


def _make_enterprise_gym(mode: str, diff: int):
    def _thunk():
        return GymnasiumEnvAdapter(EnterpriseToolUsePlugin(), obs_mode=mode, default_difficulty=diff)

    return _thunk


@pytest.mark.parametrize("obs_mode", ["dict", "text"])
def test_enterprise_gymnasium_check_env_and_async_vector_env(obs_mode: str) -> None:
    """Verify Gymnasium check_env + AsyncVectorEnv across dict and text modes for enterprise_tool_use."""
    plugin = EnterpriseToolUsePlugin()
    single = GymnasiumEnvAdapter(plugin, obs_mode=obs_mode, default_difficulty=2)
    gym_checker.check_env(single, skip_render_check=True)
    single.close()

    vec = gym.vector.AsyncVectorEnv([_make_enterprise_gym(obs_mode, (i % 4) + 1) for i in range(4)])
    try:
        vec.reset(seed=900)
        ref_actions = []
        for i in range(4):
            rr = EnvRunner(plugin)
            rr.reset(seed=900 + i, difficulty=(i % 4) + 1)
            ref_actions.append(list(rr.current_task.oracle_actions))
        max_len = max(len(a) for a in ref_actions)
        done_flags = [False] * 4
        rewards = [0.0] * 4
        for step_i in range(max_len):
            acts = [
                ref_actions[w][step_i].model_dump_json()
                if step_i < len(ref_actions[w])
                else '{"tool":"crm_list_tickets","arguments":{}}'
                for w in range(4)
            ]
            _, rews, terms, truncs, _ = vec.step(acts)
            for w in range(4):
                if not done_flags[w] and (terms[w] or truncs[w]):
                    done_flags[w] = True
                    rewards[w] = float(rews[w])
        assert all(done_flags)
        assert rewards == [1.0, 1.0, 1.0, 1.0]
    finally:
        vec.close()


def test_enterprise_os_sandbox_multi_episode_rollouts() -> None:
    """Verify EnterpriseToolUsePlugin runs cleanly inside OS-level SandboxedEnvRunner across d=1..4."""
    with SandboxedEnvRunner(
        EnterpriseToolUsePlugin(),
        config=SandboxConfig(timeout_s=10.0, cpu_time_limit_s=8, memory_limit_mb=512),
    ) as sr:
        for diff in (1, 2, 3, 4):
            sr.reset(seed=33, difficulty=diff)
            _, ver = sr.replay(sr.current_task.oracle_actions)
            assert ver.passed and ver.score == 1.0
            pname = next(iter(sr.current_task.shortcut_probes.keys()))
            sr.reset(seed=33, difficulty=diff)
            _, ver_p = sr.replay(sr.current_task.shortcut_probes[pname])
            assert not ver_p.passed and ver_p.score == 0.0


def _enterprise_touchstone_worker(args: tuple[int, str]) -> list[str]:
    wid, suite_dir_str = args
    suite_dir = Path(suite_dir_str)
    store = RegressionStore(suite_dir)
    errs: list[str] = []
    run_rec = check_suite(suite_dir, env_version=f"ent-w{wid}", lock_timeout_s=30.0)
    if run_rec.exit_code != 0 or run_rec.outcome != "passed":
        errs.append(f"w={wid} exit={run_rec.exit_code} outcome={run_rec.outcome}")
    store.append_training_session(
        TrainingSessionRecord(
            session_id=f"ent-train-w{wid}",
            suite_id=store.load_suite().suite_id,
            started_at="2026-12-12T00:00:00Z",
            finished_at="2026-12-12T00:00:02Z",
            duration_seconds=2.0,
            gpu_count=1,
            gpu_hours=0.0006,
            adapter_sha256=store.adapter_sha256(),
            gate_run_id=run_rec.run_id,
            gate_outcome=run_rec.outcome,
            gate_exit_code=run_rec.exit_code,
            trained_on_failing_version=False,
            command=["grpo-enterprise"],
            command_exit_code=0,
        )
    )
    return errs


def test_enterprise_distributed_grpo_and_concurrent_touchstone(tmp_path: Path) -> None:
    """Verify EnterpriseToolUsePlugin grader audit, GRPO batch signal, and concurrent Touchstone checks."""
    plugin = EnterpriseToolUsePlugin()

    # Grader audit across all 4 tiers
    audit_rep = audit_plugin_verifier(plugin, seeds=(101,), difficulties=(1, 2, 3, 4))
    assert audit_rep.verdict == "pass"
    assert len(audit_rep.counterexamples) == 0
    assert len(audit_rep.false_negatives) == 0

    # GRPO group signal on enterprise_tool_use
    weak = list(plugin.baseline_policies().values())[0]
    oracle = OracleAgent()
    runner = EnvRunner(plugin)
    for diff in (1, 2, 3, 4):
        runner.reset(seed=404, difficulty=diff)
        traces = [oracle.run_episode(runner)]
        for ri in range(2):
            runner.reset(seed=404, difficulty=diff)
            traces.append(weak.run_episode(runner, rollout_idx=ri))
        pname = sorted(runner.current_task.shortcut_probes.keys())[0]
        runner.reset(seed=404, difficulty=diff)
        traces.append(ShortcutProbeAgent(pname).run_episode(runner))
        grp = GRPOBatchExporter.build_grpo_group(traces)
        assert grp["has_grpo_signal"] is True

    # Concurrent Touchstone checks + training session appends across 3 processes
    suite_dir = tmp_path / "ent_suite"
    store = init_suite(
        suite_dir,
        target_kind="plugin",
        suite_id="enterprise_concurrent_suite",
        title="Enterprise Concurrent Suite",
        plugin_domain="enterprise_tool_use",
        seed=101,
        difficulty=3,
        include_starter_cases=True,
    )
    suite = store.load_suite()
    for c in suite.cases:
        store.record_review(case_id=c.id, decision="approve", reviewer="ci_test", note="approved")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=3) as pool:
        results = pool.map(_enterprise_touchstone_worker, [(w, str(suite_dir)) for w in range(3)])
    assert all(r == [] for r in results), f"Concurrent Touchstone failures: {results}"
    assert len(store.list_training_sessions()) == 3
    assert len(store.list_runs()) == 3
