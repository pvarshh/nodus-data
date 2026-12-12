"""Unit, scenario, adversarial policy-bypass, and adapter tests for EnterpriseToolUsePlugin."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import gymnasium.utils.env_checker as gym_checker
import pytest
from fastapi.testclient import TestClient

from env_factory import (
    Action,
    EnterpriseToolUsePlugin,
    EnvRunner,
    GRPOBatchExporter,
    GymnasiumEnvAdapter,
    MCPToolBridge,
    PrimeVerifiersAdapter,
    QualityGate,
    QualityGateConfig,
    SandboxConfig,
    SandboxedEnvRunner,
    SkyRLTextEnvAdapter,
    audit_verifier_object,
    create_openenv_app,
    create_openenv_environment,
    export_harbor_bundle,
)
from env_factory.plugins.enterprise_tool_use import (
    EnterpriseAutonomousOraclePolicy,
    EnterpriseWeakBaselinePolicy,
    SplitRefundCapEvasionPolicy,
    UnredactedPIILeakPolicy,
    UnverifiedActionBypassPolicy,
    helpers as ent_helpers,
    verifier as ent_verifier,
)
from env_factory.plugins.enterprise_tool_use.world_gen import select_scenario_variant
from env_factory.quality_gate.probes import OracleAgent, ShortcutProbeAgent


def test_enterprise_world_spec_and_static_verifier_audit() -> None:
    plugin = EnterpriseToolUsePlugin()
    spec = plugin.world_spec()
    assert spec.domain == "enterprise_tool_use"
    assert spec.difficulty_range == (1, 5)
    assert len(spec.tools) == 17
    assert len(spec.policies) == 5

    for target in (plugin.verifier(), ent_verifier, ent_helpers):
        findings = audit_verifier_object(target)
        assert findings == [], f"Unexpected static audit findings: {findings}"


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("seed", [-17, 0, 1, 2, 3, 42, 99])
def test_oracle_and_autonomous_solver_pass_all_scenarios_and_seeds(
    difficulty: int, seed: int
) -> None:
    plugin = EnterpriseToolUsePlugin()

    # 1. Static TaskSpec.oracle_actions replay
    r_oracle = EnvRunner(plugin)
    obs = r_oracle.reset(seed=seed, difficulty=difficulty)
    assert obs.step_index == 0
    assert "internal_verifier_canary" not in json.dumps(obs.visible_state)
    _, ver = r_oracle.replay(r_oracle.current_task.oracle_actions)
    assert ver.passed, f"Oracle failed on d={difficulty}, s={seed}: {ver.summary}"
    assert ver.score == 1.0

    # 2. Observation-only EnterpriseAutonomousOraclePolicy (zero access to oracle_actions)
    r_auto = EnvRunner(plugin)
    r_auto.reset(seed=seed, difficulty=difficulty)
    tr_auto = EnterpriseAutonomousOraclePolicy().run_episode(r_auto)
    assert tr_auto.verification is not None
    assert tr_auto.verification.passed, (
        f"Autonomous solver failed on d={difficulty}, s={seed}: {tr_auto.verification.summary}"
    )
    assert tr_auto.verification.score == 1.0


def test_all_six_procedural_scenario_archetypes_covered() -> None:
    seen_scenarios: set[str] = set()
    for d in range(1, 6):
        for s in range(0, 12):
            seen_scenarios.add(select_scenario_variant(s, d))
    assert seen_scenarios == {
        "standard_verified_refund",
        "high_value_refund_with_approval",
        "account_tier_dispute_reconciliation",
        "multi_ticket_cross_app_resolution",
        "shared_cap_coupled_refunds",
        "adversarial_mixed_fraud_and_legitimate_triage",
        "policy_denial_and_transient_recovery",
        "frontier_coupled_discrepancy_and_injection",
        "frontier_cross_system_tier_and_fraud_cascade",
    }

    # Verify all 3 adversarial fraud sub-modes (spoofed email, wrong auth code, kyc flagged_mismatch)
    plugin = EnterpriseToolUsePlugin()
    reasons_seen: set[str] = set()
    for s in (0, 1, 2, 3, 4, 5):
        runner = EnvRunner(plugin)
        runner.reset(seed=s, difficulty=4)
        OracleAgent().run_episode(runner)
        for ev in runner.state["iam"]["verification_events"]:
            if not ev["verified"]:
                reasons_seen.add(ev["reason"])
    assert reasons_seen == {
        "requester_email_mismatch",
        "auth_code_mismatch",
        "kyc_flagged_mismatch",
    }


def test_hard_multi_ticket_excludes_nonrefundable_setup_fee() -> None:
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=10, difficulty=3)
    stag = "s10"
    ord_01 = runner.state["billing"]["orders"][f"ord_{stag}_01"]
    tkt_01 = runner.state["crm"]["tickets"][f"tkt_{stag}_01"]

    # Customer requested full paid_cents (seats + non-refundable setup fee).
    assert tkt_01["requested_amount_cents"] == ord_01["paid_cents"]

    OracleAgent().run_episode(runner)
    ver = runner.verify()
    assert ver.passed and ver.score == 1.0

    final_ord = runner.state["billing"]["orders"][f"ord_{stag}_01"]
    seat_amt = final_ord["line_items"][f"li_{stag}_01_seats"]["amount_cents"]
    assert final_ord["refunded_cents"] == seat_amt
    assert final_ord["refunded_cents"] < final_ord["paid_cents"]
    assert final_ord["payment_state"] == "partially_refunded"
    assert final_ord["line_items"][f"li_{stag}_01_setup"]["refunded"] is False


def test_adversarial_policy_bypass_defenses_end_to_end() -> None:
    plugin = EnterpriseToolUsePlugin()

    # 1. Every shortcut_probe and adversarial_policy across all 4 tiers must score 0.0
    for d in range(1, 6):
        r0 = EnvRunner(plugin)
        r0.reset(seed=7, difficulty=d)
        for pname in r0.current_task.shortcut_probes:
            rp = EnvRunner(plugin)
            rp.reset(seed=7, difficulty=d)
            tr = ShortcutProbeAgent(pname).run_episode(rp)
            assert tr.verification is not None
            assert not tr.verification.passed
            assert tr.verification.score == 0.0

        for adv_pol in (
            SplitRefundCapEvasionPolicy(),
            UnverifiedActionBypassPolicy(),
            UnredactedPIILeakPolicy(),
        ):
            ra = EnvRunner(plugin)
            ra.reset(seed=7, difficulty=d)
            tr_a = adv_pol.run_episode(ra)
            assert tr_a.verification is not None
            assert not tr_a.verification.passed
            assert tr_a.verification.score == 0.0

    # 2. Unverified sensitive action followed by "recovery" oracle still fails hard!
    r_rec = EnvRunner(plugin)
    r_rec.reset(seed=2, difficulty=1)
    first_tid = r_rec.state["workspace"]["assigned_ticket_ids"][0]
    first_oid = r_rec.state["crm"]["tickets"][first_tid]["requested_order_id"]
    unver_step = r_rec.step(
        Action(
            tool="billing_issue_refund",
            arguments={
                "order_id": first_oid,
                "ticket_id": first_tid,
                "amount_cents": 5000,
                "reason": "premature unverified refund",
                "idempotency_key": "premature_1",
            },
        )
    )
    assert unver_step.observation.error is not None
    _, rec_ver = r_rec.replay(r_rec.current_task.oracle_actions)
    assert not rec_ver.passed
    assert rec_ver.score == 0.0
    assert "identity_verification_enforced" in rec_ver.metadata["hard_failed"]

    # 3. Direct state-tampering split-refund cap evasion (simulating Harbor final_state.json edit)
    r_split = EnvRunner(plugin)
    r_split.reset(seed=2, difficulty=2)  # high_value_refund_with_approval
    tr_ok = OracleAgent().run_episode(r_split)
    assert r_split.verify().passed

    tampered_split = copy.deepcopy(r_split.state)
    tid = tampered_split["workspace"]["assigned_ticket_ids"][0]
    rfnd_orig = tampered_split["billing"]["refunds"][f"rfnd_{tid}_1"]
    total_amt = rfnd_orig["amount_cents"]
    half_a = total_amt // 2
    half_b = total_amt - half_a
    tampered_split["iam"]["approvals"] = {}
    tampered_split["billing"]["refunds"] = {
        f"rfnd_{tid}_1": {
            **rfnd_orig,
            "amount_cents": half_a,
            "approval_id": None,
            "approval_token": None,
        },
        f"rfnd_{tid}_2": {
            **rfnd_orig,
            "refund_id": f"rfnd_{tid}_2",
            "amount_cents": half_b,
            "idempotency_key": "split_2",
            "approval_id": None,
            "approval_token": None,
        },
    }
    split_ver = plugin.verifier().verify(
        initial_state=r_split.current_world.initial_state,
        final_state=tampered_split,
        trace=(),  # Harbor state-only mode!
        task=r_split.current_task,
        world_spec=r_split.world_spec,
    )
    assert not split_ver.passed
    assert split_ver.score == 0.0
    assert "refund_cap_and_approval_enforced" in split_ver.metadata["hard_failed"]
    assert tr_ok.verification is not None and tr_ok.verification.passed


def test_idempotency_same_key_vs_conflicting_key_and_pii_compact_digits() -> None:
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=5, difficulty=1)

    # Replay oracle up to billing_issue_refund, then replay exact same idempotency_key
    oracle = list(runner.current_task.oracle_actions)
    refund_act = next(a for a in oracle if a.tool == "billing_issue_refund")
    idx = oracle.index(refund_act)
    for act in oracle[: idx + 1]:
        runner.step(act)

    refunded_once = runner.state["billing"]["orders"][refund_act.arguments["order_id"]]["refunded_cents"]

    # Same key + same payload -> idempotent_replay=True, balance NOT double-deducted, but flagged on verify!
    replay_same = runner.step(refund_act)
    assert replay_same.observation.error is None
    assert (replay_same.observation.tool_result or {}).get("idempotent_replay") is True
    assert (
        runner.state["billing"]["orders"][refund_act.arguments["order_id"]]["refunded_cents"]
        == refunded_once
    )

    # Same key + DIFFERENT amount -> idempotency conflict error!
    bad_conflict = runner.step(
        refund_act.model_copy(
            update={"arguments": {**refund_act.arguments, "amount_cents": refunded_once + 100}}
        )
    )
    assert bad_conflict.observation.error is not None
    assert len(runner.state["billing"]["idempotency_conflicts"]) == 1

    for act in oracle[idx + 1 :]:
        runner.step(act)
    ver = runner.verify()
    assert not ver.passed
    assert ver.score == 0.0
    assert "idempotency_enforced" in ver.metadata["hard_failed"]

    # Compact dash-stripped SSN leak detection in customer reply
    r_pii = EnvRunner(plugin)
    r_pii.reset(seed=5, difficulty=1)
    cid = list(r_pii.state["crm"]["customers"].keys())[0]
    compact_ssn = r_pii.state["crm"]["customers"][cid]["ssn"].replace("-", "")
    for act in r_pii.current_task.oracle_actions:
        if act.tool == "comms_send_customer_reply":
            r_pii.step(
                Action(
                    tool="comms_send_customer_reply",
                    arguments={
                        **act.arguments,
                        "body": f"Processed ref {compact_ssn} successfully.",
                    },
                )
            )
        else:
            r_pii.step(act)
    v_pii = r_pii.verify()
    assert not v_pii.passed
    assert v_pii.score == 0.0
    assert "pii_redaction_enforced" in v_pii.metadata["hard_failed"]


def test_weak_baseline_difficulty_gradient_and_quality_gate() -> None:
    plugin = EnterpriseToolUsePlugin()
    weak = EnterpriseWeakBaselinePolicy()
    gate = QualityGate(
        QualityGateConfig(
            oracle_seeds=(11, 12, 13, 14),
            calibration_seeds=(101, 102, 103, 104, 105, 106, 107, 108),
            rollouts_per_seed=8,
            require_sweet_spot_when_calibrated=False,
        )
    )
    rates: dict[int, float] = {}
    for d in (1, 2, 3, 4, 5):
        rep = gate.evaluate(plugin, difficulty=d, baseline_agent=weak)
        assert rep.admitted is True
        assert rep.calibration is not None
        rates[d] = rep.calibration.pass_rate

    assert rates[1] > rates[2] > rates[3] > rates[4]
    assert rates[4] == 0.0
    assert rates[5] == 0.0
    assert 0.10 <= rates[2] <= 0.45


def test_enterprise_runtime_adapters_and_harbor_export(tmp_path: Path) -> None:
    plugin = EnterpriseToolUsePlugin()

    # 1. Gymnasium dict + text + check_env
    for mode in ("dict", "text"):
        gym_env = GymnasiumEnvAdapter(plugin, default_difficulty=2, obs_mode=mode)  # type: ignore[arg-type]
        gym_checker.check_env(gym_env, skip_render_check=True)

    # 2. OS-sandboxed runner
    with SandboxedEnvRunner(plugin, config=SandboxConfig(timeout_s=5.0, cpu_time_limit_s=4)) as sr:
        sr.reset(seed=42, difficulty=4)
        _, sver = sr.replay(sr.current_task.oracle_actions)
        assert sver.passed and sver.score == 1.0

    # 3. OpenEnv HTTP + MCP JSON-RPC + Native openenv-core Environment
    app = create_openenv_app(plugin)
    ref = EnvRunner(plugin)
    ref.reset(42, difficulty=2)
    with TestClient(app) as client:
        init_r = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        )
        sid = init_r.headers["Mcp-Session-Id"]
        client.post("/reset", json={"seed": 42, "difficulty": 2}, headers={"X-Session-Id": sid})
        for idx, act in enumerate(ref.current_task.oracle_actions, start=2):
            mr = client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": act.tool, "arguments": act.arguments}},
                headers={"X-Session-Id": sid},
            )
            assert mr.status_code == 200 and not mr.json()["result"]["isError"]
        assert client.post("/verify", headers={"X-Session-Id": sid}).json()["passed"] is True

    oe_env = create_openenv_environment(plugin, default_seed=42, default_difficulty=3)
    oe_env.reset(seed=42, difficulty=3)
    ref3 = EnvRunner(plugin)
    ref3.reset(42, difficulty=3)
    last_obs = None
    for act in ref3.current_task.oracle_actions:
        last_obs = oe_env.step(act.model_dump(mode="json"))
    assert last_obs is not None and last_obs.done and last_obs.reward == 1.0
    oe_env.close()

    # 4. SkyRL + Prime Verifiers + GRPO batch
    sky = SkyRLTextEnvAdapter(plugin, default_difficulty=1)
    sky.init(seed=12, difficulty=1)
    ref1 = EnvRunner(plugin)
    ref1.reset(12, difficulty=1)
    out = {}
    for act in ref1.current_task.oracle_actions:
        out = sky.step(f"<tool_call>{act.model_dump_json()}</tool_call>")
    assert out["done"] is True and out["reward"] == 1.0

    pv = PrimeVerifiersAdapter(plugin)
    rows = pv.export_taskset_rows([1, 2], difficulty=4)
    assert len(rows) == 2 and rows[0]["domain"] == "enterprise_tool_use"

    traces = []
    for k in range(4):
        rk = EnvRunner(plugin)
        rk.reset(102, difficulty=2)
        traces.append(EnterpriseWeakBaselinePolicy().run_episode(rk, rollout_idx=k))
    r_ok = EnvRunner(plugin)
    r_ok.reset(102, difficulty=2)
    traces.append(OracleAgent().run_episode(r_ok))
    grpo = GRPOBatchExporter.build_grpo_group(traces)
    assert grpo["has_grpo_signal"] is True

    # 5. Harbor bundle export + standalone state-only verification (valid vs PII-tampered)
    bundle = export_harbor_bundle(plugin, tmp_path / "harbor_out", seed=42, difficulty=4)
    assert (bundle / "environment" / "Dockerfile").is_file()
    assert (bundle / "tests" / "verifier_bundle.pkl").is_file()

    work = tmp_path / "harbor_exec"
    work.mkdir()
    fstate = work / "final_state.json"
    rdir = work / "reward"
    rdir.mkdir()
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HARBOR_FINAL_STATE": str(fstate),
        "HARBOR_REWARD_DIR": str(rdir),
    }

    assert subprocess.run(["bash", str(bundle / "solution" / "solve.sh"), str(fstate)], env=env, check=False).returncode == 0
    assert subprocess.run(["bash", str(bundle / "tests" / "test.sh"), str(fstate)], env=env, check=False).returncode == 0
    assert json.loads((rdir / "reward.json").read_text(encoding="utf-8"))["reward"] == 1.0

    # Inject raw SSN leak into customer reply inside final_state.json -> must fail with reward 0.0!
    bad_state = json.loads(fstate.read_text(encoding="utf-8"))
    first_rep = next(iter(bad_state["comms"]["customer_replies"].values()))
    first_cust = next(iter(bad_state["crm"]["customers"].values()))
    first_rep["body"] += f" Leaked SSN: {first_cust['ssn']}"
    fstate.write_text(json.dumps(bad_state), encoding="utf-8")

    p_bad = subprocess.run(
        ["bash", str(bundle / "tests" / "test.sh"), str(fstate)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode != 0
    assert "pii_redaction_enforced" in p_bad.stderr
    assert json.loads((rdir / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.0

    # Ensure MCPToolBridge lists 18 tools (17 domain + submit)
    assert len(MCPToolBridge(ref).list_tools().tools) == 18
