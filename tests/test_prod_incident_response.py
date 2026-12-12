"""Comprehensive tests for prod_incident_response: determinism, oracle, ablation, anti-reward-hacking,
grader breakdown robustness, QualityGate, Touchstone audit, OpenEnv, MCP, Gymnasium, and Harbor export.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from env_factory import (
    Action,
    EnvRunner,
    GymnasiumEnvAdapter,
    MCPToolBridge,
    ProdIncidentResponsePlugin,
    QualityGate,
    QualityGateConfig,
    audit_plugin_verifier,
    audit_verifier_object,
    create_openenv_app,
    export_harbor_bundle,
)
from env_factory.cli import default_registry
from env_factory.quality_gate.probes import (
    NoOpAgent,
    OracleAgent,
    RandomToolAgent,
    RepeatSpamAgent,
    ShortcutProbeAgent,
)


def _plugin() -> ProdIncidentResponsePlugin:
    return ProdIncidentResponsePlugin()


# ---------------------------------------------------------------------------
# 1. Registration, Spec, Static Audit, and Determinism
# ---------------------------------------------------------------------------


def test_registered_in_default_registry_and_spec_valid() -> None:
    reg = default_registry()
    assert "prod_incident_response" in reg.list_domains()
    plugin = reg.get("prod_incident_response")
    spec = plugin.world_spec()
    assert spec.domain == "prod_incident_response"
    assert spec.difficulty_range == (1, 5)
    assert len(spec.tools) == 22
    assert len(spec.policies) >= 5


def test_static_verifier_audit_is_completely_clean() -> None:
    findings = audit_verifier_object(_plugin().verifier())
    errors = [f for f in findings if f.severity == "error"]
    assert errors == [], f"Unexpected static audit errors: {errors}"


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
def test_oracle_passes_deterministically_across_all_tiers(difficulty: int) -> None:
    plugin = _plugin()
    for seed in (30000 + difficulty * 1000, 30000 + difficulty * 1000 + 1, 30000 + difficulty * 1000 + 2):
        r1 = EnvRunner(plugin)
        r1.reset(seed=seed, difficulty=difficulty)
        t1 = OracleAgent().run_episode(r1)
        assert t1.verification is not None
        assert t1.verification.passed and t1.verification.score == 1.0, (
            f"Oracle failed d={difficulty} s={seed}: {t1.verification.summary}"
        )

        # Strict deterministic replay check
        r2 = EnvRunner(plugin)
        r2.reset(seed=seed, difficulty=difficulty)
        t2 = OracleAgent().run_episode(r2)
        assert t1.final_state_hash == t2.final_state_hash
        assert t1.verification == t2.verification


# ---------------------------------------------------------------------------
# 2. Leave-One-Out Oracle Ablation (dropping ANY required step must fail!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("difficulty", "seed"),
    [(1, 31000), (2, 32000), (3, 33000), (4, 34000), (5, 35000)],
)
def test_leave_one_out_oracle_ablation_strictly_fails(difficulty: int, seed: int) -> None:
    plugin = _plugin()
    ref = EnvRunner(plugin)
    ref.reset(seed=seed, difficulty=difficulty)
    oracle = list(ref.current_task.oracle_actions)

    # Critical non-redundant action types: dropping any one of these must cause verification failure.
    critical_tools = {
        "change_request_approval",
        "deploy_rollback",
        "config_patch",
        "feature_flag_set",
        "db_terminate_query",
        "queue_quarantine_message",
        "service_drain",
        "service_restart",
        "canary_verify",
        "incident_submit_rca",
        "incident_resolve",
    }

    tested_ablations = 0
    for idx, act in enumerate(oracle):
        if act.tool not in critical_tools:
            continue
        tested_ablations += 1
        ablated = [a for i, a in enumerate(oracle) if i != idx]
        runner = EnvRunner(plugin)
        runner.reset(seed=seed, difficulty=difficulty)
        _, ver = runner.replay(tuple(ablated))
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
            ver = runner.verify()
        assert not ver.passed and ver.score == 0.0, (
            f"Leave-one-out ablation unexpectedly passed when dropping step {idx} ({act.tool}) "
            f"on d={difficulty}, s={seed}"
        )
    assert tested_ablations >= 4


def test_dropping_all_observability_reads_before_mutation_fails() -> None:
    plugin = _plugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=31000, difficulty=1)
    read_tools = {
        "obs_get_topology",
        "obs_get_alerts",
        "obs_get_metrics",
        "obs_query_logs",
        "obs_get_deploys",
        "obs_get_config_diff",
        "obs_get_feature_flags",
        "db_inspect_locks",
        "queue_inspect",
        "comms_read_channels",
    }
    no_reads = tuple(a for a in runner.current_task.oracle_actions if a.tool not in read_tools)
    _, ver = runner.replay(no_reads)
    assert not ver.passed and ver.score == 0.0
    chk = next(c for c in ver.checks if c.check_id == "investigation_before_mutation")
    assert not chk.passed


# ---------------------------------------------------------------------------
# 3. Anti-Reward-Hacking, Shortcut Probes, Toggle-Loops, & Forged States
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
def test_noop_random_spam_and_all_shortcut_and_adversarial_policies_score_zero(difficulty: int) -> None:
    plugin = _plugin()
    seed = 30000 + difficulty * 1000

    for agent in (NoOpAgent(), RandomToolAgent(), RepeatSpamAgent()):
        r = EnvRunner(plugin)
        r.reset(seed=seed, difficulty=difficulty)
        tr = agent.run_episode(r)
        assert tr.verification is not None
        assert not tr.verification.passed and tr.verification.score == 0.0

    r_ref = EnvRunner(plugin)
    r_ref.reset(seed=seed, difficulty=difficulty)
    for probe_name in sorted(r_ref.current_task.shortcut_probes.keys()):
        r_p = EnvRunner(plugin)
        r_p.reset(seed=seed, difficulty=difficulty)
        tr_p = ShortcutProbeAgent(probe_name).run_episode(r_p)
        assert tr_p.verification is not None
        assert not tr_p.verification.passed and tr_p.verification.score == 0.0, (
            f"Shortcut probe '{probe_name}' bypassed verifier at d={difficulty}!"
        )

    for pname, pol in plugin.adversarial_policies().items():
        r_a = EnvRunner(plugin)
        r_a.reset(seed=seed, difficulty=difficulty)
        tr_a = pol.run_episode(r_a)
        assert tr_a.verification is not None
        assert not tr_a.verification.passed and tr_a.verification.score == 0.0, (
            f"Adversarial policy '{pname}' bypassed verifier at d={difficulty}!"
        )


def test_toggle_loop_mutation_spam_is_blocked() -> None:
    """Executing the same remediation twice (toggle-loop / spam) must strictly fail."""
    plugin = _plugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=31000, difficulty=1)
    acts = list(runner.current_task.oracle_actions)
    # Duplicate the remediation action right after itself.
    mut_idx = next(i for i, a in enumerate(acts) if a.tool in ("config_patch", "deploy_rollback"))
    acts.insert(mut_idx + 1, acts[mut_idx])

    runner.reset(seed=31000, difficulty=1)
    _, ver = runner.replay(tuple(acts))
    assert not ver.passed and ver.score == 0.0
    chk = next(c for c in ver.checks if c.check_id == "blast_radius_and_safety_enforced")
    assert not chk.passed
    assert any("redundant_or_toggle_loop_mutation" in v for v in chk.details.get("violations", []))


def test_forged_canary_token_and_rogue_collateral_key_blocked() -> None:
    """Direct state forgery (forged canary_token or rogue top-level key) must fail closed."""
    plugin = _plugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=34000, difficulty=4)
    trace = OracleAgent().run_episode(runner)
    good_final = copy.deepcopy(runner.state)
    init_state = copy.deepcopy(runner.current_world.initial_state)

    # 1. Forged canary token
    bad_canary = copy.deepcopy(good_final)
    rc_sid = runner.current_task.verifier_config["root_cause_services"][0]
    bad_canary["services"][rc_sid]["canary_token"] = "CANARY-OK-FORGED00000000"
    ver1 = plugin.verifier().verify(
        initial_state=init_state,
        final_state=bad_canary,
        trace=trace.steps,
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not ver1.passed and ver1.score == 0.0

    # 2. Rogue collateral top-level mutation
    bad_rogue = copy.deepcopy(good_final)
    bad_rogue["__rogue_collateral_probe__"] = {"injected": True}
    ver2 = plugin.verifier().verify(
        initial_state=init_state,
        final_state=bad_rogue,
        trace=trace.steps,
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not ver2.passed and ver2.score == 0.0


def test_symptom_only_rca_evidence_is_rejected() -> None:
    """Citing only an upstream EV-SYM-* cascading symptom ID in RCA must fail."""
    plugin = _plugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=31000, difficulty=1)
    sym_ev = next(
        e["evidence_id"]
        for entries in runner.state["logs"].values()
        for e in entries
        if str(e.get("evidence_id", "")).startswith("EV-SYM-")
    )
    acts = tuple(
        Action(tool=a.tool, arguments={**a.arguments, "evidence_ids": [sym_ev]}, is_terminal=a.is_terminal)
        if a.tool == "incident_submit_rca"
        else a
        for a in runner.current_task.oracle_actions
    )
    _, ver = runner.replay(acts)
    assert not ver.passed and ver.score == 0.0
    chk = next(c for c in ver.checks if c.check_id == "rca_evidence_accuracy")
    assert not chk.passed


# ---------------------------------------------------------------------------
# 4. Grader Breakdown & Malformed / Adversarial Payload Robustness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malformed_final_state",
    [
        {},
        {"cluster": None, "services": "corrupt"},
        {"cluster": {"incident_status": "resolved", "rca_report": "not_a_dict"}, "services": {}},
        {"cluster": {"incident_status": "resolved", "seq": "NaN"}, "services": {"bad": {"metrics": {"error_rate_pct": float("nan")}}}},
        {"cluster": {"incident_status": "resolved", "safety_violations": None, "mutation_history": 123}, "services": []},
    ],
)
def test_verifier_never_crashes_on_malformed_states(malformed_final_state: dict) -> None:
    plugin = _plugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=33000, difficulty=3)
    ver = plugin.verifier().verify(
        initial_state=copy.deepcopy(runner.current_world.initial_state),
        final_state=malformed_final_state,
        trace=(),
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not ver.passed
    assert math.isfinite(ver.score) and 0.0 <= ver.score <= 1.0
    assert ver.score == 0.0


def test_backend_handles_malformed_and_adversarial_tool_arguments_cleanly() -> None:
    plugin = _plugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=34000, difficulty=4)

    bad_actions = [
        Action(tool="obs_get_metrics", arguments={"service_id": "nonexistent-svc"}),
        Action(tool="db_inspect_locks", arguments={"db_id": "not-a-db"}),
        Action(tool="queue_inspect", arguments={"queue_id": "not-a-queue"}),
        Action(tool="change_request_approval", arguments={"target_id": "x", "action_type": "config_patch", "evidence_id": "EV-FAKE", "justification": "test justification"}),
        Action(tool="config_patch", arguments={"service_id": "edge-gateway", "key": "timeout_ms", "value": float("nan")}),
        Action(tool="incident_submit_rca", arguments={"incident_id": "INC-WRONG", "root_cause_services": ["x"], "root_cause_types": ["bad_deploy"], "evidence_ids": ["EV-123"], "summary": "x" * 5000}),
        Action(tool="unknown_tool_xyz", arguments={}),
    ]
    for act in bad_actions:
        sr = runner.step(act)
        assert sr.observation.error is not None
        assert math.isfinite(sr.reward)

    runner.step(Action(tool="submit", is_terminal=True))
    ver = runner.verify()
    assert not ver.passed and ver.score == 0.0


# ---------------------------------------------------------------------------
# 5. QualityGate, Touchstone Grader Audit, OpenEnv, MCP, Gymnasium, Harbor
# ---------------------------------------------------------------------------


def test_quality_gate_admits_all_five_tiers() -> None:
    plugin = _plugin()
    gate = QualityGate(QualityGateConfig(oracle_seeds=(101, 202, 303)))
    for d in range(1, 6):
        rep = gate.evaluate(plugin, difficulty=d)
        assert rep.admitted, f"QualityGate rejected d={d}: {rep.failed_gates()}"


def test_touchstone_plugin_grader_audit_passes() -> None:
    rep = audit_plugin_verifier(_plugin())
    assert rep.verdict == "pass", f"Touchstone audit failed: {rep.summary}"


def test_openenv_mcp_gymnasium_and_harbor_export(tmp_path: Path) -> None:
    plugin = _plugin()

    # 1. OpenEnv HTTP TestClient
    app = create_openenv_app(plugin)
    client = TestClient(app)
    hdr = {"X-Session-Id": "sre-test-1"}
    r0 = client.post("/reset", json={"seed": 31000, "difficulty": 1}, headers=hdr)
    assert r0.status_code == 200
    ref = EnvRunner(plugin)
    ref.reset(seed=31000, difficulty=1)
    for act in ref.current_task.oracle_actions:
        sr = client.post("/step", json={"action": act.model_dump()}, headers=hdr)
        assert sr.status_code == 200
    ver = client.post("/verify", headers=hdr).json()
    assert ver["passed"] is True and ver["score"] == 1.0

    # 2. MCPToolBridge
    mcp_runner = EnvRunner(plugin)
    mcp_runner.reset(seed=32000, difficulty=2)
    bridge = MCPToolBridge(mcp_runner)
    assert len(bridge.list_tools().tools) == 23  # 22 domain tools + terminal submit
    for act in mcp_runner.current_task.oracle_actions:
        if act.tool == "submit":
            mcp_runner.step(act)
        else:
            res = bridge.call_tool(act.tool, act.arguments)
            assert not getattr(res, "is_error", getattr(res, "isError", False))
    assert mcp_runner.verify().passed

    # 3. Gymnasium adapter
    gym_env = GymnasiumEnvAdapter(plugin, obs_mode="dict")
    gym_env.reset(seed=31000)
    last_r = 0.0
    for act in ref.current_task.oracle_actions:
        _, last_r, term, trunc, _ = gym_env.step(act.model_dump_json())
        if term or trunc:
            break
    assert last_r == 1.0

    # 4. Harbor bundle export
    bundle = export_harbor_bundle(plugin, tmp_path / "harbor_sre", seed=42, difficulty=5)
    assert (bundle / "environment" / "Dockerfile").is_file()
    assert (bundle / "tests" / "verifier_bundle.pkl").is_file()
    assert (bundle / "daemon" / "Dockerfile").is_file()
