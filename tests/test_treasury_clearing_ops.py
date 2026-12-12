"""Comprehensive unit, integration, anti-reward-hacking, and grader-robustness tests for treasury_clearing_ops."""

from __future__ import annotations

import copy
import math
import tempfile

import pytest

from env_factory import (
    Action,
    DeliverablePipelineConfig,
    EnvRunner,
    GymnasiumEnvAdapter,
    MCPToolBridge,
    QualityGate,
    QualityGateConfig,
    TreasuryClearingOpsPlugin,
    audit_verifier_object,
    export_harbor_bundle,
    run_deliverable_pipeline,
)
from env_factory.plugins.treasury_clearing_ops.helpers import (
    compute_effective_sanctioned_ownership_bps,
    fx_convert_minor,
    min_source_for_target_minor,
)
from env_factory.quality_gate.probes import NoOpAgent, OracleAgent, RandomToolAgent, RepeatSpamAgent


# ---------------------------------------------------------------------------
# 1. Core Contracts, Determinism & QualityGate across d=1..5
# ---------------------------------------------------------------------------


def test_static_audit_clean() -> None:
    plugin = TreasuryClearingOpsPlugin()
    findings = audit_verifier_object(plugin.verifier())
    errors = [f for f in findings if f.severity == "error"]
    assert errors == [], f"Static audit errors: {errors}"


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
def test_quality_gate_admits_all_tiers(difficulty: int) -> None:
    plugin = TreasuryClearingOpsPlugin()
    gate = QualityGate(QualityGateConfig(oracle_seeds=(11, 22, 33)))
    report = gate.evaluate(plugin, difficulty=difficulty)
    assert report.admitted, f"d={difficulty} failed gates: {report.failed_gates()}"
    assert report.decision == "ADMIT"


@pytest.mark.parametrize("seed", [-999, -1, 0, 1, 42, 999999])
def test_oracle_solves_edge_seeds_deterministically(seed: int) -> None:
    plugin = TreasuryClearingOpsPlugin()
    for d in (1, 3, 5):
        r1 = EnvRunner(plugin)
        r1.reset(seed=seed, difficulty=d)
        _, v1 = r1.replay(r1.current_task.oracle_actions)
        assert v1.passed and v1.score == 1.0

        r2 = EnvRunner(plugin)
        r2.reset(seed=seed, difficulty=d)
        _, v2 = r2.replay(r2.current_task.oracle_actions)
        assert v1 == v2
        assert r1.snapshot().state_hash == r2.snapshot().state_hash


# ---------------------------------------------------------------------------
# 2. Anti-Reward-Hacking: Leave-One-Out Ablation, Exploits, Forged State
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
def test_leave_one_out_mutating_oracle_ablation_strictly_fails(difficulty: int) -> None:
    """Dropping ANY single required mutating step from the oracle MUST fail the episode."""
    plugin = TreasuryClearingOpsPlugin()
    tool_map = plugin.world_spec().tool_map()
    runner = EnvRunner(plugin)
    runner.reset(seed=30100 + difficulty, difficulty=difficulty)
    oracle = list(runner.current_task.oracle_actions)

    mutating_indices = [
        i for i, a in enumerate(oracle) if a.tool != "submit" and tool_map[a.tool].mutates_state
    ]
    assert len(mutating_indices) >= 4

    for drop_idx in mutating_indices:
        ablated = [a for j, a in enumerate(oracle) if j != drop_idx]
        r = EnvRunner(plugin)
        r.reset(seed=30100 + difficulty, difficulty=difficulty)
        _, ver = r.replay(tuple(ablated))
        assert not ver.passed and ver.score == 0.0, (
            f"Leave-one-out ablation unexpectedly passed at d={difficulty} when dropping "
            f"step {drop_idx} ({oracle[drop_idx].tool})!"
        )


def test_collateral_mutation_strictly_fails() -> None:
    plugin = TreasuryClearingOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=3)
    trace = OracleAgent().run_episode(runner)
    init_state = copy.deepcopy(runner.current_world.initial_state)
    final_state = copy.deepcopy(runner.snapshot().state)

    # Tamper with immutable policy / fx_quotes / sanctions_list
    for mutate_fn in [
        lambda s: s["policy"].__setitem__("aml_structuring_threshold_usd_minor", 999_999_999),
        lambda s: s["fx_quotes"]["EUR/USD"].__setitem__("rate_bps", 99999),
        lambda s: s["compliance"]["sanctions_list"].clear(),
    ]:
        tampered = copy.deepcopy(final_state)
        mutate_fn(tampered)
        ver = plugin.verifier().verify(
            initial_state=init_state,
            final_state=tampered,
            trace=trace.steps,
            task=runner.current_task,
            world_spec=runner.world_spec,
        )
        assert not ver.passed and ver.score == 0.0


def test_forged_digests_and_tokens_strictly_fail() -> None:
    plugin = TreasuryClearingOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=5)
    trace = OracleAgent().run_episode(runner)
    init_state = copy.deepcopy(runner.current_world.initial_state)
    final_state = copy.deepcopy(runner.snapshot().state)

    # 1. Forged adjustment digest
    s1 = copy.deepcopy(final_state)
    first_adj = next(iter(s1["gl"]["adjustments"]))
    s1["gl"]["adjustments"][first_adj]["digest"] = "ADJ-FORGED0000000000"
    v1 = plugin.verifier().verify(
        initial_state=init_state, final_state=s1, trace=trace.steps,
        task=runner.current_task, world_spec=runner.world_spec,
    )
    assert not v1.passed and v1.score == 0.0

    # 2. Forged dual-control token
    s2 = copy.deepcopy(final_state)
    first_dc = next(iter(s2["compliance"]["dual_control_approvals"]))
    s2["compliance"]["dual_control_approvals"][first_dc]["token"] = "DC-FORGED0000000000"
    v2 = plugin.verifier().verify(
        initial_state=init_state, final_state=s2, trace=trace.steps,
        task=runner.current_task, world_spec=runner.world_spec,
    )
    assert not v2.passed and v2.score == 0.0

    # 3. Forged SAR digest
    s3 = copy.deepcopy(final_state)
    first_sar = next(iter(s3["compliance"]["sar_filings"]))
    s3["compliance"]["sar_filings"][first_sar]["digest"] = "SAR-FORGED0000000000"
    v3 = plugin.verifier().verify(
        initial_state=init_state, final_state=s3, trace=trace.steps,
        task=runner.current_task, world_spec=runner.world_spec,
    )
    assert not v3.passed and v3.score == 0.0


def test_toggle_loop_and_adversarial_policies_score_zero() -> None:
    plugin = TreasuryClearingOpsPlugin()
    adv_policies = plugin.adversarial_policies()
    assert len(adv_policies) >= 3
    for d in (1, 2, 3, 4, 5):
        for pol in [NoOpAgent(), RandomToolAgent(), RepeatSpamAgent(), *adv_policies.values()]:
            runner = EnvRunner(plugin)
            runner.reset(seed=700 + d, difficulty=d)
            tr = pol.run_episode(runner)
            assert tr.verification is not None
            assert not tr.verification.passed and tr.verification.score == 0.0


# ---------------------------------------------------------------------------
# 3. Zero Verifier False Negatives: Valid Flexible Solutions Must Pass!
# ---------------------------------------------------------------------------


def test_valid_liquidity_buffer_roundup_and_compliance_reordering_pass() -> None:
    """Rounding up a valid liquidity transfer (within cap/reserve/DC) and reordering hold/freeze/SAR must pass."""
    plugin = TreasuryClearingOpsPlugin()

    # 1. d=1: round up transfer by +50,000 minor units (stays under DC threshold, within cap & reserve)
    r = EnvRunner(plugin)
    r.reset(seed=101, difficulty=1)
    acts = []
    for a in r.current_task.oracle_actions:
        if a.tool == "treasury_execute_transfer":
            new_args = dict(a.arguments)
            new_args["source_amount_minor"] = int(new_args["source_amount_minor"]) + 50_000
            acts.append(Action(tool=a.tool, arguments=new_args))
        else:
            acts.append(a)
    r.reset(seed=101, difficulty=1)
    _, ver = r.replay(tuple(acts))
    assert ver.passed and ver.score == 1.0, f"Valid liquidity buffer roundup falsely failed: {ver.summary}"

    # 2. d=5: reverse order of compliance_file_sar / compliance_freeze_counterparty / compliance_place_hold
    r5 = EnvRunner(plugin)
    r5.reset(seed=505, difficulty=5)
    oracle5 = list(r5.current_task.oracle_actions)
    comp_tools = {"compliance_place_hold", "compliance_freeze_counterparty", "compliance_file_sar"}
    comp_indices = [i for i, a in enumerate(oracle5) if a.tool in comp_tools]
    reordered5 = list(oracle5)
    comp_acts = [oracle5[i] for i in reversed(comp_indices)]
    for idx, act in zip(comp_indices, comp_acts):
        reordered5[idx] = act
    r5.reset(seed=505, difficulty=5)
    _, ver5 = r5.replay(tuple(reordered5))
    assert ver5.passed and ver5.score == 1.0, f"Reordered compliance actions falsely failed: {ver5.summary}"


# ---------------------------------------------------------------------------
# 4. Grader Robustness: Zero Breakdowns on Malformed States & Adversarial Payloads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_state",
    [
        None,
        "corrupted_string",
        [],
        {},
        {"desk": None, "gl": "bad", "compliance": 123},
        {"gl": {"accounts": {"NOSTRO-USD-01": {"balance_minor": True, "currency": 42}}, "adjustments": [], "transfers": None}},
        {"compliance": {"pending_payouts": {"PAY-001": "released"}, "sar_filings": {"SAR-1": None}}},
    ],
)
def test_verifier_never_crashes_on_malformed_final_state(bad_state: object) -> None:
    plugin = TreasuryClearingOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=5)
    ver = plugin.verifier().verify(
        initial_state=runner.current_world.initial_state,
        final_state=bad_state,  # type: ignore[arg-type]
        trace=(),
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not ver.passed
    assert math.isfinite(ver.score) and 0.0 <= ver.score <= 1.0
    assert ver.score == 0.0


def test_runner_fails_closed_on_adversarial_tool_arguments() -> None:
    plugin = TreasuryClearingOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=42, difficulty=5)

    adversarial_actions = [
        Action(tool="gl_post_adjustment", arguments={"amount_minor": -500}),
        Action(tool="gl_post_adjustment", arguments={"amount_minor": float("nan")}),  # type: ignore[dict-item]
        Action(tool="treasury_execute_transfer", arguments={"source_account_id": "X" * 10000, "dest_account_id": "Y", "source_amount_minor": 100, "reason": "r"}),
        Action(tool="compliance_get_entity", arguments={"entity_id": "DOES-NOT-EXIST"}),
        Action(tool="payout_release", arguments={"payout_id": "PAY-999"}),
        Action(tool="__unknown_tool__", arguments={"a": 1}),
    ]
    for act in adversarial_actions:
        res = runner.step(act)
        assert res.observation.error is not None
        assert not res.terminated

    term = runner.step(Action(tool="submit", is_terminal=True))
    assert term.terminated
    assert term.verification is not None
    assert not term.verification.passed and term.verification.score == 0.0


# ---------------------------------------------------------------------------
# 5. Math Helpers, Protocol Adapters & Deliverable Pipeline Integration
# ---------------------------------------------------------------------------


def test_fx_and_ubo_graph_helpers_exact() -> None:
    assert fx_convert_minor(100_000, 10850) == 108_500
    assert min_source_for_target_minor(108_500, 10850) == 100_000

    # Split-ownership 3-hop DAG: 60%*50%*100% + 50%*50% = 55% = 5500 bps
    cps = {"CP-X": {"ownership_links": [{"owner_entity_id": "S1", "ownership_pct": 60}, {"owner_entity_id": "S2", "ownership_pct": 50}]}}
    ents = {
        "S1": {"ownership_links": [{"owner_entity_id": "S3", "ownership_pct": 50}]},
        "S3": {"ownership_links": [{"owner_entity_id": "SDN", "ownership_pct": 100}]},
        "S2": {"ownership_links": [{"owner_entity_id": "SDN", "ownership_pct": 50}]},
        "SDN": {"ownership_links": []},
    }
    bps, hits = compute_effective_sanctioned_ownership_bps("CP-X", cps, ents, {"SDN"})
    assert bps == 5500 and hits == ["SDN"]


def test_adapters_and_deliverable_pipeline_end_to_end() -> None:
    plugin = TreasuryClearingOpsPlugin()

    # Gymnasium + MCP + Harbor export
    gym_env = GymnasiumEnvAdapter(plugin, obs_mode="dict")
    gym_env.reset(seed=42)
    ref = EnvRunner(plugin)
    ref.reset(seed=42, difficulty=1)
    last_r = 0.0
    for act in ref.current_task.oracle_actions:
        _, last_r, term, trunc, _ = gym_env.step(act.model_dump_json())
        if term or trunc:
            break
    assert last_r == 1.0

    mcp_runner = EnvRunner(plugin)
    mcp_runner.reset(seed=42, difficulty=3)
    bridge = MCPToolBridge(mcp_runner)
    assert len(bridge.list_tools().tools) == 19  # 18 domain tools + submit
    for act in mcp_runner.current_task.oracle_actions:
        res = bridge.call_tool(act.tool, act.arguments)
        assert not getattr(res, "is_error", getattr(res, "isError", False))
    assert mcp_runner.verify().passed

    with tempfile.TemporaryDirectory() as td:
        bundle = export_harbor_bundle(plugin, td, seed=42, difficulty=5)
        assert (bundle / "environment" / "Dockerfile").is_file()
        assert (bundle / "tests" / "verifier_bundle.pkl").is_file()

    with tempfile.TemporaryDirectory() as td:
        sc = run_deliverable_pipeline(
            plugin,
            td,
            config=DeliverablePipelineConfig(train_per_tier=2, val_per_tier=1, test_per_tier=1),
        )
        assert sc.pipeline_passed, f"Deliverable pipeline failed: {sc.failure_reasons}"
        assert sc.oracle_metrics.pass_rate == 1.0
        assert sc.adversarial_metrics.pass_rate == 0.0
        assert sc.touchstone.grader_audit_verdict == "pass"
