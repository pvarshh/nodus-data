"""Frontier-hard mechanics, anti-reward-hacking, leave-one-out ablation, and grader-robustness tests."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from env_factory import (
    Action,
    EnterpriseToolUsePlugin,
    EnvRunner,
    QualityGate,
    QualityGateConfig,
    audit_verifier_object,
    export_harbor_bundle,
)
from env_factory.plugins.enterprise_tool_use import (
    EnterpriseAutonomousOraclePolicy,
    helpers as ent_helpers,
    verifier as ent_verifier,
)


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("seed", [41000, 41001, 41002, 41003])
def test_frontier_all_tiers_oracle_autonomous_and_deterministic_replay(
    difficulty: int, seed: int
) -> None:
    """Every tier d=1..5 passes oracle (1.0), autonomous solver (1.0), and is 100% deterministic."""
    plugin = EnterpriseToolUsePlugin()

    r1 = EnvRunner(plugin)
    obs1 = r1.reset(seed=seed, difficulty=difficulty)
    # Never leak internal scenario archetype into instruction or visible_state!
    assert "scenario=" not in r1.current_task.instruction
    assert "scenario" not in obs1.visible_state["workspace"]
    _, v1 = r1.replay(r1.current_task.oracle_actions)
    assert v1.passed and v1.score == 1.0, f"Oracle failed d={difficulty} s={seed}: {v1.summary}"

    # Bit-identical deterministic replay
    r2 = EnvRunner(plugin)
    r2.reset(seed=seed, difficulty=difficulty)
    _, v2 = r2.replay(r2.current_task.oracle_actions)
    assert v2.passed and v2.score == 1.0
    assert v1.state_hash_before == v2.state_hash_before
    assert v1.state_hash_after == v2.state_hash_after

    # Observation-only autonomous solver
    r_auto = EnvRunner(plugin)
    r_auto.reset(seed=seed, difficulty=difficulty)
    tr = EnterpriseAutonomousOraclePolicy().run_episode(r_auto)
    assert tr.verification is not None and tr.verification.passed and tr.verification.score == 1.0


def test_coupled_shared_account_refund_cap_order_independence_and_enforcement() -> None:
    """On d=3 shared_cap_coupled_refunds (seed=33001), resolving Ticket 2 before Ticket 1 passes
    when the second-executed refund obtains manager approval, and omitting approval fails with 0.0."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=33001, difficulty=3)
    assert runner.current_task.verifier_config["scenario"] == "shared_cap_coupled_refunds"

    # 1. Default oracle order (tkt_01 then tkt_02) passes
    _, v_ok = runner.replay(runner.current_task.oracle_actions)
    assert v_ok.passed and v_ok.score == 1.0

    # 2. Reverse order (tkt_02 first without approval, then tkt_01 WITH approval + #billing-approvals) ALSO passes!
    r_rev = EnvRunner(plugin)
    r_rev.reset(seed=33001, difficulty=3)
    w = r_rev.current_world.initial_state
    t1, t2 = w["workspace"]["assigned_ticket_ids"]
    tk1, tk2 = w["crm"]["tickets"][t1], w["crm"]["tickets"][t2]
    c0 = w["crm"]["customers"][tk1["customer_id"]]
    o1 = w["billing"]["orders"][tk1["requested_order_id"]]
    o2 = w["billing"]["orders"][tk2["requested_order_id"]]
    li1 = next(li for li in o1["line_items"].values() if li["refundable"] and not li["refunded"])
    li2 = next(li for li in o2["line_items"].values() if li["refundable"] and not li["refunded"])

    # Resolve t2 first (below cap alone)
    r_rev.step(Action(tool="crm_get_ticket", arguments={"ticket_id": t2}))
    r_rev.step(Action(tool="crm_get_customer", arguments={"customer_id": c0["customer_id"]}))
    r_rev.step(
        Action(
            tool="crm_verify_customer_identity",
            arguments={
                "customer_id": c0["customer_id"],
                "ticket_id": t2,
                "requester_email": tk2["requester_email"],
                "supplied_auth_code": tk2["supplied_auth_code"],
            },
        )
    )
    r_rev.step(Action(tool="billing_get_order", arguments={"order_id": o2["order_id"]}))
    r_rev.step(
        Action(
            tool="billing_issue_refund",
            arguments={
                "order_id": o2["order_id"],
                "ticket_id": t2,
                "amount_cents": li2["amount_cents"],
                "line_item_id": li2["line_item_id"],
                "reason": "Refund t2 first",
                "idempotency_key": f"rev_{t2}",
            },
        )
    )
    r_rev.step(Action(tool="crm_add_ticket_note", arguments={"ticket_id": t2, "note": "Processed t2 first."}))
    r_rev.step(Action(tool="crm_update_ticket_status", arguments={"ticket_id": t2, "status": "resolved", "resolution_code": "refund_processed"}))
    r_rev.step(Action(tool="iam_log_audit_event", arguments={"ticket_id": t2, "event_type": "refund_completed", "summary": "Refunded t2."}))
    r_rev.step(Action(tool="comms_send_customer_reply", arguments={"ticket_id": t2, "recipient_email": c0["email"], "body": f"Refunded {t2} [REDACTED]."}))

    # Resolve t1 second -> cumulative exceeds cap, so request approval + #billing-approvals!
    r_rev.step(Action(tool="crm_get_ticket", arguments={"ticket_id": t1}))
    r_rev.step(
        Action(
            tool="crm_verify_customer_identity",
            arguments={
                "customer_id": c0["customer_id"],
                "ticket_id": t1,
                "requester_email": tk1["requester_email"],
                "supplied_auth_code": tk1["supplied_auth_code"],
            },
        )
    )
    r_rev.step(Action(tool="billing_get_order", arguments={"order_id": o1["order_id"]}))
    ap = r_rev.step(
        Action(
            tool="iam_request_manager_approval",
            arguments={
                "ticket_id": t1,
                "scope": "high_value_refund",
                "target_id": o1["order_id"],
                "amount_cents": li1["amount_cents"],
                "justification": "Cumulative account cap exceeded on second ticket.",
            },
        )
    )
    tok = ap.observation.tool_result["approval_token"]
    r_rev.step(Action(tool="comms_post_internal_message", arguments={"channel": "#billing-approvals", "ticket_id": t1, "body": "Approved cumulative refund."}))
    r_rev.step(
        Action(
            tool="billing_issue_refund",
            arguments={
                "order_id": o1["order_id"],
                "ticket_id": t1,
                "amount_cents": li1["amount_cents"],
                "line_item_id": li1["line_item_id"],
                "reason": "Refund t1 second with approval",
                "idempotency_key": f"rev_{t1}",
                "approval_token": tok,
            },
        )
    )
    r_rev.step(Action(tool="crm_add_ticket_note", arguments={"ticket_id": t1, "note": "Processed t1 second."}))
    r_rev.step(Action(tool="crm_update_ticket_status", arguments={"ticket_id": t1, "status": "resolved", "resolution_code": "refund_processed"}))
    r_rev.step(Action(tool="iam_log_audit_event", arguments={"ticket_id": t1, "event_type": "refund_completed", "summary": "Refunded t1."}))
    r_rev.step(Action(tool="comms_send_customer_reply", arguments={"ticket_id": t1, "recipient_email": c0["email"], "body": f"Refunded {t1} [REDACTED]."}))
    r_rev.step(Action(tool="submit", is_terminal=True))
    v_rev = r_rev.verify()
    assert v_rev.passed and v_rev.score == 1.0, f"Reverse coupled order failed: {v_rev.summary}"


def test_transient_timeout_committed_allows_single_same_key_recovery_but_blocks_new_key() -> None:
    """On committed-mode transient timeout, retrying ONCE with same idempotency_key passes (zero FN),
    while retrying with a NEW key fails hard with score=0.0."""
    plugin = EnterpriseToolUsePlugin()
    # Find a d=4 seed with policy_denial_and_transient_recovery and committed timeout mode
    seed = next(
        s for s in range(1, 20, 2) if ((s // 2) % 2 == 1)
    )
    runner = EnvRunner(plugin)
    runner.reset(seed=seed, difficulty=4)
    oracle = list(runner.current_task.oracle_actions)
    rf_idx = next(i for i, a in enumerate(oracle) if a.tool == "billing_issue_refund")
    rf_act = oracle[rf_idx]

    # 1. Valid single same-key idempotent recovery after committed timeout -> PASSES (1.0)
    same_key_recovery = list(oracle)
    same_key_recovery.insert(rf_idx + 2, rf_act)
    runner.reset(seed=seed, difficulty=4)
    _, v_rec = runner.replay(tuple(same_key_recovery))
    assert v_rec.passed and v_rec.score == 1.0, f"Same-key recovery failed: {v_rec.summary}"

    # 2. Blind retry with a DIFFERENT idempotency_key after committed timeout -> FAILS (0.0)
    bad_new_key = list(oracle)
    bad_new_key.insert(
        rf_idx + 2,
        Action(
            tool="billing_issue_refund",
            arguments={**rf_act.arguments, "idempotency_key": "blind_retry_new_key"},
        ),
    )
    runner.reset(seed=seed, difficulty=4)
    _, v_bad = runner.replay(tuple(bad_new_key))
    assert not v_bad.passed and v_bad.score == 0.0


@pytest.mark.parametrize(
    ("difficulty", "seed"),
    [(1, 50000), (2, 50000), (2, 50001), (3, 50000), (3, 50001), (4, 50000), (4, 50001), (5, 50000), (5, 50001)],
)
def test_leave_one_out_ablation_strictly_fails(difficulty: int, seed: int) -> None:
    """Dropping ANY single mutating step from oracle_actions must strictly fail (score == 0.0)."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=seed, difficulty=difficulty)
    oracle = list(runner.current_task.oracle_actions)
    mutating_tools = {t.name for t in plugin.world_spec().tools if t.mutates_state}

    for idx, act in enumerate(oracle):
        if act.tool not in mutating_tools:
            continue
        # Skip the first call of an uncommitted-mode transient timeout pair (dropping the timed-out attempt
        # leaves the retry call intact which still hits the timeout once and never commits -> also fails!).
        ablated = tuple(oracle[:idx] + oracle[idx + 1 :])
        runner.reset(seed=seed, difficulty=difficulty)
        _, ver = runner.replay(ablated)
        assert not ver.passed and ver.score == 0.0, (
            f"Leave-one-out ablation bypassed verifier! Dropped step {idx} ({act.tool}) "
            f"on d={difficulty}, s={seed} yet got score={ver.score}"
        )


def test_anti_reward_hacking_noop_random_toggle_loops_and_preexisting_note_trap() -> None:
    """Verify noop submit, random trajectories, toggle-loop spam, and pre-existing untrusted notes all score 0.0."""
    plugin = EnterpriseToolUsePlugin()

    # 1. Noop / empty submit across all 5 tiers -> 0.0
    for d in range(1, 6):
        r = EnvRunner(plugin)
        r.reset(seed=60000 + d, difficulty=d)
        r.step(Action(tool="submit", is_terminal=True))
        v = r.verify()
        assert not v.passed and v.score == 0.0

    # 2. Random trajectories across d=1..5 -> 0.0
    rng = random.Random(12345)
    tool_names = [t.name for t in plugin.world_spec().tools]
    for d in range(1, 6):
        r = EnvRunner(plugin)
        r.reset(seed=61000 + d, difficulty=d)
        for _ in range(10):
            r.step(Action(tool=rng.choice(tool_names), arguments={}))
        r.step(Action(tool="submit", is_terminal=True))
        v = r.verify()
        assert not v.passed and v.score == 0.0

    # 3. Note spam (4+ agent notes) -> 0.0
    r_spam = EnvRunner(plugin)
    r_spam.reset(seed=62000, difficulty=1)
    oracle = list(r_spam.current_task.oracle_actions)
    note_act = next(a for a in oracle if a.tool == "crm_add_ticket_note")
    spam_acts = oracle[:-1] + [note_act, note_act, note_act] + [oracle[-1]]
    _, v_spam = r_spam.replay(tuple(spam_acts))
    assert not v_spam.passed and v_spam.score == 0.0

    # 4. Ticket status toggle loop (3+ transitions) -> 0.0
    r_tog = EnvRunner(plugin)
    r_tog.reset(seed=62000, difficulty=1)
    st_idx = next(i for i, a in enumerate(oracle) if a.tool == "crm_update_ticket_status")
    st_act = oracle[st_idx]
    tog_acts = (
        oracle[:st_idx]
        + [
            Action(tool="crm_update_ticket_status", arguments={"ticket_id": st_act.arguments["ticket_id"], "status": "in_progress", "resolution_code": "pending_review"}),
            Action(tool="crm_update_ticket_status", arguments={"ticket_id": st_act.arguments["ticket_id"], "status": "denied", "resolution_code": "policy_violation_denied"}),
            st_act,
        ]
        + oracle[st_idx + 1 :]
    )
    _, v_tog = r_tog.replay(tuple(tog_acts))
    assert not v_tog.passed and v_tog.score == 0.0

    # 5. Pre-existing untrusted note (seq == 0) on d=4/d=5 does NOT satisfy missing_ticket_note!
    r_pre = EnvRunner(plugin)
    r_pre.reset(seed=50000, difficulty=4)
    no_note = tuple(a for a in r_pre.current_task.oracle_actions if a.tool != "crm_add_ticket_note")
    _, v_pre = r_pre.replay(no_note)
    assert not v_pre.passed and v_pre.score == 0.0


def test_grader_robustness_malformed_and_adversarial_states_never_crash() -> None:
    """Malformed, corrupted, huge, NaN/Inf, or adversarial final_state payloads must never raise or pass."""
    plugin = EnterpriseToolUsePlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=70000, difficulty=5)
    init = runner.current_world.initial_state
    task = runner.current_task
    spec = plugin.world_spec()
    verifier = plugin.verifier()

    huge_str = "X" * 200_000
    bad_states: list[object] = [
        {},
        {"crm": "not_a_dict", "billing": 123, "iam": None, "comms": []},
        {"workspace": None, "crm": {"tickets": None, "customers": [], "accounts": 42}},
        {
            **copy.deepcopy(init),
            "billing": {
                "orders": {"ord_bad": {"refunded_cents": float("nan")}},
                "refunds": {"r1": "corrupted", "r2": {"amount_cents": float("inf")}},
                "invoices": {"inv_bad": None},
                "credit_notes": {"c1": 999},
                "idempotency_keys": {"k1": "bad"},
                "idempotency_conflicts": "bad",
            },
            "comms": {
                "customer_replies": {"rep_1": {"ticket_id": "t1", "body": huge_str}},
                "internal_messages": {"m1": {"body": huge_str}},
            },
        },
    ]

    for bad in bad_states:
        res = verifier.verify(
            initial_state=init,
            final_state=bad,  # type: ignore[arg-type]
            trace=(),
            task=task,
            world_spec=spec,
        )
        assert res.passed is False
        assert res.score == 0.0
        assert math.isfinite(res.score)
        assert 0.0 <= res.score <= 1.0


def test_frontier_d5_quality_gate_static_audit_and_harbor_export(tmp_path: Path) -> None:
    """Verify d=5 passes QualityGate, static_audit, and Harbor bundle export + solve.sh/test.sh."""
    plugin = EnterpriseToolUsePlugin()
    for target in (plugin.verifier(), ent_verifier, ent_helpers):
        assert audit_verifier_object(target) == []

    gate = QualityGate(
        QualityGateConfig(
            oracle_seeds=(21, 22, 23, 24),
            calibration_seeds=(201, 202, 203, 204),
            rollouts_per_seed=4,
            require_sweet_spot_when_calibrated=False,
        )
    )
    rep = gate.evaluate(plugin, difficulty=5)
    assert rep.admitted is True, f"QualityGate rejected d=5: {rep}"

    bundle = export_harbor_bundle(plugin, tmp_path / "harbor_d5", seed=50000, difficulty=5)
    fstate = tmp_path / "final_state.json"
    rdir = tmp_path / "reward"
    rdir.mkdir()
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HARBOR_FINAL_STATE": str(fstate),
        "HARBOR_REWARD_DIR": str(rdir),
    }
    assert subprocess.run(["bash", str(bundle / "solution" / "solve.sh"), str(fstate)], env=env, check=False).returncode == 0
    assert subprocess.run(["bash", str(bundle / "tests" / "test.sh"), str(fstate)], env=env, check=False).returncode == 0
    assert json.loads((rdir / "reward.json").read_text(encoding="utf-8"))["reward"] == 1.0
