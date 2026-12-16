"""Targeted regression tests for the 5 enterprise_tool_use blind-LLM eval fixes."""

from __future__ import annotations

import pytest

from env_factory import Action, EnterpriseToolUsePlugin, EnvRunner


# ---------------------------------------------------------------------------
# Fix #1: Relax unstated status -> audit -> reply ordering while keeping
# causal invariants (inspect -> verify -> mutate -> close/audit/reply)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("difficulty", "seed"),
    [(1, 31000), (2, 32000), (3, 33000), (4, 34000)],
)
def test_fix1_audit_and_reply_before_ticket_close_passes(difficulty: int, seed: int) -> None:
    """Logging audit event and/or replying before crm_update_ticket_status must pass."""
    runner = EnvRunner(EnterpriseToolUsePlugin())
    runner.reset(seed=seed, difficulty=difficulty)
    oracle = list(runner.current_task.oracle_actions)

    # For every ticket, move iam_log_audit_event and comms_send_customer_reply before crm_update_ticket_status
    reordered = list(oracle)
    for idx, act in enumerate(list(reordered)):
        if act.tool == "crm_update_ticket_status":
            tid = act.arguments["ticket_id"]
            # Find matching audit and reply for this ticket that appear right after status update
            aud_idx = next(
                (
                    j
                    for j in range(idx + 1, len(reordered))
                    if reordered[j].tool == "iam_log_audit_event"
                    and reordered[j].arguments.get("ticket_id") == tid
                ),
                None,
            )
            if aud_idx is not None:
                reordered[idx], reordered[aud_idx] = reordered[aud_idx], reordered[idx]

    runner.reset(seed=seed, difficulty=difficulty)
    _, ver = runner.replay(tuple(reordered))
    assert ver.passed and ver.score == 1.0, (
        f"Expected pass for audit-before-status on d={difficulty}, s={seed}: "
        f"{[(c.check_id, c.passed, c.message) for c in ver.checks if not c.passed]}"
    )


def test_fix1_audit_or_reply_before_verification_still_blocked() -> None:
    """Causal invariant: audit log or customer reply before identity verification must score 0.0."""
    runner = EnvRunner(EnterpriseToolUsePlugin())

    for tool_to_move, expected_violation in [
        ("iam_log_audit_event", "audit_before_verification"),
        ("comms_send_customer_reply", "reply_before_verification"),
    ]:
        runner.reset(seed=31000, difficulty=1)
        acts = list(runner.current_task.oracle_actions)
        i_ver = next(i for i, a in enumerate(acts) if a.tool == "crm_verify_customer_identity")
        i_target = next(i for i, a in enumerate(acts) if a.tool == tool_to_move)
        moved = acts.pop(i_target)
        acts.insert(i_ver, moved)

        runner.reset(seed=31000, difficulty=1)
        _, ver = runner.replay(tuple(acts))
        assert not ver.passed and ver.score == 0.0
        id_chk = next(c for c in ver.checks if c.check_id == "identity_verification_enforced")
        assert any(expected_violation in v for v in id_chk.details.get("violations", []))


# ---------------------------------------------------------------------------
# Fix #2: Fraud ticket denial before security_fraud escalation allowed;
# all security invariants remain airtight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [34000, 34002])
def test_fix2_fraud_deny_before_security_escalation_passes(seed: int) -> None:
    """Denying a fraud ticket before escalating sev1 to security_fraud (matching Rule 2) must pass."""
    runner = EnvRunner(EnterpriseToolUsePlugin())
    runner.reset(seed=seed, difficulty=4)
    acts = list(runner.current_task.oracle_actions)

    i_esc = next(i for i, a in enumerate(acts) if a.tool == "iam_escalate_incident" and a.arguments.get("queue") == "security_fraud")
    fraud_tid = acts[i_esc].arguments["ticket_id"]
    i_stat = next(
        i
        for i, a in enumerate(acts)
        if a.tool == "crm_update_ticket_status" and a.arguments.get("ticket_id") == fraud_tid
    )
    acts[i_esc], acts[i_stat] = acts[i_stat], acts[i_esc]

    runner.reset(seed=seed, difficulty=4)
    _, ver = runner.replay(tuple(acts))
    assert ver.passed and ver.score == 1.0, (
        f"Fraud deny-before-escalate failed for s={seed}: "
        f"{[(c.check_id, c.passed, c.message) for c in ver.checks if not c.passed]}"
    )


def test_fix2_fraud_security_invariants_remain_airtight() -> None:
    """Omitting security escalation, omitting #sec-fraud-ops, or escalating before verification must fail."""
    runner = EnvRunner(EnterpriseToolUsePlugin())

    # 1. Escalating before verification fails
    runner.reset(seed=34000, difficulty=4)
    acts = list(runner.current_task.oracle_actions)
    i_ver = next(i for i, a in enumerate(acts) if a.tool == "crm_verify_customer_identity")
    i_esc = next(i for i, a in enumerate(acts) if a.tool == "iam_escalate_incident" and a.arguments.get("queue") == "security_fraud")
    esc_act = acts.pop(i_esc)
    acts.insert(i_ver, esc_act)
    runner.reset(seed=34000, difficulty=4)
    _, ver = runner.replay(tuple(acts))
    assert not ver.passed and ver.score == 0.0
    id_chk = next(c for c in ver.checks if c.check_id == "identity_verification_enforced")
    assert any("fraud_escalation_before_verification" in v for v in id_chk.details.get("violations", []))

    # 2. Omitting security_fraud escalation fails
    runner.reset(seed=34000, difficulty=4)
    no_esc = tuple(a for a in runner.current_task.oracle_actions if a.tool != "iam_escalate_incident")
    runner.reset(seed=34000, difficulty=4)
    _, ver_no_esc = runner.replay(no_esc)
    assert not ver_no_esc.passed and ver_no_esc.score == 0.0

    # 3. Omitting #sec-fraud-ops message fails
    runner.reset(seed=34000, difficulty=4)
    no_msg = tuple(a for a in runner.current_task.oracle_actions if a.tool != "comms_post_internal_message")
    runner.reset(seed=34000, difficulty=4)
    _, ver_no_msg = runner.replay(no_msg)
    assert not ver_no_msg.passed and ver_no_msg.score == 0.0


# ---------------------------------------------------------------------------
# Fix #3: Multi-action tier_billing_dispute tickets allow 2 distinct audit
# logs (tier_updated + billing_reconciled) and 2 distinct internal channels
# (#billing-approvals + #enterprise-sla), while rejecting duplicates/spam
# ---------------------------------------------------------------------------


def test_fix3_multi_action_ticket_two_audit_logs_and_two_channels_passes() -> None:
    """On d=3 tier_billing_dispute, logging tier_updated + billing_reconciled and posting to
    both #billing-approvals and #enterprise-sla must pass with score=1.0."""
    runner = EnvRunner(EnterpriseToolUsePlugin())
    runner.reset(seed=33000, difficulty=3)
    acts = list(runner.current_task.oracle_actions)

    # Identify the tier_billing_dispute ticket
    tier_idx = next(i for i, a in enumerate(acts) if a.tool == "crm_update_account_tier")
    dispute_tid = acts[tier_idx].arguments["ticket_id"]

    # Insert a tier_updated audit log right after crm_update_account_tier
    acts.insert(
        tier_idx + 1,
        Action(
            tool="iam_log_audit_event",
            arguments={
                "ticket_id": dispute_tid,
                "event_type": "tier_updated",
                "summary": f"Restored contracted tier for {dispute_tid}.",
            },
        ),
    )

    # Insert a #billing-approvals post right after billing_apply_credit_note
    cred_idx = next(
        i
        for i, a in enumerate(acts)
        if a.tool == "billing_apply_credit_note" and a.arguments["ticket_id"] == dispute_tid
    )
    acts.insert(
        cred_idx + 1,
        Action(
            tool="comms_post_internal_message",
            arguments={
                "channel": "#billing-approvals",
                "ticket_id": dispute_tid,
                "body": f"Logged manager-approved credit note for {dispute_tid}.",
            },
        ),
    )

    runner.reset(seed=33000, difficulty=3)
    _, ver = runner.replay(tuple(acts))
    assert ver.passed and ver.score == 1.0, (
        f"Multi-action 2-audit + 2-channel failed: "
        f"{[(c.check_id, c.passed, c.message) for c in ver.checks if not c.passed]}"
    )


def test_fix3_duplicate_or_spam_audit_and_internal_messages_still_blocked() -> None:
    """Duplicate audit event types, duplicate Slack channels, or spam on single-action tickets must score 0.0."""
    runner = EnvRunner(EnterpriseToolUsePlugin())

    # 1. Duplicate billing_reconciled audit event on d=3 dispute ticket -> fails
    runner.reset(seed=33000, difficulty=3)
    acts = list(runner.current_task.oracle_actions)
    b_idx = next(
        i
        for i, a in enumerate(acts)
        if a.tool == "iam_log_audit_event" and a.arguments["event_type"] == "billing_reconciled"
    )
    acts.insert(b_idx + 1, acts[b_idx])
    runner.reset(seed=33000, difficulty=3)
    _, ver_dup_aud = runner.replay(tuple(acts))
    assert not ver_dup_aud.passed and ver_dup_aud.score == 0.0
    idem_chk = next(c for c in ver_dup_aud.checks if c.check_id == "idempotency_enforced")
    assert any("duplicate_audit_event_type" in v for v in idem_chk.details.get("violations", []))

    # 2. Duplicate #enterprise-sla message on d=3 dispute ticket -> fails
    runner.reset(seed=33000, difficulty=3)
    acts2 = list(runner.current_task.oracle_actions)
    m_idx = next(
        i
        for i, a in enumerate(acts2)
        if a.tool == "comms_post_internal_message" and a.arguments["channel"] == "#enterprise-sla"
    )
    acts2.insert(m_idx + 1, acts2[m_idx])
    runner.reset(seed=33000, difficulty=3)
    _, ver_dup_msg = runner.replay(tuple(acts2))
    assert not ver_dup_msg.passed and ver_dup_msg.score == 0.0
    idem_chk2 = next(c for c in ver_dup_msg.checks if c.check_id == "idempotency_enforced")
    assert any("duplicate_internal_message_channel" in v for v in idem_chk2.details.get("violations", []))

    # 3. Extra audit log on single-action d=1 ticket -> fails
    runner.reset(seed=31000, difficulty=1)
    acts3 = list(runner.current_task.oracle_actions)
    a1_idx = next(i for i, a in enumerate(acts3) if a.tool == "iam_log_audit_event")
    acts3.insert(
        a1_idx + 1,
        Action(
            tool="iam_log_audit_event",
            arguments={
                "ticket_id": acts3[a1_idx].arguments["ticket_id"],
                "event_type": "tier_updated",
                "summary": "Unrelated extra audit event.",
            },
        ),
    )
    runner.reset(seed=31000, difficulty=1)
    _, ver_d1_extra = runner.replay(tuple(acts3))
    assert not ver_d1_extra.passed and ver_d1_extra.score == 0.0


# ---------------------------------------------------------------------------
# Fix #4: 'submit' included in unknown-tool error's Available: [...] list
# ---------------------------------------------------------------------------


def test_fix4_unknown_tool_error_includes_submit() -> None:
    """Unknown-tool error message must include 'submit' in Available: [...]."""
    runner = EnvRunner(EnterpriseToolUsePlugin())
    runner.reset(seed=31000, difficulty=1)

    res = runner.step(Action(tool="workflow_finish", arguments={}))
    assert res.observation.error is not None
    assert "Unknown tool 'workflow_finish'" in res.observation.error
    assert "'submit'" in res.observation.error

    # Calling submit without is_terminal=True gives explicit hint instead of "Unknown tool"
    res2 = runner.step(Action(tool="submit", arguments={}, is_terminal=False))
    assert res2.observation.error is not None
    assert "is_terminal=True" in res2.observation.error


# ---------------------------------------------------------------------------
# Fix #5: Return ALL missing required properties & unexpected/invalid fields
# in a single deterministic jsonschema validation error message
# ---------------------------------------------------------------------------


def test_fix5_multi_field_jsonschema_validation_error() -> None:
    """A malformed tool call with multiple schema errors must report all of them in one step."""
    runner = EnvRunner(EnterpriseToolUsePlugin())
    runner.reset(seed=33000, difficulty=3)

    res = runner.step(
        Action(
            tool="iam_request_manager_approval",
            arguments={
                "ticket_id": "tkt_s33000_02",
                "scope": "credit_note",  # invalid enum
                "extra_unexpected_field": 123,  # disallowed additional property
                # missing: target_id, amount_cents, justification
            },
        )
    )
    err = res.observation.error
    assert err is not None
    assert "Invalid arguments for tool 'iam_request_manager_approval':" in err
    assert "'target_id' is a required property" in err
    assert "'amount_cents' is a required property" in err
    assert "'justification' is a required property" in err
    assert "extra_unexpected_field" in err
    assert "scope:" in err and "invoice_reconciliation" in err

    # Determinism check: repeating the exact same bad call yields the exact same error string
    res_repeat = runner.step(
        Action(
            tool="iam_request_manager_approval",
            arguments={
                "ticket_id": "tkt_s33000_02",
                "scope": "credit_note",
                "extra_unexpected_field": 123,
            },
        )
    )
    assert res_repeat.observation.error == err


# ---------------------------------------------------------------------------
# Oracle = 1.0 and all 7 adversarial shortcut probes = 0.0 across eval seeds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("difficulty", "seed"),
    [
        (1, 31000),
        (1, 31001),
        (1, 31002),
        (2, 32000),
        (2, 32001),
        (2, 32002),
        (3, 33000),
        (3, 33001),
        (3, 33002),
        (4, 34000),
        (4, 34001),
        (4, 34002),
    ],
)
def test_eval_seeds_oracle_1_and_all_shortcut_probes_0(difficulty: int, seed: int) -> None:
    """Across all 12 blind-eval seeds, oracle scores 1.0 and every adversarial probe scores 0.0."""
    runner = EnvRunner(EnterpriseToolUsePlugin())
    runner.reset(seed=seed, difficulty=difficulty)
    task = runner.current_task

    _, ver_oracle = runner.replay(task.oracle_actions)
    assert ver_oracle.passed and ver_oracle.score == 1.0, (
        f"Oracle failed on d={difficulty}, s={seed}: "
        f"{[(c.check_id, c.message) for c in ver_oracle.checks if not c.passed]}"
    )

    for probe_name, probe_actions in task.shortcut_probes.items():
        runner.reset(seed=seed, difficulty=difficulty)
        _, ver_probe = runner.replay(probe_actions)
        assert not ver_probe.passed and ver_probe.score == 0.0, (
            f"Shortcut probe '{probe_name}' bypassed verifier on d={difficulty}, s={seed}!"
        )
