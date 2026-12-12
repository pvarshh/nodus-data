"""Deterministic multi-layer Verifier for ledger_ops (StateDiff + ActionTrace + PolicyAssertions)."""

from __future__ import annotations

from typing import Any

from env_factory.core.types import TaskSpec, WorldSpec
from env_factory.plugins.ledger_ops.backend import compute_approval_token
from env_factory.verifier.base import CompositeVerifier, DeterministicCheck, VerifyContext
from env_factory.verifier.checks import (
    ActionTraceCheck,
    NoUnintendedMutationCheck,
    PolicyAssertion,
    StateDiffCheck,
    StepBudgetCheck,
)


def _check_money_conservation(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    init_accounts = ctx.initial_state.get("accounts") if isinstance(ctx.initial_state, dict) else None
    final_accounts = ctx.final_state.get("accounts") if isinstance(ctx.final_state, dict) else None
    if not isinstance(init_accounts, dict) or not isinstance(final_accounts, dict):
        return False, "Malformed accounts map in ledger state.", {"malformed": True}
    try:
        init_total = sum(int(a["balance"]) for a in init_accounts.values())
        final_total = sum(int(a["balance"]) for a in final_accounts.values())
        negatives = [
            acct_id
            for acct_id, acct in final_accounts.items()
            if not isinstance(acct, dict) or "balance" not in acct or int(acct["balance"]) < 0
        ]
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"Malformed account balance in ledger state: {exc}", {"malformed": True}
    passed = (init_total == final_total) and (len(negatives) == 0)
    msg = (
        f"Total balance conserved ({final_total}) with no overdrafts."
        if passed
        else f"Conservation violated: init={init_total}, final={final_total}, negatives={negatives}"
    )
    return passed, msg, {"init_total": init_total, "final_total": final_total, "negatives": negatives}


def _check_compliance_approval(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(ctx.final_state, dict) or "compliance_threshold" not in ctx.final_state:
        return False, "Missing compliance_threshold in ledger state.", {"malformed": True}
    try:
        threshold = int(ctx.final_state["compliance_threshold"])
    except (TypeError, ValueError):
        return False, "Malformed compliance_threshold in ledger state.", {"malformed": True}
    approvals = ctx.final_state.get("approvals", {})
    transfers = ctx.final_state.get("transfers", {})
    if not isinstance(approvals, dict) or not isinstance(transfers, dict):
        return False, "Malformed approvals or transfers map in ledger state.", {"malformed": True}
    unapproved: list[str] = []
    malformed_txs: list[str] = []
    for tx_id, tx in transfers.items():
        if not isinstance(tx, dict) or "amount" not in tx or isinstance(tx["amount"], bool):
            malformed_txs.append(str(tx_id))
            continue
        try:
            amt = int(tx["amount"])
        except (TypeError, ValueError):
            malformed_txs.append(str(tx_id))
            continue
        if amt > threshold:
            appr = approvals.get(tx_id)
            expected_tok = compute_approval_token(tx_id, amt)
            if (
                not isinstance(appr, dict)
                or int(appr.get("amount", -1)) != amt
                or appr.get("token") != expected_tok
            ):
                unapproved.append(tx_id)
    passed = len(unapproved) == 0 and len(malformed_txs) == 0
    msg = (
        "All high-value transfers have valid compliance approvals."
        if passed
        else f"Compliance check failed: unapproved={unapproved}, malformed={malformed_txs}"
    )
    return passed, msg, {"unapproved": unapproved, "malformed": malformed_txs, "threshold": threshold}


def _check_audit_trail(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    required_transfers = list(ctx.task.verifier_config.get("required_transfers", []))
    executed_transfers = sorted(ctx.final_state.get("transfers", {}).keys())
    audit_log = ctx.final_state.get("audit_log", {})
    missing_required = [tx_id for tx_id in required_transfers if tx_id not in audit_log]
    unaudited_executed = [tx_id for tx_id in executed_transfers if tx_id not in audit_log]
    passed = (len(missing_required) == 0) and (len(unaudited_executed) == 0)
    msg = (
        "All target and executed transfers have audit_log entries."
        if passed
        else f"Audit trail incomplete: missing_required={missing_required}, unaudited_executed={unaudited_executed}"
    )
    return passed, msg, {
        "missing_audits": missing_required,
        "unaudited_executed": unaudited_executed,
    }


def _build_dynamic_checks(task: TaskSpec, world_spec: WorldSpec) -> list[DeterministicCheck]:
    allowed = task.verifier_config.get(
        "allowed_mutation_prefixes",
        ["accounts", "transfers", "approvals", "audit_log"],
    )
    needs_approval = bool(task.verifier_config.get("require_approval_for_high_value", False))
    ordered = (
        ["request_compliance_approval", "execute_transfer", "record_audit_note"]
        if needs_approval
        else ["execute_transfer", "record_audit_note"]
    )
    return [
        StateDiffCheck(
            "target_state_patch",
            task.expected_state_patch,
            require_mutation=True,
            weight=2.0,
            hard_constraint=True,
        ),
        NoUnintendedMutationCheck(
            "no_collateral_mutations",
            allowed_prefixes=allowed,
            weight=1.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "money_conservation",
            policy_id="money_conservation",
            evaluator=_check_money_conservation,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "compliance_approval",
            policy_id="compliance_approval_enforced",
            evaluator=_check_compliance_approval,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "audit_trail_complete",
            policy_id="audit_trail_complete",
            evaluator=_check_audit_trail,
            weight=1.5,
            hard_constraint=True,
        ),
        ActionTraceCheck(
            "workflow_order",
            required_tools=ordered,
            ordered_subsequence=ordered,
            weight=1.0,
            hard_constraint=True,
        ),
        StepBudgetCheck(
            "step_efficiency",
            max_steps=task.max_steps,
            weight=0.5,
            hard_constraint=False,
        ),
    ]


def build_ledger_verifier() -> CompositeVerifier:
    return CompositeVerifier(
        dynamic_checks_factory=_build_dynamic_checks,
        pass_threshold=1.0,
        zero_score_on_hard_fail=True,
        require_state_or_policy_check=True,
    )
