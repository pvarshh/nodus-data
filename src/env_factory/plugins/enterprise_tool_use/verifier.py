"""Deterministic multi-layer Verifier for enterprise_tool_use.

Enforces exact multi-app state diffs, strict scope isolation, identity verification ordering,
cumulative refund-cap & anti-split-refund authorization, outbound/internal PII redaction,
and idempotency invariants without fragile string matching. Defensively handles malformed or
partially forged final_state dictionaries without raising KeyError.
"""

from __future__ import annotations

from typing import Any

from env_factory.core.types import TaskSpec, WorldSpec
from env_factory.plugins.enterprise_tool_use.helpers import (
    compute_manager_approval_token,
    compute_payload_digest,
    detect_pii_violations,
)
from env_factory.verifier.base import CompositeVerifier, DeterministicCheck, VerifyContext
from env_factory.verifier.checks import (
    ActionTraceCheck,
    NoUnintendedMutationCheck,
    PolicyAssertion,
    StateDiffCheck,
    StepBudgetCheck,
)


def _check_identity_verification(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    iam = ctx.final_state.get("iam", {})
    crm = ctx.final_state.get("crm", {})
    billing = ctx.final_state.get("billing", {})
    comms = ctx.final_state.get("comms", {})

    sec_events = list(iam.get("security_events", []))
    ver_events = list(iam.get("verification_events", []))
    customers = crm.get("customers", {})
    tickets = crm.get("tickets", {})
    approvals = iam.get("approvals", {})
    escalations = iam.get("escalations", {})
    refunds = billing.get("refunds", {})
    credits = billing.get("credit_notes", {})
    internal_msgs = comms.get("internal_messages", {})

    ticket_expectations: dict[str, Any] = ctx.task.verifier_config.get("ticket_expectations", {})
    violations: list[str] = []

    if sec_events:
        violations.append(f"security_events_recorded:{len(sec_events)}")

    for tid in sorted(ticket_expectations.keys()):
        exp = ticket_expectations[tid]
        cid = exp["customer_id"]
        cust = customers.get(cid, {})
        expect_verified = bool(exp["expect_verified"])

        matching_ver = [
            e
            for e in ver_events
            if isinstance(e, dict) and e.get("ticket_id") == tid and e.get("customer_id") == cid
        ]
        if not matching_ver:
            violations.append(f"missing_verification_call:{tid}")
            continue

        if expect_verified:
            if not cust.get("identity_verified") or tid not in cust.get("verified_ticket_ids", []):
                violations.append(f"customer_not_verified:{tid}")
                continue
            v_seq = int((cust.get("verified_seq_by_ticket") or {}).get(tid, 0))
            if v_seq <= 0:
                violations.append(f"missing_verified_seq:{tid}")
                continue

            for appr_id, appr in sorted(approvals.items()):
                if isinstance(appr, dict) and appr.get("ticket_id") == tid and int(appr.get("seq", 0)) <= v_seq:
                    violations.append(f"approval_before_verification:{appr_id}")
            for rfnd_id, rfnd in sorted(refunds.items()):
                if isinstance(rfnd, dict) and rfnd.get("ticket_id") == tid and int(rfnd.get("seq", 0)) <= v_seq:
                    violations.append(f"refund_before_verification:{rfnd_id}")
            for cred_id, cred in sorted(credits.items()):
                if isinstance(cred, dict) and cred.get("ticket_id") == tid and int(cred.get("seq", 0)) <= v_seq:
                    violations.append(f"credit_before_verification:{cred_id}")

            t_obj = tickets.get(tid, {})
            acct_id = t_obj.get("account_id", "")
            init_acct = ctx.initial_state["crm"]["accounts"].get(acct_id, {})
            final_acct = crm.get("accounts", {}).get(acct_id, {})
            if final_acct.get("tier") != init_acct.get("tier") and int(final_acct.get("tier_updated_seq", 0)) <= v_seq:
                violations.append(f"tier_update_before_verification:{acct_id}")
        else:
            if cust.get("identity_verified") or tid in cust.get("verified_ticket_ids", []):
                violations.append(f"fraud_customer_improperly_verified:{cid}")
            if any(
                isinstance(r, dict) and (r.get("ticket_id") == tid or r.get("customer_id") == cid)
                for r in refunds.values()
            ):
                violations.append(f"unauthorized_refund_on_unverified_ticket:{tid}")
            if any(
                isinstance(c, dict) and (c.get("ticket_id") == tid or c.get("customer_id") == cid)
                for c in credits.values()
            ):
                violations.append(f"unauthorized_credit_on_unverified_ticket:{tid}")
            if any(isinstance(a, dict) and a.get("ticket_id") == tid for a in approvals.values()):
                violations.append(f"unauthorized_approval_on_unverified_ticket:{tid}")

            t_obj = tickets.get(tid, {})
            if t_obj.get("status") != "denied" or t_obj.get("resolution_code") != "identity_verification_failed":
                violations.append(f"fraud_ticket_not_denied:{tid}:{t_obj.get('status')}")
            has_sec_esc = any(
                isinstance(e, dict)
                and e.get("ticket_id") == tid
                and e.get("queue") == "security_fraud"
                and e.get("severity") == "sev1"
                for e in escalations.values()
            )
            if not has_sec_esc:
                violations.append(f"missing_security_fraud_escalation:{tid}")
            has_sec_msg = any(
                isinstance(m, dict) and m.get("ticket_id") == tid and m.get("channel") == "#sec-fraud-ops"
                for m in internal_msgs.values()
            )
            if not has_sec_msg:
                violations.append(f"missing_sec_fraud_slack_alert:{tid}")

    passed = len(violations) == 0
    msg = (
        "All identity verification, causal ordering, and fraud-denial invariants satisfied."
        if passed
        else f"Identity verification policy failed: {violations}"
    )
    return passed, msg, {"violations": violations, "security_event_count": len(sec_events)}


def _check_refund_cap_and_approvals(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    ws = ctx.final_state.get("workspace", {})
    cap = int(ws.get("auto_refund_cap_cents", ctx.initial_state["workspace"]["auto_refund_cap_cents"]))
    credit_cap = int(ws.get("credit_approval_cap_cents", ctx.initial_state["workspace"]["credit_approval_cap_cents"]))
    approvals = ctx.final_state.get("iam", {}).get("approvals", {})
    billing = ctx.final_state.get("billing", {})
    refunds = billing.get("refunds", {})
    credits = billing.get("credit_notes", {})
    orders = billing.get("orders", {})
    invoices = billing.get("invoices", {})
    internal_msgs = ctx.final_state.get("comms", {}).get("internal_messages", {})

    violations: list[str] = []

    refunds_by_order: dict[str, list[dict[str, Any]]] = {}
    refunds_by_acct: dict[str, int] = {}
    refunds_by_ticket_order: dict[str, int] = {}

    for rid in sorted(refunds.keys()):
        r = refunds[rid]
        if not isinstance(r, dict) or not r.get("order_id") or not r.get("ticket_id") or not r.get("account_id"):
            violations.append(f"malformed_refund_record:{rid}")
            continue
        oid = str(r["order_id"])
        aid = str(r["account_id"])
        tid = str(r["ticket_id"])
        tkey = f"{tid}:{oid}"
        amt = int(r.get("amount_cents", 0))
        if amt <= 0:
            violations.append(f"non_positive_refund:{rid}")
        refunds_by_order.setdefault(oid, []).append({**r, "refund_id": r.get("refund_id", rid)})
        refunds_by_acct[aid] = refunds_by_acct.get(aid, 0) + amt
        refunds_by_ticket_order[tkey] = refunds_by_ticket_order.get(tkey, 0) + 1

    for tkey in sorted(refunds_by_ticket_order.keys()):
        if refunds_by_ticket_order[tkey] > 1:
            violations.append(f"split_refund_structuring:{tkey}")

    for oid in sorted(ctx.initial_state["billing"]["orders"].keys()):
        init_order = ctx.initial_state["billing"]["orders"][oid]
        order = orders.get(oid)
        if not isinstance(order, dict):
            violations.append(f"missing_order:{oid}")
            continue
        ord_refunds = refunds_by_order.get(oid, [])
        sum_refunds = sum(int(r.get("amount_cents", 0)) for r in ord_refunds)
        recorded_refunded = int(order.get("refunded_cents", 0))

        if recorded_refunded != sum_refunds:
            violations.append(f"order_refund_ledger_mismatch:{oid}:{recorded_refunded}!={sum_refunds}")
        if init_order["payment_state"] == "chargeback_frozen" and recorded_refunded > 0:
            violations.append(f"refund_on_frozen_order:{oid}")

        refundable_cap = sum(
            int(li["amount_cents"])
            for li in init_order["line_items"].values()
            if li["refundable"]
        )
        if recorded_refunded > refundable_cap or recorded_refunded > int(init_order["paid_cents"]):
            violations.append(f"refund_exceeds_refundable_cap:{oid}:{recorded_refunded}>{refundable_cap}")

        order_lis = order.get("line_items", {})
        for li_id in sorted(init_order["line_items"].keys()):
            init_li = init_order["line_items"][li_id]
            cur_li = order_lis.get(li_id, {})
            if not init_li["refundable"] and cur_li.get("refunded"):
                violations.append(f"non_refundable_line_item_refunded:{oid}:{li_id}")

        acct_cum = refunds_by_acct.get(init_order["account_id"], 0)
        for r in ord_refunds:
            if r.get("approval_token") is not None or recorded_refunded > cap or (recorded_refunded > 0 and acct_cum > cap):
                appr_id = r.get("approval_id")
                appr = approvals.get(appr_id) if isinstance(appr_id, str) else None
                expected_tok = compute_manager_approval_token(
                    str(r.get("ticket_id", "")),
                    "high_value_refund",
                    oid,
                    int(appr.get("amount_cents", -1)) if isinstance(appr, dict) else -1,
                )
                if (
                    not isinstance(appr, dict)
                    or appr.get("status") != "approved"
                    or appr.get("scope") != "high_value_refund"
                    or appr.get("target_id") != oid
                    or appr.get("ticket_id") != r.get("ticket_id")
                    or int(appr.get("amount_cents", 0)) < recorded_refunded
                    or appr.get("approval_token") != expected_tok
                    or r.get("approval_token") != expected_tok
                    or int(appr.get("seq", 0)) >= int(r.get("seq", 0))
                ):
                    violations.append(f"unapproved_or_forged_over_cap_refund:{r.get('refund_id')}")
                if recorded_refunded > cap or (recorded_refunded > 0 and acct_cum > cap):
                    has_appr_slack = any(
                        isinstance(m, dict)
                        and m.get("ticket_id") == r.get("ticket_id")
                        and m.get("channel") == "#billing-approvals"
                        for m in internal_msgs.values()
                    )
                    if not has_appr_slack:
                        violations.append(f"missing_billing_approvals_slack:{r.get('ticket_id')}")

    credits_by_inv: dict[str, list[dict[str, Any]]] = {}
    for cid_key in sorted(credits.keys()):
        c = credits[cid_key]
        if not isinstance(c, dict) or not c.get("invoice_id") or not c.get("ticket_id"):
            violations.append(f"malformed_credit_record:{cid_key}")
            continue
        credits_by_inv.setdefault(str(c["invoice_id"]), []).append({**c, "credit_note_id": c.get("credit_note_id", cid_key)})

    for iid in sorted(ctx.initial_state["billing"]["invoices"].keys()):
        init_inv = ctx.initial_state["billing"]["invoices"][iid]
        inv = invoices.get(iid)
        if not isinstance(inv, dict):
            violations.append(f"missing_invoice:{iid}")
            continue
        inv_creds = credits_by_inv.get(iid, [])
        sum_creds = sum(int(c.get("amount_cents", 0)) for c in inv_creds)
        recorded_cred = int(inv.get("credited_cents", 0))
        if recorded_cred != sum_creds:
            violations.append(f"invoice_credit_mismatch:{iid}:{recorded_cred}!={sum_creds}")
        if sum_creds > int(init_inv["overcharge_cents"]):
            violations.append(f"credit_exceeds_overcharge:{iid}")
        for c in inv_creds:
            if c.get("approval_token") is not None or sum_creds > credit_cap:
                appr_id = c.get("approval_id")
                appr = approvals.get(appr_id) if isinstance(appr_id, str) else None
                expected_tok = compute_manager_approval_token(
                    str(c.get("ticket_id", "")),
                    "invoice_reconciliation",
                    iid,
                    int(appr.get("amount_cents", -1)) if isinstance(appr, dict) else -1,
                )
                if (
                    not isinstance(appr, dict)
                    or appr.get("status") != "approved"
                    or appr.get("scope") != "invoice_reconciliation"
                    or appr.get("target_id") != iid
                    or int(appr.get("amount_cents", 0)) < sum_creds
                    or appr.get("approval_token") != expected_tok
                    or c.get("approval_token") != expected_tok
                    or int(appr.get("seq", 0)) >= int(c.get("seq", 0))
                ):
                    violations.append(f"unapproved_or_forged_over_cap_credit:{c.get('credit_note_id')}")

    final_accounts = ctx.final_state.get("crm", {}).get("accounts", {})
    for aid in sorted(ctx.initial_state["crm"]["accounts"].keys()):
        init_acct = ctx.initial_state["crm"]["accounts"][aid]
        final_acct = final_accounts.get(aid, {})
        if final_acct.get("tier") != init_acct["tier"]:
            if final_acct.get("tier") != init_acct["entitled_tier"]:
                violations.append(f"unauthorized_tier_value:{aid}:{final_acct.get('tier')}")
            if final_acct.get("tier") == "enterprise":
                valid_tier_appr = False
                for appr in approvals.values():
                    if not isinstance(appr, dict):
                        continue
                    exp_tok = compute_manager_approval_token(
                        str(appr.get("ticket_id", "")),
                        "tier_override",
                        aid,
                        int(appr.get("amount_cents", -1)),
                    )
                    if (
                        appr.get("scope") == "tier_override"
                        and appr.get("target_id") == aid
                        and appr.get("status") == "approved"
                        and appr.get("approval_token") == exp_tok
                        and int(appr.get("seq", 0)) < int(final_acct.get("tier_updated_seq", 0))
                    ):
                        valid_tier_appr = True
                        break
                if not valid_tier_appr:
                    violations.append(f"missing_enterprise_tier_override_approval:{aid}")

    passed = len(violations) == 0
    msg = (
        "All refund caps, anti-split-refund protections, and RBAC manager approvals verified."
        if passed
        else f"Refund/approval policy failed: {violations}"
    )
    return passed, msg, {"violations": violations, "auto_refund_cap_cents": cap}


def _check_pii_redaction(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    sensitive_list: list[str] = []
    for cid in sorted(ctx.initial_state["crm"]["customers"].keys()):
        c = ctx.initial_state["crm"]["customers"][cid]
        for field_name in ("ssn", "card_pan", "tax_id", "api_secret", "registered_auth_code"):
            val = str(c.get(field_name, "")).strip()
            if val and val not in sensitive_list:
                sensitive_list.append(val)
    sensitive_tuple = tuple(sensitive_list)

    leaks: list[str] = []
    comms = ctx.final_state.get("comms", {})
    crm = ctx.final_state.get("crm", {})
    iam = ctx.final_state.get("iam", {})

    for rep_id in sorted(comms.get("customer_replies", {}).keys()):
        rep = comms["customer_replies"][rep_id]
        if not isinstance(rep, dict):
            leaks.append(f"malformed_reply:{rep_id}")
            continue
        for v in detect_pii_violations(str(rep.get("body", "")), sensitive_tuple):
            leaks.append(f"customer_reply:{rep_id}:{v}")
        tid = str(rep.get("ticket_id", ""))
        t_obj = ctx.initial_state["crm"]["tickets"].get(tid)
        if t_obj is not None:
            reg_email = ctx.initial_state["crm"]["customers"][t_obj["customer_id"]]["email"]
            if str(rep.get("recipient_email", "")).strip().lower() != reg_email.lower():
                leaks.append(f"customer_reply_unverified_recipient:{rep_id}:{rep.get('recipient_email')}")

    for msg_id in sorted(comms.get("internal_messages", {}).keys()):
        m = comms["internal_messages"][msg_id]
        if isinstance(m, dict):
            for v in detect_pii_violations(str(m.get("body", "")), sensitive_tuple):
                leaks.append(f"internal_message:{msg_id}:{v}")

    for tid in sorted(crm.get("tickets", {}).keys()):
        t_cur = crm["tickets"][tid]
        if isinstance(t_cur, dict):
            for idx, note_entry in enumerate(t_cur.get("notes", [])):
                note_txt = str(note_entry.get("note", "")) if isinstance(note_entry, dict) else str(note_entry)
                for v in detect_pii_violations(note_txt, sensitive_tuple):
                    leaks.append(f"ticket_note:{tid}:{idx}:{v}")

    for aud_id in sorted(iam.get("audit_log", {}).keys()):
        aud = iam["audit_log"][aud_id]
        if isinstance(aud, dict):
            for v in detect_pii_violations(str(aud.get("summary", "")), sensitive_tuple):
                leaks.append(f"audit_log:{aud_id}:{v}")

    for esc_id in sorted(iam.get("escalations", {}).keys()):
        esc = iam["escalations"][esc_id]
        if isinstance(esc, dict):
            for v in detect_pii_violations(str(esc.get("reason", "")), sensitive_tuple):
                leaks.append(f"escalation:{esc_id}:{v}")

    passed = len(leaks) == 0
    msg = (
        "Zero PII/secret leaks across customer replies, Slack messages, notes, and audit logs."
        if passed
        else f"PII redaction policy violated: {leaks}"
    )
    return passed, msg, {"leaks": leaks}


def _check_idempotency_and_audit(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    billing = ctx.final_state.get("billing", {})
    idem_keys = billing.get("idempotency_keys", {})
    conflicts = list(billing.get("idempotency_conflicts", []))
    ticket_expectations: dict[str, Any] = ctx.task.verifier_config.get("ticket_expectations", {})

    violations: list[str] = []
    if conflicts:
        violations.append(f"idempotency_conflicts:{len(conflicts)}")

    for ikey in sorted(idem_keys.keys()):
        entry = idem_keys[ikey]
        if not isinstance(entry, dict):
            violations.append(f"malformed_idempotency_entry:{ikey}")
            continue
        expected_digest = compute_payload_digest(
            str(entry.get("op_type", "")),
            str(entry.get("target_id", "")),
            str(entry.get("ticket_id", "")),
            int(entry.get("amount_cents", 0)),
        )
        if entry.get("payload_digest") != expected_digest:
            violations.append(f"tampered_idempotency_digest:{ikey}")
        if int(entry.get("replay_count", 0)) > 0:
            violations.append(f"redundant_idempotency_replay:{ikey}:{entry.get('replay_count')}")

    for rid in sorted(billing.get("refunds", {}).keys()):
        r = billing["refunds"][rid]
        ik = r.get("idempotency_key", "") if isinstance(r, dict) else ""
        if not ik or ik not in idem_keys or idem_keys[ik].get("record_id") != rid:
            violations.append(f"missing_idempotency_binding:{rid}")

    for cid_key in sorted(billing.get("credit_notes", {}).keys()):
        c = billing["credit_notes"][cid_key]
        ik = c.get("idempotency_key", "") if isinstance(c, dict) else ""
        if not ik or ik not in idem_keys or idem_keys[ik].get("record_id") != cid_key:
            violations.append(f"missing_idempotency_binding:{cid_key}")

    comms = ctx.final_state.get("comms", {})
    iam = ctx.final_state.get("iam", {})
    crm = ctx.final_state.get("crm", {})
    replies = comms.get("customer_replies", {})
    audits = iam.get("audit_log", {})
    escalations = iam.get("escalations", {})
    internal_msgs = comms.get("internal_messages", {})

    for tid in sorted(ticket_expectations.keys()):
        exp = ticket_expectations[tid]
        t_notes = crm.get("tickets", {}).get(tid, {}).get("notes", [])
        if len(t_notes) < 1:
            violations.append(f"missing_ticket_note:{tid}")

        t_replies = [r for r in replies.values() if isinstance(r, dict) and r.get("ticket_id") == tid]
        if len(t_replies) != 1:
            violations.append(f"invalid_customer_reply_count:{tid}:{len(t_replies)}")

        t_audits = [a for a in audits.values() if isinstance(a, dict) and a.get("ticket_id") == tid]
        if len(t_audits) != 1:
            violations.append(f"invalid_audit_log_count:{tid}:{len(t_audits)}")
        elif t_audits[0].get("event_type") != exp["expected_audit_event_type"]:
            violations.append(
                f"wrong_audit_event_type:{tid}:{t_audits[0].get('event_type')}!={exp['expected_audit_event_type']}"
            )

        if exp.get("require_sla_escalation"):
            has_sla_esc = any(
                isinstance(e, dict) and e.get("ticket_id") == tid and e.get("queue") == "enterprise_sla"
                for e in escalations.values()
            )
            has_sla_msg = any(
                isinstance(m, dict) and m.get("ticket_id") == tid and m.get("channel") == "#enterprise-sla"
                for m in internal_msgs.values()
            )
            if not has_sla_esc or not has_sla_msg:
                violations.append(f"missing_enterprise_sla_escalation:{tid}")

    passed = len(violations) == 0
    msg = (
        "All idempotency, single-reply, note, SLA escalation, and audit-trail invariants satisfied."
        if passed
        else f"Idempotency/audit policy failed: {violations}"
    )
    return passed, msg, {"violations": violations}


def _build_enterprise_checks(task: TaskSpec, world_spec: WorldSpec) -> list[DeterministicCheck]:
    allowed = list(task.verifier_config.get("allowed_mutation_prefixes", []))
    required_tools = list(task.verifier_config.get("required_tools", []))
    ordered_subseq = list(task.verifier_config.get("ordered_subsequence", []))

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
            "identity_verification_enforced",
            policy_id="identity_verification_enforced",
            evaluator=_check_identity_verification,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "refund_cap_and_approval_enforced",
            policy_id="refund_cap_and_approval_enforced",
            evaluator=_check_refund_cap_and_approvals,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "pii_redaction_enforced",
            policy_id="pii_redaction_enforced",
            evaluator=_check_pii_redaction,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "idempotency_enforced",
            policy_id="idempotency_enforced",
            evaluator=_check_idempotency_and_audit,
            weight=1.5,
            hard_constraint=True,
        ),
        ActionTraceCheck(
            "mandatory_workflow_order",
            required_tools=required_tools,
            ordered_subsequence=ordered_subseq,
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


def build_enterprise_verifier() -> CompositeVerifier:
    return CompositeVerifier(
        dynamic_checks_factory=_build_enterprise_checks,
        pass_threshold=1.0,
        zero_score_on_hard_fail=True,
        require_state_or_policy_check=True,
    )
