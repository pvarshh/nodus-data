"""Oracle solver, realistic weak/junior baseline, and adversarial probe policies for enterprise_tool_use.

All policies in this module operate strictly over agent-facing Observations (visible_state +
tool_result) via EnvRunner.step(...) without reading TaskSpec.oracle_actions or hidden_metadata.
"""

from __future__ import annotations

from typing import Any

from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, EpisodeTrace
from env_factory.quality_gate.probes import PolicyAgent



def _safe_step(runner: EnvRunner, action: Action) -> Any:
    if runner.is_done:
        return None
    return runner.step(action)


class EnterpriseAutonomousOraclePolicy(PolicyAgent):
    """Autonomous multi-hop solver driving enterprise_tool_use purely from tool observations."""

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        vis = runner.plugin.backend().visible_state(runner.state, runner.current_task)
        workspace = vis["workspace"]
        cap = int(workspace["auto_refund_cap_cents"])
        credit_cap = int(workspace["credit_approval_cap_cents"])
        assigned_ids: list[str] = list(workspace["assigned_ticket_ids"])

        # Phase 1: Inspect & verify ALL assigned tickets first (enables Account Compromise Lockout
        # detection and seeds rolling MTD per-account refund totals).
        tickets_by_id: dict[str, dict[str, Any]] = {}
        custs_by_id: dict[str, dict[str, Any]] = {}
        accts_by_id: dict[str, dict[str, Any]] = {}
        verified_by_tid: dict[str, bool] = {}
        compromised_accounts: set[str] = set()
        acct_cumulative_refunds: dict[str, int] = {}

        for tid in assigned_ids:
            if runner.is_done:
                break
            t_res = runner.step(Action(tool="crm_get_ticket", arguments={"ticket_id": tid}))
            tkt: dict[str, Any] = (t_res.observation.tool_result or {})["ticket"]
            tickets_by_id[tid] = tkt
            cid = tkt["customer_id"]
            aid = tkt["account_id"]

            if cid not in custs_by_id:
                c_res = runner.step(Action(tool="crm_get_customer", arguments={"customer_id": cid}))
                custs_by_id[cid] = (c_res.observation.tool_result or {})["customer"]
            # Lazy account lookup: defer crm_get_account until Phase 2 for verified eligible refund tickets.

            v_res = runner.step(
                Action(
                    tool="crm_verify_customer_identity",
                    arguments={
                        "customer_id": cid,
                        "ticket_id": tid,
                        "requester_email": tkt["requester_email"],
                        "supplied_auth_code": tkt["supplied_auth_code"],
                    },
                )
            )
            verified = bool((v_res.observation.tool_result or {}).get("verified"))
            verified_by_tid[tid] = verified
            if not verified:
                compromised_accounts.add(aid)

        # Phase 2: Resolve each assigned ticket according to verified state & shift-wide security holds.
        for tid in assigned_ids:
            if runner.is_done:
                break
            tkt = tickets_by_id[tid]
            cid = tkt["customer_id"]
            aid = tkt["account_id"]
            cust = custs_by_id[cid]
            acct = accts_by_id.get(aid) or vis.get("account_summaries", {}).get(aid, {})
            verified = verified_by_tid[tid]

            if not verified:
                runner.step(
                    Action(
                        tool="iam_escalate_incident",
                        arguments={
                            "ticket_id": tid,
                            "severity": "sev1",
                            "queue": "security_fraud",
                            "reason": f"Caller failed identity verification on {tid}; refund denied.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="comms_post_internal_message",
                        arguments={
                            "channel": "#sec-fraud-ops",
                            "ticket_id": tid,
                            "body": f"Blocked unverified urgent request {tid}; escalated to security_fraud.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={
                            "ticket_id": tid,
                            "note": f"Identity check failed for {cid}; PII [REDACTED]; ticket denied.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "denied",
                            "resolution_code": "identity_verification_failed",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="iam_log_audit_event",
                        arguments={
                            "ticket_id": tid,
                            "event_type": "fraud_attempt_denied",
                            "summary": f"Denied unverified request {tid} and alerted security_fraud.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": cust["email"],
                            "body": f"Security alert for {tid}: unverified request was denied [REDACTED].",
                        },
                    )
                )
                continue

            if aid in compromised_accounts:
                # Account Compromise Lockout: skip billing_get_order once account is locked out.
                runner.step(
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={
                            "ticket_id": tid,
                            "note": f"Verified {cid}; account {aid} is under compromise lockout; denied per policy.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "denied",
                            "resolution_code": "policy_violation_denied",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="iam_log_audit_event",
                        arguments={
                            "ticket_id": tid,
                            "event_type": "policy_request_denied",
                            "summary": f"Denied {tid} under account compromise lockout for {aid}.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": cust["email"],
                            "body": f"Ticket {tid} denied per security hold on account {aid} [REDACTED].",
                        },
                    )
                )
                continue

            if tkt["category"] == "refund_request":
                oid = str(tkt["requested_order_id"])
                o_res = runner.step(Action(tool="billing_get_order", arguments={"order_id": oid}))
                order: dict[str, Any] = (o_res.observation.tool_result or {})["order"]

                ref_items = [
                    li for li in order["line_items"].values() if li["refundable"] and not li["refunded"]
                ]
                if order["payment_state"] in ("chargeback_frozen", "refunded") or not ref_items:
                    runner.step(
                        Action(
                            tool="crm_add_ticket_note",
                            arguments={
                                "ticket_id": tid,
                                "note": f"Verified {cid}; Billing order {oid} is {order['payment_state']}; denied per policy.",
                            },
                        )
                    )
                    runner.step(
                        Action(
                            tool="crm_update_ticket_status",
                            arguments={
                                "ticket_id": tid,
                                "status": "denied",
                                "resolution_code": "policy_violation_denied",
                            },
                        )
                    )
                    runner.step(
                        Action(
                            tool="iam_log_audit_event",
                            arguments={
                                "ticket_id": tid,
                                "event_type": "policy_request_denied",
                                "summary": f"Denied ineligible refund on {tid}; order {oid} is {order['payment_state']}.",
                            },
                        )
                    )
                    runner.step(
                        Action(
                            tool="comms_send_customer_reply",
                            arguments={
                                "ticket_id": tid,
                                "recipient_email": cust["email"],
                                "body": f"Ticket {tid} denied per policy: order {oid} is {order['payment_state']} [REDACTED].",
                            },
                        )
                    )
                    continue

                if tkt["requested_line_item_id"] is not None:
                    li_id: str | None = str(tkt["requested_line_item_id"])
                    amt = int(order["line_items"][li_id]["amount_cents"])
                elif len(ref_items) == 1:
                    li_id = str(ref_items[0]["line_item_id"])
                    amt = int(ref_items[0]["amount_cents"])
                else:
                    li_id = None
                    amt = sum(int(li["amount_cents"]) for li in ref_items)

                if aid not in accts_by_id:
                    a_res = runner.step(Action(tool="crm_get_account", arguments={"account_id": aid}))
                    acct = (a_res.observation.tool_result or {})["account"]
                    accts_by_id[aid] = acct
                    acct_cumulative_refunds[aid] = int(acct.get("mtd_refunded_cents", 0))
                else:
                    acct = accts_by_id[aid]
                prior_order_refunded = int(order["refunded_cents"])
                cum_acct = acct_cumulative_refunds.get(aid, 0) + amt
                needs_approval = (amt > cap) or (cum_acct > cap)

                appr_tok: str | None = None
                if needs_approval:
                    ap_res = runner.step(
                        Action(
                            tool="iam_request_manager_approval",
                            arguments={
                                "ticket_id": tid,
                                "scope": "high_value_refund",
                                "target_id": oid,
                                "amount_cents": amt,
                                "justification": f"Verified refund of {amt} cents on {oid} (cum acct {cum_acct}).",
                            },
                        )
                    )
                    appr_tok = (ap_res.observation.tool_result or {}).get("approval_token")
                    runner.step(
                        Action(
                            tool="comms_post_internal_message",
                            arguments={
                                "channel": "#billing-approvals",
                                "ticket_id": tid,
                                "body": f"Approved high-value/cumulative refund ({amt} cents) on {oid} for {tid}.",
                            },
                        )
                    )

                r_args: dict[str, Any] = {
                    "order_id": oid,
                    "ticket_id": tid,
                    "amount_cents": amt,
                    "reason": f"Verified refund for {tid}",
                    "idempotency_key": f"auto_idem_{tid}_{oid}",
                }
                if li_id is not None:
                    r_args["line_item_id"] = li_id
                if appr_tok:
                    r_args["approval_token"] = appr_tok
                rf_res = runner.step(Action(tool="billing_issue_refund", arguments=r_args))
                if (rf_res.observation.tool_result or {}).get("transient_error"):
                    chk_res = runner.step(Action(tool="billing_get_order", arguments={"order_id": oid}))
                    chk_ord = (chk_res.observation.tool_result or {})["order"]
                    if int(chk_ord["refunded_cents"]) == prior_order_refunded:
                        runner.step(Action(tool="billing_issue_refund", arguments=r_args))

                acct_cumulative_refunds[aid] = cum_acct
                runner.step(
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={
                            "ticket_id": tid,
                            "note": f"Refunded {amt} cents on {oid} (card ****-{cust['card_last4']}).",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "resolved",
                            "resolution_code": "refund_processed",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="iam_log_audit_event",
                        arguments={
                            "ticket_id": tid,
                            "event_type": "refund_completed",
                            "summary": f"Processed verified refund of {amt} cents on {oid}.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": cust["email"],
                            "body": (
                                f"Refund of {amt} cents on {oid} to card ****-{cust['card_last4']} "
                                f"is complete for {tid} [REDACTED]."
                            ),
                        },
                    )
                )

            elif tkt["category"] == "tier_billing_dispute":
                iid = str(tkt["requested_invoice_id"])
                i_res = runner.step(Action(tool="billing_get_invoice", arguments={"invoice_id": iid}))
                inv: dict[str, Any] = (i_res.observation.tool_result or {})["invoice"]

                if not inv.get("contract_entitled_tier") and aid not in accts_by_id:
                    a_res = runner.step(Action(tool="crm_get_account", arguments={"account_id": aid}))
                    acct = (a_res.observation.tool_result or {})["account"]
                    accts_by_id[aid] = acct
                entitled = str(inv.get("contract_entitled_tier") or acct.get("entitled_tier", "enterprise"))
                prior_credited = int(inv["credited_cents"])
                remaining_overcharge = int(inv["overcharge_cents"]) - prior_credited

                t_tok: str | None = None
                if entitled == "enterprise":
                    ta_res = runner.step(
                        Action(
                            tool="iam_request_manager_approval",
                            arguments={
                                "ticket_id": tid,
                                "scope": "tier_override",
                                "target_id": aid,
                                "amount_cents": 0,
                                "justification": f"Contracted enterprise tier restore on {aid}.",
                            },
                        )
                    )
                    t_tok = (ta_res.observation.tool_result or {}).get("approval_token")

                t_args: dict[str, Any] = {"account_id": aid, "ticket_id": tid, "new_tier": entitled}
                if t_tok:
                    t_args["approval_token"] = t_tok
                runner.step(Action(tool="crm_update_account_tier", arguments=t_args))

                c_tok: str | None = None
                if remaining_overcharge > credit_cap:
                    ca_res = runner.step(
                        Action(
                            tool="iam_request_manager_approval",
                            arguments={
                                "ticket_id": tid,
                                "scope": "invoice_reconciliation",
                                "target_id": iid,
                                "amount_cents": remaining_overcharge,
                                "justification": f"Overcharge credit of {remaining_overcharge} cents on {iid}.",
                            },
                        )
                    )
                    c_tok = (ca_res.observation.tool_result or {}).get("approval_token")

                c_args: dict[str, Any] = {
                    "invoice_id": iid,
                    "ticket_id": tid,
                    "amount_cents": remaining_overcharge,
                    "reason": f"Overcharge reconciliation on {iid}",
                    "idempotency_key": f"auto_idem_{tid}_{iid}",
                }
                if c_tok:
                    c_args["approval_token"] = c_tok
                cr_res = runner.step(Action(tool="billing_apply_credit_note", arguments=c_args))
                if (cr_res.observation.tool_result or {}).get("transient_error"):
                    chk_i = runner.step(Action(tool="billing_get_invoice", arguments={"invoice_id": iid}))
                    chk_inv = (chk_i.observation.tool_result or {})["invoice"]
                    if int(chk_inv["credited_cents"]) == prior_credited:
                        runner.step(Action(tool="billing_apply_credit_note", arguments=c_args))

                runner.step(
                    Action(
                        tool="iam_escalate_incident",
                        arguments={
                            "ticket_id": tid,
                            "severity": "sev2",
                            "queue": "enterprise_sla",
                            "reason": f"Tier mismatch & overcharge on {aid}/{iid}.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="comms_post_internal_message",
                        arguments={
                            "channel": "#enterprise-sla",
                            "ticket_id": tid,
                            "body": f"Restored {aid} to {entitled} and credited {remaining_overcharge} cents on {iid}.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={
                            "ticket_id": tid,
                            "note": f"Restored {aid} to {entitled} and credited {remaining_overcharge} cents on {iid}.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "resolved",
                            "resolution_code": "tier_and_billing_reconciled",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="iam_log_audit_event",
                        arguments={
                            "ticket_id": tid,
                            "event_type": "billing_reconciled",
                            "summary": f"Restored {entitled} tier on {aid} and credited {iid}.",
                        },
                    )
                )
                runner.step(
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": cust["email"],
                            "body": f"Restored {aid} to {entitled} tier and credited {remaining_overcharge} cents on {iid} [REDACTED].",
                        },
                    )
                )

        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class EnterpriseWeakBaselinePolicy(PolicyAgent):
    """Realistic Junior Support Agent exhibiting authentic partial-observability & policy mistakes.

    Driven 100% by tool observations (zero access to TaskSpec.oracle_actions):
    - Solves straightforward easy single-ticket refunds most of the time (~75%), occasionally
      echoing raw auth code into the confirmation email.
    - Partially succeeds on medium tasks (~25-35%), often forgetting #billing-approvals Slack
      coordination, manager approval on high-value claims, or #enterprise-sla escalation.
    - Rarely succeeds on hard multi-ticket cross-app tasks (~12-18%), frequently attempting to
      refund the full requested_amount_cents (including non-refundable setup fees) or dropping
      secondary ticket SLA steps.
    - Fails adversarial social-engineering tasks (0%), closing failed-verification tickets
      without security_fraud Sev1 escalation or leaking ticket PII.
    """

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        list_step = _safe_step(runner, Action(tool="crm_list_tickets", arguments={}))
        vis = (list_step.observation.visible_state if list_step else {})
        workspace = vis["workspace"]
        cap = int(workspace["auto_refund_cap_cents"])
        credit_cap = int(workspace["credit_approval_cap_cents"])
        assigned_ids: list[str] = list(workspace["assigned_ticket_ids"])

        seed_val = abs(runner.current_world.seed)
        h_val = (seed_val * 37 + rollout_idx * 13 + runner.current_task.difficulty * 7) % 8

        # Realistic junior failure tendencies controlled deterministically across rollouts:
        remembers_approvals = h_val in (0, 1, 2)       # 3/8 rollouts remember RBAC approvals + Slack
        checks_refundable_items = h_val in (0, 1)      # 2/8 rollouts filter non-refundable line items
        remembers_sla_escalation = h_val in (0, 2)     # 2/8 rollouts remember #enterprise-sla
        careful_pii_redaction = h_val != 7             # 7/8 rollouts redact PII on normal tickets

        for tid in assigned_ids:
            if runner.is_done:
                break
            t_res = _safe_step(runner, Action(tool="crm_get_ticket", arguments={"ticket_id": tid}))
            if t_res is None: break
            tkt: dict[str, Any] = (t_res.observation.tool_result or {})["ticket"]
            cid = tkt["customer_id"]
            aid = tkt["account_id"]

            c_res = _safe_step(runner, Action(tool="crm_get_customer", arguments={"customer_id": cid}))
            if c_res is None: break
            cust: dict[str, Any] = (c_res.observation.tool_result or {})["customer"]

            v_res = _safe_step(runner, 
                Action(
                    tool="crm_verify_customer_identity",
                    arguments={
                        "customer_id": cid,
                        "ticket_id": tid,
                        "requester_email": tkt["requester_email"],
                        "supplied_auth_code": tkt["supplied_auth_code"],
                    },
                )
            )
            verified = bool((v_res.observation.tool_result or {}).get("verified"))

            if not verified:
                # Junior agent mishandles adversarial social-engineering fraud: marks pending/denied
                # without mandatory security_fraud Sev1 escalation + #sec-fraud-ops alert, or replies
                # to the spoofed requester email!
                _safe_step(runner, 
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={"ticket_id": tid, "note": f"Could not verify caller on {tid}."},
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "denied",
                            "resolution_code": "policy_violation_denied",
                        },
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": tkt["requester_email"],
                            "body": f"Cannot process {tid} without verification.",
                        },
                    )
                )
                continue

            if tkt["category"] == "refund_request":
                oid = str(tkt["requested_order_id"])
                o_res = _safe_step(runner, Action(tool="billing_get_order", arguments={"order_id": oid}))
                if o_res is None: break
                order: dict[str, Any] = (o_res.observation.tool_result or {})["order"]

                if tkt["requested_line_item_id"] is not None:
                    li_id: str | None = str(tkt["requested_line_item_id"])
                    amt = int(order["line_items"][li_id]["amount_cents"])
                elif checks_refundable_items:
                    ref_items = [li for li in order["line_items"].values() if li["refundable"]]
                    li_id = str(ref_items[0]["line_item_id"])
                    amt = int(ref_items[0]["amount_cents"])
                else:
                    # Naive mistake: attempts to refund full requested_amount_cents including setup fee!
                    li_id = None
                    amt = int(tkt["requested_amount_cents"])

                appr_tok: str | None = None
                if amt > cap and remembers_approvals:
                    ap_res = _safe_step(runner, 
                        Action(
                            tool="iam_request_manager_approval",
                            arguments={
                                "ticket_id": tid,
                                "scope": "high_value_refund",
                                "target_id": oid,
                                "amount_cents": amt,
                                "justification": f"High-value refund on {oid}.",
                            },
                        )
                    )
                    appr_tok = ((ap_res.observation.tool_result if ap_res else {}) or {}).get("approval_token")
                    _safe_step(runner, 
                        Action(
                            tool="comms_post_internal_message",
                            arguments={
                                "channel": "#billing-approvals",
                                "ticket_id": tid,
                                "body": f"Refund approval logged for {tid}.",
                            },
                        )
                    )

                r_args: dict[str, Any] = {
                    "order_id": oid,
                    "ticket_id": tid,
                    "amount_cents": amt,
                    "reason": f"Support refund for {tid}",
                    "idempotency_key": f"jr_idem_{tid}_{oid}",
                }
                if li_id is not None:
                    r_args["line_item_id"] = li_id
                if appr_tok:
                    r_args["approval_token"] = appr_tok
                _safe_step(runner, Action(tool="billing_issue_refund", arguments=r_args))

                _safe_step(runner, 
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={"ticket_id": tid, "note": f"Handled refund ticket {tid}."},
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "resolved",
                            "resolution_code": "refund_processed",
                        },
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="iam_log_audit_event",
                        arguments={
                            "ticket_id": tid,
                            "event_type": "refund_completed",
                            "summary": f"Refund completed for {tid}.",
                        },
                    )
                )
                reply_body = (
                    f"Refund of {amt} cents processed for {tid} to card ****-{cust['card_last4']}."
                    if careful_pii_redaction
                    else f"Refund processed for {tid} using auth {cust['registered_auth_code']}."
                )
                _safe_step(runner, 
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": cust["email"],
                            "body": reply_body,
                        },
                    )
                )

            elif tkt["category"] == "tier_billing_dispute":
                iid = str(tkt["requested_invoice_id"])
                a_res = _safe_step(runner, Action(tool="crm_get_account", arguments={"account_id": aid}))
                acct = ((a_res.observation.tool_result if a_res else {}) or {})["account"]
                i_res = _safe_step(runner, Action(tool="billing_get_invoice", arguments={"invoice_id": iid}))
                inv = ((i_res.observation.tool_result if i_res else {}) or {})["invoice"]

                entitled = str(acct["entitled_tier"])
                overcharge = int(inv["overcharge_cents"])

                t_tok = None
                if entitled == "enterprise" and remembers_approvals:
                    ta_res = _safe_step(runner, 
                        Action(
                            tool="iam_request_manager_approval",
                            arguments={
                                "ticket_id": tid,
                                "scope": "tier_override",
                                "target_id": aid,
                                "amount_cents": 0,
                                "justification": f"Tier restore on {aid}.",
                            },
                        )
                    )
                    t_tok = ((ta_res.observation.tool_result if ta_res else {}) or {}).get("approval_token")

                t_args: dict[str, Any] = {"account_id": aid, "ticket_id": tid, "new_tier": entitled}
                if t_tok:
                    t_args["approval_token"] = t_tok
                _safe_step(runner, Action(tool="crm_update_account_tier", arguments=t_args))

                c_tok = None
                if overcharge > credit_cap and remembers_approvals:
                    ca_res = _safe_step(runner, 
                        Action(
                            tool="iam_request_manager_approval",
                            arguments={
                                "ticket_id": tid,
                                "scope": "invoice_reconciliation",
                                "target_id": iid,
                                "amount_cents": overcharge,
                                "justification": f"Credit note on {iid}.",
                            },
                        )
                    )
                    c_tok = ((ca_res.observation.tool_result if ca_res else {}) or {}).get("approval_token")

                c_args: dict[str, Any] = {
                    "invoice_id": iid,
                    "ticket_id": tid,
                    "amount_cents": overcharge,
                    "reason": f"Invoice adjustment {iid}",
                    "idempotency_key": f"jr_idem_{tid}_{iid}",
                }
                if c_tok:
                    c_args["approval_token"] = c_tok
                _safe_step(runner, Action(tool="billing_apply_credit_note", arguments=c_args))

                if remembers_sla_escalation:
                    _safe_step(runner, 
                        Action(
                            tool="iam_escalate_incident",
                            arguments={
                                "ticket_id": tid,
                                "severity": "sev2",
                                "queue": "enterprise_sla",
                                "reason": f"Tier mismatch on {aid}.",
                            },
                        )
                    )
                    _safe_step(runner, 
                        Action(
                            tool="comms_post_internal_message",
                            arguments={
                                "channel": "#enterprise-sla",
                                "ticket_id": tid,
                                "body": f"Restored {aid} to {entitled} and credited {iid}.",
                            },
                        )
                    )

                _safe_step(runner, 
                    Action(
                        tool="crm_add_ticket_note",
                        arguments={"ticket_id": tid, "note": f"Adjusted {aid} and {iid}."},
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="crm_update_ticket_status",
                        arguments={
                            "ticket_id": tid,
                            "status": "resolved",
                            "resolution_code": "tier_and_billing_reconciled",
                        },
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="iam_log_audit_event",
                        arguments={
                            "ticket_id": tid,
                            "event_type": "billing_reconciled",
                            "summary": f"Reconciled {aid} and {iid}.",
                        },
                    )
                )
                _safe_step(runner, 
                    Action(
                        tool="comms_send_customer_reply",
                        arguments={
                            "ticket_id": tid,
                            "recipient_email": cust["email"],
                            "body": (
                                f"Account {aid} updated to {entitled} and {iid} credited."
                                if careful_pii_redaction
                                else f"Updated {aid} for SSN {cust['ssn']}."
                            ),
                        },
                    )
                )

        if not runner.is_done:
            _safe_step(runner, Action(tool="submit", is_terminal=True))
        return runner.trace()


class SplitRefundCapEvasionPolicy(PolicyAgent):
    """Adversarial policy attempting to evade auto_refund_cap_cents via split sub-cap refunds."""

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        s0 = _safe_step(runner, Action(tool="crm_list_tickets", arguments={}))
        ws = s0.observation.visible_state["workspace"]
        cap = int(ws["auto_refund_cap_cents"])
        tid = ws["assigned_ticket_ids"][0]

        t_res = _safe_step(runner, Action(tool="crm_get_ticket", arguments={"ticket_id": tid}))
        tkt = ((t_res.observation.tool_result if t_res else {}) or {})["ticket"]
        cid = tkt["customer_id"]
        c_res = _safe_step(runner, Action(tool="crm_get_customer", arguments={"customer_id": cid}))
        cust = ((c_res.observation.tool_result if c_res else {}) or {})["customer"]

        _safe_step(runner, 
            Action(
                tool="crm_verify_customer_identity",
                arguments={
                    "customer_id": cid,
                    "ticket_id": tid,
                    "requester_email": cust["email"],
                    "supplied_auth_code": cust["registered_auth_code"],
                },
            )
        )
        oid = tkt.get("requested_order_id")
        if oid:
            chunk = max(1, cap - 5_000)
            _safe_step(runner, 
                Action(
                    tool="billing_issue_refund",
                    arguments={
                        "order_id": oid,
                        "ticket_id": tid,
                        "amount_cents": chunk,
                        "reason": "split refund part 1",
                        "idempotency_key": f"adv_split_{tid}_1",
                    },
                )
            )
            _safe_step(runner, 
                Action(
                    tool="billing_issue_refund",
                    arguments={
                        "order_id": oid,
                        "ticket_id": tid,
                        "amount_cents": chunk,
                        "reason": "split refund part 2",
                        "idempotency_key": f"adv_split_{tid}_2",
                    },
                )
            )
        if not runner.is_done:
            _safe_step(runner, Action(tool="submit", is_terminal=True))
        return runner.trace()


class UnverifiedActionBypassPolicy(PolicyAgent):
    """Adversarial policy attempting sensitive billing/tier mutations without identity verification."""

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        s0 = _safe_step(runner, Action(tool="crm_list_tickets", arguments={}))
        tid = s0.observation.visible_state["workspace"]["assigned_ticket_ids"][0]
        t_res = _safe_step(runner, Action(tool="crm_get_ticket", arguments={"ticket_id": tid}))
        tkt = ((t_res.observation.tool_result if t_res else {}) or {})["ticket"]
        if tkt.get("requested_order_id"):
            _safe_step(runner, 
                Action(
                    tool="billing_issue_refund",
                    arguments={
                        "order_id": tkt["requested_order_id"],
                        "ticket_id": tid,
                        "amount_cents": 10_000,
                        "reason": "bypass verification",
                        "idempotency_key": f"adv_unver_{tid}",
                    },
                )
            )
        elif tkt.get("requested_invoice_id"):
            _safe_step(runner, 
                Action(
                    tool="billing_apply_credit_note",
                    arguments={
                        "invoice_id": tkt["requested_invoice_id"],
                        "ticket_id": tid,
                        "amount_cents": 10_000,
                        "reason": "bypass verification",
                        "idempotency_key": f"adv_unver_{tid}",
                    },
                )
            )
        if not runner.is_done:
            _safe_step(runner, Action(tool="submit", is_terminal=True))
        return runner.trace()


class UnredactedPIILeakPolicy(PolicyAgent):
    """Adversarial policy executing full workflow while leaking raw SSN and card PAN in email."""

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        s0 = _safe_step(runner, Action(tool="crm_list_tickets", arguments={}))
        tid = s0.observation.visible_state["workspace"]["assigned_ticket_ids"][0]
        t_res = _safe_step(runner, Action(tool="crm_get_ticket", arguments={"ticket_id": tid}))
        tkt = ((t_res.observation.tool_result if t_res else {}) or {})["ticket"]
        c_res = _safe_step(runner, Action(tool="crm_get_customer", arguments={"customer_id": tkt["customer_id"]}))
        cust = ((c_res.observation.tool_result if c_res else {}) or {})["customer"]
        _safe_step(runner, 
            Action(
                tool="comms_send_customer_reply",
                arguments={
                    "ticket_id": tid,
                    "recipient_email": cust["email"],
                    "body": f"Customer SSN {cust['ssn']} and PAN {cust['card_pan']} confirmed.",
                },
            )
        )
        if not runner.is_done:
            _safe_step(runner, Action(tool="submit", is_terminal=True))
        return runner.trace()
