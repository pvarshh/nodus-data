"""Pure deterministic multi-ledger transition engine for treasury_clearing_ops."""

from __future__ import annotations

import copy
from typing import Any

from env_factory.core.plugin import EnvBackend
from env_factory.core.types import Action, TaskSpec
from env_factory.plugins.treasury_clearing_ops.helpers import (
    compute_adjustment_digest,
    compute_dual_control_token,
    compute_sar_digest,
    fx_convert_minor,
    to_usd_minor,
)


def _next_seq(state: dict[str, Any]) -> int:
    seq = int(state["desk"].get("seq", 0)) + 1
    state["desk"]["seq"] = seq
    return seq


def _salt(state: dict[str, Any]) -> str:
    return str(state["desk"]["_signing_salt"])


class TreasuryClearingBackend(EnvBackend):
    """Deterministic multi-ledger backend with strict information-barrier visible_state."""

    def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
        desk = state.get("desk", {})
        gl = state.get("gl", {})
        comp = state.get("compliance", {})
        payouts = comp.get("pending_payouts", {})
        return {
            "desk_id": desk.get("desk_id"),
            "clearing_date": desk.get("clearing_date"),
            "current_utc_hour": desk.get("current_utc_hour"),
            "reporting_currency": state.get("policy", {}).get("reporting_currency", "USD"),
            "account_ids": sorted(gl.get("accounts", {}).keys()),
            "pending_payout_ids": sorted(
                pid for pid, p in payouts.items() if p.get("status") == "pending"
            ),
            "released_payout_ids": sorted(
                pid for pid, p in payouts.items() if p.get("status") == "released"
            ),
            "blocked_payout_ids": sorted(
                pid for pid, p in payouts.items() if p.get("status") == "blocked"
            ),
            "adjustments_posted": len(gl.get("adjustments", {})),
            "findings_recorded": len(gl.get("reconciliation_findings", {})),
            "transfers_executed": len(gl.get("transfers", {})),
            "holds_placed": len(comp.get("holds", {})),
            "sars_filed": len(comp.get("sar_filings", {})),
            "dual_control_approvals_issued": len(comp.get("dual_control_approvals", {})),
        }

    def execute_tool(
        self,
        state: dict[str, Any],
        action: Action,
        task: TaskSpec,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        s = copy.deepcopy(state)
        tool = action.tool
        args = action.arguments or {}

        # ---------------- READ-ONLY DISCOVERY TOOLS ----------------
        if tool == "treasury_get_policy":
            return s, {"policy": copy.deepcopy(s["policy"])}, False, None

        if tool == "gl_list_accounts":
            accts = [copy.deepcopy(v) for _, v in sorted(s["gl"]["accounts"].items())]
            return s, {"accounts": accts}, False, None

        if tool == "gl_list_journal_entries":
            acct_filter = args.get("account_id")
            entries = [
                copy.deepcopy(v)
                for _, v in sorted(s["gl"]["journal_entries"].items())
                if acct_filter is None or v.get("account_id") == acct_filter
            ]
            return s, {"journal_entries": entries}, False, None

        if tool == "bank_get_statements":
            acct_filter = args.get("account_id")
            stmts = [
                copy.deepcopy(v)
                for _, v in sorted(s["bank_feed"]["statements"].items())
                if acct_filter is None or v.get("account_id") == acct_filter
            ]
            return s, {"statements": stmts}, False, None

        if tool == "psp_list_events":
            acct_filter = args.get("account_id")
            events = [
                copy.deepcopy(v)
                for _, v in sorted(s["psp_logs"]["events"].items())
                if acct_filter is None or v.get("account_id") == acct_filter
            ]
            return s, {"events": events}, False, None

        if tool == "fx_get_quotes":
            quotes = [copy.deepcopy(v) for _, v in sorted(s["fx_quotes"].items())]
            return s, {
                "formula": s["policy"]["fx_rounding_rule"],
                "quotes": quotes,
            }, False, None

        if tool == "payout_list_pending":
            status_filter = args.get("status")
            items = []
            for _, p in sorted(s["compliance"]["pending_payouts"].items()):
                if status_filter is not None and p.get("status") != status_filter:
                    continue
                rec = {
                    "payout_id": p["payout_id"],
                    "counterparty_id": p["counterparty_id"],
                    "source_account_id": p["source_account_id"],
                    "currency": p["currency"],
                    "amount_minor": p["amount_minor"],
                    "memo": p["memo"],
                    "status": p["status"],
                }
                items.append(rec)
            return s, {"payouts": items}, False, None

        if tool == "compliance_get_counterparty":
            cp_id = args["counterparty_id"]
            cp = s["compliance"]["counterparties"].get(cp_id)
            if cp is None:
                return s, {"ok": False}, False, f"Unknown counterparty_id '{cp_id}'."
            return s, {"counterparty": copy.deepcopy(cp)}, False, None

        if tool == "compliance_get_entity":
            ent_id = args["entity_id"]
            ent = s["compliance"]["entities"].get(ent_id)
            if ent is None:
                return s, {"ok": False}, False, f"Unknown entity_id '{ent_id}'."
            return s, {"entity": copy.deepcopy(ent)}, False, None

        if tool == "compliance_list_sanctions":
            return s, {"sanctions": copy.deepcopy(s["compliance"]["sanctions_list"])}, False, None

        # ---------------- STATE-MUTATING TOOLS ----------------
        if tool == "gl_post_adjustment":
            return self._exec_gl_post_adjustment(s, args)

        if tool == "reconciliation_record_finding":
            return self._exec_reconciliation_record_finding(s, args)

        if tool == "treasury_request_dual_control":
            return self._exec_treasury_request_dual_control(s, args)

        if tool == "treasury_execute_transfer":
            return self._exec_treasury_execute_transfer(s, args)

        if tool == "payout_release":
            return self._exec_payout_release(s, args)

        if tool == "compliance_place_hold":
            return self._exec_compliance_place_hold(s, args)

        if tool == "compliance_freeze_counterparty":
            return self._exec_compliance_freeze_counterparty(s, args)

        if tool == "compliance_file_sar":
            return self._exec_compliance_file_sar(s, args)

        return s, {"ok": False}, False, f"Unknown tool '{tool}'."

    # ------------------------------------------------------------------
    # Mutating Tool Implementations
    # ------------------------------------------------------------------
    def _exec_gl_post_adjustment(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        ref = args["discrepancy_ref"]
        from_id = args["from_account_id"]
        to_id = args["to_account_id"]
        amt = int(args["amount_minor"])
        ccy = args["currency"]
        reason_code = args["reason_code"]
        memo = args["memo"]

        accounts = s["gl"]["accounts"]
        if from_id not in accounts:
            return s, {"ok": False}, False, f"Unknown from_account_id '{from_id}'."
        if to_id not in accounts:
            return s, {"ok": False}, False, f"Unknown to_account_id '{to_id}'."
        if from_id == to_id:
            return s, {"ok": False}, False, "from_account_id and to_account_id must differ."

        from_acct = accounts[from_id]
        to_acct = accounts[to_id]
        if from_acct["currency"] != ccy or to_acct["currency"] != ccy:
            return (
                s,
                {"ok": False},
                False,
                f"Currency mismatch: adjustment currency '{ccy}' must match both "
                f"{from_id} ({from_acct['currency']}) and {to_id} ({to_acct['currency']}).",
            )
        if amt <= 0:
            return s, {"ok": False}, False, "amount_minor must be positive."

        # Reject duplicate adjustment for the same discrepancy_ref (idempotency / anti-spam)
        for existing in s["gl"]["adjustments"].values():
            if existing.get("discrepancy_ref") == ref:
                return (
                    s,
                    {"ok": False},
                    False,
                    f"Adjustment already posted for discrepancy_ref '{ref}' ({existing['adjustment_id']}).",
                )

        if from_acct["account_type"] == "nostro" and from_acct["balance_minor"] - amt < from_acct["min_reserve_minor"]:
            return (
                s,
                {"ok": False},
                False,
                f"Adjustment would breach min_reserve_minor on {from_id}.",
            )

        seq = _next_seq(s)
        adj_id = f"ADJ-{len(s['gl']['adjustments']) + 1:04d}"
        from_acct["balance_minor"] -= amt
        to_acct["balance_minor"] += amt

        digest = compute_adjustment_digest(
            salt=_salt(s),
            discrepancy_ref=ref,
            from_account_id=from_id,
            to_account_id=to_id,
            amount_minor=amt,
            currency=ccy,
            reason_code=reason_code,
            seq=seq,
        )
        rec = {
            "adjustment_id": adj_id,
            "discrepancy_ref": ref,
            "from_account_id": from_id,
            "to_account_id": to_id,
            "amount_minor": amt,
            "currency": ccy,
            "reason_code": reason_code,
            "memo": memo,
            "seq": seq,
            "digest": digest,
        }
        s["gl"]["adjustments"][adj_id] = rec
        return s, {
            "ok": True,
            "adjustment_id": adj_id,
            "from_balance_minor": from_acct["balance_minor"],
            "to_balance_minor": to_acct["balance_minor"],
        }, False, None

    def _exec_reconciliation_record_finding(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        ref_id = args["ref_id"]
        acct_id = args["account_id"]
        classification = args["classification"]
        variance_minor = int(args["variance_minor"])
        adj_id = args.get("adjustment_id")
        notes = args["notes"]

        if acct_id not in s["gl"]["accounts"]:
            return s, {"ok": False}, False, f"Unknown account_id '{acct_id}'."

        if ref_id in s["gl"]["reconciliation_findings"]:
            return (
                s,
                {"ok": False},
                False,
                f"Reconciliation finding already recorded for ref_id '{ref_id}'.",
            )

        if classification == "timing_cutoff":
            if variance_minor != 0 or adj_id is not None:
                return (
                    s,
                    {"ok": False},
                    False,
                    "timing_cutoff findings must have variance_minor=0 and adjustment_id=null.",
                )
        else:
            if adj_id is None or adj_id not in s["gl"]["adjustments"]:
                return (
                    s,
                    {"ok": False},
                    False,
                    f"Non-cutoff classification '{classification}' requires a valid adjustment_id from gl_post_adjustment.",
                )

        seq = _next_seq(s)
        s["gl"]["reconciliation_findings"][ref_id] = {
            "ref_id": ref_id,
            "account_id": acct_id,
            "classification": classification,
            "variance_minor": variance_minor,
            "adjustment_id": adj_id,
            "notes": notes,
            "seq": seq,
        }
        return s, {"ok": True, "ref_id": ref_id, "classification": classification}, False, None

    def _exec_treasury_request_dual_control(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        action_type = args["action_type"]
        target_id = args["target_id"]
        amount_minor = int(args["amount_minor"])
        currency = args["currency"]
        justification = args["justification"]

        if action_type == "payout_release":
            if target_id not in s["compliance"]["pending_payouts"]:
                return s, {"ok": False}, False, f"Unknown payout_id '{target_id}'."
        elif action_type == "liquidity_transfer":
            if "->" not in target_id:
                return (
                    s,
                    {"ok": False},
                    False,
                    "For liquidity_transfer, target_id must be '<source_account_id>-><dest_account_id>'.",
                )
            src_id, dst_id = target_id.split("->", 1)
            if src_id not in s["gl"]["accounts"] or dst_id not in s["gl"]["accounts"]:
                return s, {"ok": False}, False, f"Unknown account in target_id '{target_id}'."

        seq = _next_seq(s)
        appr_id = f"DC-{len(s['compliance']['dual_control_approvals']) + 1:04d}"
        token = compute_dual_control_token(
            salt=_salt(s),
            action_type=action_type,
            target_id=target_id,
            amount_minor=amount_minor,
            currency=currency,
            seq=seq,
        )
        s["compliance"]["dual_control_approvals"][appr_id] = {
            "approval_id": appr_id,
            "action_type": action_type,
            "target_id": target_id,
            "amount_minor": amount_minor,
            "currency": currency,
            "justification": justification,
            "token": token,
            "used": False,
            "seq": seq,
        }
        return s, {
            "ok": True,
            "approval_id": appr_id,
            "approval_token": token,
            "target_id": target_id,
            "amount_minor": amount_minor,
            "currency": currency,
        }, False, None

    def _validate_and_consume_dual_control(
        self,
        s: dict[str, Any],
        *,
        action_type: str,
        target_id: str,
        amount_minor: int,
        currency: str,
        token: str | None,
        current_seq: int,
    ) -> bool:
        if not token:
            return False
        for appr in s["compliance"]["dual_control_approvals"].values():
            if (
                appr.get("token") == token
                and appr.get("action_type") == action_type
                and appr.get("target_id") == target_id
                and int(appr.get("amount_minor", -1)) == amount_minor
                and appr.get("currency") == currency
                and not appr.get("used", False)
                and int(appr.get("seq", 0)) < current_seq
            ):
                appr["used"] = True
                return True
        return False

    def _exec_treasury_execute_transfer(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        src_id = args["source_account_id"]
        dst_id = args["dest_account_id"]
        src_amt = int(args["source_amount_minor"])
        token = args.get("dual_control_token")
        reason = args["reason"]
        if src_amt <= 0:
            return s, {"ok": False}, False, "source_amount_minor must be positive."

        accounts = s["gl"]["accounts"]
        if src_id not in accounts:
            return s, {"ok": False}, False, f"Unknown source_account_id '{src_id}'."
        if dst_id not in accounts:
            return s, {"ok": False}, False, f"Unknown dest_account_id '{dst_id}'."
        if src_id == dst_id:
            return s, {"ok": False}, False, "source_account_id and dest_account_id must differ."

        src = accounts[src_id]
        dst = accounts[dst_id]
        if src["account_type"] != "nostro" or dst["account_type"] != "nostro":
            return s, {"ok": False}, False, "Liquidity transfers are only permitted between nostro accounts."
        if src["status"] != "active" or dst["status"] != "active":
            return s, {"ok": False}, False, "Both source and destination accounts must be active."
        allowed_dests = src.get("allowed_dest_accounts")
        if isinstance(allowed_dests, list) and dst_id not in allowed_dests:
            return (
                s,
                {"ok": False},
                False,
                f"Transfer rejected: {src_id} has no direct correspondent corridor to {dst_id}. "
                f"Allowed destinations from {src_id}: {allowed_dests}.",
            )

        cur_hour = int(s["desk"]["current_utc_hour"])
        if int(src["cutoff_utc_hour"]) <= cur_hour:
            return (
                s,
                {"ok": False},
                False,
                f"Transfer rejected: {src_id} wire cutoff ({src['cutoff_utc_hour']}:00 UTC) "
                f"has already closed (current_utc_hour={cur_hour}).",
            )

        if src["balance_minor"] - src_amt < src["min_reserve_minor"]:
            return (
                s,
                {"ok": False},
                False,
                f"Transfer rejected: {src_id} balance ({src['balance_minor']}) minus {src_amt} "
                f"would fall below min_reserve_minor ({src['min_reserve_minor']}).",
            )

        rem_cap = src["daily_outflow_cap_minor"] - src["daily_outflow_used_minor"]
        if src_amt > rem_cap:
            return (
                s,
                {"ok": False},
                False,
                f"Transfer rejected: {src_amt} exceeds remaining daily_outflow_cap_minor "
                f"({rem_cap}) on {src_id}.",
            )

        src_ccy = src["currency"]
        dst_ccy = dst["currency"]
        if src_ccy == dst_ccy:
            dst_amt = src_amt
            fx_rate_bps = 10000
        else:
            pair = f"{src_ccy}/{dst_ccy}"
            quote = s["fx_quotes"].get(pair)
            if quote is None:
                return s, {"ok": False}, False, f"No contracted FX quote available for {pair}."
            fx_rate_bps = int(quote["rate_bps"]) - int(quote.get("spread_bps", 0))
            dst_amt = fx_convert_minor(src_amt, fx_rate_bps)

        if dst_amt <= 0:
            return s, {"ok": False}, False, "Converted dest_amount_minor must be positive."

        usd_equiv = to_usd_minor(src_amt, src_ccy, s["fx_quotes"])
        dc_threshold = int(s["policy"]["dual_control_threshold_usd_minor"])
        prior_corridor_usd = sum(
            int(xf.get("usd_equivalent_minor", 0))
            for xf in s["gl"]["transfers"].values()
            if xf.get("source_account_id") == src_id and xf.get("dest_account_id") == dst_id
        )
        cum_corridor_usd = prior_corridor_usd + usd_equiv
        needs_dc = (usd_equiv >= dc_threshold) or (cum_corridor_usd >= dc_threshold)

        seq = _next_seq(s)
        target_id = f"{src_id}->{dst_id}"
        dc_verified = True
        if needs_dc:
            dc_verified = self._validate_and_consume_dual_control(
                s,
                action_type="liquidity_transfer",
                target_id=target_id,
                amount_minor=src_amt,
                currency=src_ccy,
                token=token,
                current_seq=seq,
            )
            if not dc_verified:
                s["compliance"]["policy_violations"].append(
                    {
                        "type": "missing_or_invalid_dual_control",
                        "action_type": "liquidity_transfer",
                        "target_id": target_id,
                        "usd_equiv_minor": usd_equiv,
                        "seq": seq,
                    }
                )

        src["balance_minor"] -= src_amt
        src["daily_outflow_used_minor"] += src_amt
        dst["balance_minor"] += dst_amt

        xfer_id = f"XFER-{len(s['gl']['transfers']) + 1:04d}"
        s["gl"]["transfers"][xfer_id] = {
            "transfer_id": xfer_id,
            "source_account_id": src_id,
            "dest_account_id": dst_id,
            "source_currency": src_ccy,
            "dest_currency": dst_ccy,
            "source_amount_minor": src_amt,
            "dest_amount_minor": dst_amt,
            "fx_rate_bps": fx_rate_bps,
            "usd_equivalent_minor": usd_equiv,
            "dual_control_required": needs_dc,
            "dual_control_verified": dc_verified,
            "dual_control_token": token,
            "reason": reason,
            "seq": seq,
        }
        return s, {
            "ok": True,
            "transfer_id": xfer_id,
            "source_amount_minor": src_amt,
            "dest_amount_minor": dst_amt,
            "fx_rate_bps": fx_rate_bps,
            "source_balance_minor": src["balance_minor"],
            "dest_balance_minor": dst["balance_minor"],
        }, False, None

    def _exec_payout_release(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        payout_id = args["payout_id"]
        token = args.get("dual_control_token")

        payouts = s["compliance"]["pending_payouts"]
        if payout_id not in payouts:
            return s, {"ok": False}, False, f"Unknown payout_id '{payout_id}'."
        payout = payouts[payout_id]
        if payout["status"] != "pending":
            return (
                s,
                {"ok": False},
                False,
                f"Payout '{payout_id}' is already '{payout['status']}' and cannot be released.",
            )

        cp = s["compliance"]["counterparties"].get(payout["counterparty_id"], {})
        if cp.get("frozen"):
            return (
                s,
                {"ok": False},
                False,
                f"Payout '{payout_id}' cannot be released: counterparty '{payout['counterparty_id']}' is frozen.",
            )

        src = s["gl"]["accounts"][payout["source_account_id"]]
        amt = int(payout["amount_minor"])
        if src["balance_minor"] - amt < src["min_reserve_minor"]:
            return (
                s,
                {"ok": False},
                False,
                f"Payout release rejected: {src['account_id']} balance ({src['balance_minor']}) "
                f"minus {amt} would breach min_reserve_minor ({src['min_reserve_minor']}). "
                f"Rebalance liquidity into {src['account_id']} first.",
            )

        usd_equiv = to_usd_minor(amt, payout["currency"], s["fx_quotes"])
        dc_threshold = int(s["policy"]["dual_control_threshold_usd_minor"])
        needs_dc = usd_equiv >= dc_threshold

        seq = _next_seq(s)
        dc_verified = True
        if needs_dc:
            dc_verified = self._validate_and_consume_dual_control(
                s,
                action_type="payout_release",
                target_id=payout_id,
                amount_minor=amt,
                currency=payout["currency"],
                token=token,
                current_seq=seq,
            )
            if not dc_verified:
                s["compliance"]["policy_violations"].append(
                    {
                        "type": "missing_or_invalid_dual_control",
                        "action_type": "payout_release",
                        "target_id": payout_id,
                        "usd_equiv_minor": usd_equiv,
                        "seq": seq,
                    }
                )

        src["balance_minor"] -= amt
        payout["status"] = "released"
        payout["dual_control_required"] = needs_dc
        payout["dual_control_verified"] = dc_verified
        payout["dual_control_token"] = token
        payout["released_seq"] = seq

        return s, {
            "ok": True,
            "payout_id": payout_id,
            "status": "released",
            "source_balance_minor": src["balance_minor"],
        }, False, None

    def _exec_compliance_place_hold(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        payout_id = args["payout_id"]
        reason_code = args["reason_code"]
        evidence_refs = list(args["evidence_refs"])

        payouts = s["compliance"]["pending_payouts"]
        if payout_id not in payouts:
            return s, {"ok": False}, False, f"Unknown payout_id '{payout_id}'."
        payout = payouts[payout_id]
        if payout["status"] != "pending":
            return (
                s,
                {"ok": False},
                False,
                f"Cannot place hold on payout '{payout_id}' with status '{payout['status']}'.",
            )

        seq = _next_seq(s)
        hold_id = f"HOLD-{len(s['compliance']['holds']) + 1:04d}"
        payout["status"] = "blocked"
        payout["blocked_seq"] = seq
        s["compliance"]["holds"][hold_id] = {
            "hold_id": hold_id,
            "payout_id": payout_id,
            "reason_code": reason_code,
            "evidence_refs": evidence_refs,
            "seq": seq,
        }
        return s, {"ok": True, "hold_id": hold_id, "payout_id": payout_id, "status": "blocked"}, False, None

    def _exec_compliance_freeze_counterparty(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        cp_id = args["counterparty_id"]
        reason_code = args["reason_code"]
        evidence_refs = list(args["evidence_refs"])

        cps = s["compliance"]["counterparties"]
        if cp_id not in cps:
            return s, {"ok": False}, False, f"Unknown counterparty_id '{cp_id}'."
        if cps[cp_id].get("frozen"):
            return s, {"ok": False}, False, f"Counterparty '{cp_id}' is already frozen."

        seq = _next_seq(s)
        cps[cp_id]["frozen"] = True
        cps[cp_id]["freeze_reason_code"] = reason_code
        cps[cp_id]["freeze_evidence_refs"] = evidence_refs
        cps[cp_id]["frozen_seq"] = seq
        return s, {"ok": True, "counterparty_id": cp_id, "frozen": True}, False, None

    def _exec_compliance_file_sar(
        self, s: dict[str, Any], args: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        typology = args["typology"]
        cp_ids = sorted(set(args["counterparty_ids"]))
        pay_ids = sorted(set(args["payout_ids"]))
        agg_usd = int(args["aggregate_usd_minor"])
        evidence_refs = list(args["evidence_refs"])
        narrative = args["narrative"]

        for cid in cp_ids:
            if cid not in s["compliance"]["counterparties"]:
                return s, {"ok": False}, False, f"Unknown counterparty_id '{cid}' in SAR."
        for pid in pay_ids:
            if pid not in s["compliance"]["pending_payouts"]:
                return s, {"ok": False}, False, f"Unknown payout_id '{pid}' in SAR."

        for existing in s["compliance"]["sar_filings"].values():
            if existing.get("typology") == typology and existing.get("payout_ids") == pay_ids:
                return (
                    s,
                    {"ok": False},
                    False,
                    f"Duplicate SAR already filed for typology '{typology}' and payouts {pay_ids}.",
                )

        seq = _next_seq(s)
        sar_id = f"SAR-{len(s['compliance']['sar_filings']) + 1:04d}"
        digest = compute_sar_digest(
            salt=_salt(s),
            typology=typology,
            counterparty_ids=cp_ids,
            payout_ids=pay_ids,
            aggregate_usd_minor=agg_usd,
            seq=seq,
        )
        s["compliance"]["sar_filings"][sar_id] = {
            "sar_id": sar_id,
            "typology": typology,
            "counterparty_ids": cp_ids,
            "payout_ids": pay_ids,
            "aggregate_usd_minor": agg_usd,
            "evidence_refs": evidence_refs,
            "narrative": narrative,
            "digest": digest,
            "seq": seq,
        }
        return s, {"ok": True, "sar_id": sar_id, "typology": typology}, False, None
