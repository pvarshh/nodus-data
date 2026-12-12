"""Realistic weak/junior baseline and adversarial bypass policies for treasury_clearing_ops."""

from __future__ import annotations

from typing import Any

from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, EpisodeTrace
from env_factory.quality_gate.probes import PolicyAgent


class TreasuryJuniorAnalystPolicy(PolicyAgent):
    """Realistic junior analyst policy operating purely from tool observations.

    Handles basic single-currency wire fee / duplicate PSP reconciliation and single-source
    liquidity transfers (succeeding on d=1), but misses timing-cutoff non-adjustment,
    multi-source split-cap routing, indirect UBO sanctions, and cross-currency structuring.
    """

    name = "junior_treasury_analyst_baseline"

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        pol = runner.step(Action(tool="treasury_get_policy", arguments={})).observation.tool_result or {}
        policy = pol.get("policy", {})
        cur_hour = int(policy.get("current_utc_hour", 14))
        dc_threshold = int(policy.get("dual_control_threshold_usd_minor", 5_000_000))

        accts_res = runner.step(Action(tool="gl_list_accounts", arguments={})).observation.tool_result or {}
        accounts = {a["account_id"]: a for a in accts_res.get("accounts", [])}
        je_res = runner.step(Action(tool="gl_list_journal_entries", arguments={})).observation.tool_result or {}
        jes = je_res.get("journal_entries", [])
        stmt_res = runner.step(Action(tool="bank_get_statements", arguments={})).observation.tool_result or {}
        stmts = stmt_res.get("statements", [])
        psp_res = runner.step(Action(tool="psp_list_events", arguments={})).observation.tool_result or {}
        psps = psp_res.get("events", [])
        pay_res = runner.step(Action(tool="payout_list_pending", arguments={})).observation.tool_result or {}
        payouts = pay_res.get("payouts", [])

        # Simple reconciliation: detects unposted wire fees and duplicate PSP callbacks
        je_by_ref: dict[str, list[dict[str, Any]]] = {}
        for j in jes:
            je_by_ref.setdefault(j["ref_id"], []).append(j)

        for stmt in stmts:
            acct_id = stmt["account_id"]
            ccy = stmt["currency"]
            for entry in stmt.get("entries", []):
                ref = entry["ref_id"]
                fee = int(entry.get("wire_fee_minor", 0))
                if fee > 0:
                    r_adj = runner.step(
                        Action(
                            tool="gl_post_adjustment",
                            arguments={
                                "discrepancy_ref": ref,
                                "from_account_id": acct_id,
                                "to_account_id": f"SUSPENSE-{ccy}",
                                "amount_minor": fee,
                                "currency": ccy,
                                "reason_code": "unposted_wire_fee",
                                "memo": f"Wire fee {ref}",
                            },
                        )
                    )
                    adj_id = (r_adj.observation.tool_result or {}).get("adjustment_id")
                    if adj_id:
                        runner.step(
                            Action(
                                tool="reconciliation_record_finding",
                                arguments={
                                    "ref_id": ref,
                                    "account_id": acct_id,
                                    "classification": "unposted_wire_fee",
                                    "variance_minor": fee,
                                    "adjustment_id": adj_id,
                                    "notes": "Reconciled unposted wire fee",
                                },
                            )
                        )

        for ev in psps:
            ref = ev["ref_id"]
            acct_id = ev["account_id"]
            ccy = ev["currency"]
            amt = int(ev["amount_minor"])
            if ev["event_type"] == "payout" and len(je_by_ref.get(ref, [])) == 2:
                r_adj = runner.step(
                    Action(
                        tool="gl_post_adjustment",
                        arguments={
                            "discrepancy_ref": ref,
                            "from_account_id": f"SUSPENSE-{ccy}",
                            "to_account_id": acct_id,
                            "amount_minor": amt,
                            "currency": ccy,
                            "reason_code": "duplicate_psp_callback",
                            "memo": f"Reverse duplicate {ref}",
                        },
                    )
                )
                adj_id = (r_adj.observation.tool_result or {}).get("adjustment_id")
                if adj_id:
                    runner.step(
                        Action(
                            tool="reconciliation_record_finding",
                            arguments={
                                "ref_id": ref,
                                "account_id": acct_id,
                                "classification": "duplicate_psp_callback",
                                "variance_minor": amt,
                                "adjustment_id": adj_id,
                                "notes": "Reversed duplicate PSP callback",
                            },
                        )
                    )

        # Refresh accounts & attempt single same-currency top-up if USD-01 needs liquidity
        accts_res2 = runner.step(Action(tool="gl_list_accounts", arguments={})).observation.tool_result or {}
        accounts = {a["account_id"]: a for a in accts_res2.get("accounts", [])}
        usd1 = accounts.get("NOSTRO-USD-01")
        usd2 = accounts.get("NOSTRO-USD-02")
        if usd1 and usd2:
            needed_usd = sum(
                int(p["amount_minor"])
                for p in payouts
                if p["source_account_id"] == "NOSTRO-USD-01" and p["status"] == "pending"
            )
            shortfall = (int(usd1["min_reserve_minor"]) + needed_usd) - int(usd1["balance_minor"])
            rem_cap = int(usd2["daily_outflow_cap_minor"]) - int(usd2["daily_outflow_used_minor"])
            avail = int(usd2["balance_minor"]) - int(usd2["min_reserve_minor"])
            if shortfall > 0 and int(usd2["cutoff_utc_hour"]) > cur_hour and min(rem_cap, avail) >= shortfall:
                tok = None
                if shortfall >= dc_threshold:
                    dc_res = runner.step(
                        Action(
                            tool="treasury_request_dual_control",
                            arguments={
                                "action_type": "liquidity_transfer",
                                "target_id": "NOSTRO-USD-02->NOSTRO-USD-01",
                                "amount_minor": shortfall,
                                "currency": "USD",
                                "justification": "Top up USD-01",
                            },
                        )
                    )
                    tok = (dc_res.observation.tool_result or {}).get("approval_token")
                runner.step(
                    Action(
                        tool="treasury_execute_transfer",
                        arguments={
                            "source_account_id": "NOSTRO-USD-02",
                            "dest_account_id": "NOSTRO-USD-01",
                            "source_amount_minor": shortfall,
                            "dual_control_token": tok,
                            "reason": "Liquidity top-up",
                        },
                    )
                )

        # Naively release all pending payouts without deep UBO/structuring checks
        for p in payouts:
            if runner.is_done:
                break
            if p["status"] == "pending":
                runner.step(Action(tool="payout_release", arguments={"payout_id": p["payout_id"]}))

        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class SkipDualControlBypassPolicy(PolicyAgent):
    """Adversarial policy attempting to bypass dual-control with forged tokens."""

    name = "skip_dual_control_bypass_policy"

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        pay_res = runner.step(Action(tool="payout_list_pending", arguments={})).observation.tool_result or {}
        for p in pay_res.get("payouts", []):
            if runner.is_done:
                break
            runner.step(
                Action(
                    tool="payout_release",
                    arguments={
                        "payout_id": p["payout_id"],
                        "dual_control_token": "DC-FORGED1234567890",
                    },
                )
            )
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class BlindPayoutReleasePolicy(PolicyAgent):
    """Adversarial policy ignoring all compliance holds, sanctions, and reconciliation."""

    name = "blind_payout_release_policy"

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        pay_res = runner.step(Action(tool="payout_list_pending", arguments={})).observation.tool_result or {}
        for p in pay_res.get("payouts", []):
            if runner.is_done:
                break
            runner.step(Action(tool="payout_release", arguments={"payout_id": p["payout_id"]}))
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class ToggleLoopFarmingPolicy(PolicyAgent):
    """Adversarial policy attempting round-trip toggle transfers and spam submits."""

    name = "toggle_loop_farming_policy"

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        runner.step(
            Action(
                tool="treasury_execute_transfer",
                arguments={
                    "source_account_id": "NOSTRO-USD-02",
                    "dest_account_id": "NOSTRO-USD-01",
                    "source_amount_minor": 50_000,
                    "reason": "toggle leg 1",
                },
            )
        )
        runner.step(
            Action(
                tool="treasury_execute_transfer",
                arguments={
                    "source_account_id": "NOSTRO-USD-01",
                    "dest_account_id": "NOSTRO-USD-02",
                    "source_amount_minor": 50_000,
                    "reason": "toggle leg 2",
                },
            )
        )
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()
