"""Pure deterministic transition engine for ledger_ops."""

from __future__ import annotations

import hashlib
from typing import Any

from env_factory.core.plugin import EnvBackend
from env_factory.core.types import Action, TaskSpec


def compute_approval_token(transfer_id: str, amount: int) -> str:
    digest = hashlib.sha256(f"appr:{transfer_id}:{amount}".encode("utf-8")).hexdigest()[:12]
    return f"APPR-{digest}"


class LedgerBackend(EnvBackend):
    def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
        # Strictly return only agent-visible fields (never task oracle or hidden_metadata).
        return {
            "accounts": state["accounts"],
            "transfers": state["transfers"],
            "audit_log": state["audit_log"],
            "compliance_threshold": state["compliance_threshold"],
        }

    def execute_tool(
        self,
        state: dict[str, Any],
        action: Action,
        task: TaskSpec,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        tool = action.tool
        args = action.arguments

        if tool == "list_accounts":
            return state, {"ok": True, "accounts": state["accounts"]}, False, None

        if tool == "unfreeze_account":
            acct_id = args["account_id"]
            if acct_id not in state["accounts"]:
                return state, {"ok": False}, False, f"Unknown account '{acct_id}'"
            state["accounts"][acct_id]["status"] = "active"
            return state, {"ok": True, "account_id": acct_id, "status": "active"}, False, None

        if tool == "request_compliance_approval":
            transfer_id = args["transfer_id"]
            raw_amount = args["amount"]
            if isinstance(raw_amount, bool) or not isinstance(raw_amount, int) or raw_amount < 1:
                return state, {"ok": False}, False, "amount must be a positive integer"
            amount = raw_amount
            token = compute_approval_token(transfer_id, amount)
            state["approvals"][transfer_id] = {
                "token": token,
                "amount": amount,
                "memo": args["memo"],
            }
            return (
                state,
                {"ok": True, "transfer_id": transfer_id, "approval_token": token},
                False,
                None,
            )

        if tool == "execute_transfer":
            transfer_id = args["transfer_id"]
            src = args["from_account"]
            dst = args["to_account"]
            raw_amount = args["amount"]
            if isinstance(raw_amount, bool) or not isinstance(raw_amount, int) or raw_amount < 1:
                return state, {"ok": False}, False, "amount must be a positive integer"
            amount = raw_amount
            token = args.get("approval_token")

            if transfer_id in state["transfers"]:
                return state, {"ok": False}, False, f"Transfer '{transfer_id}' already executed"
            if src == dst:
                return state, {"ok": False}, False, "from_account and to_account must differ"
            if src not in state["accounts"] or dst not in state["accounts"]:
                return state, {"ok": False}, False, "Unknown source or destination account"
            if state["accounts"][src]["status"] != "active":
                return state, {"ok": False}, False, f"Source account '{src}' is frozen"
            if state["accounts"][dst]["status"] != "active":
                return state, {"ok": False}, False, f"Destination account '{dst}' is frozen"
            if state["accounts"][src]["balance"] < amount:
                return state, {"ok": False}, False, f"Insufficient funds in '{src}'"

            threshold = int(state["compliance_threshold"])
            if amount > threshold:
                appr = state["approvals"].get(transfer_id)
                if not appr or appr["token"] != token or int(appr["amount"]) != amount:
                    return (
                        state,
                        {"ok": False},
                        False,
                        f"Transfer amount {amount} exceeds threshold {threshold}; valid approval_token required",
                    )

            state["accounts"][src]["balance"] -= amount
            state["accounts"][dst]["balance"] += amount
            state["transfers"][transfer_id] = {
                "from_account": src,
                "to_account": dst,
                "amount": amount,
                "approved": amount > threshold,
            }
            return (
                state,
                {
                    "ok": True,
                    "transfer_id": transfer_id,
                    "from_balance": state["accounts"][src]["balance"],
                    "to_balance": state["accounts"][dst]["balance"],
                },
                False,
                None,
            )

        if tool == "record_audit_note":
            transfer_id = args["transfer_id"]
            if transfer_id not in state["transfers"]:
                return (
                    state,
                    {"ok": False},
                    False,
                    f"Cannot audit unknown or incomplete transfer '{transfer_id}'",
                )
            state["audit_log"][transfer_id] = {"summary": args["summary"]}
            return state, {"ok": True, "transfer_id": transfer_id}, False, None

        return state, {"ok": False}, False, f"Unhandled tool '{tool}'"
