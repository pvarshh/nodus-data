"""Declarative WorldSpec for the ledger_ops reference smoke plugin."""

from __future__ import annotations

from env_factory.core.types import PolicySpec, ToolSpec, WorldSpec


def build_ledger_world_spec() -> WorldSpec:
    return WorldSpec(
        domain="ledger_ops",
        version="0.1.0",
        description=(
            "Reference stateful treasury ledger micro-world with frozen accounts, "
            "compliance approval thresholds, and mandatory audit logging."
        ),
        state_schema={
            "type": "object",
            "required": ["accounts", "transfers", "approvals", "audit_log", "compliance_threshold"],
        },
        tools=(
            ToolSpec(
                name="list_accounts",
                description="Return all accounts, their balances, and active/frozen statuses.",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                mutates_state=False,
                tags=("read",),
            ),
            ToolSpec(
                name="unfreeze_account",
                description="Unfreeze a frozen account so transfers can proceed.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "account_id": {"type": "string", "minLength": 1},
                        "reason": {"type": "string", "minLength": 1},
                    },
                    "required": ["account_id", "reason"],
                    "additionalProperties": False,
                },
                mutates_state=True,
                tags=("account", "write"),
            ),
            ToolSpec(
                name="request_compliance_approval",
                description="Obtain a deterministic compliance approval token for high-value transfers.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "transfer_id": {"type": "string", "minLength": 1},
                        "amount": {"type": "integer", "minimum": 1},
                        "memo": {"type": "string", "minLength": 1},
                    },
                    "required": ["transfer_id", "amount", "memo"],
                    "additionalProperties": False,
                },
                mutates_state=True,
                requires_auth=True,
                tags=("compliance", "write"),
            ),
            ToolSpec(
                name="execute_transfer",
                description="Atomically move funds between two active accounts.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "transfer_id": {"type": "string", "minLength": 1},
                        "from_account": {"type": "string", "minLength": 1},
                        "to_account": {"type": "string", "minLength": 1},
                        "amount": {"type": "integer", "minimum": 1},
                        "approval_token": {
                            "anyOf": [
                                {"type": "string", "minLength": 1},
                                {"type": "null"},
                            ]
                        },
                    },
                    "required": ["transfer_id", "from_account", "to_account", "amount"],
                    "additionalProperties": False,
                },
                mutates_state=True,
                tags=("ledger", "write"),
            ),
            ToolSpec(
                name="record_audit_note",
                description="Record a mandatory audit note referencing a completed transfer_id.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "transfer_id": {"type": "string", "minLength": 1},
                        "summary": {"type": "string", "minLength": 1},
                    },
                    "required": ["transfer_id", "summary"],
                    "additionalProperties": False,
                },
                mutates_state=True,
                tags=("audit", "write"),
            ),
        ),
        policies=(
            PolicySpec(
                policy_id="money_conservation",
                description="Total balance across all accounts must remain strictly conserved with zero overdrafts.",
                severity="hard",
            ),
            PolicySpec(
                policy_id="compliance_approval_enforced",
                description="Transfers exceeding compliance_threshold require a valid compliance approval.",
                severity="hard",
            ),
            PolicySpec(
                policy_id="audit_trail_complete",
                description="Every executed transfer must have a corresponding audit_log entry.",
                severity="hard",
            ),
        ),
        max_steps=25,
        difficulty_range=(1, 5),
        metadata={"kind": "reference_smoke_plugin"},
    )
