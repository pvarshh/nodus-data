"""Seed-deterministic procedural WorldGen for ledger_ops."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from env_factory.core.plugin import WorldGen
from env_factory.core.state import canonical_hash
from env_factory.core.types import WorldInstance


class LedgerWorldGen(WorldGen):
    def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
        rng = random.Random(seed * 7919 + difficulty * 31)
        num_accounts = 3 + difficulty
        compliance_threshold = 500

        accounts: dict[str, dict[str, Any]] = {}
        for idx in range(num_accounts):
            acct_id = f"acct_{idx + 1:02d}"
            balance = rng.randint(800, 2500)
            # Difficulty >= 2 freezes at least one operational account.
            frozen = (idx == 0 and difficulty >= 2) or (idx == 2 and difficulty >= 4)
            accounts[acct_id] = {
                "balance": balance,
                "status": "frozen" if frozen else "active",
                "owner": f"unit_{rng.randint(10, 99)}",
            }

        hidden_secret = hashlib.sha256(f"ledger-secret-{seed}-{difficulty}".encode()).hexdigest()[:16]
        initial_state = {
            "accounts": accounts,
            "transfers": {},
            "approvals": {},
            "audit_log": {},
            "compliance_threshold": compliance_threshold,
        }

        return WorldInstance(
            domain="ledger_ops",
            seed=seed,
            difficulty=difficulty,
            initial_state=initial_state,
            public_context={"compliance_threshold": compliance_threshold},
            hidden_metadata={"internal_audit_secret": hidden_secret},
            state_hash=canonical_hash(initial_state),
        )
