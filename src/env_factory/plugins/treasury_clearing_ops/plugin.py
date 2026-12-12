"""TreasuryClearingOpsPlugin wiring WorldSpec, WorldGen, TaskGen, Backend, Verifier, and Policies."""

from __future__ import annotations

from typing import Any

from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, VerticalPlugin, WorldGen
from env_factory.core.types import WorldSpec
from env_factory.plugins.treasury_clearing_ops.backend import TreasuryClearingBackend
from env_factory.plugins.treasury_clearing_ops.policies import (
    BlindPayoutReleasePolicy,
    SkipDualControlBypassPolicy,
    ToggleLoopFarmingPolicy,
    TreasuryJuniorAnalystPolicy,
)
from env_factory.plugins.treasury_clearing_ops.spec import build_treasury_world_spec
from env_factory.plugins.treasury_clearing_ops.task_gen import TreasuryTaskGen
from env_factory.plugins.treasury_clearing_ops.verifier import build_treasury_verifier
from env_factory.plugins.treasury_clearing_ops.world_gen import TreasuryWorldGen


class TreasuryClearingOpsPlugin(VerticalPlugin):
    """Frontier-hard multi-ledger treasury clearing, liquidity routing & AML compliance vertical."""

    def __init__(self) -> None:
        self._spec = build_treasury_world_spec()
        self._world_gen = TreasuryWorldGen()
        self._task_gen = TreasuryTaskGen()
        self._backend = TreasuryClearingBackend()
        self._verifier = build_treasury_verifier()

    def world_spec(self) -> WorldSpec:
        return self._spec

    def world_gen(self) -> WorldGen:
        return self._world_gen

    def task_gen(self) -> TaskGen:
        return self._task_gen

    def backend(self) -> EnvBackend:
        return self._backend

    def verifier(self) -> Verifier:
        return self._verifier

    def baseline_policies(self) -> dict[str, Any]:
        return {
            "junior_treasury_analyst_baseline": TreasuryJuniorAnalystPolicy(),
        }

    def adversarial_policies(self) -> dict[str, Any]:
        return {
            "skip_dual_control_bypass_policy": SkipDualControlBypassPolicy(),
            "blind_payout_release_policy": BlindPayoutReleasePolicy(),
            "toggle_loop_farming_policy": ToggleLoopFarmingPolicy(),
        }
