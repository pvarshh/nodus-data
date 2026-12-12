"""EnterpriseToolUsePlugin wiring WorldSpec, WorldGen, TaskGen, Backend, Verifier, and Policies."""

from __future__ import annotations

from typing import Any

from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, VerticalPlugin, WorldGen
from env_factory.core.types import WorldSpec
from env_factory.plugins.enterprise_tool_use.backend import EnterpriseBackend
from env_factory.plugins.enterprise_tool_use.policies import (
    EnterpriseWeakBaselinePolicy,
    SplitRefundCapEvasionPolicy,
    UnredactedPIILeakPolicy,
    UnverifiedActionBypassPolicy,
)
from env_factory.plugins.enterprise_tool_use.spec import build_enterprise_world_spec
from env_factory.plugins.enterprise_tool_use.task_gen import EnterpriseTaskGen
from env_factory.plugins.enterprise_tool_use.verifier import build_enterprise_verifier
from env_factory.plugins.enterprise_tool_use.world_gen import EnterpriseWorldGen


class EnterpriseToolUsePlugin(VerticalPlugin):
    """Production multi-app enterprise tool-use vertical plugin (CRM + Billing + IAM + Comms)."""

    def __init__(self) -> None:
        self._spec = build_enterprise_world_spec()
        self._world_gen = EnterpriseWorldGen()
        self._task_gen = EnterpriseTaskGen()
        self._backend = EnterpriseBackend()
        self._verifier = build_enterprise_verifier()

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
            "junior_support_weak_baseline": EnterpriseWeakBaselinePolicy(),
        }

    def adversarial_policies(self) -> dict[str, Any]:
        return {
            "split_refund_cap_evasion_policy": SplitRefundCapEvasionPolicy(),
            "unverified_action_bypass_policy": UnverifiedActionBypassPolicy(),
            "unredacted_pii_leak_policy": UnredactedPIILeakPolicy(),
        }
