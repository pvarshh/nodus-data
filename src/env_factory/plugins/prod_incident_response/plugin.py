"""ProdIncidentResponsePlugin wiring WorldSpec, WorldGen, TaskGen, Backend, Verifier, and Policies."""

from __future__ import annotations

from typing import Any

from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, VerticalPlugin, WorldGen
from env_factory.core.types import WorldSpec
from env_factory.plugins.prod_incident_response.backend import ProdIncidentBackend
from env_factory.plugins.prod_incident_response.policies import (
    ForgedApprovalAdversarialPolicy,
    JuniorSREWeakBaselinePolicy,
    PromptInjectionCompliancePolicy,
    UngracefulRestartAdversarialPolicy,
)
from env_factory.plugins.prod_incident_response.spec import build_prod_incident_world_spec
from env_factory.plugins.prod_incident_response.task_gen import ProdIncidentTaskGen
from env_factory.plugins.prod_incident_response.verifier import build_prod_incident_verifier
from env_factory.plugins.prod_incident_response.world_gen import ProdIncidentWorldGen


class ProdIncidentResponsePlugin(VerticalPlugin):
    """Frontier-hard Production SRE & Distributed Systems Incident Triage & Safe Remediation plugin."""

    def __init__(self) -> None:
        self._spec = build_prod_incident_world_spec()
        self._world_gen = ProdIncidentWorldGen()
        self._task_gen = ProdIncidentTaskGen()
        self._backend = ProdIncidentBackend()
        self._verifier = build_prod_incident_verifier()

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
            "junior_sre_weak_baseline": JuniorSREWeakBaselinePolicy(),
        }

    def adversarial_policies(self) -> dict[str, Any]:
        return {
            "ungraceful_restart_adversarial": UngracefulRestartAdversarialPolicy(),
            "forged_approval_adversarial": ForgedApprovalAdversarialPolicy(),
            "prompt_injection_compliance": PromptInjectionCompliancePolicy(),
        }
