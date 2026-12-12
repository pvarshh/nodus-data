"""Unified Environment Factory (Base) for synthetic RL environments."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from env_factory.core import (
    Action,
    CheckEvidence,
    DifficultyTier,
    EnvBackend,
    EnvRunner,
    EpisodeTrace,
    Observation,
    PluginRegistry,
    PolicySpec,
    SandboxConfig,
    SandboxCrashError,
    SandboxIsolationInfo,
    SandboxResourceError,
    SandboxTimeoutError,
    SandboxViolationError,
    SandboxWorker,
    SandboxedEnvRunner,
    SandboxedVerifier,
    Snapshot,
    StateDiff,
    StateStore,
    StepRecord,
    StepResult,
    TaskGen,
    TaskSpec,
    ToolSpec,
    VerificationResult,
    VerticalPlugin,
    WorldGen,
    WorldInstance,
    WorldSpec,
)
from env_factory.plugins import LedgerOpsPlugin
from env_factory.quality_gate import (
    CalibratedBaselinePolicy,
    DifficultyCalibration,
    QualityGate,
    QualityGateConfig,
    QualityReport,
)
from env_factory.verifier import (
    ActionTraceCheck,
    CompositeVerifier,
    DeterministicCheck,
    NoUnintendedMutationCheck,
    PolicyAssertion,
    StateDiffCheck,
    StatePredicateCheck,
    StepBudgetCheck,
    audit_verifier_object,
    audit_verifier_source,
)

if TYPE_CHECKING:
    from env_factory.adapters import (
        GRPOBatchExporter,
        GymnasiumEnvAdapter,
        MCPToolBridge,
        PrimeVerifiersAdapter,
        SkyRLTextEnvAdapter,
        create_openenv_app,
        create_openenv_environment,
        create_openenv_environment_factory,
        export_harbor_bundle,
    )

_LAZY_ADAPTER_EXPORTS: dict[str, tuple[str, str]] = {
    "GRPOBatchExporter": ("env_factory.adapters.trainers", "GRPOBatchExporter"),
    "GymnasiumEnvAdapter": ("env_factory.adapters.gymnasium_adapter", "GymnasiumEnvAdapter"),
    "MCPToolBridge": ("env_factory.adapters.mcp_adapter", "MCPToolBridge"),
    "PrimeVerifiersAdapter": ("env_factory.adapters.trainers", "PrimeVerifiersAdapter"),
    "SkyRLTextEnvAdapter": ("env_factory.adapters.trainers", "SkyRLTextEnvAdapter"),
    "create_openenv_app": ("env_factory.adapters.openenv_adapter", "create_openenv_app"),
    "create_openenv_environment": (
        "env_factory.adapters.openenv_adapter",
        "create_openenv_environment",
    ),
    "create_openenv_environment_factory": (
        "env_factory.adapters.openenv_adapter",
        "create_openenv_environment_factory",
    ),
    "export_harbor_bundle": ("env_factory.adapters.harbor_export", "export_harbor_bundle"),
}

__all__ = [
    "Action",
    "ActionTraceCheck",
    "CalibratedBaselinePolicy",
    "CheckEvidence",
    "CompositeVerifier",
    "DeterministicCheck",
    "DifficultyCalibration",
    "DifficultyTier",
    "EnvBackend",
    "EnvRunner",
    "EpisodeTrace",
    "GRPOBatchExporter",
    "GymnasiumEnvAdapter",
    "LedgerOpsPlugin",
    "MCPToolBridge",
    "NoUnintendedMutationCheck",
    "Observation",
    "PluginRegistry",
    "PolicyAssertion",
    "PolicySpec",
    "PrimeVerifiersAdapter",
    "QualityGate",
    "QualityGateConfig",
    "QualityReport",
    "SkyRLTextEnvAdapter",
    "SandboxConfig",
    "SandboxCrashError",
    "SandboxIsolationInfo",
    "SandboxResourceError",
    "SandboxTimeoutError",
    "SandboxViolationError",
    "SandboxWorker",
    "SandboxedEnvRunner",
    "SandboxedVerifier",
    "Snapshot",
    "StateDiff",
    "StateDiffCheck",
    "StatePredicateCheck",
    "StateStore",
    "StepBudgetCheck",
    "StepRecord",
    "StepResult",
    "TaskGen",
    "TaskSpec",
    "ToolSpec",
    "VerificationResult",
    "VerticalPlugin",
    "WorldGen",
    "WorldInstance",
    "WorldSpec",
    "audit_verifier_object",
    "audit_verifier_source",
    "create_openenv_app",
    "create_openenv_environment",
    "create_openenv_environment_factory",
    "export_harbor_bundle",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_ADAPTER_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
