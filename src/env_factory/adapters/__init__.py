"""Framework adapters for Gymnasium, MCP, OpenEnv, Harbor, SkyRL, Verifiers, and GRPO."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from env_factory.adapters.gymnasium_adapter import GymnasiumEnvAdapter, GymnasiumVerticalPlugin
    from env_factory.adapters.harbor_export import export_harbor_bundle
    from env_factory.adapters.mcp_adapter import MCPToolBridge
    from env_factory.adapters.openenv_adapter import (
        create_openenv_app,
        create_openenv_environment,
        create_openenv_environment_factory,
    )
    from env_factory.adapters.trainers import (
        GRPOBatchExporter,
        PrimeVerifiersAdapter,
        SkyRLTextEnvAdapter,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GRPOBatchExporter": ("env_factory.adapters.trainers", "GRPOBatchExporter"),
    "GymnasiumEnvAdapter": ("env_factory.adapters.gymnasium_adapter", "GymnasiumEnvAdapter"),
    "GymnasiumVerticalPlugin": ("env_factory.adapters.gymnasium_adapter", "GymnasiumVerticalPlugin"),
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
    "GRPOBatchExporter",
    "GymnasiumEnvAdapter",
    "GymnasiumVerticalPlugin",
    "MCPToolBridge",
    "PrimeVerifiersAdapter",
    "SkyRLTextEnvAdapter",
    "create_openenv_app",
    "create_openenv_environment",
    "create_openenv_environment_factory",
    "export_harbor_bundle",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
