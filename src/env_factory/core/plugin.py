"""Thin vertical plugin contract: WorldGen, TaskGen, EnvBackend, Verifier, and PluginRegistry."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from env_factory.core.types import (
    Action,
    TaskSpec,
    VerificationResult,
    WorldInstance,
    WorldSpec,
)

if TYPE_CHECKING:
    from env_factory.core.types import StepRecord


class WorldGen(ABC):
    """Procedural, strictly seed-deterministic world generator."""

    @abstractmethod
    def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
        """Return a deterministic WorldInstance for (seed, difficulty)."""


class TaskGen(ABC):
    """Procedural task + oracle + adversarial probe synthesizer over a WorldInstance."""

    @abstractmethod
    def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
        """Synthesize a verifiable TaskSpec with deterministic oracle actions."""


class EnvBackend(ABC):
    """Domain-specific state transition engine executing validated tool calls."""

    @abstractmethod
    def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
        """Return the partial, information-barrier-safe observation of the current state."""

    @abstractmethod
    def execute_tool(
        self,
        state: dict[str, Any],
        action: Action,
        task: TaskSpec,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        """Execute a tool call against state.

        Returns:
            (new_state, tool_result_payload, terminated, error_message)
        """


class Verifier(ABC):
    """Pure, deterministic, side-effect-free verifier contract."""

    @property
    def is_deterministic(self) -> bool:
        return True

    @abstractmethod
    def verify(
        self,
        *,
        initial_state: dict[str, Any],
        final_state: dict[str, Any],
        trace: tuple[StepRecord, ...],
        task: TaskSpec,
        world_spec: WorldSpec,
    ) -> VerificationResult:
        """Evaluate an episode purely from states, trace, task, and world spec."""


class VerticalPlugin(ABC):
    """Thin vertical plugin contract. New domains only implement these 5 hooks."""

    @abstractmethod
    def world_spec(self) -> WorldSpec:
        """Return the declarative WorldSpec for this vertical."""

    @abstractmethod
    def world_gen(self) -> WorldGen:
        """Return the procedural WorldGen for this vertical."""

    @abstractmethod
    def task_gen(self) -> TaskGen:
        """Return the procedural TaskGen for this vertical."""

    @abstractmethod
    def backend(self) -> EnvBackend:
        """Return the deterministic EnvBackend executing tool actions."""

    @abstractmethod
    def verifier(self) -> Verifier:
        """Return the deterministic Verifier for this vertical."""

    def baseline_policies(self) -> dict[str, Any]:
        """Return optional realistic weak/baseline PolicyAgent instances keyed by policy name."""
        return {}

    def adversarial_policies(self) -> dict[str, Any]:
        """Return optional adversarial/policy-bypass PolicyAgent instances keyed by policy name."""
        return {}


class PluginRegistry:
    """Thread-safe in-memory registry for vertical plugins."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, VerticalPlugin] = {}

    def register(self, plugin: VerticalPlugin, *, overwrite: bool = False) -> None:
        if not isinstance(plugin, VerticalPlugin):
            raise TypeError(
                f"PluginRegistry.register expects a VerticalPlugin, got {type(plugin).__name__}"
            )
        spec = plugin.world_spec()
        if not isinstance(spec, WorldSpec):
            raise TypeError(
                f"Plugin.world_spec() must return a WorldSpec, got {type(spec).__name__}"
            )
        domain = spec.domain
        with self._lock:
            if domain in self._plugins and not overwrite:
                raise ValueError(f"Plugin for domain '{domain}' is already registered.")
            self._plugins[domain] = plugin

    def get(self, domain: str) -> VerticalPlugin:
        with self._lock:
            if domain not in self._plugins:
                known = ", ".join(sorted(self._plugins)) or "<none>"
                raise KeyError(f"Unknown plugin domain '{domain}'. Registered: {known}")
            return self._plugins[domain]

    def list_domains(self) -> list[str]:
        with self._lock:
            return sorted(self._plugins.keys())
