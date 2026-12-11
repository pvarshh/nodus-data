"""LedgerOpsPlugin wiring WorldSpec, WorldGen, TaskGen, Backend, and Verifier."""

from __future__ import annotations

from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, VerticalPlugin, WorldGen
from env_factory.core.types import WorldSpec
from env_factory.plugins.ledger_ops.backend import LedgerBackend
from env_factory.plugins.ledger_ops.spec import build_ledger_world_spec
from env_factory.plugins.ledger_ops.task_gen import LedgerTaskGen
from env_factory.plugins.ledger_ops.verifier import build_ledger_verifier
from env_factory.plugins.ledger_ops.world_gen import LedgerWorldGen


class LedgerOpsPlugin(VerticalPlugin):
    """Thin reference vertical plugin proving the end-to-end Unified Environment Factory loop."""

    def __init__(self) -> None:
        self._spec = build_ledger_world_spec()
        self._world_gen = LedgerWorldGen()
        self._task_gen = LedgerTaskGen()
        self._backend = LedgerBackend()
        self._verifier = build_ledger_verifier()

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
