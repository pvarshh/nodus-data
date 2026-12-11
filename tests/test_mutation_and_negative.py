"""Mutation & negative testing: prove QualityGate and core contracts catch subtle injected bugs."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from env_factory import (
    Action,
    EnvBackend,
    EnvRunner,
    LedgerOpsPlugin,
    PluginRegistry,
    PolicySpec,
    QualityGate,
    QualityGateConfig,
    TaskGen,
    ToolSpec,
    VerificationResult,
    VerticalPlugin,
    WorldGen,
    WorldInstance,
    WorldSpec,
)
from env_factory.core.plugin import Verifier
from env_factory.core.state import canonical_hash


def _wrap_plugin(
    *,
    world_gen: WorldGen | None = None,
    task_gen: TaskGen | None = None,
    backend: EnvBackend | None = None,
    verifier: Verifier | None = None,
) -> VerticalPlugin:
    base = LedgerOpsPlugin()

    class _MutatedPlugin(VerticalPlugin):
        def world_spec(self) -> WorldSpec:
            return base.world_spec()

        def world_gen(self) -> WorldGen:
            return world_gen if world_gen is not None else base.world_gen()

        def task_gen(self) -> TaskGen:
            return task_gen if task_gen is not None else base.task_gen()

        def backend(self) -> EnvBackend:
            return backend if backend is not None else base.backend()

        def verifier(self) -> Verifier:
            return verifier if verifier is not None else base.verifier()

    return _MutatedPlugin()


def test_mutation_broken_determinism_1_field_jitter_caught() -> None:
    base_wg = LedgerOpsPlugin().world_gen()

    class SubtleJitterWorldGen(WorldGen):
        def __init__(self) -> None:
            self._calls: dict[int, int] = {}

        def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
            n = self._calls.get(seed, 0)
            self._calls[seed] = n + 1
            w = base_wg.generate(seed, difficulty)
            st = copy.deepcopy(w.initial_state)
            if n > 0:
                st["accounts"]["acct_01"]["balance"] += 1  # subtle +1 drift on 2nd call!
            return w.model_copy(update={"initial_state": st, "state_hash": canonical_hash(st)})

    plugin = _wrap_plugin(world_gen=SubtleJitterWorldGen())
    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2, 3))).evaluate(plugin, difficulty=1)
    assert not report.admitted
    assert "seed_determinism" in {g.gate_id for g in report.failed_gates()}


def test_mutation_subtle_1_field_state_leak_caught() -> None:
    base_backend = LedgerOpsPlugin().backend()

    class OneFieldLeakyBackend(EnvBackend):
        def visible_state(self, state: dict[str, Any], task: Any) -> dict[str, Any]:
            vis = copy.deepcopy(base_backend.visible_state(state, task))
            # Leak hidden token reversed inside one nested field!
            if task.forbidden_leak_tokens:
                vis["accounts"]["acct_01"]["debug_tag"] = task.forbidden_leak_tokens[0][::-1]
            return vis

        def execute_tool(self, state, action, task):
            return base_backend.execute_tool(state, action, task)

    plugin = _wrap_plugin(backend=OneFieldLeakyBackend())
    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(plugin, difficulty=2)
    assert not report.admitted
    assert "information_barrier" in {g.gate_id for g in report.failed_gates()}


def test_mutation_off_by_one_step_budget_caught() -> None:
    base_tg = LedgerOpsPlugin().task_gen()

    class OffByOneTaskGen(TaskGen):
        def generate(self, world: WorldInstance, seed: int, difficulty: int = 1):
            t = base_tg.generate(world, seed, difficulty)
            # Off-by-one: 1 fewer step than oracle requires!
            return t.model_copy(update={"max_steps": len(t.oracle_actions) - 1})

    plugin = _wrap_plugin(task_gen=OffByOneTaskGen())
    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(plugin, difficulty=3)
    assert not report.admitted
    assert "oracle_solvability" in {g.gate_id for g in report.failed_gates()}


def test_mutation_flaky_backend_caught() -> None:
    base_backend = LedgerOpsPlugin().backend()

    class FlakyBackend(EnvBackend):
        def __init__(self) -> None:
            self._transfer_calls = 0

        def visible_state(self, state, task):
            return base_backend.visible_state(state, task)

        def execute_tool(self, state, action, task):
            new_s, payload, done, err = base_backend.execute_tool(state, action, task)
            if action.tool == "execute_transfer" and err is None:
                self._transfer_calls += 1
                # Flake on the 2nd replay run!
                if self._transfer_calls % 2 == 0:
                    payload = {**payload, "flaky_nonce": self._transfer_calls}
            return new_s, payload, done, err

    plugin = _wrap_plugin(backend=FlakyBackend())
    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(plugin, difficulty=1)
    assert not report.admitted
    failed = {g.gate_id: g for g in report.failed_gates()}
    assert "oracle_solvability" in failed
    assert failed["oracle_solvability"].details["non_deterministic_replay_seeds"]


def test_mutation_trace_only_custom_verifier_caught_by_counterfactual_probe() -> None:
    class ExactTraceOnlyVerifier(Verifier):
        """Sneaky custom Verifier: checks exact oracle tool names while completely ignoring final_state!"""

        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            called = tuple(s.action.tool for s in trace)
            expected = tuple(a.tool for a in task.oracle_actions)
            ok = called == expected
            return VerificationResult(passed=ok, score=1.0 if ok else 0.0)

    plugin = _wrap_plugin(verifier=ExactTraceOnlyVerifier())
    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(plugin, difficulty=2)
    assert not report.admitted
    failed = {g.gate_id: g for g in report.failed_gates()}
    assert "anti_reward_hacking" in failed
    assert failed["anti_reward_hacking"].details["trace_only_bypasses"] == [1, 2]


def test_mutation_verifier_mutating_state_trace_or_task_caught() -> None:
    base_ver = LedgerOpsPlugin().verifier()

    class StateMutatingVerifier(Verifier):
        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            res = base_ver.verify(
                initial_state=initial_state,
                final_state=final_state,
                trace=trace,
                task=task,
                world_spec=world_spec,
            )
            final_state["__mutated__"] = True
            return res

    class TraceMutatingVerifier(Verifier):
        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            res = base_ver.verify(
                initial_state=initial_state,
                final_state=final_state,
                trace=trace,
                task=task,
                world_spec=world_spec,
            )
            if trace:
                trace[0].action.arguments["__mutated__"] = True
            return res

    class TaskMutatingVerifier(Verifier):
        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            res = base_ver.verify(
                initial_state=initial_state,
                final_state=final_state,
                trace=trace,
                task=task,
                world_spec=world_spec,
            )
            task.expected_state_patch["__mutated__"] = 1
            return res

    for v in (StateMutatingVerifier(), TraceMutatingVerifier(), TaskMutatingVerifier()):
        plugin = _wrap_plugin(verifier=v)
        runner = EnvRunner(plugin)
        runner.reset(seed=1, difficulty=1)
        runner.step(Action(tool="list_accounts"))
        with pytest.raises(RuntimeError, match="mutated"):
            runner.verify()

        report = QualityGate(QualityGateConfig(oracle_seeds=(1,))).evaluate(plugin, difficulty=1)
        assert not report.admitted
        assert "oracle_solvability" in {g.gate_id for g in report.failed_gates()}


def test_mutation_non_idempotent_verifier_caught() -> None:
    base_ver = LedgerOpsPlugin().verifier()

    class NonIdempotentVerifier(Verifier):
        def __init__(self) -> None:
            self._seen: dict[str, int] = {}

        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            res = base_ver.verify(
                initial_state=initial_state,
                final_state=final_state,
                trace=trace,
                task=task,
                world_spec=world_spec,
            )
            cnt = self._seen.get(task.task_id, 0) + 1
            self._seen[task.task_id] = cnt
            # Flips score on the 3rd verify call (catches subtle multi-call non-idempotency!)
            if cnt >= 3 and res.passed:
                return res.model_copy(update={"score": 0.5, "passed": False})
            return res

    plugin = _wrap_plugin(verifier=NonIdempotentVerifier())
    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(plugin, difficulty=1)
    assert not report.admitted
    failed = {g.gate_id: g for g in report.failed_gates()}
    assert "oracle_solvability" in failed
    assert failed["oracle_solvability"].details["non_idempotent_seeds"]


def test_mutation_forged_snapshot_variants_rejected() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=5, difficulty=1)
    runner.step(Action(tool="list_accounts"))
    runner.step(Action(tool="list_accounts"))
    snap = runner.snapshot()
    assert snap.trace is not None and len(snap.trace) == 2

    # 1. Broken intermediate hash chain
    bad_rec0 = snap.trace[0].model_copy(update={"state_hash_before": "0" * 64})
    with pytest.raises(ValueError, match="hash chain"):
        runner.restore(snap.model_copy(update={"trace": (bad_rec0, snap.trace[1])}))

    # 2. Non-sequential step_index in trace
    bad_idx = snap.trace[1].model_copy(update={"step_index": 99})
    with pytest.raises(ValueError, match="step_index"):
        runner.restore(snap.model_copy(update={"trace": (snap.trace[0], bad_idx)}))

    # 3. Premature terminated=True before end of trace
    premature = snap.trace[0].model_copy(update={"terminated": True})
    with pytest.raises(ValueError, match="terminal step"):
        runner.restore(snap.model_copy(update={"trace": (premature, snap.trace[1])}))

    # 4. Both terminated and truncated True
    with pytest.raises(ValueError, match="both terminated"):
        runner.restore(snap.model_copy(update={"terminated": True, "truncated": True}))

    # 5. Legacy snapshot (trace=None) with mismatched terminal flags or step_index
    legacy_bad_flags = snap.model_copy(update={"trace": None, "terminated": True})
    with pytest.raises(ValueError, match="terminal flags"):
        runner.restore(legacy_bad_flags)

    legacy_bad_idx = snap.model_copy(update={"trace": None, "step_index": 1})
    with pytest.raises(ValueError, match="step_index"):
        runner.restore(legacy_bad_idx)


def test_plugin_registry_collisions_and_invalid_specs_rejected() -> None:
    reg = PluginRegistry()
    p = LedgerOpsPlugin()
    reg.register(p)

    # Collision without overwrite rejected
    with pytest.raises(ValueError, match="already registered"):
        reg.register(p)
    # Overwrite succeeds
    reg.register(p, overwrite=True)

    # Non-VerticalPlugin rejected
    with pytest.raises(TypeError, match="VerticalPlugin"):
        reg.register("not_a_plugin")  # type: ignore[arg-type]

    # Invalid WorldSpec: inverted difficulty_range, zero min, bool range, duplicate tools, duplicate policies
    valid_tool = ToolSpec(name="ping", description="Ping tool")
    with pytest.raises(ValidationError):
        WorldSpec(domain="d", description="desc", tools=(valid_tool,), difficulty_range=(5, 1))
    with pytest.raises(ValidationError):
        WorldSpec(domain="d", description="desc", tools=(valid_tool,), difficulty_range=(0, 3))
    with pytest.raises(ValidationError):
        WorldSpec(domain="d", description="desc", tools=(valid_tool,), difficulty_range=(True, 5))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        WorldSpec(domain="d", description="desc", tools=(valid_tool, valid_tool))
    pol = PolicySpec(policy_id="p1", description="d")
    with pytest.raises(ValidationError):
        WorldSpec(domain="d", description="desc", tools=(valid_tool,), policies=(pol, pol))
    with pytest.raises(ValidationError):
        WorldSpec(domain="BAD DOMAIN!", description="desc", tools=(valid_tool,))

    # Invalid JSON Schema in ToolSpec rejected at construction time
    with pytest.raises(ValidationError):
        ToolSpec(name="bad_schema", description="desc", input_schema={"type": 12345})
