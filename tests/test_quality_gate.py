import pytest

from env_factory import (
    CalibratedBaselinePolicy,
    CompositeVerifier,
    DifficultyTier,
    LedgerOpsPlugin,
    QualityGate,
    QualityGateConfig,
    StateDiffCheck,
    VerticalPlugin,
)
from env_factory.quality_gate.metrics import estimate_pass_at_k


def test_unbiased_pass_at_k_estimator() -> None:
    assert estimate_pass_at_k(10, 0, 1) == 0.0
    assert estimate_pass_at_k(10, 10, 1) == 1.0
    assert pytest.approx(estimate_pass_at_k(10, 2, 1)) == 0.2
    # 1 - C(8, 4)/C(10, 4) = 1 - 70/210 = 2/3
    assert pytest.approx(estimate_pass_at_k(10, 2, 4), rel=1e-6) == 2.0 / 3.0


def test_quality_gate_admits_sweet_spot_plugin() -> None:
    plugin = LedgerOpsPlugin()
    gate = QualityGate(
        QualityGateConfig(
            oracle_seeds=(10, 20, 30),
            calibration_seeds=(101, 102, 103, 104, 105),
            rollouts_per_seed=8,
            sweet_spot_min=0.10,
            sweet_spot_max=0.40,
        )
    )
    baseline = CalibratedBaselinePolicy(difficulty_pass_probs={3: 0.25}, seed=2026)
    report = gate.evaluate(plugin, difficulty=3, baseline_agent=baseline)

    assert report.admitted is True
    assert report.decision == "ADMIT"
    assert report.failed_gates() == []
    assert report.calibration is not None
    assert report.calibration.tier == DifficultyTier.SWEET_SPOT
    assert 0.10 <= report.calibration.pass_rate <= 0.40
    assert report.calibration.pass_at_k[4] >= report.calibration.pass_at_k[1]


def test_quality_gate_flags_trivial_and_too_hard_tiers() -> None:
    plugin = LedgerOpsPlugin()
    gate = QualityGate(
        QualityGateConfig(
            oracle_seeds=(10, 20),
            calibration_seeds=(101, 102, 103),
            rollouts_per_seed=6,
        )
    )

    too_easy = CalibratedBaselinePolicy(difficulty_pass_probs={1: 0.85}, seed=99)
    r_easy = gate.evaluate(plugin, difficulty=1, baseline_agent=too_easy)
    assert r_easy.decision == "CALIBRATE_HARDER"
    assert r_easy.admitted is False
    assert r_easy.calibration is not None
    assert r_easy.calibration.tier == DifficultyTier.TRIVIAL

    too_hard = CalibratedBaselinePolicy(difficulty_pass_probs={5: 0.0}, seed=99)
    r_hard = gate.evaluate(plugin, difficulty=5, baseline_agent=too_hard)
    assert r_hard.decision == "CALIBRATE_EASIER"
    assert r_hard.admitted is False
    assert r_hard.calibration is not None
    assert r_hard.calibration.tier == DifficultyTier.TOO_HARD


def test_quality_gate_rejects_weak_verifier_vulnerable_to_shortcut() -> None:
    class WeakLedgerPlugin(VerticalPlugin):
        """A buggy plugin whose verifier checks balances but forgets the audit_log policy."""

        def __init__(self) -> None:
            self._inner = LedgerOpsPlugin()

        def world_spec(self):
            return self._inner.world_spec()

        def world_gen(self):
            return self._inner.world_gen()

        def task_gen(self):
            return self._inner.task_gen()

        def backend(self):
            return self._inner.backend()

        def verifier(self):
            # Intentionally omits audit_trail_complete & action trace checks!
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    StateDiffCheck("only_balances", task.expected_state_patch)
                ]
            )

    gate = QualityGate(QualityGateConfig(oracle_seeds=(10, 20)))
    report = gate.evaluate(WeakLedgerPlugin(), difficulty=2)
    assert report.admitted is False
    assert report.decision == "REJECT"
    failed_ids = {g.gate_id for g in report.failed_gates()}
    assert "anti_reward_hacking" in failed_ids


def test_quality_gate_rejects_information_barrier_leak() -> None:
    from env_factory.core.plugin import EnvBackend

    inner = LedgerOpsPlugin()

    class LeakyBackend(EnvBackend):
        def visible_state(self, state, task):
            base = inner.backend().visible_state(state, task)
            # Intentionally leak forbidden token into visible_state!
            base["leaked_secret"] = task.forbidden_leak_tokens[0]
            return base

        def execute_tool(self, state, action, task):
            return inner.backend().execute_tool(state, action, task)

    class LeakyPlugin(VerticalPlugin):
        def world_spec(self): return inner.world_spec()
        def world_gen(self): return inner.world_gen()
        def task_gen(self): return inner.task_gen()
        def backend(self): return LeakyBackend()
        def verifier(self): return inner.verifier()

    report = QualityGate(QualityGateConfig(oracle_seeds=(10, 20))).evaluate(LeakyPlugin(), difficulty=2)
    assert report.admitted is False
    assert report.decision == "REJECT"
    assert "information_barrier" in {g.gate_id for g in report.failed_gates()}


def test_quality_gate_rejects_non_deterministic_world_gen() -> None:
    from env_factory.core.plugin import WorldGen
    from env_factory.core.state import canonical_hash

    inner = LedgerOpsPlugin()
    counter = {"n": 0}

    class FlakyWorldGen(WorldGen):
        def generate(self, seed: int, difficulty: int = 1):
            w = inner.world_gen().generate(seed, difficulty)
            counter["n"] += 1
            mutated = dict(w.initial_state)
            mutated["flaky_nonce"] = counter["n"]
            return w.model_copy(update={"initial_state": mutated, "state_hash": canonical_hash(mutated)})

    class FlakyPlugin(VerticalPlugin):
        def world_spec(self): return inner.world_spec()
        def world_gen(self): return FlakyWorldGen()
        def task_gen(self): return inner.task_gen()
        def backend(self): return inner.backend()
        def verifier(self): return inner.verifier()

    report = QualityGate(QualityGateConfig(oracle_seeds=(10, 20))).evaluate(FlakyPlugin(), difficulty=1)
    assert report.admitted is False
    assert report.decision == "REJECT"
    assert "seed_determinism" in {g.gate_id for g in report.failed_gates()}
