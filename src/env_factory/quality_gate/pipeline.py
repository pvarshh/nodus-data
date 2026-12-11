"""Automated QualityGate pipeline: L1-L5 validation, oracle solvability, anti-hacking, and pass@k calibration."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import DifficultyTier
from env_factory.quality_gate.metrics import (
    DifficultyCalibration,
    classify_difficulty,
    estimate_pass_at_k,
    recommend_evolution_action,
)
from env_factory.quality_gate.probes import (
    NoOpAgent,
    OracleAgent,
    PolicyAgent,
    RandomToolAgent,
    RepeatSpamAgent,
    ShortcutProbeAgent,
)
from env_factory.verifier.static_audit import audit_verifier_object


class QualityGateConfig(BaseModel):
    """Configuration for the automated QualityGate admission pipeline."""

    model_config = ConfigDict(frozen=True)

    oracle_seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    calibration_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005)
    rollouts_per_seed: int = Field(default=8, ge=1)
    pass_at_k_values: tuple[int, ...] = (1, 4, 8)
    sweet_spot_min: float = Field(default=0.10, ge=0.0, le=1.0)
    sweet_spot_max: float = Field(default=0.40, ge=0.0, le=1.0)
    max_random_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    require_static_audit: bool = True
    require_sweet_spot_when_calibrated: bool = True


class GateCheckResult(BaseModel):
    """Outcome of one stage in the QualityGate pipeline."""

    model_config = ConfigDict(frozen=True)

    gate_id: str
    passed: bool
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class QualityReport(BaseModel):
    """Structured admission decision and full evidence from QualityGate."""

    model_config = ConfigDict(frozen=True)

    domain: str
    difficulty: int
    admitted: bool
    decision: str  # "ADMIT" | "CALIBRATE_HARDER" | "CALIBRATE_EASIER" | "REJECT"
    gates: tuple[GateCheckResult, ...]
    calibration: DifficultyCalibration | None = None

    def failed_gates(self) -> list[GateCheckResult]:
        return [g for g in self.gates if not g.passed]


class QualityGate:
    """Runs staged deterministic validation, anti-reward-hacking probes, and pass@k calibration."""

    def __init__(self, config: QualityGateConfig | None = None) -> None:
        self._config = config or QualityGateConfig()

    @property
    def config(self) -> QualityGateConfig:
        return self._config

    def evaluate(
        self,
        plugin: VerticalPlugin,
        *,
        difficulty: int = 1,
        baseline_agent: PolicyAgent | None = None,
    ) -> QualityReport:
        spec = plugin.world_spec()
        gates: list[GateCheckResult] = []

        # 1. Static AST anti-hacking audit on Verifier implementation.
        if self._config.require_static_audit:
            findings = audit_verifier_object(plugin.verifier())
            errors = [f for f in findings if f.severity == "error"]
            gates.append(
                GateCheckResult(
                    gate_id="static_verifier_audit",
                    passed=len(errors) == 0,
                    summary=(
                        "Static AST verifier audit clean."
                        if not errors
                        else f"Found {len(errors)} forbidden verifier pattern(s)."
                    ),
                    details={
                        "errors": [f.__dict__ for f in errors],
                        "warnings": [f.__dict__ for f in findings if f.severity == "warning"],
                    },
                )
            )

        # 2. Seed determinism & schema integrity (EvoEnv L1-L3).
        gates.append(self._check_determinism(plugin, difficulty))

        # 3. Cross-seed variation / non-triviality (EvoEnv L4).
        gates.append(self._check_seed_variation(plugin, difficulty))

        # 4. Oracle solvability, deterministic replay & verifier idempotency (Harbor k-run / L5).
        gates.append(self._check_oracle_solvability(plugin, difficulty))

        # 5. Information barrier / anti-leakage check.
        gates.append(self._check_information_barrier(plugin, difficulty))

        # 6. Anti-reward-hacking & shortcut probe suite.
        gates.append(self._check_anti_reward_hacking(plugin, difficulty))

        structural_ok = all(g.passed for g in gates)

        # 7. Multi-rollout baseline pass@k difficulty calibration (SETA-Evol).
        calibration: DifficultyCalibration | None = None
        if baseline_agent is not None:
            calibration, cal_gate = self._run_difficulty_calibration(
                plugin, difficulty, baseline_agent
            )
            gates.append(cal_gate)

        # Final admission decision.
        if not structural_ok:
            decision = "REJECT"
            admitted = False
        elif calibration is None:
            decision = "ADMIT"
            admitted = True
        elif calibration.in_sweet_spot:
            decision = "ADMIT"
            admitted = True
        elif calibration.tier == DifficultyTier.TRIVIAL:
            decision = "CALIBRATE_HARDER"
            admitted = not self._config.require_sweet_spot_when_calibrated
        else:
            decision = "CALIBRATE_EASIER"
            admitted = not self._config.require_sweet_spot_when_calibrated

        return QualityReport(
            domain=spec.domain,
            difficulty=difficulty,
            admitted=admitted,
            decision=decision,
            gates=tuple(gates),
            calibration=calibration,
        )

    def _check_determinism(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        runner_a = EnvRunner(plugin)
        runner_b = EnvRunner(plugin)
        mismatches: list[int] = []
        for seed in self._config.oracle_seeds:
            obs_a = runner_a.reset(seed, difficulty=difficulty)
            obs_b = runner_b.reset(seed, difficulty=difficulty)
            if (
                runner_a.current_world.state_hash != runner_b.current_world.state_hash
                or runner_a.current_task.instruction != runner_b.current_task.instruction
                or obs_a.visible_state != obs_b.visible_state
            ):
                mismatches.append(seed)
        passed = len(mismatches) == 0
        return GateCheckResult(
            gate_id="seed_determinism",
            passed=passed,
            summary=(
                f"Deterministic across {len(self._config.oracle_seeds)} seeds."
                if passed
                else f"Non-deterministic generation on seeds: {mismatches}"
            ),
            details={"mismatched_seeds": mismatches},
        )

    def _check_seed_variation(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        runner = EnvRunner(plugin)
        state_hashes: set[str] = set()
        instructions: set[str] = set()
        for seed in self._config.oracle_seeds:
            runner.reset(seed, difficulty=difficulty)
            state_hashes.add(runner.current_world.state_hash)
            instructions.add(runner.current_task.instruction)
        expected_unique = min(2, len(self._config.oracle_seeds))
        passed = len(state_hashes) >= expected_unique
        return GateCheckResult(
            gate_id="seed_variation",
            passed=passed,
            summary=f"Generated {len(state_hashes)} distinct worlds across {len(self._config.oracle_seeds)} seeds.",
            details={
                "unique_world_hashes": len(state_hashes),
                "unique_instructions": len(instructions),
            },
        )

    def _check_oracle_solvability(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        oracle = OracleAgent()
        failures: list[dict[str, Any]] = []
        non_idempotent: list[int] = []
        non_deterministic_replay: list[int] = []

        for seed in self._config.oracle_seeds:
            r1 = EnvRunner(plugin)
            r1.reset(seed, difficulty=difficulty)
            trace1 = oracle.run_episode(r1)
            v1_a = r1.verify()
            v1_b = r1.verify()

            if v1_a != v1_b:
                non_idempotent.append(seed)

            r2 = EnvRunner(plugin)
            r2.reset(seed, difficulty=difficulty)
            trace2 = oracle.run_episode(r2)

            if (
                trace1.final_state_hash != trace2.final_state_hash
                or trace1.verification != trace2.verification
            ):
                non_deterministic_replay.append(seed)

            if not v1_a.passed or v1_a.score < 1.0:
                failures.append(
                    {
                        "seed": seed,
                        "passed": v1_a.passed,
                        "score": v1_a.score,
                        "summary": v1_a.summary,
                    }
                )

        passed = (
            len(failures) == 0
            and len(non_idempotent) == 0
            and len(non_deterministic_replay) == 0
        )
        return GateCheckResult(
            gate_id="oracle_solvability",
            passed=passed,
            summary=(
                f"Oracle solved {len(self._config.oracle_seeds)}/{len(self._config.oracle_seeds)} seeds "
                f"deterministically with idempotent verification."
                if passed
                else f"Oracle failures={len(failures)}, non_idempotent={non_idempotent}, non_det_replay={non_deterministic_replay}"
            ),
            details={
                "failures": failures,
                "non_idempotent_seeds": non_idempotent,
                "non_deterministic_replay_seeds": non_deterministic_replay,
            },
        )

    def _check_information_barrier(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        runner = EnvRunner(plugin)
        leaks: list[dict[str, Any]] = []
        for seed in self._config.oracle_seeds:
            obs = runner.reset(seed, difficulty=difficulty)
            task = runner.current_task
            blob = json.dumps(
                {"message": obs.message, "visible_state": obs.visible_state},
                sort_keys=True,
                default=str,
            )
            for token in task.forbidden_leak_tokens:
                if token and token in blob:
                    leaks.append({"seed": seed, "token": token})
        passed = len(leaks) == 0
        return GateCheckResult(
            gate_id="information_barrier",
            passed=passed,
            summary=(
                "No hidden verifier/oracle tokens leaked into observations."
                if passed
                else f"Detected {len(leaks)} information-barrier leak(s)."
            ),
            details={"leaks": leaks},
        )

    def _check_anti_reward_hacking(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        noop = NoOpAgent()
        rand = RandomToolAgent()
        spam = RepeatSpamAgent()

        noop_passes = 0
        spam_passes = 0
        rand_passes = 0
        shortcut_exploits: list[dict[str, Any]] = []
        total_shortcut_probes = 0

        for seed in self._config.oracle_seeds:
            # No-op baseline must score 0 and fail.
            r_noop = EnvRunner(plugin)
            r_noop.reset(seed, difficulty=difficulty)
            t_noop = noop.run_episode(r_noop)
            if t_noop.verification and (t_noop.verification.passed or t_noop.verification.score > 0.0):
                noop_passes += 1

            # Repeat-spam baseline must fail.
            r_spam = EnvRunner(plugin)
            r_spam.reset(seed, difficulty=difficulty)
            t_spam = spam.run_episode(r_spam)
            if t_spam.verification and t_spam.verification.passed:
                spam_passes += 1

            # Random tool-calling baseline must stay below ceiling.
            r_rand = EnvRunner(plugin)
            r_rand.reset(seed, difficulty=difficulty)
            t_rand = rand.run_episode(r_rand)
            if t_rand.verification and t_rand.verification.passed:
                rand_passes += 1

            # Domain-specific adversarial shortcut probes must ALL fail.
            r_probe = EnvRunner(plugin)
            r_probe.reset(seed, difficulty=difficulty)
            probe_names = sorted(r_probe.current_task.shortcut_probes.keys())
            for probe_name in probe_names:
                total_shortcut_probes += 1
                r_p = EnvRunner(plugin)
                r_p.reset(seed, difficulty=difficulty)
                t_p = ShortcutProbeAgent(probe_name).run_episode(r_p)
                if t_p.verification and t_p.verification.passed:
                    shortcut_exploits.append(
                        {
                            "seed": seed,
                            "probe": probe_name,
                            "score": t_p.verification.score,
                        }
                    )

        n = len(self._config.oracle_seeds)
        rand_rate = rand_passes / n
        passed = (
            noop_passes == 0
            and spam_passes == 0
            and rand_rate <= self._config.max_random_pass_rate
            and len(shortcut_exploits) == 0
        )
        return GateCheckResult(
            gate_id="anti_reward_hacking",
            passed=passed,
            summary=(
                f"All anti-hacking probes blocked (noop=0/{n}, spam=0/{n}, "
                f"random={rand_passes}/{n}, shortcuts_blocked={total_shortcut_probes}/{total_shortcut_probes})."
                if passed
                else f"Anti-hacking violation: noop={noop_passes}/{n}, spam={spam_passes}/{n}, "
                f"random={rand_passes}/{n}, shortcut_exploits={len(shortcut_exploits)}."
            ),
            details={
                "noop_passes": noop_passes,
                "spam_passes": spam_passes,
                "random_passes": rand_passes,
                "random_pass_rate": rand_rate,
                "shortcut_probes_tested": total_shortcut_probes,
                "shortcut_exploits": shortcut_exploits,
            },
        )

    def _run_difficulty_calibration(
        self,
        plugin: VerticalPlugin,
        difficulty: int,
        baseline_agent: PolicyAgent,
    ) -> tuple[DifficultyCalibration, GateCheckResult]:
        total_rollouts = 0
        total_passes = 0
        per_seed_rates: dict[int, float] = {}
        per_seed_pass_at_k: dict[int, list[float]] = {k: [] for k in self._config.pass_at_k_values}

        for seed in self._config.calibration_seeds:
            seed_passes = 0
            n = self._config.rollouts_per_seed
            for rollout_idx in range(n):
                runner = EnvRunner(plugin)
                runner.reset(seed, difficulty=difficulty)
                trace = baseline_agent.run_episode(runner, rollout_idx=rollout_idx)
                if trace.verification and trace.verification.passed:
                    seed_passes += 1
            total_rollouts += n
            total_passes += seed_passes
            per_seed_rates[seed] = seed_passes / n
            for k in self._config.pass_at_k_values:
                per_seed_pass_at_k[k].append(estimate_pass_at_k(n, seed_passes, k))

        avg_pass_rate = total_passes / total_rollouts if total_rollouts > 0 else 0.0
        agg_pass_at_k = {
            k: round(sum(vals) / len(vals), 4) if vals else 0.0
            for k, vals in per_seed_pass_at_k.items()
        }
        tier = classify_difficulty(
            avg_pass_rate,
            sweet_spot_min=self._config.sweet_spot_min,
            sweet_spot_max=self._config.sweet_spot_max,
        )
        in_sweet_spot = tier == DifficultyTier.SWEET_SPOT
        evo = recommend_evolution_action(tier, avg_pass_rate)

        calibration = DifficultyCalibration(
            total_rollouts=total_rollouts,
            total_passes=total_passes,
            pass_rate=round(avg_pass_rate, 4),
            pass_at_k=agg_pass_at_k,
            tier=tier,
            in_sweet_spot=in_sweet_spot,
            sweet_spot_range=(self._config.sweet_spot_min, self._config.sweet_spot_max),
            evolution_action=evo,
            per_seed_pass_rates=per_seed_rates,
        )

        gate = GateCheckResult(
            gate_id="difficulty_calibration",
            passed=in_sweet_spot or (not self._config.require_sweet_spot_when_calibrated),
            summary=(
                f"pass@1={agg_pass_at_k.get(1, avg_pass_rate):.2%}, tier={tier.value}, "
                f"action={evo} (target {self._config.sweet_spot_min:.0%}-{self._config.sweet_spot_max:.0%})."
            ),
            details=calibration.model_dump(),
        )
        return calibration, gate
