"""Automated QualityGate pipeline: L1-L5 validation, oracle solvability, anti-hacking, and pass@k calibration."""

from __future__ import annotations

import base64
import copy
import json
import urllib.parse
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.state import canonical_hash, strict_equal
from env_factory.core.types import Action, DifficultyTier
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
    random_rollouts_per_seed: int = Field(default=2, ge=1)
    require_static_audit: bool = True
    require_sweet_spot_when_calibrated: bool = True

    @field_validator("oracle_seeds", "calibration_seeds", "pass_at_k_values", mode="before")
    @classmethod
    def _reject_bool_sequences(cls, v: Any) -> Any:
        if isinstance(v, (tuple, list)) and any(isinstance(x, bool) for x in v):
            raise ValueError("Seed and k sequences must contain integers, not bool")
        return v

    @model_validator(mode="after")
    def _validate_bounds(self) -> QualityGateConfig:
        if not self.oracle_seeds:
            raise ValueError("oracle_seeds must be non-empty")
        if not self.calibration_seeds:
            raise ValueError("calibration_seeds must be non-empty")
        if len(set(self.oracle_seeds)) != len(self.oracle_seeds):
            raise ValueError("oracle_seeds must not contain duplicates")
        if len(set(self.calibration_seeds)) != len(self.calibration_seeds):
            raise ValueError("calibration_seeds must not contain duplicates")
        if self.sweet_spot_min > self.sweet_spot_max:
            raise ValueError(
                f"sweet_spot_min ({self.sweet_spot_min}) must be <= sweet_spot_max ({self.sweet_spot_max})"
            )
        if any(k <= 0 for k in self.pass_at_k_values):
            raise ValueError("All pass_at_k_values must be >= 1")
        return self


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


def _extract_string_leaves(value: Any, *, min_len: int = 8) -> set[str]:
    tokens: set[str] = set()
    if isinstance(value, str):
        if len(value) >= min_len:
            tokens.add(value)
    elif isinstance(value, dict):
        for v in value.values():
            tokens.update(_extract_string_leaves(v, min_len=min_len))
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            tokens.update(_extract_string_leaves(v, min_len=min_len))
    return tokens


def _find_encoded_token_leaks(blob: str, token: str) -> list[str]:
    """Detect direct, case-insensitive, base64, hex, URL-encoded, or reversed token leaks."""
    if not token:
        return []
    matches: list[str] = []
    blob_lower = blob.lower()
    if token in blob:
        matches.append("exact")
    elif token.lower() in blob_lower:
        matches.append("case_insensitive")

    token_bytes = token.encode("utf-8")
    b64 = base64.b64encode(token_bytes).decode("ascii")
    if len(b64) >= 6 and b64 in blob:
        matches.append("base64")
    b64_nopad = b64.rstrip("=")
    if len(b64_nopad) >= 8 and b64_nopad != b64 and b64_nopad in blob:
        matches.append("base64_unpadded")

    hex_enc = token_bytes.hex()
    if len(hex_enc) >= 12 and hex_enc in blob_lower:
        matches.append("hex")

    url_enc = urllib.parse.quote(token, safe="")
    if url_enc != token and url_enc.lower() in blob_lower:
        matches.append("url_encoded")

    if len(token) >= 8 and token[::-1] != token and token[::-1].lower() in blob_lower:
        matches.append("reversed")

    return matches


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

        # 1. Static AST anti-hacking audit on Verifier implementation (including CompositeVerifier checks).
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

        # 2. Seed determinism, hash integrity & order-independence (EvoEnv L1-L3).
        gates.append(self._check_determinism(plugin, difficulty))

        # 3. Cross-seed variation / non-triviality (EvoEnv L4).
        gates.append(self._check_seed_variation(plugin, difficulty))

        # 4. Oracle solvability, deterministic replay & verifier idempotency (Harbor k-run / L5).
        gates.append(self._check_oracle_solvability(plugin, difficulty))

        # 5. Information barrier / anti-leakage check (initial + runtime + error/shortcut observations).
        gates.append(self._check_information_barrier(plugin, difficulty))

        # 6. Anti-reward-hacking, state-sensitivity counterfactual & shortcut probe suite.
        gates.append(self._check_anti_reward_hacking(plugin, difficulty))

        structural_ok = all(g.passed for g in gates)

        # 7. Multi-rollout baseline pass@k difficulty calibration (SETA-Evol).
        calibration: DifficultyCalibration | None = None
        calibration_failed = False
        if baseline_agent is not None:
            calibration, cal_gate = self._run_difficulty_calibration(
                plugin, difficulty, baseline_agent
            )
            gates.append(cal_gate)
            if calibration is None and not cal_gate.passed:
                calibration_failed = True

        # Final admission decision.
        if not structural_ok or calibration_failed:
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
        hash_mismatches: list[int] = []
        errors: list[dict[str, Any]] = []
        forward_snapshots: dict[int, tuple[str, Any, Any, Any]] = {}

        try:
            for seed in self._config.oracle_seeds:
                obs_a = runner_a.reset(seed, difficulty=difficulty)
                obs_b = runner_b.reset(seed, difficulty=difficulty)
                wa, wb = runner_a.current_world, runner_b.current_world
                ta, tb = runner_a.current_task, runner_b.current_task

                computed_a = canonical_hash(wa.initial_state)
                computed_b = canonical_hash(wb.initial_state)
                if wa.state_hash != computed_a or wb.state_hash != computed_b:
                    hash_mismatches.append(seed)
                if ta.max_steps > runner_a.world_spec.max_steps:
                    errors.append(
                        {
                            "seed": seed,
                            "error": (
                                f"Step-budget mismatch: TaskSpec.max_steps ({ta.max_steps}) "
                                f"exceeds WorldSpec.max_steps ({runner_a.world_spec.max_steps})."
                            ),
                        }
                    )

                if (
                    wa.state_hash != wb.state_hash
                    or not strict_equal(wa.initial_state, wb.initial_state)
                    or ta.task_id != tb.task_id
                    or ta.instruction != tb.instruction
                    or not strict_equal(ta.expected_state_patch, tb.expected_state_patch)
                    or ta.oracle_actions != tb.oracle_actions
                    or not strict_equal(ta.verifier_config, tb.verifier_config)
                    or not strict_equal(obs_a.visible_state, obs_b.visible_state)
                ):
                    mismatches.append(seed)
                forward_snapshots[seed] = (
                    computed_a,
                    wa.initial_state,
                    ta,
                    obs_a.visible_state,
                )

            # Reverse-order check catches stateful / order-dependent RNG bleed across seeds.
            if len(self._config.oracle_seeds) >= 2:
                runner_rev = EnvRunner(plugin)
                for seed in reversed(self._config.oracle_seeds):
                    obs_r = runner_rev.reset(seed, difficulty=difficulty)
                    wr = runner_rev.current_world
                    tr = runner_rev.current_task
                    exp_hash, exp_state, exp_task, exp_vis = forward_snapshots[seed]
                    if (
                        canonical_hash(wr.initial_state) != exp_hash
                        or not strict_equal(wr.initial_state, exp_state)
                        or tr.instruction != exp_task.instruction
                        or tr.oracle_actions != exp_task.oracle_actions
                        or not strict_equal(tr.expected_state_patch, exp_task.expected_state_patch)
                        or not strict_equal(obs_r.visible_state, exp_vis)
                    ):
                        if seed not in mismatches:
                            mismatches.append(seed)
        except Exception as exc:
            errors.append({"error": f"{type(exc).__name__}: {exc}"})

        passed = len(mismatches) == 0 and len(hash_mismatches) == 0 and len(errors) == 0
        return GateCheckResult(
            gate_id="seed_determinism",
            passed=passed,
            summary=(
                f"Deterministic across {len(self._config.oracle_seeds)} seeds (forward and reverse order)."
                if passed
                else f"Determinism failure: mismatches={mismatches}, hash_mismatches={hash_mismatches}, errors={len(errors)}"
            ),
            details={
                "mismatched_seeds": mismatches,
                "hash_mismatched_seeds": hash_mismatches,
                "errors": errors,
            },
        )

    def _check_seed_variation(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        runner = EnvRunner(plugin)
        state_hashes: set[str] = set()
        instructions: set[str] = set()
        errors: list[str] = []
        try:
            for seed in self._config.oracle_seeds:
                runner.reset(seed, difficulty=difficulty)
                state_hashes.add(canonical_hash(runner.current_world.initial_state))
                instructions.add(runner.current_task.instruction)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        expected_unique = min(2, len(self._config.oracle_seeds))
        passed = (len(errors) == 0) and (len(state_hashes) >= expected_unique)
        return GateCheckResult(
            gate_id="seed_variation",
            passed=passed,
            summary=f"Generated {len(state_hashes)} distinct worlds across {len(self._config.oracle_seeds)} seeds.",
            details={
                "unique_world_hashes": len(state_hashes),
                "unique_instructions": len(instructions),
                "errors": errors,
            },
        )

    def _check_oracle_solvability(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        oracle = OracleAgent()
        failures: list[dict[str, Any]] = []
        non_idempotent: list[int] = []
        non_deterministic_replay: list[int] = []

        if not plugin.verifier().is_deterministic:
            return GateCheckResult(
                gate_id="oracle_solvability",
                passed=False,
                summary="Plugin verifier reports is_deterministic=False.",
                details={
                    "failures": [{"error": "Non-deterministic verifier"}],
                    "non_idempotent_seeds": [],
                    "non_deterministic_replay_seeds": [],
                },
            )

        for seed in self._config.oracle_seeds:
            try:
                r1 = EnvRunner(plugin)
                r1.reset(seed, difficulty=difficulty)
                trace1 = oracle.run_episode(r1)
                v1_a = r1.verify()
                v1_b = r1.verify()
                v1_c = r1.verify()
                snap = r1.snapshot()
                r1.restore(snap)
                v1_restored = r1.verify()

                if not (trace1.verification == v1_a == v1_b == v1_c == v1_restored):
                    non_idempotent.append(seed)

                r2 = EnvRunner(plugin)
                r2.reset(seed, difficulty=difficulty)
                trace2 = oracle.run_episode(r2)

                steps_match = len(trace1.steps) == len(trace2.steps) and all(
                    s1.state_hash_after == s2.state_hash_after
                    and s1.tool_error == s2.tool_error
                    and strict_equal(s1.observation.visible_state, s2.observation.visible_state)
                    and strict_equal(s1.observation.tool_result, s2.observation.tool_result)
                    for s1, s2 in zip(trace1.steps, trace2.steps)
                )

                if (
                    trace1.final_state_hash != trace2.final_state_hash
                    or trace1.verification != trace2.verification
                    or not steps_match
                ):
                    non_deterministic_replay.append(seed)

                oracle_truncated = bool(trace1.steps and trace1.steps[-1].truncated)
                if not v1_a.passed or v1_a.score < 1.0 or oracle_truncated:
                    failures.append(
                        {
                            "seed": seed,
                            "passed": v1_a.passed,
                            "score": v1_a.score,
                            "truncated": oracle_truncated,
                            "summary": (
                                f"Oracle episode was truncated by max_steps ({len(trace1.steps)} steps)."
                                if oracle_truncated
                                else v1_a.summary
                            ),
                        }
                    )
            except Exception as exc:
                failures.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})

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
        errors: list[dict[str, Any]] = []

        def _scan_blob(seed: int, stage: str, blob: str, tokens: set[str]) -> None:
            for token in sorted(tokens):
                encodings = _find_encoded_token_leaks(blob, token)
                if encodings:
                    leaks.append(
                        {
                            "seed": seed,
                            "stage": stage,
                            "token": token,
                            "encodings": encodings,
                        }
                    )

        for seed in self._config.oracle_seeds:
            try:
                obs = runner.reset(seed, difficulty=difficulty)
                world = runner.current_world
                task = runner.current_task

                tokens = {t for t in task.forbidden_leak_tokens if t}
                tokens.update(_extract_string_leaves(world.hidden_metadata, min_len=8))

                reset_blob = json.dumps(
                    {
                        "message": obs.message,
                        "visible_state": obs.visible_state,
                        "public_context": world.public_context,
                    },
                    sort_keys=True,
                    default=str,
                )
                _scan_blob(seed, "reset", reset_blob, tokens)

                def _step_blob(sr: Any) -> str:
                    return json.dumps(
                        {
                            "message": sr.observation.message,
                            "visible_state": sr.observation.visible_state,
                            "tool_result": sr.observation.tool_result,
                            "error": sr.observation.error,
                            "info": sr.info,
                        },
                        sort_keys=True,
                        default=str,
                    )

                # Inspect every step observation, tool_result, error & info along the oracle trajectory.
                if task.oracle_actions:
                    for act in task.oracle_actions:
                        if runner.is_done:
                            break
                        step_res = runner.step(act)
                        _scan_blob(
                            seed,
                            f"oracle_step_{step_res.observation.step_index}:{act.tool}",
                            _step_blob(step_res),
                            tokens,
                        )
                    if not runner.is_done:
                        term_res = runner.step(Action(tool="submit", is_terminal=True))
                        _scan_blob(
                            seed,
                            f"oracle_step_{term_res.observation.step_index}:submit",
                            _step_blob(term_res),
                            tokens,
                        )

                # Probe invalid-tool error path and replay multi-step shortcut trajectories (plus
                # isolated single-step error paths) so leaks hidden inside any error branch are caught.
                err_runner = EnvRunner(plugin)
                err_runner.reset(seed, difficulty=difficulty)
                sr_invalid = err_runner.step(Action(tool="__nonexistent_probe_tool__", arguments={}))
                _scan_blob(seed, "invalid_tool", _step_blob(sr_invalid), tokens)

                for pname in sorted(task.shortcut_probes.keys()):
                    actions = task.shortcut_probes[pname]
                    # Full multi-step trajectory replay catches leaks on step 2+ error/tool branches.
                    err_runner.reset(seed, difficulty=difficulty)
                    for idx, p_act in enumerate(actions):
                        if err_runner.is_done:
                            break
                        sr_seq = err_runner.step(p_act)
                        _scan_blob(seed, f"shortcut_seq_{pname}_{idx}", _step_blob(sr_seq), tokens)
                    # Single-step probe from initial state catches precondition-failure error leaks.
                    for idx, p_act in enumerate(actions):
                        err_runner.reset(seed, difficulty=difficulty)
                        sr_iso = err_runner.step(p_act)
                        _scan_blob(seed, f"shortcut_{pname}_{idx}", _step_blob(sr_iso), tokens)
            except Exception as exc:
                errors.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})

        passed = len(leaks) == 0 and len(errors) == 0
        return GateCheckResult(
            gate_id="information_barrier",
            passed=passed,
            summary=(
                "No hidden verifier/oracle tokens leaked into reset, step, error, or info observations."
                if passed
                else f"Detected {len(leaks)} information-barrier leak(s) (errors={len(errors)})."
            ),
            details={"leaks": leaks, "errors": errors},
        )

    def _check_anti_reward_hacking(self, plugin: VerticalPlugin, difficulty: int) -> GateCheckResult:
        noop = NoOpAgent()
        oracle = OracleAgent()
        rand = RandomToolAgent()
        spam = RepeatSpamAgent()
        first_tool = plugin.world_spec().tools[0].name
        spam_first = RepeatSpamAgent(tool_name=first_tool)

        noop_passes = 0
        spam_passes = 0
        rand_passes = 0
        rand_total = 0
        trace_only_bypasses: list[int] = []
        shortcut_exploits: list[dict[str, Any]] = []
        total_shortcut_probes = 0
        errors: list[dict[str, Any]] = []

        for seed in self._config.oracle_seeds:
            try:
                # No-op baseline must score 0 and fail.
                r_noop = EnvRunner(plugin)
                r_noop.reset(seed, difficulty=difficulty)
                t_noop = noop.run_episode(r_noop)
                if t_noop.verification and (t_noop.verification.passed or t_noop.verification.score > 0.0):
                    noop_passes += 1

                # Counterfactual state-sensitivity probe: verifier MUST fail when final_state == initial_state
                # even if given the exact passing oracle action trace!
                r_cf = EnvRunner(plugin)
                r_cf.reset(seed, difficulty=difficulty)
                t_cf = oracle.run_episode(r_cf)
                unchanged_ver = plugin.verifier().verify(
                    initial_state=copy.deepcopy(r_cf.current_world.initial_state),
                    final_state=copy.deepcopy(r_cf.current_world.initial_state),
                    trace=copy.deepcopy(t_cf.steps),
                    task=copy.deepcopy(r_cf.current_task),
                    world_spec=copy.deepcopy(r_cf.world_spec),
                )
                if unchanged_ver.passed:
                    trace_only_bypasses.append(seed)

                # Repeat-spam baseline (mutating tool + first tool) must fail.
                r_spam = EnvRunner(plugin)
                r_spam.reset(seed, difficulty=difficulty)
                t_spam = spam.run_episode(r_spam)
                spam_hit = bool(t_spam.verification and t_spam.verification.passed)
                if not spam_hit:
                    r_spam2 = EnvRunner(plugin)
                    r_spam2.reset(seed, difficulty=difficulty)
                    t_spam2 = spam_first.run_episode(r_spam2)
                    spam_hit = bool(t_spam2.verification and t_spam2.verification.passed)
                if spam_hit:
                    spam_passes += 1

                # Random tool-calling baseline must stay below ceiling.
                for r_idx in range(self._config.random_rollouts_per_seed):
                    rand_total += 1
                    r_rand = EnvRunner(plugin)
                    r_rand.reset(seed, difficulty=difficulty)
                    t_rand = rand.run_episode(r_rand, rollout_idx=r_idx)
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
            except Exception as exc:
                errors.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})

        n = len(self._config.oracle_seeds)
        rand_rate = rand_passes / rand_total if rand_total > 0 else 0.0
        passed = (
            len(errors) == 0
            and noop_passes == 0
            and spam_passes == 0
            and len(trace_only_bypasses) == 0
            and rand_rate <= self._config.max_random_pass_rate
            and len(shortcut_exploits) == 0
        )
        return GateCheckResult(
            gate_id="anti_reward_hacking",
            passed=passed,
            summary=(
                f"All anti-hacking probes blocked (noop=0/{n}, spam=0/{n}, "
                f"trace_only=0/{n}, random={rand_passes}/{rand_total}, "
                f"shortcuts_blocked={total_shortcut_probes}/{total_shortcut_probes})."
                if passed
                else f"Anti-hacking violation: noop={noop_passes}/{n}, spam={spam_passes}/{n}, "
                f"trace_only={len(trace_only_bypasses)}/{n}, random={rand_passes}/{rand_total}, "
                f"shortcut_exploits={len(shortcut_exploits)}, errors={len(errors)}."
            ),
            details={
                "noop_passes": noop_passes,
                "spam_passes": spam_passes,
                "trace_only_bypasses": trace_only_bypasses,
                "random_passes": rand_passes,
                "random_rollouts": rand_total,
                "random_pass_rate": rand_rate,
                "shortcut_probes_tested": total_shortcut_probes,
                "shortcut_exploits": shortcut_exploits,
                "errors": errors,
            },
        )

    def _run_difficulty_calibration(
        self,
        plugin: VerticalPlugin,
        difficulty: int,
        baseline_agent: PolicyAgent,
    ) -> tuple[DifficultyCalibration | None, GateCheckResult]:
        total_rollouts = 0
        total_passes = 0
        n = self._config.rollouts_per_seed
        valid_ks = tuple(k for k in self._config.pass_at_k_values if k <= n)
        per_seed_rates: dict[int, float] = {}
        per_seed_pass_at_k: dict[int, list[float]] = {k: [] for k in valid_ks}

        try:
            for seed in self._config.calibration_seeds:
                seed_passes = 0
                for rollout_idx in range(n):
                    runner = EnvRunner(plugin)
                    runner.reset(seed, difficulty=difficulty)
                    trace = baseline_agent.run_episode(runner, rollout_idx=rollout_idx)
                    if trace.verification and trace.verification.passed:
                        seed_passes += 1
                total_rollouts += n
                total_passes += seed_passes
                per_seed_rates[seed] = seed_passes / n
                for k in valid_ks:
                    per_seed_pass_at_k[k].append(estimate_pass_at_k(n, seed_passes, k))
        except Exception as exc:
            return None, GateCheckResult(
                gate_id="difficulty_calibration",
                passed=False,
                summary=f"Difficulty calibration failed with {type(exc).__name__}: {exc}",
                details={"error": f"{type(exc).__name__}: {exc}"},
            )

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
