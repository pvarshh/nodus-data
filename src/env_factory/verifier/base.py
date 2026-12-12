"""Deterministic Verifier base classes and CompositeVerifier."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from env_factory.core.plugin import Verifier
from env_factory.core.state import StateDiff, canonical_hash, compute_state_diff
from env_factory.core.types import (
    CheckEvidence,
    StepRecord,
    TaskSpec,
    VerificationResult,
    WorldSpec,
)

_VALID_CHECK_CATEGORIES: frozenset[str] = frozenset(
    {"state_diff", "action_trace", "policy", "budget", "custom"}
)


def _context_mutables_hash(
    trace: tuple[StepRecord, ...],
    task: TaskSpec,
    world_spec: WorldSpec,
    state_diff: StateDiff | None = None,
) -> str:
    """Fast canonical digest of all mutable dict payloads inside frozen trace/task/spec/diff models."""
    return canonical_hash(
        (
            tuple(
                (r.action.arguments, r.observation.visible_state, r.observation.tool_result)
                for r in trace
            ),
            task.expected_state_patch,
            task.verifier_config,
            tuple(a.arguments for a in task.oracle_actions),
            {
                k: tuple(a.arguments for a in acts)
                for k, acts in task.shortcut_probes.items()
            },
            world_spec.metadata,
            world_spec.state_schema,
            tuple((t.input_schema, t.output_schema) for t in world_spec.tools),
            tuple(p.params for p in world_spec.policies),
            tuple((c.path, c.kind, c.before, c.after) for c in state_diff.changes)
            if state_diff is not None
            else (),
        )
    )


@dataclass(frozen=True)
class VerifyContext:
    """Immutable bundle passed to every deterministic verification check."""

    initial_state: dict[str, Any]
    final_state: dict[str, Any]
    state_diff: StateDiff
    trace: tuple[StepRecord, ...]
    task: TaskSpec
    world_spec: WorldSpec


class DeterministicCheck(ABC):
    """Single deterministic check returning structured CheckEvidence."""

    check_id: str
    category: str
    weight: float
    hard_constraint: bool

    def __init__(
        self,
        check_id: str,
        *,
        category: str,
        weight: float = 1.0,
        hard_constraint: bool = False,
    ) -> None:
        if not isinstance(check_id, str) or not check_id.strip():
            raise ValueError("check_id must be a non-empty string")
        if category not in _VALID_CHECK_CATEGORIES:
            raise ValueError(
                f"category must be one of {sorted(_VALID_CHECK_CATEGORIES)}, got {category!r}"
            )
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("weight must be a finite number > 0, not bool")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("weight must be finite and > 0")
        self.check_id = check_id
        self.category = category
        self.weight = float(weight)
        self.hard_constraint = bool(hard_constraint)

    @abstractmethod
    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        """Purely evaluate ctx and return CheckEvidence."""


CheckFactory = Callable[[TaskSpec, WorldSpec], Sequence[DeterministicCheck]]


class CompositeVerifier(Verifier):
    """Deterministic multi-layer verifier combining state-diff, action-trace, and policy checks.

    Explicitly enforces deterministic-only evaluation (no LLM-as-a-judge-only shortcuts)
    and zeroes episode score whenever any hard policy/state constraint fails.
    """

    def __init__(
        self,
        checks: Sequence[DeterministicCheck] = (),
        *,
        dynamic_checks_factory: CheckFactory | None = None,
        pass_threshold: float = 1.0,
        zero_score_on_hard_fail: bool = True,
        require_state_or_policy_check: bool = True,
        fail_closed: bool = False,
    ) -> None:
        if isinstance(pass_threshold, bool) or not isinstance(pass_threshold, (int, float)):
            raise TypeError("pass_threshold must be a finite number in (0.0, 1.0], not bool")
        if not math.isfinite(pass_threshold) or not (0.0 < pass_threshold <= 1.0):
            raise ValueError("pass_threshold must be finite and in (0.0, 1.0]")
        self._static_checks = tuple(checks)
        self._dynamic_factory = dynamic_checks_factory
        self._pass_threshold = float(pass_threshold)
        self._zero_score_on_hard_fail = zero_score_on_hard_fail
        self._require_state_or_policy_check = require_state_or_policy_check
        self._fail_closed = bool(fail_closed)

    @property
    def is_deterministic(self) -> bool:
        return True

    def verify(
        self,
        *,
        initial_state: dict[str, Any],
        final_state: dict[str, Any],
        trace: tuple[StepRecord, ...],
        task: TaskSpec,
        world_spec: WorldSpec,
    ) -> VerificationResult:
        dynamic = (
            tuple(self._dynamic_factory(task, world_spec))
            if self._dynamic_factory is not None
            else ()
        )
        all_checks = self._static_checks + dynamic
        if not all_checks:
            raise ValueError("CompositeVerifier must have at least one deterministic check.")

        seen_ids: set[str] = set()
        for c in all_checks:
            if not isinstance(c, DeterministicCheck):
                raise TypeError(
                    f"CompositeVerifier checks must be DeterministicCheck instances, got {type(c).__name__}"
                )
            if c.check_id in seen_ids:
                raise ValueError(f"Duplicate check_id '{c.check_id}' in CompositeVerifier.")
            seen_ids.add(c.check_id)

        if self._require_state_or_policy_check:
            categories = {c.category for c in all_checks}
            if not (categories & {"state_diff", "policy"}):
                raise ValueError(
                    "CompositeVerifier requires at least one 'state_diff' or 'policy' check "
                    "to prevent trace-only or superficial reward hacking."
                )

        init_hash = canonical_hash(initial_state)
        final_hash = canonical_hash(final_state)
        # deep_lists=True: list-valued state (CRM tickets, order line items, audit logs) diffs
        # per-index element instead of collapsing into one opaque whole-list change (closes H2).
        diff = compute_state_diff(initial_state, final_state, deep_lists=True)
        ctx_mut_hash = _context_mutables_hash(trace, task, world_spec, diff)
        ctx = VerifyContext(
            initial_state=initial_state,
            final_state=final_state,
            state_diff=diff,
            trace=trace,
            task=task,
            world_spec=world_spec,
        )

        evidences: list[CheckEvidence] = []
        hard_failed: list[str] = []

        grader_breakdowns: list[dict[str, Any]] = []
        for check in all_checks:
            try:
                ev = check.evaluate(ctx)
                if not isinstance(ev, CheckEvidence):
                    raise TypeError(
                        f"DeterministicCheck '{check.check_id}' must return CheckEvidence, got {type(ev).__name__}"
                    )
                if canonical_hash(initial_state) != init_hash or canonical_hash(final_state) != final_hash:
                    raise RuntimeError(
                        f"DeterministicCheck '{check.check_id}' mutated state during verification; checks must be pure."
                    )
                if ev.check_id != check.check_id:
                    raise ValueError(
                        f"Check '{check.check_id}' returned mismatched check_id '{ev.check_id}'."
                    )
                if ev.category != check.category:
                    raise ValueError(
                        f"Check '{check.check_id}' returned category '{ev.category}', expected '{check.category}'."
                    )
                if not math.isclose(ev.weight, check.weight, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(
                        f"Check '{check.check_id}' returned mismatched weight {ev.weight}, expected {check.weight}."
                    )
                if (
                    isinstance(ev.score, bool)
                    or not isinstance(ev.score, (int, float))
                    or not math.isfinite(ev.score)
                    or not (0.0 <= float(ev.score) <= 1.0)
                ):
                    raise ValueError(
                        f"Check '{check.check_id}' returned invalid score {ev.score!r}; expected finite float in [0.0, 1.0]."
                    )
            except Exception as exc:
                if not self._fail_closed:
                    raise
                grader_breakdowns.append(
                    {
                        "check_id": check.check_id,
                        "exception_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                ev = CheckEvidence(
                    check_id=check.check_id,
                    category=check.category,
                    passed=False,
                    score=0.0,
                    weight=check.weight,
                    hard_constraint=True,
                    message=f"Grader breakdown in check '{check.check_id}': {type(exc).__name__}: {exc}",
                    details={
                        "grader_breakdown": True,
                        "exception_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            evidences.append(ev)
            if (check.hard_constraint or ev.hard_constraint) and not ev.passed:
                hard_failed.append(ev.check_id)

        if _context_mutables_hash(trace, task, world_spec, diff) != ctx_mut_hash:
            raise RuntimeError(
                "DeterministicCheck mutated verification context (trace/task/world_spec/diff); checks must be pure."
            )

        # Overflow-proof weighted average using max-weight normalization + math.fsum.
        max_weight = max(e.weight for e in evidences)
        scaled_weights = [e.weight / max_weight for e in evidences]
        total_weight = math.fsum(scaled_weights)
        weighted_sum = math.fsum(e.score * sw for e, sw in zip(evidences, scaled_weights))
        raw_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        raw_score = min(1.0, max(0.0, raw_score))

        if hard_failed:
            final_score = 0.0 if self._zero_score_on_hard_fail else round(raw_score, 6)
            passed = False
            summary = f"Failed hard constraint(s): {', '.join(hard_failed)}"
        else:
            if self._pass_threshold == 1.0:
                passed = all(e.passed and e.score >= 1.0 for e in evidences)
            else:
                passed = raw_score >= self._pass_threshold
            final_score = round(raw_score, 6)
            # Never round a failing sub-threshold score up to pass_threshold.
            if not passed and final_score >= self._pass_threshold:
                final_score = min(raw_score, self._pass_threshold - 1e-6)
                final_score = max(0.0, round(final_score, 6))
            passed_count = sum(1 for e in evidences if e.passed)
            summary = f"Passed {passed_count}/{len(evidences)} checks (score={final_score:.3f})"

        return VerificationResult(
            passed=passed,
            score=final_score,
            deterministic=True,
            checks=tuple(evidences),
            summary=summary,
            metadata={
                "hard_failed": hard_failed,
                "changed_paths": sorted(diff.changed_paths),
                "step_count": len(trace),
                **(
                    {"grader_breakdown": True, "grader_breakdowns": grader_breakdowns}
                    if grader_breakdowns
                    else {}
                ),
            },
        )


class FailClosedVerifier(Verifier):
    """Fail-closed runtime wrapper around any Verifier.

    Guarantees that a buggy check, unexpected exception, non-finite/out-of-bounds reward,
    invalid return type, or non-deterministic flag NEVER crashes a training worker or
    silently returns passed=True. Instead, it emits a structured VerificationResult with
    passed=False, score=0.0, and metadata["grader_breakdown"] = True.
    """

    def __init__(self, inner: Verifier) -> None:
        self._inner = inner

    @property
    def inner(self) -> Verifier:
        return self._inner

    @property
    def is_deterministic(self) -> bool:
        try:
            return bool(self._inner.is_deterministic)
        except Exception:
            return False

    @staticmethod
    def _breakdown_result(reason: str, *, exception_type: str = "GraderBreakdownError") -> VerificationResult:
        ev = CheckEvidence(
            check_id="verifier_runtime_guard",
            category="custom",
            passed=False,
            score=0.0,
            weight=1.0,
            hard_constraint=True,
            message=f"Fail-closed grader breakdown: {reason}",
            details={
                "grader_breakdown": True,
                "exception_type": exception_type,
                "error": reason,
            },
        )
        return VerificationResult(
            passed=False,
            score=0.0,
            deterministic=True,
            checks=(ev,),
            summary=f"Fail-closed grader breakdown: {reason}",
            metadata={
                "grader_breakdown": True,
                "hard_failed": ["verifier_runtime_guard"],
                "exception_type": exception_type,
                "error": reason,
            },
        )

    def verify(
        self,
        *,
        initial_state: dict[str, Any],
        final_state: dict[str, Any],
        trace: tuple[StepRecord, ...],
        task: TaskSpec,
        world_spec: WorldSpec,
    ) -> VerificationResult:
        try:
            result = self._inner.verify(
                initial_state=initial_state,
                final_state=final_state,
                trace=trace,
                task=task,
                world_spec=world_spec,
            )
        except Exception as exc:
            return self._breakdown_result(
                f"{type(exc).__name__}: {exc}",
                exception_type=type(exc).__name__,
            )

        if not isinstance(result, VerificationResult):
            return self._breakdown_result(
                f"Verifier returned {type(result).__name__} instead of VerificationResult.",
                exception_type="TypeError",
            )
        if not result.deterministic:
            return self._breakdown_result(
                "Verifier returned deterministic=False.",
                exception_type="NonDeterministicVerifierError",
            )
        score = result.score
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not (0.0 <= float(score) <= 1.0)
        ):
            return self._breakdown_result(
                f"Verifier returned invalid score {score!r}; expected finite float in [0.0, 1.0].",
                exception_type="InvalidRewardError",
            )
        for chk in result.checks:
            if (
                isinstance(chk.score, bool)
                or not isinstance(chk.score, (int, float))
                or not math.isfinite(chk.score)
                or not (0.0 <= float(chk.score) <= 1.0)
            ):
                return self._breakdown_result(
                    f"Check '{chk.check_id}' returned invalid score {chk.score!r}.",
                    exception_type="InvalidCheckScoreError",
                )
        return result
