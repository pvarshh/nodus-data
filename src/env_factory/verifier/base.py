"""Deterministic Verifier base classes and CompositeVerifier."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from env_factory.core.plugin import Verifier
from env_factory.core.state import StateDiff, compute_state_diff
from env_factory.core.types import (
    CheckEvidence,
    StepRecord,
    TaskSpec,
    VerificationResult,
    WorldSpec,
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
        if weight <= 0:
            raise ValueError("weight must be > 0")
        self.check_id = check_id
        self.category = category
        self.weight = weight
        self.hard_constraint = hard_constraint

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
    ) -> None:
        if not (0.0 < pass_threshold <= 1.0):
            raise ValueError("pass_threshold must be in (0.0, 1.0]")
        self._static_checks = tuple(checks)
        self._dynamic_factory = dynamic_checks_factory
        self._pass_threshold = pass_threshold
        self._zero_score_on_hard_fail = zero_score_on_hard_fail
        self._require_state_or_policy_check = require_state_or_policy_check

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

        if self._require_state_or_policy_check:
            categories = {c.category for c in all_checks}
            if not (categories & {"state_diff", "policy"}):
                raise ValueError(
                    "CompositeVerifier requires at least one 'state_diff' or 'policy' check "
                    "to prevent trace-only or superficial reward hacking."
                )

        diff = compute_state_diff(initial_state, final_state)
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
        total_weight = 0.0
        weighted_sum = 0.0

        for check in all_checks:
            ev = check.evaluate(ctx)
            evidences.append(ev)
            total_weight += ev.weight
            weighted_sum += ev.score * ev.weight
            if (check.hard_constraint or ev.hard_constraint) and not ev.passed:
                hard_failed.append(ev.check_id)

        raw_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        if hard_failed:
            final_score = 0.0 if self._zero_score_on_hard_fail else raw_score
            passed = False
            summary = f"Failed hard constraint(s): {', '.join(hard_failed)}"
        else:
            final_score = round(raw_score, 6)
            passed = final_score >= self._pass_threshold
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
            },
        )
