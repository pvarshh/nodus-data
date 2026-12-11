"""Built-in deterministic checks: StateDiff, StatePredicate, ActionTrace, PolicyAssertion, Budget."""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

from env_factory.core.state import get_by_dotted_path, strict_equal
from env_factory.core.types import CheckEvidence
from env_factory.verifier.base import DeterministicCheck, VerifyContext


class StateDiffCheck(DeterministicCheck):
    """Verify exact target values on dotted state paths and confirm state changed as intended."""

    def __init__(
        self,
        check_id: str,
        expected_paths: dict[str, Any],
        *,
        require_mutation: bool = True,
        weight: float = 1.0,
        hard_constraint: bool = True,
    ) -> None:
        super().__init__(
            check_id,
            category="state_diff",
            weight=weight,
            hard_constraint=hard_constraint,
        )
        self._expected_paths = copy.deepcopy(dict(expected_paths))
        self._require_mutation = require_mutation

    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        if not self._expected_paths:
            return CheckEvidence(
                check_id=self.check_id,
                category=self.category,
                passed=False,
                score=0.0,
                weight=self.weight,
                hard_constraint=self.hard_constraint,
                message="No expected_paths configured for StateDiffCheck.",
            )

        matched = 0
        mismatches: dict[str, dict[str, Any]] = {}
        for path, expected_val in self._expected_paths.items():
            exists, actual_val = get_by_dotted_path(ctx.final_state, path)
            if exists and strict_equal(actual_val, expected_val):
                matched += 1
            else:
                mismatches[path] = {
                    "expected": copy.deepcopy(expected_val),
                    "actual": copy.deepcopy(actual_val) if exists else "<MISSING>",
                }

        mutated_ok = (not self._require_mutation) or (not ctx.state_diff.is_empty)
        score = matched / len(self._expected_paths)
        passed = (matched == len(self._expected_paths)) and mutated_ok
        if not mutated_ok:
            score = 0.0
        msg = (
            "All target state paths matched."
            if passed
            else f"Matched {matched}/{len(self._expected_paths)} paths; mutated_ok={mutated_ok}."
        )
        return CheckEvidence(
            check_id=self.check_id,
            category=self.category,
            passed=passed,
            score=score,
            weight=self.weight,
            hard_constraint=self.hard_constraint,
            message=msg,
            details={"mismatches": mismatches, "changed_paths": sorted(ctx.state_diff.changed_paths)},
        )


class NoUnintendedMutationCheck(DeterministicCheck):
    """Fail if the agent mutated state paths outside the allowed prefix/path allowlist."""

    def __init__(
        self,
        check_id: str,
        allowed_prefixes: Iterable[str],
        *,
        weight: float = 1.0,
        hard_constraint: bool = True,
    ) -> None:
        super().__init__(
            check_id,
            category="state_diff",
            weight=weight,
            hard_constraint=hard_constraint,
        )
        self._allowed = tuple(p for p in allowed_prefixes if p)

    def _is_allowed(self, path: str) -> bool:
        return any(path == p or path.startswith(f"{p}.") for p in self._allowed)

    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        violations = sorted(p for p in ctx.state_diff.changed_paths if not self._is_allowed(p))
        passed = len(violations) == 0
        return CheckEvidence(
            check_id=self.check_id,
            category=self.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            weight=self.weight,
            hard_constraint=self.hard_constraint,
            message=(
                "No unintended state mutations detected."
                if passed
                else f"Unauthorized state mutations: {violations}"
            ),
            details={"violations": violations, "allowed_prefixes": list(self._allowed)},
        )


class StatePredicateCheck(DeterministicCheck):
    """Evaluate a pure deterministic Python predicate over (initial_state, final_state)."""

    def __init__(
        self,
        check_id: str,
        predicate: Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]],
        *,
        category: str = "state_diff",
        weight: float = 1.0,
        hard_constraint: bool = True,
    ) -> None:
        super().__init__(
            check_id,
            category=category,
            weight=weight,
            hard_constraint=hard_constraint,
        )
        self._predicate = predicate

    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        passed, msg = self._predicate(ctx.initial_state, ctx.final_state)
        return CheckEvidence(
            check_id=self.check_id,
            category=self.category,
            passed=bool(passed),
            score=1.0 if passed else 0.0,
            weight=self.weight,
            hard_constraint=self.hard_constraint,
            message=msg,
        )


class ActionTraceCheck(DeterministicCheck):
    """Verify tool-call trace invariants: required tools, ordering constraints, and forbidden tools."""

    def __init__(
        self,
        check_id: str,
        *,
        required_tools: Sequence[str] = (),
        ordered_subsequence: Sequence[str] = (),
        forbidden_tools: Sequence[str] = (),
        require_no_tool_errors: bool = False,
        weight: float = 1.0,
        hard_constraint: bool = True,
    ) -> None:
        super().__init__(
            check_id,
            category="action_trace",
            weight=weight,
            hard_constraint=hard_constraint,
        )
        self._required_tools = tuple(required_tools)
        self._ordered_subsequence = tuple(ordered_subsequence)
        self._forbidden_tools = set(forbidden_tools)
        self._require_no_tool_errors = require_no_tool_errors

    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        successful_tools = [s.action.tool for s in ctx.trace if s.tool_error is None]
        all_called = [s.action.tool for s in ctx.trace]
        errors = [s.tool_error for s in ctx.trace if s.tool_error is not None]

        # Enforce multiplicity when a tool appears multiple times in required_tools.
        req_counts = Counter(self._required_tools)
        succ_counts = Counter(successful_tools)
        missing: list[str] = []
        for tool_name, needed in req_counts.items():
            shortfall = needed - succ_counts.get(tool_name, 0)
            if shortfall > 0:
                missing.extend([tool_name] * shortfall)

        forbidden_used = sorted(t for t in set(all_called) if t in self._forbidden_tools)

        # Verify ordered_subsequence appears in order among successful tool calls.
        order_ok = True
        if self._ordered_subsequence:
            idx = 0
            for tool_name in successful_tools:
                if tool_name == self._ordered_subsequence[idx]:
                    idx += 1
                    if idx == len(self._ordered_subsequence):
                        break
            order_ok = idx == len(self._ordered_subsequence)

        err_ok = (not self._require_no_tool_errors) or (len(errors) == 0)
        passed = (not missing) and (not forbidden_used) and order_ok and err_ok

        reasons: list[str] = []
        if missing:
            reasons.append(f"missing required tools={missing}")
        if forbidden_used:
            reasons.append(f"forbidden tools used={forbidden_used}")
        if not order_ok:
            reasons.append(f"ordered subsequence {list(self._ordered_subsequence)} not satisfied")
        if not err_ok:
            reasons.append(f"tool errors encountered={len(errors)}")

        return CheckEvidence(
            check_id=self.check_id,
            category=self.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            weight=self.weight,
            hard_constraint=self.hard_constraint,
            message="Action trace invariants satisfied." if passed else "; ".join(reasons),
            details={
                "called_tools": all_called,
                "successful_tools": successful_tools,
                "missing_tools": missing,
                "forbidden_used": forbidden_used,
                "order_ok": order_ok,
                "error_count": len(errors),
            },
        )


class PolicyAssertion(DeterministicCheck):
    """Domain policy assertion evaluated purely over VerifyContext (state + trace + policies)."""

    def __init__(
        self,
        check_id: str,
        policy_id: str,
        evaluator: Callable[[VerifyContext], tuple[bool, str, dict[str, Any]]],
        *,
        weight: float = 1.0,
        hard_constraint: bool = True,
    ) -> None:
        super().__init__(
            check_id,
            category="policy",
            weight=weight,
            hard_constraint=hard_constraint,
        )
        self._policy_id = policy_id
        self._evaluator = evaluator

    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        passed, msg, details = self._evaluator(ctx)
        merged = {"policy_id": self._policy_id, **details}
        return CheckEvidence(
            check_id=self.check_id,
            category=self.category,
            passed=bool(passed),
            score=1.0 if passed else 0.0,
            weight=self.weight,
            hard_constraint=self.hard_constraint,
            message=msg,
            details=merged,
        )


class StepBudgetCheck(DeterministicCheck):
    """Enforce efficiency / anti-looping step budget on the episode trace."""

    def __init__(
        self,
        check_id: str,
        max_steps: int,
        *,
        weight: float = 0.5,
        hard_constraint: bool = False,
    ) -> None:
        super().__init__(
            check_id,
            category="budget",
            weight=weight,
            hard_constraint=hard_constraint,
        )
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int >= 0, not bool")
        if max_steps < 0:
            raise ValueError("max_steps must be >= 0")
        self._max_steps = max_steps

    def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
        steps = len(ctx.trace)
        passed = steps <= self._max_steps
        return CheckEvidence(
            check_id=self.check_id,
            category=self.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            weight=self.weight,
            hard_constraint=self.hard_constraint,
            message=f"Used {steps}/{self._max_steps} steps.",
            details={"steps": steps, "max_steps": self._max_steps},
        )
