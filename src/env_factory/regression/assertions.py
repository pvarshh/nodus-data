"""Declarative, zero-eval, type-strict assertion evaluator for adapter observations."""

from __future__ import annotations

import math
from typing import Any

from env_factory.core.state import strict_equal
from env_factory.regression.models import AssertionResult, AssertionSpec


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _strict_value_equal(actual: Any, expected: Any) -> bool:
    """Type-strict equality that separates bool from int/float, rejects NaN/Inf, and equates finite 1 and 1.0."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual is expected
    if (isinstance(actual, float) and not math.isfinite(actual)) or (
        isinstance(expected, float) and not math.isfinite(expected)
    ):
        return False
    if _is_finite_number(actual) and _is_finite_number(expected):
        return actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        if len(actual) != len(expected):
            return False
        return all(k in expected and _strict_value_equal(v, expected[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _strict_value_equal(a, b) for a, b in zip(actual, expected)
        )
    return strict_equal(actual, expected)


def resolve_path(observation: Any, path: str) -> tuple[bool, Any]:
    """Resolve a dotted path against a JSON-like observation without crashing or coercing.

    Supports nested dict keys and non-negative integer list indices (e.g. orders.0.paid).
    Missing keys or out-of-range/invalid indices return (False, None).
    """
    if not isinstance(observation, (dict, list)):
        return False, None

    current: Any = observation
    for segment in path.split("."):
        if isinstance(current, dict):
            if segment not in current:
                return False, None
            current = current[segment]
        elif isinstance(current, list):
            if not (segment.isascii() and segment.isdigit()):
                return False, None
            idx = int(segment)
            if idx < 0 or idx >= len(current):
                return False, None
            current = current[idx]
        else:
            return False, None
    return True, current


def evaluate_assertion(observation: dict[str, Any], spec: AssertionSpec) -> AssertionResult:
    """Evaluate one declarative assertion. Missing fields and wrong types never pass."""
    found, actual = resolve_path(observation, spec.path)
    if not found:
        return AssertionResult(
            path=spec.path,
            operator=spec.operator,
            expected=spec.expected,
            actual=None,
            found=False,
            passed=False,
            reason=f"Missing observation field {spec.path!r}.",
        )

    op = spec.operator
    expected = spec.expected

    if op == "eq":
        passed = _strict_value_equal(actual, expected)
        reason = "" if passed else f"Expected {spec.path} == {expected!r}, observed {actual!r}."
        return AssertionResult(
            path=spec.path,
            operator=op,
            expected=expected,
            actual=actual,
            found=True,
            passed=passed,
            reason=reason,
        )

    if op == "ne":
        if (isinstance(actual, float) and not math.isfinite(actual)) or (
            isinstance(expected, float) and not math.isfinite(expected)
        ):
            return AssertionResult(
                path=spec.path,
                operator=op,
                expected=expected,
                actual=actual,
                found=True,
                passed=False,
                reason=f"Operator 'ne' rejects non-finite float values on {spec.path}.",
            )
        both_numeric = _is_finite_number(actual) and _is_finite_number(expected)
        same_type = type(actual) is type(expected)
        if not (both_numeric or same_type):
            return AssertionResult(
                path=spec.path,
                operator=op,
                expected=expected,
                actual=actual,
                found=True,
                passed=False,
                reason=(
                    f"Type mismatch for 'ne' on {spec.path}: observed {type(actual).__name__}, "
                    f"expected {type(expected).__name__}."
                ),
            )
        passed = not _strict_value_equal(actual, expected)
        reason = "" if passed else f"Expected {spec.path} != {expected!r}, observed {actual!r}."
        return AssertionResult(
            path=spec.path,
            operator=op,
            expected=expected,
            actual=actual,
            found=True,
            passed=passed,
            reason=reason,
        )

    if op in ("lte", "gte"):
        if not (_is_finite_number(actual) and _is_finite_number(expected)):
            return AssertionResult(
                path=spec.path,
                operator=op,
                expected=expected,
                actual=actual,
                found=True,
                passed=False,
                reason=(
                    f"Operator {op!r} requires finite numbers; observed {actual!r} "
                    f"({type(actual).__name__}) vs expected {expected!r} ({type(expected).__name__})."
                ),
            )
        passed = (actual <= expected) if op == "lte" else (actual >= expected)
        cmp_sym = "<=" if op == "lte" else ">="
        reason = "" if passed else f"Expected {spec.path} {cmp_sym} {expected!r}, observed {actual!r}."
        return AssertionResult(
            path=spec.path,
            operator=op,
            expected=expected,
            actual=actual,
            found=True,
            passed=passed,
            reason=reason,
        )

    if op in ("contains", "not_contains"):
        if isinstance(actual, str):
            if not isinstance(expected, str):
                return AssertionResult(
                    path=spec.path,
                    operator=op,
                    expected=expected,
                    actual=actual,
                    found=True,
                    passed=False,
                    reason=(
                        f"Operator {op!r} on string requires string expected value, "
                        f"got {type(expected).__name__}."
                    ),
                )
            contained = expected in actual
        elif isinstance(actual, list):
            contained = any(_strict_value_equal(item, expected) for item in actual)
        elif isinstance(actual, dict):
            if not isinstance(expected, str):
                return AssertionResult(
                    path=spec.path,
                    operator=op,
                    expected=expected,
                    actual=actual,
                    found=True,
                    passed=False,
                    reason=(
                        f"Operator {op!r} on dict requires string key expected value, "
                        f"got {type(expected).__name__}."
                    ),
                )
            contained = expected in actual
        else:
            return AssertionResult(
                path=spec.path,
                operator=op,
                expected=expected,
                actual=actual,
                found=True,
                passed=False,
                reason=(
                    f"Operator {op!r} requires str, list, or dict observation; "
                    f"observed {type(actual).__name__}."
                ),
            )
        passed = contained if op == "contains" else (not contained)
        verb = "contain" if op == "contains" else "not contain"
        reason = "" if passed else f"Expected {spec.path} to {verb} {expected!r}."
        return AssertionResult(
            path=spec.path,
            operator=op,
            expected=expected,
            actual=actual,
            found=True,
            passed=passed,
            reason=reason,
        )

    return AssertionResult(
        path=spec.path,
        operator=op,
        expected=expected,
        actual=actual,
        found=True,
        passed=False,
        reason=f"Unsupported operator {op!r}.",
    )


def evaluate_all_assertions(
    observation: dict[str, Any], specs: tuple[AssertionSpec, ...] | list[AssertionSpec]
) -> tuple[bool, tuple[AssertionResult, ...]]:
    """Evaluate all assertions for a case; returns (all_passed, results)."""
    if not specs:
        return False, ()
    results = tuple(evaluate_assertion(observation, spec) for spec in specs)
    return all(r.passed for r in results), results
