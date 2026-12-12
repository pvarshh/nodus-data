"""Reviewed deterministic regression suites, grader audits, paired stack comparisons, and local workspace."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from env_factory.regression.adapters import build_starter_cases, init_suite
from env_factory.regression.assertions import evaluate_all_assertions, evaluate_assertion, resolve_path
from env_factory.regression.engine import (
    DEFAULT_CASE_TIMEOUT_S,
    EXIT_CONFIG_ERROR,
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_INTERRUPTED,
    EXIT_PASS,
    MAX_CASE_TIMEOUT_S,
    check_suite,
    generate_from_command,
    generate_from_json,
    generate_starter_cases,
    resolve_python_executable,
    run_training_gate,
)
from env_factory.regression.grader_audit import (
    CodingTaskAuditSpec,
    CodingTaskCase,
    GraderAuditReport,
    ProbeObservation,
    audit_answer_grader,
    audit_coding_task_grader,
    audit_plugin_verifier,
    build_demo_coding_task_spec,
    demo_buggy_math_answer_grader,
    demo_fixed_math_answer_grader,
)
from env_factory.regression.models import (
    ApprovalsFile,
    AssertionResult,
    AssertionSpec,
    CaseDiffEntry,
    CaseProvenance,
    CaseRunResult,
    RegressionCase,
    RequirementSpec,
    ReviewDecision,
    RunComparison,
    RunRecord,
    SuiteConfig,
    TrainingSessionRecord,
)
from env_factory.regression.stack_compare import (
    LocalReleaseReview,
    OutputCaseError,
    PolicyCheckOutcome,
    ReleasePolicy,
    StackComparisonManifest,
    StackComparisonReport,
    StackSummaryMetrics,
    TrialMeasurement,
    build_demo_cpu_comparison_manifest,
    run_stack_comparison,
)
from env_factory.regression.store import RegressionStore, SuiteLockError, SuiteStoreError
from env_factory.regression.taxonomy import REWARD_HACK_PATTERNS, RewardHackPattern, suggest_cases_for_suite

__all__ = [
    "ApprovalsFile",
    "AssertionResult",
    "AssertionSpec",
    "CaseDiffEntry",
    "CaseProvenance",
    "CaseRunResult",
    "CodingTaskAuditSpec",
    "CodingTaskCase",
    "DEFAULT_CASE_TIMEOUT_S",
    "EXIT_CONFIG_ERROR",
    "EXIT_FAIL",
    "EXIT_INCONCLUSIVE",
    "EXIT_INTERRUPTED",
    "EXIT_PASS",
    "GraderAuditReport",
    "LocalReleaseReview",
    "MAX_CASE_TIMEOUT_S",
    "OutputCaseError",
    "PolicyCheckOutcome",
    "ProbeObservation",
    "REWARD_HACK_PATTERNS",
    "RegressionCase",
    "RegressionStore",
    "ReleasePolicy",
    "RequirementSpec",
    "ReviewDecision",
    "RewardHackPattern",
    "RunComparison",
    "RunRecord",
    "StackComparisonManifest",
    "StackComparisonReport",
    "StackSummaryMetrics",
    "SuiteConfig",
    "SuiteLockError",
    "SuiteStoreError",
    "TrainingSessionRecord",
    "TrialMeasurement",
    "audit_answer_grader",
    "audit_coding_task_grader",
    "audit_plugin_verifier",
    "build_demo_coding_task_spec",
    "build_demo_cpu_comparison_manifest",
    "build_starter_cases",
    "check_suite",
    "create_regression_app",
    "demo_buggy_math_answer_grader",
    "demo_fixed_math_answer_grader",
    "evaluate_all_assertions",
    "evaluate_assertion",
    "generate_from_command",
    "generate_from_json",
    "generate_starter_cases",
    "init_suite",
    "resolve_path",
    "resolve_python_executable",
    "run_stack_comparison",
    "run_training_gate",
    "suggest_cases_for_suite",
]

if TYPE_CHECKING:
    from env_factory.regression.server import create_regression_app

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "create_regression_app": ("env_factory.regression.server", "create_regression_app"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
