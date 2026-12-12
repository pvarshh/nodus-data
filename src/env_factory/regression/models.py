"""Data models for reviewed RL regression suites, approvals, runs, and evidence."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from env_factory.core.state import canonical_hash

AssertionOperator = Literal["eq", "ne", "lte", "gte", "contains", "not_contains"]
ApprovalDecisionKind = Literal["approve", "reject"]
ApprovalStatus = Literal["approved", "unapproved", "stale", "rejected"]
CaseRunStatus = Literal["passed", "failed", "inconclusive"]
RunMode = Literal["approved", "experimental"]
RunOutcome = Literal["passed", "failed", "inconclusive", "error", "interrupted"]
TargetKind = Literal["example", "plugin", "http", "command", "harbor", "custom"]
CaseDiffStatus = Literal[
    "fixed",
    "regressed",
    "still_failing",
    "still_passing",
    "inconclusive",
    "new_pass",
    "new_fail",
    "removed",
]

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")

EXIT_PASS = 0
EXIT_FAIL = 2
EXIT_INCONCLUSIVE = 3
EXIT_CONFIG_ERROR = 4
EXIT_INTERRUPTED = 130


def validate_safe_id(value: str, label: str = "id") -> str:
    if not isinstance(value, str) or not SAFE_ID_RE.match(value):
        raise ValueError(
            f"Invalid {label} {value!r}: must match {SAFE_ID_RE.pattern} (alphanumeric start, max 128 chars)."
        )
    return value


class AssertionSpec(BaseModel):
    """Single declarative assertion over an adapter observation dictionary."""

    model_config = ConfigDict(frozen=True)

    path: str = Field(..., min_length=1)
    operator: AssertionOperator
    expected: Any

    @field_validator("path")
    @classmethod
    def _validate_path(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped or stripped.startswith(".") or stripped.endswith(".") or ".." in stripped:
            raise ValueError(f"Invalid dotted assertion path: {v!r}")
        return stripped


class CaseProvenance(BaseModel):
    """Origin metadata for a regression case."""

    model_config = ConfigDict(frozen=True)

    kind: str = Field(default="authored", min_length=1)
    source: str = Field(default="Owner-authored regression", min_length=1)
    pattern_id: str | None = None


class RequirementSpec(BaseModel):
    """Declarative environment rule that regression cases verify."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        return validate_safe_id(v, "requirement_id")


class RegressionCase(BaseModel):
    """One deterministic regression test case bound to an exact content hash."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    requirement_id: str = Field(..., min_length=1)
    input: dict[str, Any] = Field(default_factory=dict)
    assertions: tuple[AssertionSpec, ...] = Field(..., min_length=1)
    provenance: CaseProvenance = Field(default_factory=CaseProvenance)
    description: str = ""

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        return validate_safe_id(v, "case_id")

    @field_validator("requirement_id")
    @classmethod
    def _validate_req_id(cls, v: str) -> str:
        return validate_safe_id(v, "requirement_id")

    def content_payload(self) -> dict[str, Any]:
        """Exact canonical content covered by human review approval."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "requirement_id": self.requirement_id,
            "input": self.input,
            "assertions": [a.model_dump() for a in self.assertions],
        }

    def content_hash(self) -> str:
        """Stable SHA-256 hash of this case's exact content; any edit invalidates prior approval."""
        return canonical_hash(self.content_payload())


class SuiteConfig(BaseModel):
    """Persistent suite manifest stored in suite.json."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = Field(default=1, ge=1)
    suite_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = ""
    target_kind: TargetKind = "custom"
    target_config: dict[str, Any] = Field(default_factory=dict)
    python: str | None = None
    requirements: tuple[RequirementSpec, ...] = Field(default_factory=tuple)
    cases: tuple[RegressionCase, ...] = Field(default_factory=tuple)

    @field_validator("suite_id")
    @classmethod
    def _validate_suite_id(cls, v: str) -> str:
        return validate_safe_id(v, "suite_id")

    def get_case(self, case_id: str) -> RegressionCase | None:
        for case in self.cases:
            if case.id == case_id:
                return case
        return None


class ReviewDecision(BaseModel):
    """Human review sign-off bound to a case's exact SHA-256 content hash."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(..., min_length=1)
    case_sha256: str = Field(..., min_length=64, max_length=64)
    decision: ApprovalDecisionKind
    reviewer: str = Field(..., min_length=1)
    timestamp: str = Field(..., min_length=1)
    note: str = ""

    @field_validator("case_id")
    @classmethod
    def _validate_case_id(cls, v: str) -> str:
        return validate_safe_id(v, "case_id")


class ApprovalsFile(BaseModel):
    """Git-committable approval decisions without duplicating test content."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = Field(default=1, ge=1)
    decisions: dict[str, ReviewDecision] = Field(default_factory=dict)


class AssertionResult(BaseModel):
    """Observed evaluation result for a single declarative assertion."""

    model_config = ConfigDict(frozen=True)

    path: str
    operator: AssertionOperator
    expected: Any
    actual: Any = None
    found: bool
    passed: bool
    reason: str = ""


class CaseRunResult(BaseModel):
    """Per-case execution outcome, observations, and assertion evidence."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    title: str
    requirement_id: str
    case_sha256: str
    approval_status: ApprovalStatus
    status: CaseRunStatus
    duration_ms: float = Field(ge=0.0)
    observation: dict[str, Any] | None = None
    assertions: tuple[AssertionResult, ...] = Field(default_factory=tuple)
    error: str | None = None
    stderr: str = ""


class RunRecord(BaseModel):
    """Complete immutable evidence record for one regression suite execution."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    suite_id: str
    started_at: str
    finished_at: str
    mode: RunMode
    adapter_sha256: str
    python_executable: str
    exit_code: int
    outcome: RunOutcome
    summary: dict[str, int] = Field(default_factory=dict)
    results: tuple[CaseRunResult, ...] = Field(default_factory=tuple)
    env_version: str = ""
    error: str | None = None


class CaseDiffEntry(BaseModel):
    """Status transition for one case between two runs."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    title: str
    base_status: CaseRunStatus | None
    head_status: CaseRunStatus | None
    transition: CaseDiffStatus


class RunComparison(BaseModel):
    """Comparison of two runs (e.g. before and after fixing an evaluator bug)."""

    model_config = ConfigDict(frozen=True)

    base_run_id: str
    head_run_id: str
    base_adapter_sha256: str
    head_adapter_sha256: str
    changes: tuple[CaseDiffEntry, ...] = Field(default_factory=tuple)
    fixed_count: int = 0
    regressed_count: int = 0
    still_failing_count: int = 0
    still_passing_count: int = 0


class TrainingSessionRecord(BaseModel):
    """Local record of training execution duration against suite pass/fail status."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    suite_id: str
    started_at: str
    finished_at: str
    duration_seconds: float = Field(ge=0.0)
    gpu_count: int = Field(default=0, ge=0)
    gpu_hours: float = Field(default=0.0, ge=0.0)
    adapter_sha256: str
    gate_run_id: str | None = None
    gate_outcome: str
    gate_exit_code: int
    trained_on_failing_version: bool
    command: tuple[str, ...]
    command_exit_code: int
