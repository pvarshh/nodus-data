"""Typed models for the 5-stage RL Environment Compiler and Compilation Certificate."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from env_factory.core.state import canonical_hash


class CompilerConfig(BaseModel):
    """Configuration for deterministic 5-stage RL Environment Compilation."""

    model_config = ConfigDict(frozen=True)

    seeds: tuple[int, ...] = (101, 202, 303)
    difficulties: tuple[int, ...] | None = None
    random_rollouts_per_seed: int = Field(default=2, ge=1)
    max_ablation_steps_per_task: int = Field(default=16, ge=1)
    require_mutating_ablation_kill_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    require_static_audit: bool = True
    require_shaped_reward_monotonicity: bool = True
    require_causal_trace_integrity: bool = True
    require_collateral_mutation_rejection: bool = True
    fail_closed_exports: bool = True

    @field_validator("seeds", "difficulties", mode="before")
    @classmethod
    def _reject_bool_sequences(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, (tuple, list)) and any(isinstance(x, bool) for x in v):
            raise ValueError("Seed and difficulty sequences must contain integers, not bool")
        return v

    @model_validator(mode="after")
    def _validate_bounds(self) -> CompilerConfig:
        if not self.seeds:
            raise ValueError("seeds must be non-empty")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates")
        if self.difficulties is not None:
            if not self.difficulties:
                raise ValueError("difficulties must be non-empty when provided")
            if len(set(self.difficulties)) != len(self.difficulties):
                raise ValueError("difficulties must not contain duplicates")
            if any(d < 1 for d in self.difficulties):
                raise ValueError("all difficulties must be >= 1")
        return self


class StageReport(BaseModel):
    """Structured outcome of a single compiler stage."""

    model_config = ConfigDict(frozen=True)

    stage_id: str
    name: str
    passed: bool
    summary: str
    checks: dict[str, bool] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    failures: tuple[str, ...] = ()


class ExploitProbeResult(BaseModel):
    """Single entry in the compiler's adversarial exploit / mutation probe matrix."""

    model_config = ConfigDict(frozen=True)

    probe_id: str
    category: str
    difficulty: int
    seed: int
    blocked: bool
    score: float | None = None
    passed_verifier: bool | None = None
    grader_breakdown: bool = False
    detail: str = ""


class CompilationReport(BaseModel):
    """Verifiable Compilation Certificate emitted by EnvCompiler."""

    model_config = ConfigDict(frozen=True)

    compiler_version: str = "1.0.0"
    domain: str
    plugin_version: str
    compiled_at: str
    certified: bool
    verdict: Literal["CERTIFIED", "REJECTED"]
    difficulties_tested: tuple[int, ...]
    seeds_tested: tuple[int, ...]
    stages: tuple[StageReport, ...]
    exploit_probe_matrix: tuple[ExploitProbeResult, ...]
    ablation_kill_rate: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    mutating_ablation_kill_rate: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    determinism_hash: str
    leak_check_verdict: Literal["clean", "leaked", "error"]
    grader_breakdown_count: int = Field(default=0, ge=0)
    static_audit_summary: dict[str, Any] = Field(default_factory=dict)
    failure_reasons: tuple[str, ...] = ()
    certificate_hash: str
    emitted_artifacts: dict[str, str] = Field(default_factory=dict)

    def failed_stages(self) -> list[StageReport]:
        return [s for s in self.stages if not s.passed]

    def failed_probes(self) -> list[ExploitProbeResult]:
        return [p for p in self.exploit_probe_matrix if not p.blocked]

    def compute_expected_certificate_hash(self) -> str:
        payload = {
            "compiler_version": self.compiler_version,
            "domain": self.domain,
            "plugin_version": self.plugin_version,
            "certified": self.certified,
            "verdict": self.verdict,
            "difficulties_tested": list(self.difficulties_tested),
            "seeds_tested": list(self.seeds_tested),
            "stages": [s.model_dump(mode="json") for s in self.stages],
            "ablation_kill_rate": self.ablation_kill_rate,
            "mutating_ablation_kill_rate": self.mutating_ablation_kill_rate,
            "determinism_hash": self.determinism_hash,
            "leak_check_verdict": self.leak_check_verdict,
            "grader_breakdown_count": self.grader_breakdown_count,
            "static_audit_summary": self.static_audit_summary,
            "failure_reasons": list(self.failure_reasons),
        }
        return canonical_hash(payload)

    def verify_certificate_hash(self) -> bool:
        return self.certificate_hash == self.compute_expected_certificate_hash()


CompilationCertificate = CompilationReport


class CompilationError(RuntimeError):
    """Raised when fail-closed export is attempted on an uncertified RL environment."""

    def __init__(self, report: CompilationReport, message: str | None = None) -> None:
        self.report = report
        reasons = "; ".join(report.failure_reasons[:5]) or "one or more compiler stages failed"
        super().__init__(
            message
            or f"Environment '{report.domain}' failed RL compiler certification ({report.verdict}): {reasons}"
        )
