"""Declarative contracts for worlds, tools, policies, tasks, stepping, and verification."""

from __future__ import annotations

from enum import Enum
from typing import Any

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DifficultyTier(str, Enum):
    TRIVIAL = "trivial"          # pass rate > 0.40 (too easy for RL signal)
    SWEET_SPOT = "sweet_spot"    # pass rate in [0.10, 0.40] (productive GRPO frontier)
    TOO_HARD = "too_hard"        # pass rate < 0.10 (too hard / sparse signal)


class ToolSpec(BaseModel):
    """Declarative tool definition compatible with MCP (mcp.types.Tool) and OpenAI tool calling."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(..., min_length=1, pattern=r"^[a-zA-Z_][a-zA-Z0-9_.-]*$")
    description: str = Field(..., min_length=1)
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )
    output_schema: dict[str, Any] | None = None
    mutates_state: bool = True
    requires_auth: bool = False
    tags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_schemas(self) -> ToolSpec:
        for label, schema in (("input_schema", self.input_schema), ("output_schema", self.output_schema)):
            if schema is None:
                continue
            try:
                validator_cls = jsonschema.validators.validator_for(schema)
                validator_cls.check_schema(schema)
            except Exception as exc:
                raise ValueError(f"ToolSpec '{self.name}' has invalid {label}: {exc}") from exc
        return self


class PolicySpec(BaseModel):
    """Declarative domain/safety policy rule enforced or verified deterministically."""

    model_config = ConfigDict(frozen=True)

    policy_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    severity: str = Field(default="hard", pattern=r"^(hard|soft)$")
    params: dict[str, Any] = Field(default_factory=dict)


class WorldSpec(BaseModel):
    """Declarative blueprint for a vertical environment family."""

    model_config = ConfigDict(frozen=True)

    domain: str = Field(..., min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    version: str = Field(default="0.1.0")
    description: str = Field(..., min_length=1)
    state_schema: dict[str, Any] = Field(default_factory=dict)
    tools: tuple[ToolSpec, ...] = Field(..., min_length=1)
    policies: tuple[PolicySpec, ...] = ()
    max_steps: int = Field(default=30, ge=1)
    difficulty_range: tuple[int, int] = (1, 5)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("difficulty_range", mode="before")
    @classmethod
    def _reject_bool_difficulty_range(cls, v: Any) -> Any:
        if isinstance(v, (tuple, list)) and any(isinstance(x, bool) for x in v):
            raise ValueError("difficulty_range bounds must be integers, not bool")
        return v

    @model_validator(mode="after")
    def _validate_spec_integrity(self) -> WorldSpec:
        min_d, max_d = self.difficulty_range
        if isinstance(min_d, bool) or isinstance(max_d, bool):
            raise ValueError("difficulty_range bounds must be integers, not bool")
        if min_d < 1 or min_d > max_d:
            raise ValueError(
                f"difficulty_range must satisfy 1 <= min <= max, got ({min_d}, {max_d})"
            )

        seen_tools: set[str] = set()
        for tool in self.tools:
            if tool.name in seen_tools:
                raise ValueError(f"Duplicate tool name '{tool.name}' in WorldSpec '{self.domain}'.")
            seen_tools.add(tool.name)

        seen_policies: set[str] = set()
        for policy in self.policies:
            if policy.policy_id in seen_policies:
                raise ValueError(
                    f"Duplicate policy_id '{policy.policy_id}' in WorldSpec '{self.domain}'."
                )
            seen_policies.add(policy.policy_id)

        return self

    def tool_map(self) -> dict[str, ToolSpec]:
        return {tool.name: tool for tool in self.tools}


class WorldInstance(BaseModel):
    """Concrete seed-instantiated world produced by WorldGen."""

    model_config = ConfigDict(frozen=True)

    domain: str
    seed: int
    difficulty: int = Field(default=1, ge=1)
    initial_state: dict[str, Any]
    public_context: dict[str, Any] = Field(default_factory=dict)
    hidden_metadata: dict[str, Any] = Field(default_factory=dict)
    state_hash: str


class Action(BaseModel):
    """Standardized agent action (structured tool call or terminal finish)."""

    model_config = ConfigDict(frozen=True)

    tool: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought: str | None = None
    is_terminal: bool = False


class TaskSpec(BaseModel):
    """Declarative synthetic task paired with deterministic oracle and adversarial probes."""

    model_config = ConfigDict(frozen=True)

    task_id: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    seed: int
    difficulty: int = Field(default=1, ge=1)
    instruction: str = Field(..., min_length=1)
    max_steps: int = Field(default=30, ge=1)
    expected_state_patch: dict[str, Any] = Field(default_factory=dict)
    verifier_config: dict[str, Any] = Field(default_factory=dict)
    oracle_actions: tuple[Action, ...] = ()
    shortcut_probes: dict[str, tuple[Action, ...]] = Field(default_factory=dict)
    forbidden_leak_tokens: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


class Observation(BaseModel):
    """Agent-facing observation at reset or after each step (strictly separated from hidden state)."""

    model_config = ConfigDict(frozen=True)

    step_index: int = Field(..., ge=0)
    message: str
    tool_result: dict[str, Any] | None = None
    visible_state: dict[str, Any] = Field(default_factory=dict)
    available_tools: tuple[str, ...] = ()
    done: bool = False
    error: str | None = None


class CheckEvidence(BaseModel):
    """Structured result of a single deterministic verifier assertion."""

    model_config = ConfigDict(frozen=True)

    check_id: str
    category: str  # "state_diff" | "action_trace" | "policy" | "budget" | "custom"
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    hard_constraint: bool = False
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Aggregate deterministic verification result for an episode."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    deterministic: bool = True
    checks: tuple[CheckEvidence, ...] = ()
    state_hash_before: str = ""
    state_hash_after: str = ""
    summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepRecord(BaseModel):
    """Immutable audit log entry for one environment step."""

    model_config = ConfigDict(frozen=True)

    step_index: int
    action: Action
    observation: Observation
    reward: float = Field(..., allow_inf_nan=False)
    terminated: bool
    truncated: bool
    state_hash_before: str
    state_hash_after: str
    tool_error: str | None = None


class StepResult(BaseModel):
    """Return object of EnvRunner.step(action)."""

    model_config = ConfigDict(frozen=True)

    observation: Observation
    reward: float = Field(..., allow_inf_nan=False)
    terminated: bool
    truncated: bool
    info: dict[str, Any] = Field(default_factory=dict)
    verification: VerificationResult | None = None


class Snapshot(BaseModel):
    """Serializable point-in-time snapshot enabling branching, rollback, and deterministic replay."""

    model_config = ConfigDict(frozen=True)

    domain: str
    task_id: str
    seed: int
    step_index: int = Field(..., ge=0)
    state: dict[str, Any]
    state_hash: str
    trace_length: int = Field(..., ge=0)
    terminated: bool
    truncated: bool
    initial_state_hash: str = ""
    trace: tuple[StepRecord, ...] | None = None


class EpisodeTrace(BaseModel):
    """Complete trajectory record for RL trainers (GRPO / veRL / SkyRL / Prime Verifiers)."""

    model_config = ConfigDict(frozen=True)

    domain: str
    task_id: str
    seed: int
    difficulty: int
    instruction: str
    initial_state_hash: str
    final_state_hash: str
    steps: tuple[StepRecord, ...] = ()
    verification: VerificationResult | None = None
    total_reward: float = Field(default=0.0, allow_inf_nan=False)
    # H6: carry the exact tool schemas and the pre-step-0 visible_state the policy observed, so
    # GRPOBatchExporter.trace_to_messages() can reconstruct a complete train/inference-matching
    # prompt (system tool schemas + initial state) instead of only the bare instruction string.
    tools: tuple[ToolSpec, ...] = ()
    initial_visible_state: dict[str, Any] = Field(default_factory=dict)
