"""Standardized EnvRunner: reset(seed), step(action), verify(), snapshot(), restore(), replay()."""

from __future__ import annotations

import copy
import functools
import json
import math
from typing import Any, Iterable

import jsonschema

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.state import StateStore, canonical_hash, canonical_json, fast_deepcopy
from env_factory.core.types import (
    Action,
    EpisodeTrace,
    Observation,
    Snapshot,
    StepRecord,
    StepResult,
    TaskSpec,
    VerificationResult,
    WorldInstance,
    WorldSpec,
)


@functools.lru_cache(maxsize=256)
def _compile_tool_validator(schema_json: str) -> Any:
    schema = json.loads(schema_json)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    return validator_cls(schema)


def _contains_non_finite_float(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(
            _contains_non_finite_float(k) or _contains_non_finite_float(v)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_non_finite_float(v) for v in value)
    return False


def _sanitize_non_finite_floats(value: Any) -> Any:
    """Replace NaN/Inf floats with deterministic JSON-safe string markers for rejected trace records."""
    if isinstance(value, float):
        if math.isnan(value):
            return "<non-finite:NaN>"
        if math.isinf(value):
            return "<non-finite:Infinity>" if value > 0 else "<non-finite:-Infinity>"
        return value
    if isinstance(value, dict):
        return {
            _sanitize_non_finite_floats(k): _sanitize_non_finite_floats(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_non_finite_floats(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_non_finite_floats(v) for v in value)
    return value


class EnvRunner:
    """Domain-agnostic runtime executing any VerticalPlugin deterministically."""

    def __init__(
        self,
        plugin: VerticalPlugin,
        *,
        shaped_terminal_reward: bool = False,
        fail_closed_verifier: bool = False,
    ) -> None:
        self._plugin = plugin
        self._world_spec: WorldSpec = plugin.world_spec()
        self._world_gen = plugin.world_gen()
        self._task_gen = plugin.task_gen()
        self._backend = plugin.backend()
        raw_verifier = plugin.verifier()
        if fail_closed_verifier:
            from env_factory.verifier.base import FailClosedVerifier

            self._verifier = (
                raw_verifier
                if isinstance(raw_verifier, FailClosedVerifier)
                else FailClosedVerifier(raw_verifier)
            )
        else:
            self._verifier = raw_verifier
        self._fail_closed_verifier = bool(fail_closed_verifier)
        self._tool_map = self._world_spec.tool_map()
        self._tool_validators: dict[str, Any] = {}
        for name, tool_spec in self._tool_map.items():
            self._tool_validators[name] = _compile_tool_validator(
                canonical_json(tool_spec.input_schema)
            )
        # H6: opt-in shaped partial-credit terminal reward. When False (default, unchanged
        # behavior), reward = verification.score only if the episode fully passed, else 0.0. When
        # True, reward = verification.score unless a hard_constraint check failed, so an episode
        # that completes most sub-goals without violating any hard policy still carries graded
        # signal instead of every sub-threshold rollout collapsing to an identical 0.0 reward.
        self._shaped_terminal_reward = bool(shaped_terminal_reward)

        self._world: WorldInstance | None = None
        self._task: TaskSpec | None = None
        self._initial_state: dict[str, Any] = {}
        self._initial_state_hash: str = ""
        self._initial_visible_state: dict[str, Any] = {}
        self._store: StateStore | None = None
        self._trace: list[StepRecord] = []
        self._step_index: int = 0
        self._terminated: bool = False
        self._truncated: bool = False
        self._last_verification: VerificationResult | None = None

    @property
    def plugin(self) -> VerticalPlugin:
        return self._plugin

    @property
    def world_spec(self) -> WorldSpec:
        return self._world_spec

    @property
    def current_world(self) -> WorldInstance:
        if self._world is None:
            raise RuntimeError("EnvRunner has not been reset yet.")
        return self._world

    @property
    def current_task(self) -> TaskSpec:
        if self._task is None:
            raise RuntimeError("EnvRunner has not been reset yet.")
        return self._task

    @property
    def state(self) -> dict[str, Any]:
        if self._store is None:
            raise RuntimeError("EnvRunner has not been reset yet.")
        return self._store.read()

    @property
    def is_done(self) -> bool:
        return self._terminated or self._truncated

    def reset(
        self,
        seed: int = 0,
        *,
        difficulty: int = 1,
        world: WorldInstance | None = None,
        task: TaskSpec | None = None,
    ) -> Observation:
        """Reset environment deterministically for (seed, difficulty) or explicit world/task."""
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int):
            raise TypeError(f"difficulty must be an int, got {type(difficulty).__name__}")

        min_d, max_d = self._world_spec.difficulty_range
        if not (min_d <= difficulty <= max_d):
            raise ValueError(
                f"difficulty={difficulty} out of WorldSpec range [{min_d}, {max_d}]"
            )

        resolved_world = world if world is not None else self._world_gen.generate(seed, difficulty)
        if resolved_world.domain != self._world_spec.domain:
            raise ValueError(
                f"WorldInstance domain '{resolved_world.domain}' does not match "
                f"WorldSpec domain '{self._world_spec.domain}'."
            )
        resolved_task = (
            task if task is not None else self._task_gen.generate(resolved_world, seed, difficulty)
        )
        if resolved_task.domain != self._world_spec.domain:
            raise ValueError(
                f"TaskSpec domain '{resolved_task.domain}' does not match "
                f"WorldSpec domain '{self._world_spec.domain}'."
            )

        self._world = resolved_world
        self._task = resolved_task
        self._initial_state = fast_deepcopy(self._world.initial_state)
        self._initial_state_hash = canonical_hash(self._initial_state)
        self._store = StateStore(self._initial_state)
        self._trace = []
        self._step_index = 0
        self._terminated = False
        self._truncated = False
        self._last_verification = None

        visible = fast_deepcopy(self._backend.visible_state(self._store.read(), self._task))
        self._initial_visible_state = fast_deepcopy(visible)
        return Observation(
            step_index=0,
            message=self._task.instruction,
            tool_result=None,
            visible_state=visible,
            available_tools=tuple(t.name for t in self._world_spec.tools),
            done=False,
        )

    def _is_synthetic_submit(self, action: Action) -> bool:
        return (
            action.tool == "submit"
            and action.is_terminal
            and "submit" not in self._tool_map
        )

    def _validate_action(self, action: Action) -> str | None:
        if _contains_non_finite_float(action.arguments):
            return (
                f"Invalid arguments for tool '{action.tool}': "
                f"non-finite float values (NaN/Inf) are disallowed."
            )
        if self._is_synthetic_submit(action):
            return None
        tool_spec = self._tool_map.get(action.tool)
        if tool_spec is None:
            if action.tool == "submit":
                return "Synthetic tool 'submit' requires is_terminal=True."
            available = sorted(set(self._tool_map) | {"submit"})
            return f"Unknown tool '{action.tool}'. Available: {available}"
        validator = self._tool_validators[action.tool]
        errors = list(validator.iter_errors(action.arguments))
        if errors:
            formatted: list[str] = []
            for err in sorted(
                errors,
                key=lambda e: (
                    tuple(str(p) for p in e.path),
                    str(e.validator),
                    str(e.message),
                ),
            ):
                if err.path:
                    path_str = ".".join(str(p) for p in err.path)
                    entry = f"{path_str}: {err.message}"
                else:
                    entry = str(err.message)
                if entry not in formatted:
                    formatted.append(entry)
            return f"Invalid arguments for tool '{action.tool}': {'; '.join(formatted)}"
        return None

    def step(self, action: Action | dict[str, Any]) -> StepResult:
        """Execute a single validated tool action and advance episode state."""
        if self._store is None or self._task is None:
            raise RuntimeError("EnvRunner.reset() must be called before step().")
        if self.is_done:
            raise RuntimeError("Episode is already done; call reset() or restore().")

        parsed = action if isinstance(action, Action) else Action.model_validate(action)
        # Copy arguments so external mutations to the caller's dict cannot alter recorded trace.
        parsed = parsed.model_copy(update={"arguments": fast_deepcopy(parsed.arguments)})
        hash_before = self._store.hash()

        validation_error = self._validate_action(parsed)
        terminated = False
        tool_error: str | None = None
        tool_payload: dict[str, Any] | None = None

        if validation_error is not None:
            tool_error = validation_error
            tool_payload = {"ok": False, "error": validation_error}
            if _contains_non_finite_float(parsed.arguments):
                parsed = parsed.model_copy(
                    update={"arguments": _sanitize_non_finite_floats(parsed.arguments)}
                )
        elif self._is_synthetic_submit(parsed):
            terminated = True
            tool_payload = {"ok": True, "submitted": True}
        else:
            new_state, tool_payload, backend_done, tool_error = self._backend.execute_tool(
                self._store.read(), parsed, self._task
            )
            if not isinstance(new_state, dict):
                raise RuntimeError(
                    f"Backend.execute_tool must return a dict state, got {type(new_state).__name__}"
                )
            self._store.replace(new_state)
            terminated = bool(backend_done or parsed.is_terminal)

        # Invalidate any cached mid-episode verification once a step executes.
        self._last_verification = None
        hash_after = self._store.hash()
        self._step_index += 1

        max_steps = min(self._task.max_steps, self._world_spec.max_steps)
        truncated = (not terminated) and (self._step_index >= max_steps)
        self._terminated = terminated
        self._truncated = truncated

        visible = fast_deepcopy(self._backend.visible_state(self._store.read(), self._task))
        tool_payload_copy = fast_deepcopy(tool_payload)
        msg = (
            f"Tool '{parsed.tool}' failed: {tool_error}"
            if tool_error
            else f"Tool '{parsed.tool}' executed."
        )
        recorded_obs = Observation(
            step_index=self._step_index,
            message=msg,
            tool_result=tool_payload_copy,
            visible_state=visible,
            available_tools=tuple(t.name for t in self._world_spec.tools),
            done=self.is_done,
            error=tool_error,
        )
        returned_obs = Observation(
            step_index=self._step_index,
            message=msg,
            tool_result=fast_deepcopy(tool_payload_copy),
            visible_state=fast_deepcopy(visible),
            available_tools=tuple(t.name for t in self._world_spec.tools),
            done=self.is_done,
            error=tool_error,
        )

        # Record step before terminal verification so trace includes the terminal action.
        tentative_record = StepRecord(
            step_index=self._step_index,
            action=parsed,
            observation=recorded_obs,
            reward=0.0,
            terminated=terminated,
            truncated=truncated,
            state_hash_before=hash_before,
            state_hash_after=hash_after,
            tool_error=tool_error,
        )
        self._trace.append(tentative_record)

        verification: VerificationResult | None = None
        reward = 0.0
        if self.is_done:
            verification = self.verify()
            if self._shaped_terminal_reward:
                hard_failed_terminal = bool(verification.metadata.get("hard_failed"))
                reward = verification.score if not hard_failed_terminal else 0.0
            else:
                reward = verification.score if verification.passed else 0.0
            if (
                isinstance(reward, bool)
                or not isinstance(reward, (int, float))
                or not math.isfinite(reward)
                or not (0.0 <= float(reward) <= 1.0)
            ):
                if self._fail_closed_verifier:
                    reward = 0.0
                else:
                    raise RuntimeError(
                        f"Verifier produced invalid terminal reward {reward!r}; expected finite float in [0.0, 1.0]."
                    )
            # Update final record with verified terminal reward.
            self._trace[-1] = tentative_record.model_copy(update={"reward": reward})

        info: dict[str, Any] = {
            "task_id": self._task.task_id,
            "step_index": self._step_index,
            "state_hash": hash_after,
            "tool_error": tool_error,
        }
        if verification is not None:
            info["verification"] = verification.model_dump()

        return StepResult(
            observation=returned_obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
            verification=verification,
        )

    def verify(self) -> VerificationResult:
        """Run deterministic verifier without mutating environment state, trace, task, or spec."""
        if self._store is None or self._task is None:
            raise RuntimeError("EnvRunner.reset() must be called before verify().")
        if not self._verifier.is_deterministic:
            raise RuntimeError(
                "Non-deterministic verifiers are disallowed as primary EnvRunner verifiers."
            )

        snapshot_before_verify = self._store.hash()
        initial_copy = fast_deepcopy(self._initial_state)
        final_copy = self._store.read()
        trace_copy = tuple(
            rec.model_copy(
                update={
                    "action": rec.action.model_copy(
                        update={"arguments": fast_deepcopy(rec.action.arguments)}
                    ),
                    "observation": rec.observation.model_copy(
                        update={
                            "visible_state": fast_deepcopy(rec.observation.visible_state),
                            "tool_result": fast_deepcopy(rec.observation.tool_result),
                        }
                    ),
                }
            )
            for rec in self._trace
        )
        task_copy = self._task.model_copy(
            update={
                "expected_state_patch": fast_deepcopy(self._task.expected_state_patch),
                "verifier_config": fast_deepcopy(self._task.verifier_config),
                "oracle_actions": tuple(
                    a.model_copy(update={"arguments": fast_deepcopy(a.arguments)})
                    for a in self._task.oracle_actions
                ),
                "shortcut_probes": {
                    k: tuple(
                        a.model_copy(update={"arguments": fast_deepcopy(a.arguments)})
                        for a in acts
                    )
                    for k, acts in self._task.shortcut_probes.items()
                },
            }
        )
        spec_copy = self._world_spec.model_copy(
            update={
                "metadata": fast_deepcopy(self._world_spec.metadata),
                "state_schema": fast_deepcopy(self._world_spec.state_schema),
                "tools": tuple(
                    t.model_copy(
                        update={
                            "input_schema": fast_deepcopy(t.input_schema),
                            "output_schema": fast_deepcopy(t.output_schema),
                        }
                    )
                    for t in self._world_spec.tools
                ),
                "policies": tuple(
                    p.model_copy(update={"params": fast_deepcopy(p.params)})
                    for p in self._world_spec.policies
                ),
            }
        )

        def _ctx_digest() -> str:
            return canonical_hash(
                (
                    tuple(
                        (r.action.arguments, r.observation.visible_state, r.observation.tool_result)
                        for r in trace_copy
                    ),
                    task_copy.expected_state_patch,
                    task_copy.verifier_config,
                    tuple(a.arguments for a in task_copy.oracle_actions),
                    {
                        k: tuple(a.arguments for a in acts)
                        for k, acts in task_copy.shortcut_probes.items()
                    },
                    spec_copy.metadata,
                    spec_copy.state_schema,
                    tuple((t.input_schema, t.output_schema) for t in spec_copy.tools),
                    tuple(p.params for p in spec_copy.policies),
                )
            )

        init_hash_before = canonical_hash(initial_copy)
        final_hash_before = canonical_hash(final_copy)
        ctx_hash_before = _ctx_digest()

        result = self._verifier.verify(
            initial_state=initial_copy,
            final_state=final_copy,
            trace=trace_copy,
            task=task_copy,
            world_spec=spec_copy,
        )
        if not isinstance(result, VerificationResult):
            raise RuntimeError(
                f"Verifier.verify() must return VerificationResult, got {type(result).__name__}"
            )
        if not result.deterministic:
            raise RuntimeError(
                "Verifier returned deterministic=False; non-deterministic results are disallowed."
            )
        if (
            self._store.hash() != snapshot_before_verify
            or canonical_hash(initial_copy) != init_hash_before
            or canonical_hash(final_copy) != final_hash_before
            or _ctx_digest() != ctx_hash_before
        ):
            raise RuntimeError(
                "Verifier mutated environment state or verification context; verifiers must be pure."
            )

        enriched = result.model_copy(
            update={
                "state_hash_before": self._initial_state_hash,
                "state_hash_after": snapshot_before_verify,
            }
        )
        self._last_verification = enriched
        return enriched

    def clone(self) -> EnvRunner:
        """Create a state-isolated copy of this runner without re-running WorldGen/TaskGen."""
        cloned = EnvRunner(
            self._plugin,
            shaped_terminal_reward=self._shaped_terminal_reward,
            fail_closed_verifier=self._fail_closed_verifier,
        )
        cloned._world = copy.deepcopy(self._world)
        cloned._task = copy.deepcopy(self._task)
        cloned._initial_state = copy.deepcopy(self._initial_state)
        cloned._initial_state_hash = self._initial_state_hash
        cloned._initial_visible_state = copy.deepcopy(self._initial_visible_state)
        cloned._store = StateStore(self._store.read()) if self._store is not None else None
        cloned._trace = copy.deepcopy(self._trace)
        cloned._step_index = self._step_index
        cloned._terminated = self._terminated
        cloned._truncated = self._truncated
        cloned._last_verification = copy.deepcopy(self._last_verification)
        return cloned

    def snapshot(self) -> Snapshot:
        """Capture an immutable point-in-time snapshot of the running episode."""
        if self._store is None or self._task is None or self._world is None:
            raise RuntimeError("EnvRunner.reset() must be called before snapshot().")
        return Snapshot(
            domain=self._world_spec.domain,
            task_id=self._task.task_id,
            seed=self._world.seed,
            step_index=self._step_index,
            state=self._store.read(),
            state_hash=self._store.hash(),
            trace_length=len(self._trace),
            terminated=self._terminated,
            truncated=self._truncated,
            initial_state_hash=self._initial_state_hash,
            trace=copy.deepcopy(tuple(self._trace)),
        )

    def restore(self, snapshot: Snapshot) -> Observation:
        """Restore environment state and exact trace back to a captured Snapshot."""
        if self._store is None or self._task is None or self._world is None:
            raise RuntimeError("EnvRunner.reset() must be called before restore().")
        if snapshot.domain != self._world_spec.domain or snapshot.task_id != self._task.task_id:
            raise ValueError("Snapshot does not match active domain/task.")
        if isinstance(snapshot.seed, bool) or snapshot.seed != self._world.seed:
            raise ValueError(
                f"Snapshot seed ({snapshot.seed}) does not match active seed ({self._world.seed})."
            )
        if isinstance(snapshot.step_index, bool) or snapshot.step_index < 0:
            raise ValueError(f"Snapshot step_index ({snapshot.step_index}) must be >= 0.")
        if snapshot.initial_state_hash and snapshot.initial_state_hash != self._initial_state_hash:
            raise ValueError("Snapshot initial_state_hash does not match active episode initial state.")
        if snapshot.terminated and snapshot.truncated:
            raise ValueError("Snapshot cannot have both terminated=True and truncated=True.")
        max_steps = min(self._task.max_steps, self._world_spec.max_steps)
        if snapshot.step_index > max_steps:
            raise ValueError(
                f"Snapshot step_index ({snapshot.step_index}) exceeds max_steps ({max_steps})."
            )
        if snapshot.step_index == max_steps and not (snapshot.terminated or snapshot.truncated):
            raise ValueError(
                f"Snapshot at max_steps ({max_steps}) must have terminated=True or truncated=True."
            )
        if snapshot.truncated and snapshot.step_index < max_steps:
            raise ValueError(
                f"Snapshot cannot be truncated before max_steps ({snapshot.step_index} < {max_steps})."
            )
        if snapshot.step_index != snapshot.trace_length:
            raise ValueError("Snapshot step_index does not match trace_length.")

        computed_hash = canonical_hash(snapshot.state)
        if computed_hash != snapshot.state_hash:
            raise ValueError("Snapshot state_hash does not match canonical_hash(snapshot.state).")

        if snapshot.trace is not None:
            if len(snapshot.trace) != snapshot.trace_length:
                raise ValueError("Snapshot trace_length does not match len(snapshot.trace).")
            if snapshot.trace:
                expected_prev = self._initial_state_hash
                for idx, rec in enumerate(snapshot.trace):
                    if rec.step_index != idx + 1:
                        raise ValueError(
                            f"Snapshot trace step_index mismatch at position {idx}: "
                            f"expected {idx + 1}, got {rec.step_index}."
                        )
                    if rec.state_hash_before != expected_prev:
                        raise ValueError(
                            f"Snapshot trace hash chain broken at step {rec.step_index}."
                        )
                    if rec.terminated and rec.truncated:
                        raise ValueError(
                            f"Snapshot trace step {rec.step_index} cannot be both terminated and truncated."
                        )
                    if rec.truncated and rec.step_index < max_steps:
                        raise ValueError(
                            f"Snapshot trace step {rec.step_index} cannot be truncated before max_steps ({max_steps})."
                        )
                    if rec.step_index == max_steps and not (rec.terminated or rec.truncated):
                        raise ValueError(
                            f"Snapshot trace step {rec.step_index} at max_steps must be terminated or truncated."
                        )
                    if idx < len(snapshot.trace) - 1 and (rec.terminated or rec.truncated):
                        raise ValueError(
                            f"Snapshot trace has terminal step {rec.step_index} before end of trace."
                        )
                    if rec.observation.step_index != rec.step_index:
                        raise ValueError(
                            f"Snapshot trace observation step_index mismatch at step {rec.step_index}."
                        )
                    if rec.observation.done != (rec.terminated or rec.truncated):
                        raise ValueError(
                            f"Snapshot trace observation done flag mismatch at step {rec.step_index}."
                        )
                    if (
                        isinstance(rec.reward, bool)
                        or not isinstance(rec.reward, (int, float))
                        or not math.isfinite(rec.reward)
                    ):
                        raise ValueError(
                            f"Snapshot trace reward must be a finite float at step {rec.step_index}."
                        )
                    expected_prev = rec.state_hash_after
                last = snapshot.trace[-1]
                if last.state_hash_after != snapshot.state_hash:
                    raise ValueError("Snapshot trace tail state_hash_after does not match state_hash.")
                if snapshot.terminated != last.terminated or snapshot.truncated != last.truncated:
                    raise ValueError("Snapshot terminal flags do not match trace tail.")
            else:
                if snapshot.state_hash != self._initial_state_hash:
                    raise ValueError("Empty-trace snapshot state_hash does not match initial_state_hash.")
                if snapshot.terminated or snapshot.truncated:
                    raise ValueError("Empty-trace snapshot cannot be terminated or truncated.")
            restored_trace = list(copy.deepcopy(snapshot.trace))
        else:
            if snapshot.trace_length > len(self._trace):
                raise ValueError("Cannot restore forward beyond current recorded trace.")
            if snapshot.trace_length > 0:
                tail = self._trace[snapshot.trace_length - 1]
                if tail.state_hash_after != snapshot.state_hash:
                    raise ValueError(
                        "Legacy snapshot state_hash does not match current trace at trace_length; "
                        "cross-branch restore requires a snapshot carrying its trace."
                    )
                if snapshot.terminated != tail.terminated or snapshot.truncated != tail.truncated:
                    raise ValueError("Legacy snapshot terminal flags do not match trace at trace_length.")
            else:
                if snapshot.state_hash != self._initial_state_hash:
                    raise ValueError("Snapshot state_hash does not match initial_state_hash.")
                if snapshot.terminated or snapshot.truncated:
                    raise ValueError("Empty-trace snapshot cannot be terminated or truncated.")
            restored_trace = self._trace[: snapshot.trace_length]

        self._store.replace(snapshot.state)
        self._trace = restored_trace
        self._step_index = snapshot.step_index
        self._terminated = snapshot.terminated
        self._truncated = snapshot.truncated
        self._last_verification = None

        visible = fast_deepcopy(self._backend.visible_state(self._store.read(), self._task))
        return Observation(
            step_index=self._step_index,
            message=f"Restored snapshot at step {self._step_index}.",
            tool_result=None,
            visible_state=visible,
            available_tools=tuple(t.name for t in self._world_spec.tools),
            done=self.is_done,
        )

    def replay(self, actions: Iterable[Action | dict[str, Any]]) -> tuple[list[StepResult], VerificationResult]:
        """Run a full sequence of actions from current state and return results + verification."""
        results: list[StepResult] = []
        for act in actions:
            if self.is_done:
                break
            results.append(self.step(act))
        verification = self._last_verification if self._last_verification is not None else self.verify()
        return results, verification

    def trace(self) -> EpisodeTrace:
        """Export immutable EpisodeTrace for RL trainers and quality analytics."""
        if self._store is None or self._task is None or self._world is None:
            raise RuntimeError("EnvRunner.reset() must be called before trace().")
        verification = self._last_verification or self.verify()
        return EpisodeTrace(
            domain=self._world_spec.domain,
            task_id=self._task.task_id,
            seed=self._world.seed,
            difficulty=self._task.difficulty,
            instruction=self._task.instruction,
            initial_state_hash=self._initial_state_hash,
            final_state_hash=self._store.hash(),
            steps=copy.deepcopy(tuple(self._trace)),
            verification=verification,
            total_reward=sum(s.reward for s in self._trace),
            tools=self._world_spec.tools,
            initial_visible_state=copy.deepcopy(self._initial_visible_state),
        )
