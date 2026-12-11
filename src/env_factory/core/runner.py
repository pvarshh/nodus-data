"""Standardized EnvRunner: reset(seed), step(action), verify(), snapshot(), restore(), replay()."""

from __future__ import annotations

import copy
from typing import Any, Iterable

import jsonschema

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.state import StateStore, canonical_hash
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


class EnvRunner:
    """Domain-agnostic runtime executing any VerticalPlugin deterministically."""

    def __init__(self, plugin: VerticalPlugin) -> None:
        self._plugin = plugin
        self._world_spec: WorldSpec = plugin.world_spec()
        self._world_gen = plugin.world_gen()
        self._task_gen = plugin.task_gen()
        self._backend = plugin.backend()
        self._verifier = plugin.verifier()
        self._tool_map = self._world_spec.tool_map()

        self._world: WorldInstance | None = None
        self._task: TaskSpec | None = None
        self._initial_state: dict[str, Any] = {}
        self._initial_state_hash: str = ""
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
        min_d, max_d = self._world_spec.difficulty_range
        if not (min_d <= difficulty <= max_d):
            raise ValueError(
                f"difficulty={difficulty} out of WorldSpec range [{min_d}, {max_d}]"
            )

        self._world = world if world is not None else self._world_gen.generate(seed, difficulty)
        self._task = (
            task if task is not None else self._task_gen.generate(self._world, seed, difficulty)
        )
        self._initial_state = copy.deepcopy(self._world.initial_state)
        self._initial_state_hash = canonical_hash(self._initial_state)
        self._store = StateStore(self._initial_state)
        self._trace = []
        self._step_index = 0
        self._terminated = False
        self._truncated = False
        self._last_verification = None

        visible = self._backend.visible_state(self._store.read(), self._task)
        return Observation(
            step_index=0,
            message=self._task.instruction,
            tool_result=None,
            visible_state=visible,
            available_tools=tuple(t.name for t in self._world_spec.tools),
            done=False,
        )

    def _validate_action(self, action: Action) -> str | None:
        if action.tool == "submit" and action.is_terminal:
            return None
        tool_spec = self._tool_map.get(action.tool)
        if tool_spec is None:
            return f"Unknown tool '{action.tool}'. Available: {sorted(self._tool_map)}"
        try:
            jsonschema.validate(instance=action.arguments, schema=tool_spec.input_schema)
        except jsonschema.ValidationError as exc:
            return f"Invalid arguments for tool '{action.tool}': {exc.message}"
        return None

    def step(self, action: Action | dict[str, Any]) -> StepResult:
        """Execute a single validated tool action and advance episode state."""
        if self._store is None or self._task is None:
            raise RuntimeError("EnvRunner.reset() must be called before step().")
        if self.is_done:
            raise RuntimeError("Episode is already done; call reset() or restore().")

        parsed = action if isinstance(action, Action) else Action.model_validate(action)
        state_before = self._store.read()
        hash_before = canonical_hash(state_before)

        validation_error = self._validate_action(parsed)
        terminated = False
        tool_error: str | None = None
        tool_payload: dict[str, Any] | None = None

        if validation_error is not None:
            tool_error = validation_error
            tool_payload = {"ok": False, "error": validation_error}
            new_state = state_before
        elif parsed.tool == "submit" and parsed.is_terminal:
            terminated = True
            tool_payload = {"ok": True, "submitted": True}
            new_state = state_before
        else:
            new_state, tool_payload, backend_done, tool_error = self._backend.execute_tool(
                copy.deepcopy(state_before), parsed, self._task
            )
            terminated = bool(backend_done or parsed.is_terminal)

        self._store.replace(new_state)
        hash_after = self._store.hash()
        self._step_index += 1

        max_steps = min(self._task.max_steps, self._world_spec.max_steps)
        truncated = (not terminated) and (self._step_index >= max_steps)
        self._terminated = terminated
        self._truncated = truncated

        visible = self._backend.visible_state(self._store.read(), self._task)
        msg = (
            f"Tool '{parsed.tool}' failed: {tool_error}"
            if tool_error
            else f"Tool '{parsed.tool}' executed."
        )
        obs = Observation(
            step_index=self._step_index,
            message=msg,
            tool_result=tool_payload,
            visible_state=visible,
            available_tools=tuple(t.name for t in self._world_spec.tools),
            done=self.is_done,
            error=tool_error,
        )

        # Record step before terminal verification so trace includes the terminal action.
        tentative_record = StepRecord(
            step_index=self._step_index,
            action=parsed,
            observation=obs,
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
            reward = verification.score if verification.passed else 0.0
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
            observation=obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
            verification=verification,
        )

    def verify(self) -> VerificationResult:
        """Run deterministic verifier without mutating environment state."""
        if self._store is None or self._task is None:
            raise RuntimeError("EnvRunner.reset() must be called before verify().")
        if not self._verifier.is_deterministic:
            raise RuntimeError(
                "Non-deterministic verifiers are disallowed as primary EnvRunner verifiers."
            )

        snapshot_before_verify = self._store.hash()
        result = self._verifier.verify(
            initial_state=copy.deepcopy(self._initial_state),
            final_state=self._store.read(),
            trace=tuple(self._trace),
            task=self._task,
            world_spec=self._world_spec,
        )
        if self._store.hash() != snapshot_before_verify:
            raise RuntimeError("Verifier mutated environment state; verifiers must be pure.")

        enriched = result.model_copy(
            update={
                "state_hash_before": self._initial_state_hash,
                "state_hash_after": snapshot_before_verify,
            }
        )
        self._last_verification = enriched
        return enriched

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
        )

    def restore(self, snapshot: Snapshot) -> Observation:
        """Restore environment state and trace pointer back to an earlier Snapshot."""
        if self._store is None or self._task is None or self._world is None:
            raise RuntimeError("EnvRunner.reset() must be called before restore().")
        if snapshot.domain != self._world_spec.domain or snapshot.task_id != self._task.task_id:
            raise ValueError("Snapshot does not match active domain/task.")
        if snapshot.trace_length > len(self._trace):
            raise ValueError("Cannot restore forward beyond current recorded trace.")

        self._store.replace(snapshot.state)
        self._trace = self._trace[: snapshot.trace_length]
        self._step_index = snapshot.step_index
        self._terminated = snapshot.terminated
        self._truncated = snapshot.truncated
        self._last_verification = None

        visible = self._backend.visible_state(self._store.read(), self._task)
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
        verification = self.verify()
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
            steps=tuple(self._trace),
            verification=verification,
            total_reward=sum(s.reward for s in self._trace),
        )
