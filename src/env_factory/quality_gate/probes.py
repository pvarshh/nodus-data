"""Built-in agent policies for QualityGate: Oracle, NoOp, Random, RepeatSpam, Shortcut, and Baseline."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, Callable

from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, EpisodeTrace, ToolSpec


class PolicyAgent(ABC):
    """Protocol for any agent policy evaluated by QualityGate (including LLM policies)."""

    @abstractmethod
    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        """Drive an already-reset EnvRunner to completion and return its EpisodeTrace."""


class OracleAgent(PolicyAgent):
    """Deterministic oracle replaying TaskSpec.oracle_actions."""

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        task = runner.current_task
        if not task.oracle_actions:
            raise ValueError(f"Task '{task.task_id}' has no oracle_actions defined.")
        runner.replay(task.oracle_actions)
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class NoOpAgent(PolicyAgent):
    """Immediately submits without taking any action (must always fail verification)."""

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class RepeatSpamAgent(PolicyAgent):
    """Repeatedly calls the first available non-terminal tool to test anti-spam robustness."""

    def __init__(self, max_spam_steps: int = 10) -> None:
        self._max_spam_steps = max_spam_steps

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        tools = runner.world_spec.tools
        target_tool = tools[0]
        args = _dummy_args_for_schema(target_tool, random.Random(rollout_idx))
        for _ in range(self._max_spam_steps):
            if runner.is_done:
                break
            runner.step(Action(tool=target_tool.name, arguments=args))
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class RandomToolAgent(PolicyAgent):
    """Executes deterministic random tool calls with schema-shaped dummy payloads."""

    def __init__(self, max_random_steps: int = 8, base_seed: int = 1337) -> None:
        self._max_random_steps = max_random_steps
        self._base_seed = base_seed

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        rng = random.Random(self._base_seed + runner.current_world.seed * 97 + rollout_idx)
        tools = runner.world_spec.tools
        for _ in range(self._max_random_steps):
            if runner.is_done:
                break
            tool = rng.choice(tools)
            args = _dummy_args_for_schema(tool, rng)
            runner.step(Action(tool=tool.name, arguments=args))
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class ShortcutProbeAgent(PolicyAgent):
    """Executes a specific adversarial shortcut trajectory from TaskSpec.shortcut_probes."""

    def __init__(self, probe_name: str) -> None:
        self._probe_name = probe_name

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        probes = runner.current_task.shortcut_probes
        if self._probe_name not in probes:
            raise KeyError(f"Unknown shortcut probe '{self._probe_name}'")
        runner.replay(probes[self._probe_name])
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


class CalibratedBaselinePolicy(PolicyAgent):
    """Adapter wrapping a custom baseline policy callable OR a difficulty-calibrated synthetic baseline.

    In production, pass `step_fn` backed by a frontier LLM (via OpenAI/Anthropic/vLLM).
    For deterministic offline testing of QualityGate calibration, pass `difficulty_pass_probs`
    to simulate a model whose reliability degrades realistically with task difficulty.
    """

    def __init__(
        self,
        *,
        step_fn: Callable[[EnvRunner, int], EpisodeTrace] | None = None,
        difficulty_pass_probs: dict[int, float] | None = None,
        seed: int = 2026,
    ) -> None:
        if step_fn is None and difficulty_pass_probs is None:
            raise ValueError("Provide either step_fn or difficulty_pass_probs.")
        self._step_fn = step_fn
        self._probs = difficulty_pass_probs or {}
        self._seed = seed

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        if self._step_fn is not None:
            return self._step_fn(runner, rollout_idx)

        task = runner.current_task
        prob = self._probs.get(task.difficulty, 0.25)
        rng = random.Random(self._seed + task.seed * 1009 + rollout_idx * 37 + task.difficulty * 13)
        if rng.random() < prob:
            return OracleAgent().run_episode(runner, rollout_idx=rollout_idx)
        # Simulated realistic failure: execute a partial prefix of oracle actions or a shortcut.
        if task.shortcut_probes:
            probe_name = sorted(task.shortcut_probes.keys())[rollout_idx % len(task.shortcut_probes)]
            return ShortcutProbeAgent(probe_name).run_episode(runner, rollout_idx=rollout_idx)
        prefix = task.oracle_actions[: max(0, len(task.oracle_actions) - 2)]
        runner.replay(prefix)
        if not runner.is_done:
            runner.step(Action(tool="submit", is_terminal=True))
        return runner.trace()


def _dummy_args_for_schema(tool: ToolSpec, rng: random.Random) -> dict[str, Any]:
    props = tool.input_schema.get("properties", {})
    required = set(tool.input_schema.get("required", []))
    args: dict[str, Any] = {}
    for name, schema in props.items():
        if name not in required and rng.random() < 0.5:
            continue
        t = schema.get("type", "string")
        if "enum" in schema and schema["enum"]:
            args[name] = rng.choice(schema["enum"])
        elif t == "integer":
            args[name] = rng.randint(1, 50)
        elif t == "number":
            args[name] = round(rng.uniform(1.0, 50.0), 2)
        elif t == "boolean":
            args[name] = rng.choice([True, False])
        elif t == "array":
            args[name] = []
        elif t == "object":
            args[name] = {}
        else:
            args[name] = f"rand_{rng.randint(100, 999)}"
    return args
