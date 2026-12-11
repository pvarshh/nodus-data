"""Native Farama Gymnasium Env adapter wrapping EnvRunner."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action


class GymnasiumEnvAdapter(gym.Env):
    """Standard gymnasium.Env wrapper around EnvRunner for RL toolchains."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, plugin: VerticalPlugin, *, default_difficulty: int = 1) -> None:
        super().__init__()
        self._runner = EnvRunner(plugin)
        self._default_difficulty = default_difficulty
        # Structured JSON-compatible spaces for text/tool-use RL environments.
        self.action_space = spaces.Text(max_length=16384)
        self.observation_space = spaces.Text(max_length=65536)

    @property
    def runner(self) -> EnvRunner:
        return self._runner

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        resolved_seed = 0 if seed is None else int(seed)
        difficulty = int(opts.get("difficulty", self._default_difficulty))
        obs = self._runner.reset(resolved_seed, difficulty=difficulty)
        info = {
            "domain": self._runner.world_spec.domain,
            "task_id": self._runner.current_task.task_id,
            "seed": resolved_seed,
            "difficulty": difficulty,
            "state_hash": self._runner.current_world.state_hash,
        }
        return obs.model_dump(), info

    def step(
        self, action: Action | dict[str, Any] | str
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if isinstance(action, str):
            import json

            parsed: Action | dict[str, Any] = json.loads(action)
        else:
            parsed = action
        res = self._runner.step(parsed)
        return (
            res.observation.model_dump(),
            float(res.reward),
            bool(res.terminated),
            bool(res.truncated),
            dict(res.info),
        )

    def render(self) -> str:
        snap = self._runner.snapshot()
        return f"[{snap.domain} task={snap.task_id} step={snap.step_index} hash={snap.state_hash[:12]}]"
