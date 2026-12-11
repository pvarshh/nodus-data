"""Native Farama Gymnasium Env adapter wrapping EnvRunner."""

from __future__ import annotations

import copy
import json
import random
import string
from typing import Any, Literal, Sequence

import gymnasium as gym
from gymnasium import spaces

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, ToolSpec
from env_factory.quality_gate.probes import _dummy_args_for_schema


class JsonObjectSpace(spaces.Space[dict[str, Any]]):
    """Gymnasium Space representing structured JSON-compatible dictionary observations."""

    def __init__(self, *, seed: int | None = None) -> None:
        super().__init__(shape=None, dtype=None, seed=seed)

    def sample(self, mask: Any = None, probability: Any = None) -> dict[str, Any]:
        return {
            "step_index": int(self.np_random.integers(0, 10)),
            "message": "",
            "tool_result": None,
            "visible_state": {},
            "available_tools": (),
            "done": False,
            "error": None,
        }

    def contains(self, x: Any) -> bool:
        if not isinstance(x, dict):
            return False
        try:
            json.dumps(x, allow_nan=False, default=str)
        except (TypeError, ValueError):
            return False
        return True

    def __repr__(self) -> str:
        return "JsonObjectSpace()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, JsonObjectSpace)


class ToolActionSpace(spaces.Space[dict[str, Any]]):
    """Gymnasium Space representing structured tool-call actions for a WorldSpec."""

    def __init__(self, tools: Sequence[ToolSpec], *, seed: int | None = None) -> None:
        if not tools:
            raise ValueError("ToolActionSpace requires at least one ToolSpec")
        self._tools: tuple[ToolSpec, ...] = tuple(tools)
        super().__init__(shape=None, dtype=None, seed=seed)

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._tools

    def sample(self, mask: Any = None, probability: Any = None) -> dict[str, Any]:
        # Sample deterministically from Gymnasium's space RNG without mutating env RNG.
        idx = int(self.np_random.integers(0, len(self._tools)))
        arg_seed = int(self.np_random.integers(0, 2**31 - 1))
        tool = self._tools[idx]
        args = _dummy_args_for_schema(tool, random.Random(arg_seed))
        return {
            "tool": tool.name,
            "arguments": args,
            "is_terminal": False,
        }

    def contains(self, x: Any) -> bool:
        if isinstance(x, Action):
            return True
        if isinstance(x, str):
            try:
                parsed = json.loads(x)
            except json.JSONDecodeError:
                return False
            return isinstance(parsed, dict) and isinstance(parsed.get("tool"), str) and len(parsed["tool"]) >= 1
        if isinstance(x, dict):
            tool = x.get("tool")
            args = x.get("arguments", {})
            return isinstance(tool, str) and len(tool) >= 1 and isinstance(args, dict)
        return False

    def __repr__(self) -> str:
        names = [t.name for t in self._tools]
        return f"ToolActionSpace(tools={names!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ToolActionSpace) and self._tools == other._tools


class GymnasiumEnvAdapter(gym.Env):
    """Standard gymnasium.Env wrapper around EnvRunner for RL toolchains."""

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(
        self,
        plugin: VerticalPlugin,
        *,
        default_difficulty: int = 1,
        obs_mode: Literal["dict", "text"] = "dict",
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if obs_mode not in ("dict", "text"):
            raise ValueError(f"obs_mode must be 'dict' or 'text', got {obs_mode!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; supported: {self.metadata['render_modes']}"
            )
        self._runner = EnvRunner(plugin)
        self._default_difficulty = default_difficulty
        self._obs_mode = obs_mode
        self.render_mode = render_mode

        if obs_mode == "text":
            self.action_space: spaces.Space[Any] = spaces.Text(max_length=16384, charset=string.printable)
            self.observation_space: spaces.Space[Any] = spaces.Text(max_length=65536, charset=string.printable)
        else:
            self.action_space = ToolActionSpace(self._runner.world_spec.tools)
            self.observation_space = JsonObjectSpace()

    @property
    def runner(self) -> EnvRunner:
        return self._runner

    def _format_obs(self, obs_dict: dict[str, Any]) -> dict[str, Any] | str:
        if self._obs_mode == "text":
            return json.dumps(obs_dict, sort_keys=True, ensure_ascii=True, default=str)
        # Ensure fresh non-shared containers (including lists/dicts) for Gymnasium compliance.
        fresh = copy.deepcopy(obs_dict)
        if isinstance(fresh.get("available_tools"), tuple):
            fresh["available_tools"] = list(fresh["available_tools"])
        return fresh

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        if seed is None:
            resolved_seed = int(self.np_random.integers(0, 2**31 - 1))
        else:
            resolved_seed = int(seed)
        difficulty = int(opts.get("difficulty", self._default_difficulty))
        obs = self._runner.reset(resolved_seed, difficulty=difficulty)
        info = {
            "domain": self._runner.world_spec.domain,
            "task_id": self._runner.current_task.task_id,
            "seed": resolved_seed,
            "difficulty": difficulty,
            "state_hash": self._runner.current_world.state_hash,
        }
        return self._format_obs(obs.model_dump()), info

    def step(
        self, action: Action | dict[str, Any] | str
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        parsed: Action | dict[str, Any]
        if isinstance(action, str):
            try:
                decoded = json.loads(action)
                if not isinstance(decoded, dict) or not isinstance(decoded.get("tool"), str) or not decoded["tool"]:
                    parsed = Action(tool="__malformed_action__", arguments={"raw": action})
                else:
                    parsed = decoded
            except json.JSONDecodeError:
                parsed = Action(tool="__malformed_action__", arguments={"raw": action})
        else:
            parsed = action
        res = self._runner.step(parsed)
        return (
            self._format_obs(res.observation.model_dump()),
            float(res.reward),
            bool(res.terminated),
            bool(res.truncated),
            copy.deepcopy(dict(res.info)),
        )

    def render(self) -> str:
        snap = self._runner.snapshot()
        return f"[{snap.domain} task={snap.task_id} step={snap.step_index} hash={snap.state_hash[:12]}]"
