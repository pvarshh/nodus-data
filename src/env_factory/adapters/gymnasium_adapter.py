"""Native Farama Gymnasium Env adapter wrapping EnvRunner."""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import random
import string
import struct
from types import ModuleType
from typing import Any, Callable, Literal, Sequence

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector.utils.shared_memory import (
    create_shared_memory,
    read_from_shared_memory,
    write_to_shared_memory,
)
from pydantic import ValidationError

from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, VerticalPlugin, WorldGen
from env_factory.core.runner import EnvRunner
from env_factory.core.state import canonical_hash, fast_deepcopy
from env_factory.core.types import Action, PolicySpec, TaskSpec, ToolSpec, WorldInstance, WorldSpec
from env_factory.verifier.base import CompositeVerifier
from env_factory.verifier.checks import NoUnintendedMutationCheck, StateDiffCheck
from env_factory.quality_gate.probes import _dummy_args_for_schema


# M4: obs_mode="text" action_space previously used charset=string.printable (ASCII-only), so any
# UTF-8 action containing non-ASCII text (internationalized names, tickets, etc.) failed
# action_space.contains(action) even though _format_obs's ensure_ascii=True observation encoding
# never produces raw non-ASCII itself. Widen to the printable Basic Multilingual Plane so realistic
# internationalized tool-call JSON validates correctly.
_UTF8_BMP_PRINTABLE_CHARSET: frozenset[str] = frozenset(
    chr(_cp) for _cp in range(0x20, 0x10000) if chr(_cp).isprintable()
)


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is disallowed.")


class JsonObjectSpace(spaces.Space[dict[str, Any]]):
    """Gymnasium Space representing structured JSON-compatible dictionary observations."""

    def __init__(self, *, max_bytes: int = 65536, seed: int | None = None) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 64:
            raise ValueError("max_bytes must be an int >= 64")
        self.max_bytes = max_bytes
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
            encoded = json.dumps(x, allow_nan=False, default=str).encode("utf-8")
        except (TypeError, ValueError):
            return False
        return len(encoded) <= self.max_bytes

    def __repr__(self) -> str:
        return "JsonObjectSpace()"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, JsonObjectSpace) and self.max_bytes == other.max_bytes


@create_shared_memory.register(JsonObjectSpace)
def _create_json_object_shared_memory(
    space: JsonObjectSpace,
    n: int = 1,
    ctx: ModuleType = mp,
) -> Any:
    return ctx.Array("B", n * (4 + space.max_bytes))


@write_to_shared_memory.register(JsonObjectSpace)
def _write_json_object_to_shared_memory(
    space: JsonObjectSpace,
    index: int,
    values: dict[str, Any],
    shared_memory: Any,
) -> None:
    encoded = json.dumps(values, allow_nan=False, default=str).encode("utf-8")
    if len(encoded) > space.max_bytes:
        raise ValueError(
            f"Serialized observation ({len(encoded)} bytes) exceeds "
            f"JsonObjectSpace.max_bytes={space.max_bytes}."
        )
    slot_size = 4 + space.max_bytes
    offset = index * slot_size
    # M4: hold the shared-memory lock for the whole length-prefix + payload write so a concurrent
    # AsyncVectorEnv reader can never observe a torn read (length header from one write paired
    # with payload bytes from another).
    with shared_memory.get_lock():
        buf = np.frombuffer(shared_memory.get_obj(), dtype=np.uint8)
        buf[offset : offset + 4] = np.frombuffer(struct.pack(">I", len(encoded)), dtype=np.uint8)
        buf[offset + 4 : offset + 4 + len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)


class _SharedJsonObservations(Sequence[dict[str, Any]]):
    """Live view over JsonObjectSpace shared memory for Gymnasium AsyncVectorEnv.

    Gymnasium's AsyncVectorEnv invokes read_from_shared_memory once in __init__ and
    returns deepcopy(self.observations) (or self.observations when copy=False) after
    each reset/step. Reading on demand ensures workers' updates are always observed.
    """

    def __init__(self, space: JsonObjectSpace, shared_memory: Any, n: int) -> None:
        self._space = space
        self._shared_memory = shared_memory
        self._n = n

    def _read_one(self, index: int) -> dict[str, Any]:
        slot_size = 4 + self._space.max_bytes
        offset = index * slot_size
        # M4: hold the shared-memory lock for the whole length-prefix + payload read so a
        # concurrently writing worker can never produce a torn read (json.JSONDecodeError).
        with self._shared_memory.get_lock():
            buf = np.frombuffer(self._shared_memory.get_obj(), dtype=np.uint8)
            length = struct.unpack(">I", buf[offset : offset + 4].tobytes())[0]
            if length == 0:
                return {}
            raw = buf[offset + 4 : offset + 4 + length].tobytes().decode("utf-8")
        return json.loads(raw, parse_constant=_reject_nonfinite_json)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return tuple(self._read_one(i) for i in range(*index.indices(self._n)))
        if index < 0:
            index += self._n
        if index < 0 or index >= self._n:
            raise IndexError("SharedJsonObservations index out of range")
        return self._read_one(index)

    def __deepcopy__(self, memo: dict[int, Any]) -> tuple[dict[str, Any], ...]:
        return tuple(self._read_one(i) for i in range(self._n))

    def __repr__(self) -> str:
        return repr(tuple(self._read_one(i) for i in range(self._n)))


@read_from_shared_memory.register(JsonObjectSpace)
def _read_json_object_from_shared_memory(
    space: JsonObjectSpace,
    shared_memory: Any,
    n: int = 1,
) -> Sequence[dict[str, Any]]:
    return _SharedJsonObservations(space, shared_memory, n)


class JsonTextSpace(spaces.Text):
    """spaces.Text subclass with live shared-memory reads for Gymnasium AsyncVectorEnv.

    Gymnasium's built-in read_from_shared_memory(spaces.Text) snapshots an immutable tuple
    once during AsyncVectorEnv.__init__(), causing stale zero-filled strings on reset()/step().
    Registering a live Sequence[str] view fixes AsyncVectorEnv(shared_memory=True).
    """


@create_shared_memory.register(JsonTextSpace)
def _create_json_text_shared_memory(
    space: JsonTextSpace,
    n: int = 1,
    ctx: ModuleType = mp,
) -> Any:
    return ctx.Array("B", n * (4 + space.max_length))


@write_to_shared_memory.register(JsonTextSpace)
def _write_json_text_to_shared_memory(
    space: JsonTextSpace,
    index: int,
    values: str,
    shared_memory: Any,
) -> None:
    encoded = values.encode("utf-8")
    if len(encoded) > space.max_length:
        raise ValueError(
            f"Encoded text observation ({len(encoded)} bytes) exceeds "
            f"JsonTextSpace.max_length={space.max_length}."
        )
    slot_size = 4 + space.max_length
    offset = index * slot_size
    with shared_memory.get_lock():
        buf = np.frombuffer(shared_memory.get_obj(), dtype=np.uint8)
        buf[offset : offset + 4] = np.frombuffer(struct.pack(">I", len(encoded)), dtype=np.uint8)
        buf[offset + 4 : offset + 4 + len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)


class _SharedTextObservations(Sequence[str]):
    """Live UTF-8 view over JsonTextSpace shared memory for Gymnasium AsyncVectorEnv."""

    def __init__(self, space: JsonTextSpace, shared_memory: Any, n: int) -> None:
        self._space = space
        self._shared_memory = shared_memory
        self._n = n

    def _read_one(self, index: int) -> str:
        slot_size = 4 + self._space.max_length
        offset = index * slot_size
        with self._shared_memory.get_lock():
            buf = np.frombuffer(self._shared_memory.get_obj(), dtype=np.uint8)
            length = struct.unpack(">I", buf[offset : offset + 4].tobytes())[0]
            if length == 0:
                return ""
            return buf[offset + 4 : offset + 4 + length].tobytes().decode("utf-8")

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return tuple(self._read_one(i) for i in range(*index.indices(self._n)))
        if index < 0:
            index += self._n
        if index < 0 or index >= self._n:
            raise IndexError("SharedTextObservations index out of range")
        return self._read_one(index)

    def __deepcopy__(self, memo: dict[int, Any]) -> tuple[str, ...]:
        return tuple(self._read_one(i) for i in range(self._n))

    def __repr__(self) -> str:
        return repr(tuple(self._read_one(i) for i in range(self._n)))


@read_from_shared_memory.register(JsonTextSpace)
def _read_json_text_from_shared_memory(
    space: JsonTextSpace,
    shared_memory: Any,
    n: int = 1,
) -> Sequence[str]:
    return _SharedTextObservations(space, shared_memory, n)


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
                parsed = json.loads(x, parse_constant=_reject_nonfinite_json)
            except (json.JSONDecodeError, ValueError):
                return False
            if not isinstance(parsed, dict):
                return False
            tool = parsed.get("tool")
            args = parsed.get("arguments", {})
            is_term = parsed.get("is_terminal", False)
            return (
                isinstance(tool, str)
                and len(tool) >= 1
                and isinstance(args, dict)
                and isinstance(is_term, bool)
            )
        if isinstance(x, dict):
            tool = x.get("tool")
            args = x.get("arguments", {})
            is_term = x.get("is_terminal", False)
            return (
                isinstance(tool, str)
                and len(tool) >= 1
                and isinstance(args, dict)
                and isinstance(is_term, bool)
            )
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
        default_difficulty: int | None = None,
        obs_mode: Literal["dict", "text"] = "dict",
        render_mode: str | None = None,
        max_obs_bytes: int = 65536,
    ) -> None:
        super().__init__()
        if obs_mode not in ("dict", "text"):
            raise ValueError(f"obs_mode must be 'dict' or 'text', got {obs_mode!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; supported: {self.metadata['render_modes']}"
            )
        self._runner = EnvRunner(plugin)
        min_d, max_d = self._runner.world_spec.difficulty_range
        resolved_default = min_d if default_difficulty is None else default_difficulty
        if isinstance(resolved_default, bool) or not isinstance(resolved_default, int):
            raise TypeError(
                f"default_difficulty must be an int or None, got {type(resolved_default).__name__}"
            )
        if not (min_d <= resolved_default <= max_d):
            raise ValueError(
                f"default_difficulty={resolved_default} out of WorldSpec range [{min_d}, {max_d}]"
            )
        self._default_difficulty = resolved_default
        self._obs_mode = obs_mode
        self.render_mode = render_mode

        if isinstance(max_obs_bytes, bool) or not isinstance(max_obs_bytes, int) or max_obs_bytes < 64:
            raise ValueError("max_obs_bytes must be an int >= 64")
        if obs_mode == "text":
            self.action_space: spaces.Space[Any] = spaces.Text(
                max_length=16384, charset=_UTF8_BMP_PRINTABLE_CHARSET
            )
            self.observation_space: spaces.Space[Any] = JsonTextSpace(max_length=max_obs_bytes, charset=string.printable)
        else:
            self.action_space = ToolActionSpace(self._runner.world_spec.tools)
            self.observation_space = JsonObjectSpace(max_bytes=max_obs_bytes)

    @property
    def runner(self) -> EnvRunner:
        return self._runner

    def _format_obs(self, obs_dict: dict[str, Any]) -> dict[str, Any] | str:
        if self._obs_mode == "text":
            return json.dumps(obs_dict, sort_keys=True, ensure_ascii=True, default=str, allow_nan=False)
        # Ensure fresh non-shared containers (including lists/dicts) for Gymnasium compliance.
        fresh = fast_deepcopy(obs_dict)
        if isinstance(fresh.get("available_tools"), tuple):
            fresh["available_tools"] = list(fresh["available_tools"])
        return fresh

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if isinstance(seed, bool):
            raise TypeError("seed must be an int or None, not bool")
        super().reset(seed=seed)
        opts = options or {}
        if seed is None:
            resolved_seed = int(self.np_random.integers(0, 2**31 - 1))
        else:
            resolved_seed = int(seed)
        raw_difficulty = opts.get("difficulty", self._default_difficulty)
        if isinstance(raw_difficulty, bool) or not isinstance(raw_difficulty, int):
            raise TypeError(f"difficulty must be an int, got {type(raw_difficulty).__name__}")
        difficulty = int(raw_difficulty)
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
                decoded = json.loads(action, parse_constant=_reject_nonfinite_json)
                if not isinstance(decoded, dict) or not isinstance(decoded.get("tool"), str) or not decoded["tool"]:
                    parsed = Action(tool="__malformed_action__", arguments={"raw": action})
                else:
                    parsed = Action.model_validate(decoded)
            except (json.JSONDecodeError, ValueError, ValidationError):
                parsed = Action(tool="__malformed_action__", arguments={"raw": action})
        else:
            parsed = action
        res = self._runner.step(parsed)
        return (
            self._format_obs(res.observation.model_dump()),
            float(res.reward),
            bool(res.terminated),
            bool(res.truncated),
            fast_deepcopy(dict(res.info)),
        )

    def render(self) -> str:
        snap = self._runner.snapshot()
        return f"[{snap.domain} task={snap.task_id} step={snap.step_index} hash={snap.state_hash[:12]}]"


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and tuples into JSON-safe Python primitives."""
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return value


class _GymWorldGen(WorldGen):
    def __init__(
        self,
        *,
        env_id: str,
        domain: str,
        env_kwargs_fn: Callable[[int, int], dict[str, Any]] | None,
        state_extractor: Callable[[gym.Env, Any, dict[str, Any]], dict[str, Any]] | None,
    ) -> None:
        self._env_id = env_id
        self._domain = domain
        self._env_kwargs_fn = env_kwargs_fn
        self._state_extractor = state_extractor

    def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
        kwargs = dict(self._env_kwargs_fn(seed, difficulty)) if self._env_kwargs_fn is not None else {}
        env = gym.make(self._env_id, **kwargs)
        try:
            obs, info = env.reset(seed=seed)
            extra = (
                _to_json_safe(self._state_extractor(env, obs, dict(info)))
                if self._state_extractor is not None
                else {}
            )
        finally:
            env.close()
        state: dict[str, Any] = {
            "env_id": self._env_id,
            "env_kwargs": _to_json_safe(kwargs),
            "gym_seed": int(seed),
            "obs": _to_json_safe(obs),
            "action_history": [],
            "last_reward": 0.0,
            "total_gym_reward": 0.0,
            "terminated": False,
            "truncated": False,
            "solved": False,
        }
        if isinstance(extra, dict):
            state["extra"] = extra
        return WorldInstance(
            domain=self._domain,
            seed=seed,
            difficulty=difficulty,
            initial_state=state,
            state_hash=canonical_hash(state),
        )


class _GymTaskGen(TaskGen):
    def __init__(
        self,
        *,
        env_id: str,
        domain: str,
        tool_name: str,
        max_steps: int,
        oracle_fn: Callable[[dict[str, Any], int, int], Sequence[int]],
        instruction_fn: Callable[[dict[str, Any], int, int], str] | None,
    ) -> None:
        self._env_id = env_id
        self._domain = domain
        self._tool_name = tool_name
        self._max_steps = max_steps
        self._oracle_fn = oracle_fn
        self._instruction_fn = instruction_fn

    def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
        oracle_ints = [int(a) for a in self._oracle_fn(copy.deepcopy(world.initial_state), seed, difficulty)]
        oracle_actions = tuple(
            Action(tool=self._tool_name, arguments={"action": a}) for a in oracle_ints
        )
        instruction = (
            self._instruction_fn(world.initial_state, seed, difficulty)
            if self._instruction_fn is not None
            else f"Solve Gymnasium environment '{self._env_id}' (seed={seed}, difficulty={difficulty})."
        )
        return TaskSpec(
            task_id=f"{self._domain}-d{difficulty}-s{seed}",
            domain=self._domain,
            seed=seed,
            difficulty=difficulty,
            instruction=instruction,
            max_steps=self._max_steps,
            expected_state_patch={"solved": True},
            verifier_config={
                "allowed_mutation_prefixes": [
                    "obs",
                    "action_history",
                    "last_reward",
                    "total_gym_reward",
                    "terminated",
                    "truncated",
                    "solved",
                    "extra",
                ]
            },
            oracle_actions=oracle_actions,
        )


class _GymBackend(EnvBackend):
    def __init__(
        self,
        *,
        env_id: str,
        tool_name: str,
        goal_predicate: Callable[[dict[str, Any]], bool],
        state_extractor: Callable[[gym.Env, Any, dict[str, Any]], dict[str, Any]] | None,
    ) -> None:
        self._env_id = env_id
        self._tool_name = tool_name
        self._goal_predicate = goal_predicate
        self._state_extractor = state_extractor

    def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
        vis = {
            "env_id": state["env_id"],
            "obs": state["obs"],
            "terminated": state["terminated"],
            "truncated": state["truncated"],
            "solved": state["solved"],
        }
        if "extra" in state:
            vis["extra"] = state["extra"]
        return vis

    def execute_tool(
        self, state: dict[str, Any], action: Action, task: TaskSpec
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        s = copy.deepcopy(state)
        if action.tool != self._tool_name:
            return s, {"ok": False}, False, f"Unknown tool '{action.tool}'"
        act_int = int(action.arguments["action"])
        kwargs = dict(s.get("env_kwargs") or {})
        new_history = list(s.get("action_history") or []) + [act_int]

        env = gym.make(self._env_id, **kwargs)
        try:
            obs, info = env.reset(seed=int(s["gym_seed"]))
            last_rew = 0.0
            total_rew = 0.0
            term = False
            trunc = False
            for step_act in new_history:
                obs, rew, term, trunc, info = env.step(int(step_act))
                last_rew = float(rew)
                total_rew += last_rew
                if term or trunc:
                    break
            extra = (
                _to_json_safe(self._state_extractor(env, obs, dict(info)))
                if self._state_extractor is not None
                else None
            )
        finally:
            env.close()

        s["obs"] = _to_json_safe(obs)
        s["action_history"] = new_history
        s["last_reward"] = last_rew
        s["total_gym_reward"] = total_rew
        s["terminated"] = bool(term)
        s["truncated"] = bool(trunc)
        if extra is not None:
            s["extra"] = extra
        s["solved"] = bool(self._goal_predicate(s))

        done = bool(term or trunc)
        payload = {
            "obs": s["obs"],
            "gym_reward": last_rew,
            "terminated": bool(term),
            "truncated": bool(trunc),
            "solved": s["solved"],
        }
        return s, payload, done, None


def _default_gym_goal_predicate(state: dict[str, Any]) -> bool:
    return bool(state.get("terminated")) and float(state.get("last_reward", 0.0)) > 0.0


class GymnasiumVerticalPlugin(VerticalPlugin):
    """Generic VerticalPlugin adapter wrapping any deterministic discrete public Gymnasium env.

    Enables compiling, certifying, and exporting real Gymnasium environments (e.g. FrozenLake-v1,
    Taxi-v4, CliffWalking-v1) through EnvCompiler, EnvRunner, OpenEnv, MCP, and Harbor.
    """

    def __init__(
        self,
        env_id: str,
        *,
        oracle_fn: Callable[[dict[str, Any], int, int], Sequence[int]],
        domain: str | None = None,
        description: str | None = None,
        tool_name: str = "gym_step",
        env_kwargs_fn: Callable[[int, int], dict[str, Any]] | None = None,
        goal_predicate: Callable[[dict[str, Any]], bool] | None = None,
        state_extractor: Callable[[gym.Env, Any, dict[str, Any]], dict[str, Any]] | None = None,
        instruction_fn: Callable[[dict[str, Any], int, int], str] | None = None,
        max_steps: int = 64,
        difficulty_range: tuple[int, int] = (1, 1),
    ) -> None:
        self._env_id = env_id
        self._domain = domain or f"gym_{env_id.lower().replace('-', '_')}"
        self._description = description or f"Public Gymnasium environment '{env_id}' wrapped as VerticalPlugin."
        self._tool_name = tool_name
        self._oracle_fn = oracle_fn
        self._env_kwargs_fn = env_kwargs_fn
        self._goal_predicate = goal_predicate or _default_gym_goal_predicate
        self._state_extractor = state_extractor
        self._instruction_fn = instruction_fn
        self._max_steps = int(max_steps)
        self._difficulty_range = difficulty_range

        # Probe action_space bounds once from a temporary env instance.
        probe_kwargs = dict(env_kwargs_fn(0, difficulty_range[0])) if env_kwargs_fn is not None else {}
        probe_env = gym.make(env_id, **probe_kwargs)
        try:
            if not isinstance(probe_env.action_space, spaces.Discrete):
                raise TypeError(
                    f"GymnasiumVerticalPlugin currently supports Discrete action spaces, "
                    f"got {type(probe_env.action_space).__name__} for '{env_id}'."
                )
            self._action_start = int(probe_env.action_space.start)
            self._action_n = int(probe_env.action_space.n)
        finally:
            probe_env.close()

    def world_spec(self) -> WorldSpec:
        return WorldSpec(
            domain=self._domain,
            description=self._description,
            tools=(
                ToolSpec(
                    name=self._tool_name,
                    description=(
                        f"Execute a discrete action in Gymnasium '{self._env_id}' "
                        f"({self._action_start}..{self._action_start + self._action_n - 1})."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "integer",
                                "minimum": self._action_start,
                                "maximum": self._action_start + self._action_n - 1,
                            }
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                    mutates_state=True,
                ),
            ),
            policies=(
                PolicySpec(
                    policy_id="gym_goal_reached",
                    description=f"Reach the verified goal condition in '{self._env_id}' without collateral state tampering.",
                ),
            ),
            max_steps=self._max_steps,
            difficulty_range=self._difficulty_range,
        )

    def world_gen(self) -> WorldGen:
        return _GymWorldGen(
            env_id=self._env_id,
            domain=self._domain,
            env_kwargs_fn=self._env_kwargs_fn,
            state_extractor=self._state_extractor,
        )

    def task_gen(self) -> TaskGen:
        return _GymTaskGen(
            env_id=self._env_id,
            domain=self._domain,
            tool_name=self._tool_name,
            max_steps=self._max_steps,
            oracle_fn=self._oracle_fn,
            instruction_fn=self._instruction_fn,
        )

    def backend(self) -> EnvBackend:
        return _GymBackend(
            env_id=self._env_id,
            tool_name=self._tool_name,
            goal_predicate=self._goal_predicate,
            state_extractor=self._state_extractor,
        )

    def verifier(self) -> Verifier:
        return CompositeVerifier(
            dynamic_checks_factory=lambda task, spec: [
                StateDiffCheck("gym_solved", task.expected_state_patch, hard_constraint=True),
                NoUnintendedMutationCheck(
                    "no_collateral",
                    task.verifier_config["allowed_mutation_prefixes"],
                    hard_constraint=True,
                ),
            ]
        )
