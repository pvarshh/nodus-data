"""Built-in agent policies for QualityGate: Oracle, NoOp, Random, RepeatSpam, Shortcut, and Baseline."""

from __future__ import annotations

import math
import random
import re
import string
import uuid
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
    """Repeatedly calls a non-terminal tool (preferring mutating tools) to test anti-spam robustness."""

    def __init__(self, max_spam_steps: int = 10, *, tool_name: str | None = None) -> None:
        self._max_spam_steps = max_spam_steps
        self._tool_name = tool_name

    def run_episode(self, runner: EnvRunner, *, rollout_idx: int = 0) -> EpisodeTrace:
        tools = runner.world_spec.tools
        if self._tool_name is not None:
            target_tool = runner.world_spec.tool_map()[self._tool_name]
        else:
            mutating = [t for t in tools if t.mutates_state]
            target_tool = mutating[0] if mutating else tools[0]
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
        if difficulty_pass_probs is not None:
            for diff, p in difficulty_pass_probs.items():
                if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
                    raise ValueError(
                        f"difficulty_pass_probs[{diff}]={p} must be finite and in [0.0, 1.0]"
                    )
        self._step_fn = step_fn
        self._probs = dict(difficulty_pass_probs or {})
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


def _dummy_value_for_schema(schema: Any, rng: random.Random, *, depth: int = 0) -> Any:
    if isinstance(schema, bool):
        return f"rand_{rng.randint(100, 999)}" if schema else None
    if not isinstance(schema, dict) or depth > 6:
        return f"rand_{rng.randint(100, 999)}"
    if "const" in schema:
        return schema["const"]
    if "enum" in schema and schema["enum"]:
        return rng.choice(schema["enum"])
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list) and branches:
            non_null = [
                b for b in branches
                if not (isinstance(b, dict) and b.get("type") == "null")
            ]
            chosen = rng.choice(non_null or branches)
            return _dummy_value_for_schema(chosen, rng, depth=depth + 1)

    raw_type = schema.get("type", "string")
    if isinstance(raw_type, list):
        candidates = [x for x in raw_type if x != "null"]
        t = candidates[0] if candidates else "null"
    else:
        t = raw_type

    if t == "null":
        return None
    if t == "integer":
        lo = math.ceil(float(schema["minimum"])) if "minimum" in schema else 1
        if "exclusiveMinimum" in schema and not isinstance(schema["exclusiveMinimum"], bool):
            lo = max(lo, math.floor(float(schema["exclusiveMinimum"])) + 1)
        hi = math.floor(float(schema["maximum"])) if "maximum" in schema else max(lo + 50, 50)
        if "exclusiveMaximum" in schema and not isinstance(schema["exclusiveMaximum"], bool):
            hi = min(hi, math.ceil(float(schema["exclusiveMaximum"])) - 1)
        if hi < lo:
            hi = lo
        return rng.randint(lo, hi)
    if t == "number":
        lo_f = float(schema.get("minimum", 1.0))
        if "exclusiveMinimum" in schema and not isinstance(schema["exclusiveMinimum"], bool):
            ex_lo = float(schema["exclusiveMinimum"])
            lo_f = max(lo_f, ex_lo + 1e-4)
        hi_f = float(schema.get("maximum", max(lo_f + 50.0, 50.0)))
        if "exclusiveMaximum" in schema and not isinstance(schema["exclusiveMaximum"], bool):
            ex_hi = float(schema["exclusiveMaximum"])
            hi_f = min(hi_f, ex_hi - 1e-4)
        if hi_f < lo_f:
            hi_f = lo_f
        return round(rng.uniform(lo_f, hi_f), 4)
    if t == "boolean":
        return rng.choice([True, False])
    if t == "array":
        min_items = max(0, min(int(schema.get("minItems", 0)), 4))
        item_schema = schema.get("items", {"type": "string"})
        return [_dummy_value_for_schema(item_schema, rng, depth=depth + 1) for _ in range(min_items)]
    if t == "object":
        props = schema.get("properties")
        if not isinstance(props, dict):
            return {}
        req = set(schema.get("required", []))
        out: dict[str, Any] = {}
        for k, sub in props.items():
            if sub is False:
                continue
            if k not in req and rng.random() < 0.5:
                continue
            out[k] = _dummy_value_for_schema(sub, rng, depth=depth + 1)
        return out
    min_len = max(0, int(schema.get("minLength", 0)))
    max_len = schema.get("maxLength")
    max_len_int = int(max_len) if max_len is not None and int(max_len) >= 0 else None

    # L4: synthesize a value that actually satisfies a declared "pattern"/"format" constraint
    # instead of always emitting an opaque "rand_NNN" that schema validation rejects before ever
    # reaching EnvBackend.execute_tool(), which made RandomToolAgent/RepeatSpamAgent test JSON
    # Schema rejection rather than backend/verifier robustness on patterned tool arguments.
    fmt_val = _dummy_format_value(schema.get("format"), rng)
    if fmt_val is not None and (min_len <= len(fmt_val)) and (max_len_int is None or len(fmt_val) <= max_len_int):
        pattern = schema.get("pattern")
        if not pattern or re.search(pattern, fmt_val):
            return fmt_val

    pattern = schema.get("pattern")
    if pattern:
        pattern_val = _dummy_pattern_value(pattern, rng, min_len, max_len_int)
        if pattern_val is not None:
            return pattern_val

    val = f"rand_{rng.randint(100, 999)}"
    if len(val) < min_len:
        val = val + ("x" * (min_len - len(val)))
    if max_len_int is not None and len(val) > max_len_int:
        val = val[:max_len_int]
    return val


def _dummy_format_value(fmt: Any, rng: random.Random) -> str | None:
    """Synthesize a value satisfying a common JSON Schema string "format" keyword."""
    if not isinstance(fmt, str):
        return None
    n = rng.randint(1000, 9999)
    if fmt == "email":
        return f"user{n}@example.com"
    if fmt in ("uuid",):
        return str(uuid.UUID(int=rng.getrandbits(128)))
    if fmt == "date":
        return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if fmt in ("date-time", "datetime"):
        return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z"
    if fmt in ("uri", "url", "iri"):
        return f"https://example.com/resource/{n}"
    if fmt in ("ipv4",):
        return f"{rng.randint(1, 254)}.{rng.randint(0, 254)}.{rng.randint(0, 254)}.{rng.randint(1, 254)}"
    if fmt in ("hostname",):
        return f"host-{n}.example.com"
    return None


def _dummy_pattern_value(
    pattern: str, rng: random.Random, min_len: int, max_len: int | None
) -> str | None:
    """Best-effort synthesis of a value matching a declared regex "pattern" by trying a bounded
    set of realistic candidate shapes (common entity-ID / token / timestamp / email templates)
    against the compiled pattern, rather than hand-parsing arbitrary regex syntax."""
    try:
        compiled = re.compile(pattern)
    except re.error:
        return None

    def _fits(cand: str) -> bool:
        return len(cand) >= min_len and (max_len is None or len(cand) <= max_len) and bool(compiled.fullmatch(cand))

    for _ in range(50):
        n = rng.randint(0, 999999)
        hex8 = f"{n:08x}"
        candidates = [
            f"ACCT-{n % 10000:04d}",
            f"ID{n % 100000:05d}",
            f"{n % 1000000:06d}",
            f"tok_{hex8}",
            f"tx_{hex8}",
            f"tx-{hex8}",
            f"TX-{n % 10000:04d}",
            f"req_{hex8}",
            f"user{n}@example.com",
            f"2026-{(n % 12) + 1:02d}-{(n % 28) + 1:02d}",
            f"2026-{(n % 12) + 1:02d}-{(n % 28) + 1:02d}T00:00:00Z",
            str(uuid.UUID(int=rng.getrandbits(128))),
            hex8,
            "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(max(1, min(min_len or 8, 32)))),
            "".join(rng.choice(string.ascii_lowercase) for _ in range(max(1, min(min_len or 6, 32)))),
            "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(max(1, min(min_len or 8, 32)))),
            "".join(rng.choice(string.digits) for _ in range(max(1, min(min_len or 4, 32)))),
        ]
        for cand in candidates:
            if _fits(cand):
                return cand
    return None


def _dummy_args_for_schema(tool: ToolSpec, rng: random.Random) -> dict[str, Any]:
    props = tool.input_schema.get("properties", {})
    if not isinstance(props, dict):
        return {}
    required = set(tool.input_schema.get("required", []))
    args: dict[str, Any] = {}
    for name, schema in props.items():
        if schema is False:
            continue
        if name not in required and rng.random() < 0.5:
            continue
        args[name] = _dummy_value_for_schema(schema, rng, depth=0)
    return args
