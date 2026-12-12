"""Adapters for SkyRL (BaseTextEnv), Prime Intellect Verifiers, and veRL / TRL GRPO trainers."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Sequence

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, EpisodeTrace


_OPEN_TAG_RE = re.compile(r"<tool_call>")
_CLOSE_TAG_RE = re.compile(r"</tool_call>")
_MAX_ACTION_CHARS = 262_144


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is disallowed in tool actions.")


def _extract_single_tool_call_json(
    action_text: str,
    *,
    max_action_chars: int = _MAX_ACTION_CHARS,
) -> str:
    """Extract exactly one JSON object from raw JSON or a single <tool_call>...</tool_call> block.

    Rejects non-strings, oversized payloads, stray leading/trailing closing tags, unclosed tags,
    multiple <tool_call> blocks, or non-finite JSON tokens. Handles nested JSON strings that
    may themselves contain '</tool_call>'.
    """
    if not isinstance(action_text, str):
        raise ValueError(f"Action text must be a str, got {type(action_text).__name__}.")
    if len(action_text) > max_action_chars:
        raise ValueError(f"Action text exceeds max length of {max_action_chars} characters.")

    text = action_text.strip()
    if not text:
        raise ValueError("Empty action text.")

    open_matches = list(_OPEN_TAG_RE.finditer(text))
    if not open_matches:
        if _CLOSE_TAG_RE.search(text):
            raise ValueError("Unexpected closing </tool_call> tag without opening <tool_call>.")
        return text

    prefix_before_open = text[: open_matches[0].start()]
    if _CLOSE_TAG_RE.search(prefix_before_open):
        raise ValueError("Unexpected closing </tool_call> tag before opening <tool_call>.")

    # Parse JSON starting right after the first <tool_call>, using JSONDecoder.raw_decode so
    # string literals containing '</tool_call>' do not truncate parsing prematurely.
    decoder = json.JSONDecoder(parse_constant=_reject_nonfinite_json)
    start_after_open = open_matches[0].end()
    ws_offset = len(text[start_after_open:]) - len(text[start_after_open:].lstrip())
    json_start = start_after_open + ws_offset
    if json_start >= len(text) or text[json_start] != "{":
        raise ValueError("Expected a JSON object inside <tool_call>...</tool_call>.")

    try:
        _, json_end = decoder.raw_decode(text, json_start)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON inside <tool_call>: {exc.msg}") from exc

    rest = text[json_end:].lstrip()
    if not rest.startswith("</tool_call>"):
        raise ValueError("Expected closing </tool_call> immediately after JSON object.")

    after_close = rest[len("</tool_call>") :]
    if _OPEN_TAG_RE.search(after_close) or _CLOSE_TAG_RE.search(after_close):
        raise ValueError("Multiple <tool_call> blocks found; emit exactly one tool call per turn.")

    return text[json_start:json_end]


def parse_text_action(action_text: str) -> Action:
    """Parse an LLM text output containing raw JSON or <tool_call>{...}</tool_call> into an Action."""
    json_blob = _extract_single_tool_call_json(action_text)
    try:
        data = json.loads(json_blob, parse_constant=_reject_nonfinite_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON action: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Tool call JSON must be an object, got {type(data).__name__}.")

    if "name" in data and "tool" not in data:
        args = data.get("arguments", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("Tool 'arguments' must be a JSON object.")
        is_term = (
            data["is_terminal"]
            if "is_terminal" in data
            else data["name"] == "submit"
        )
        data = {
            "tool": data["name"],
            "arguments": args,
            "thought": data.get("thought"),
            "is_terminal": is_term,
        }
    else:
        args = data.get("arguments", {})
        if args is None:
            data = {**data, "arguments": {}}
        elif not isinstance(args, dict):
            raise ValueError("Tool 'arguments' must be a JSON object.")
        if data.get("tool") == "submit" and "is_terminal" not in data:
            data = {**data, "is_terminal": True}

    return Action.model_validate(data)


try:
    from skyrl_gym.envs.base_text_env import BaseTextEnv as _SkyRLBaseTextEnv
except ImportError:  # pragma: no cover - optional upstream skyrl-gym dependency
    _SkyRLBaseTextEnv = object  # type: ignore[misc,assignment]


class SkyRLTextEnvAdapter(_SkyRLBaseTextEnv):  # type: ignore[misc]
    """SkyRL BaseTextEnv-compatible text-in/text-out multi-turn environment wrapper.

    Inherits from ``skyrl_gym.envs.base_text_env.BaseTextEnv`` when ``skyrl-gym`` is
    installed so ``skyrl_gym.register`` / ``skyrl_gym.make`` accept it natively.
    Supports both ``init(seed=..., difficulty=...)`` and SkyRL's
    ``init(prompt: ConversationType)`` calling conventions.
    """

    def __init__(
        self,
        plugin: VerticalPlugin,
        *,
        default_seed: int = 0,
        default_difficulty: int | None = None,
    ) -> None:
        if _SkyRLBaseTextEnv is not object:
            super().__init__()
        self._runner = EnvRunner(plugin)
        min_d, max_d = plugin.world_spec().difficulty_range
        resolved_diff = min_d if default_difficulty is None else default_difficulty
        if isinstance(default_seed, bool) or not isinstance(default_seed, int):
            raise TypeError(f"default_seed must be an int, got {type(default_seed).__name__}")
        if isinstance(resolved_diff, bool) or not isinstance(resolved_diff, int):
            raise TypeError(f"default_difficulty must be an int or None, got {type(resolved_diff).__name__}")
        if not (min_d <= resolved_diff <= max_d):
            raise ValueError(
                f"default_difficulty={resolved_diff} out of WorldSpec range [{min_d}, {max_d}]"
            )
        self._default_seed = default_seed
        self._default_difficulty = resolved_diff
        self.turns = 0
        self.max_turns = plugin.world_spec().max_steps
        self._initialized = False
        self._done = False

    def init(
        self,
        seed: int | list[dict[str, str]] | None = None,
        difficulty: int | None = None,
        *,
        prompt: list[dict[str, str]] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        if isinstance(seed, list):
            # Standard SkyRL BaseTextEnv.init(prompt: ConversationType) invocation.
            prompt = seed
            resolved_seed = self._default_seed
        elif seed is None:
            resolved_seed = self._default_seed
        else:
            resolved_seed = seed
        resolved_difficulty = self._default_difficulty if difficulty is None else difficulty
        obs = self._runner.reset(resolved_seed, difficulty=resolved_difficulty)
        self.turns = 0
        self.max_turns = min(self._runner.current_task.max_steps, self._runner.world_spec.max_steps)
        self._initialized = True
        self._done = False
        tools_json = json.dumps(
            [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                }
                for t in self._runner.world_spec.tools
            ],
            sort_keys=True,
            allow_nan=False,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    f"Domain: {self._runner.world_spec.domain}. "
                    f"Respond with a JSON tool call inside <tool_call>...</tool_call> "
                    f"or {{\"tool\": \"submit\", \"is_terminal\": true}} when done. "
                    f"Available tools: {tools_json}"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"instruction": obs.message, "visible_state": obs.visible_state},
                    sort_keys=True,
                    default=str,
                    allow_nan=False,
                ),
            },
        ]
        if prompt:
            # Preserve any caller-supplied SkyRL prompt turns while prepending domain/task context.
            extra_turns = [
                dict(m)
                for m in prompt
                if isinstance(m, dict) and "role" in m and "content" in m
            ]
            messages = list(messages) + extra_turns
        meta = {
            "task_id": self._runner.current_task.task_id,
            "seed": resolved_seed,
            "difficulty": resolved_difficulty,
        }
        return messages, meta

    def step(self, action_text: str) -> dict[str, Any]:
        if not self._initialized:
            raise RuntimeError("SkyRLTextEnvAdapter.init() must be called before step().")
        if self._done:
            raise RuntimeError("Episode is already done; call init() to start a new episode.")

        self.turns += 1
        try:
            action = parse_text_action(action_text)
        except Exception as exc:
            # Surface malformed model output cleanly as an observation so RL learns format compliance.
            done = self.turns >= self.max_turns
            self._done = done
            reward = 0.0
            meta: dict[str, Any] = {"parse_error": str(exc), "turns": self.turns}
            if done:
                ver = self._runner.verify()
                reward = float(ver.score if ver.passed else 0.0)
                meta["verification"] = ver.model_dump()
                meta["truncated_by_max_turns"] = True
            return {
                "observations": [
                    {"role": "user", "content": json.dumps({"ok": False, "parse_error": str(exc)})}
                ],
                "reward": reward,
                "done": done,
                "metadata": meta,
                "postprocessed_action": None,
            }

        res = self._runner.step(action)
        done = bool(res.terminated or res.truncated or self.turns >= self.max_turns)
        reward = float(res.reward)
        meta = dict(res.info)
        meta["turns"] = self.turns

        # If max_turns was reached due to earlier parse-error turns, run verification once cleanly.
        if done and not (res.terminated or res.truncated):
            ver = self._runner.verify()
            reward = float(ver.score if ver.passed else 0.0)
            meta["verification"] = ver.model_dump()
            meta["truncated_by_max_turns"] = True

        self._done = done
        obs_payload = {
            "message": res.observation.message,
            "tool_result": res.observation.tool_result,
            "visible_state": res.observation.visible_state,
            "error": res.observation.error,
        }
        return {
            "observations": [
                {
                    "role": "user",
                    "content": json.dumps(obs_payload, sort_keys=True, default=str, allow_nan=False),
                }
            ],
            "reward": reward,
            "done": done,
            "metadata": meta,
            "postprocessed_action": None,
        }

    def close(self) -> None:
        return None

    def get_metrics(self) -> dict[str, Any]:
        if not self._initialized:
            raise RuntimeError("SkyRLTextEnvAdapter.init() must be called before get_metrics().")
        ver = self._runner.verify()
        return {
            "turns": self.turns,
            "passed": float(ver.passed),
            "score": float(ver.score),
            "num_checks": len(ver.checks),
        }

    @staticmethod
    def aggregate_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
        if not metrics:
            return {}
        buckets: dict[str, list[float]] = {}
        for row in metrics:
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    buckets.setdefault(k, []).append(float(v))
        return {k: sum(vals) / len(vals) for k, vals in buckets.items() if vals}


class PrimeVerifiersAdapter:
    """Prime Intellect Verifiers (v1 Taskset + Rubric) compatibility adapter."""

    def __init__(self, plugin: VerticalPlugin) -> None:
        self._plugin = plugin

    def export_taskset_rows(
        self,
        seeds: Sequence[int],
        *,
        difficulty: int = 1,
    ) -> list[dict[str, Any]]:
        """Export serializable TaskData rows matching Verifiers v1 Taskset conventions."""
        rows: list[dict[str, Any]] = []
        spec = self._plugin.world_spec()
        for seed in seeds:
            runner = EnvRunner(self._plugin)
            obs = runner.reset(seed, difficulty=difficulty)
            task = runner.current_task
            rows.append(
                {
                    "id": task.task_id,
                    "name": f"{spec.domain}/{task.task_id}",
                    "description": spec.description,
                    "task_id": task.task_id,
                    "domain": spec.domain,
                    "seed": seed,
                    "difficulty": difficulty,
                    "prompt": [
                        {"role": "user", "content": obs.message},
                    ],
                    "visible_state": obs.visible_state,
                    "tools": [t.model_dump(mode="json") for t in spec.tools],
                    "max_steps": min(task.max_steps, spec.max_steps),
                    "tags": list(task.tags),
                }
            )
        return rows

    def rubric_score(self, runner: EnvRunner) -> tuple[float, dict[str, float]]:
        """Deterministic rubric scorer returning scalar reward and per-check metrics."""
        ver = runner.verify()
        metrics = {f"check/{c.check_id}": c.score for c in ver.checks}
        metrics["passed"] = 1.0 if ver.passed else 0.0
        reward = ver.score if ver.passed else 0.0
        return reward, metrics


class GRPOBatchExporter:
    """Export EpisodeTrace rollouts into veRL / TRL GRPO training groups with group-normalized advantages."""

    @staticmethod
    def trace_to_messages(trace: EpisodeTrace) -> list[dict[str, Any]]:
        """Reconstruct the full train/inference-matching prompt for one rollout (H6): the system
        message carries the exact tool JSON schemas the policy needed to act, the first user turn
        carries the pre-step-0 visible_state (not just the bare instruction string), each
        assistant turn preserves the model's chain-of-thought (action.thought), and each tool
        response turn includes the post-step visible_state update - closing the information gap
        that silently trained/scored policies on trajectories missing the exact state and tool
        schemas they acted on.
        """
        messages: list[dict[str, Any]] = []
        if trace.tools:
            tool_schema_json = json.dumps(
                [
                    {"name": t.name, "description": t.description, "parameters": t.input_schema}
                    for t in trace.tools
                ],
                sort_keys=True,
                default=str,
                allow_nan=False,
            )
            messages.append(
                {
                    "role": "system",
                    "content": f"Available tools: {tool_schema_json}",
                }
            )
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "instruction": trace.instruction,
                        "visible_state": trace.initial_visible_state,
                    },
                    sort_keys=True,
                    default=str,
                    allow_nan=False,
                ),
            }
        )
        for step in trace.steps:
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "tool": step.action.tool,
                            "arguments": step.action.arguments,
                            "is_terminal": step.action.is_terminal,
                            "thought": step.action.thought,
                        },
                        sort_keys=True,
                        default=str,
                        allow_nan=False,
                    ),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "name": step.action.tool,
                    "content": json.dumps(
                        {
                            "tool_result": step.observation.tool_result,
                            "error": step.tool_error,
                            "visible_state": step.observation.visible_state,
                        },
                        sort_keys=True,
                        default=str,
                        allow_nan=False,
                    ),
                }
            )
        return messages

    @classmethod
    def build_grpo_group(
        cls,
        traces: Sequence[EpisodeTrace],
        *,
        eps: float = 1e-8,
    ) -> dict[str, Any]:
        """Convert a group of K rollouts for the same prompt into a GRPO-ready batch dict."""
        if not traces:
            raise ValueError("traces must be non-empty")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError(f"eps must be a finite float >= 0, got {type(eps).__name__}")
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"eps={eps} must be finite and >= 0")

        ref_domain = traces[0].domain
        ref_task_id = traces[0].task_id
        ref_instruction = traces[0].instruction
        for t in traces[1:]:
            if t.domain != ref_domain or t.task_id != ref_task_id or t.instruction != ref_instruction:
                raise ValueError(
                    f"All traces in a GRPO group must share (domain, task_id, instruction); "
                    f"expected ({ref_domain!r}, {ref_task_id!r}), got ({t.domain!r}, {t.task_id!r})."
                )

        rewards = [
            float(t.verification.score if (t.verification and t.verification.passed) else 0.0)
            for t in traces
        ]
        if any(not math.isfinite(r) for r in rewards):
            raise ValueError("All rollout rewards must be finite.")

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(max(0.0, var_r))
        has_signal = std_r > 1e-9

        samples = []
        for trace, r in zip(traces, rewards):
            adv = (r - mean_r) / (std_r + eps) if has_signal else 0.0
            samples.append(
                {
                    "task_id": trace.task_id,
                    "seed": trace.seed,
                    "difficulty": trace.difficulty,
                    "messages": cls.trace_to_messages(trace),
                    "reward": r,
                    "advantage": round(adv, 6),
                    "passed": bool(trace.verification and trace.verification.passed),
                    "step_count": len(trace.steps),
                }
            )

        return {
            "domain": ref_domain,
            "task_id": ref_task_id,
            "group_size": len(traces),
            "mean_reward": round(mean_r, 6),
            "std_reward": round(std_r, 6),
            "has_grpo_signal": has_signal,
            "samples": samples,
        }
