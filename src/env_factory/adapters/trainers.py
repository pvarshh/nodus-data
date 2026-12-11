"""Adapters for SkyRL (BaseTextEnv), Prime Intellect Verifiers, and veRL / TRL GRPO trainers."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Sequence

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action, EpisodeTrace


_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_text_action(action_text: str) -> Action:
    """Parse an LLM text output containing raw JSON or <tool_call>{...}</tool_call> into an Action."""
    text = action_text.strip()
    match = _TOOL_TAG_RE.search(text)
    json_blob = match.group(1) if match else text
    data = json.loads(json_blob)
    if "name" in data and "tool" not in data:
        data = {
            "tool": data["name"],
            "arguments": data.get("arguments", {}),
            "is_terminal": data.get("name") == "submit" or bool(data.get("is_terminal", False)),
        }
    return Action.model_validate(data)


class SkyRLTextEnvAdapter:
    """SkyRL BaseTextEnv-compatible text-in/text-out multi-turn environment wrapper.

    Matches SkyRL's `init()`, `step(action: str) -> BaseTextEnvStepOutput`, `close()`, `get_metrics()`.
    """

    def __init__(self, plugin: VerticalPlugin) -> None:
        self._runner = EnvRunner(plugin)
        self.turns = 0
        self.max_turns = plugin.world_spec().max_steps

    def init(self, seed: int = 0, difficulty: int = 1) -> tuple[list[dict[str, str]], dict[str, Any]]:
        obs = self._runner.reset(seed, difficulty=difficulty)
        self.turns = 0
        self.max_turns = min(self._runner.current_task.max_steps, self._runner.world_spec.max_steps)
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
                ),
            },
        ]
        meta = {
            "task_id": self._runner.current_task.task_id,
            "seed": seed,
            "difficulty": difficulty,
        }
        return messages, meta

    def step(self, action_text: str) -> dict[str, Any]:
        self.turns += 1
        try:
            action = parse_text_action(action_text)
        except Exception as exc:
            # Surface malformed model output cleanly as an observation so RL learns format compliance.
            return {
                "observations": [
                    {"role": "user", "content": json.dumps({"ok": False, "parse_error": str(exc)})}
                ],
                "reward": 0.0,
                "done": self.turns >= self.max_turns,
                "metadata": {"parse_error": str(exc), "turns": self.turns},
            }

        res = self._runner.step(action)
        obs_payload = {
            "message": res.observation.message,
            "tool_result": res.observation.tool_result,
            "visible_state": res.observation.visible_state,
            "error": res.observation.error,
        }
        return {
            "observations": [{"role": "user", "content": json.dumps(obs_payload, sort_keys=True)}],
            "reward": float(res.reward),
            "done": bool(res.terminated or res.truncated),
            "metadata": dict(res.info),
        }

    def close(self) -> None:
        return None

    def get_metrics(self) -> dict[str, Any]:
        ver = self._runner.verify()
        return {
            "turns": self.turns,
            "passed": float(ver.passed),
            "score": float(ver.score),
            "num_checks": len(ver.checks),
        }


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
                    "task_id": task.task_id,
                    "domain": spec.domain,
                    "seed": seed,
                    "difficulty": difficulty,
                    "prompt": [
                        {"role": "user", "content": obs.message},
                    ],
                    "visible_state": obs.visible_state,
                    "tools": [t.model_dump() for t in spec.tools],
                    "max_steps": task.max_steps,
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
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": trace.instruction},
        ]
        for step in trace.steps:
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "tool": step.action.tool,
                            "arguments": step.action.arguments,
                            "is_terminal": step.action.is_terminal,
                        },
                        sort_keys=True,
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
                        },
                        sort_keys=True,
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

        rewards = [
            float(t.verification.score if (t.verification and t.verification.passed) else 0.0)
            for t in traces
        ]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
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
            "domain": traces[0].domain,
            "task_id": traces[0].task_id,
            "group_size": len(traces),
            "mean_reward": round(mean_r, 6),
            "std_reward": round(std_r, 6),
            "has_grpo_signal": has_signal,
            "samples": samples,
        }
