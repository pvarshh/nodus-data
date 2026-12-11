"""Export any VerticalPlugin task instance into a self-contained Harbor / Terminal-Bench task bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.state import canonical_hash

_SAFE_TASK_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def export_harbor_bundle(
    plugin: VerticalPlugin,
    output_dir: str | Path,
    *,
    seed: int,
    difficulty: int = 1,
) -> Path:
    """Write a Harbor-format task directory (task.toml, instruction.md, environment/, solution/, tests/)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if isinstance(difficulty, bool) or not isinstance(difficulty, int):
        raise TypeError(f"difficulty must be an int, got {type(difficulty).__name__}")

    runner = EnvRunner(plugin)
    obs = runner.reset(seed, difficulty=difficulty)
    spec = runner.world_spec
    world = runner.current_world
    task = runner.current_task

    if not _SAFE_TASK_ID_RE.match(task.task_id) or ".." in task.task_id:
        raise ValueError(f"Unsafe task_id for filesystem export: {task.task_id!r}")

    base = Path(output_dir).resolve()
    root = (base / task.task_id).resolve()
    if root.parent != base:
        raise ValueError(f"Resolved bundle path escapes output_dir: {root}")

    (root / "environment").mkdir(parents=True, exist_ok=True)
    (root / "solution").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    effective_max_steps = min(task.max_steps, spec.max_steps)
    task_toml = (
        'version = "1.0"\n\n'
        "[metadata]\n"
        f"task_id = {json.dumps(task.task_id)}\n"
        f"domain = {json.dumps(spec.domain)}\n"
        f"seed = {int(seed)}\n"
        f"difficulty = {int(difficulty)}\n"
        f"max_steps = {int(effective_max_steps)}\n"
        f"state_hash = {json.dumps(canonical_hash(world.initial_state))}\n"
    )
    (root / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction_md = (
        f"# {task.task_id}\n\n"
        f"{obs.message}\n\n"
        "## Visible Initial State\n\n"
        "```json\n"
        f"{json.dumps(obs.visible_state, indent=2, sort_keys=True, allow_nan=False)}\n"
        "```\n"
    )
    (root / "instruction.md").write_text(instruction_md, encoding="utf-8")

    (root / "environment" / "initial_state.json").write_text(
        json.dumps(world.initial_state, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    (root / "environment" / "world_spec.json").write_text(
        json.dumps(spec.model_dump(), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    (root / "solution" / "oracle.json").write_text(
        json.dumps([a.model_dump() for a in task.oracle_actions], indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    verify_py = '''"""Harbor deterministic verification entrypoint for exported EnvFactory task."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {token}")


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: verify.py <final_state.json>", file=sys.stderr)
        return 2

    tests_dir = Path(__file__).parent
    expected_path = tests_dir / "expected_state_patch.json"
    initial_path = tests_dir.parent / "environment" / "initial_state.json"
    actual_path = Path(sys.argv[1])

    try:
        expected = json.loads(
            expected_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite,
        )
        actual = json.loads(
            actual_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite,
        )
        initial = (
            json.loads(
                initial_path.read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite,
            )
            if initial_path.exists()
            else None
        )
    except Exception as exc:
        print(f"FAILED: could not load JSON: {exc}", file=sys.stderr)
        return 1

    if not isinstance(expected, dict) or not expected:
        print("FAILED: expected_state_patch.json must be a non-empty JSON object.", file=sys.stderr)
        return 1
    if not isinstance(actual, dict):
        print("FAILED: actual state must be a JSON object.", file=sys.stderr)
        return 1

    if initial is not None and _strict_equal(initial, actual):
        print("FAILED: final state is unchanged from initial_state.json.", file=sys.stderr)
        return 1

    for dotted, val in expected.items():
        if not isinstance(dotted, str) or not dotted:
            print(f"FAILED: invalid path key {dotted!r}", file=sys.stderr)
            return 1
        cur: Any = actual
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                print(f"FAILED: missing path {dotted!r}", file=sys.stderr)
                return 1
            cur = cur[part]
        if not _strict_equal(cur, val):
            print(f"FAILED: {dotted}: expected {val!r}, got {cur!r}", file=sys.stderr)
            return 1

    print("VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    (root / "tests" / "verify.py").write_text(verify_py, encoding="utf-8")
    (root / "tests" / "expected_state_patch.json").write_text(
        json.dumps(task.expected_state_patch, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    test_sh = r"""#!/usr/bin/env bash
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL_STATE="${1:-${HARBOR_FINAL_STATE:-/workspace/final_state.json}}"
REWARD_DIR="${HARBOR_REWARD_DIR:-/logs/verifier}"
mkdir -p "$REWARD_DIR" 2>/dev/null || true
if python3 "$SCRIPT_DIR/verify.py" "$FINAL_STATE"; then
  if [ -w "$REWARD_DIR" ]; then
    printf '{"reward": 1.0}\n' > "$REWARD_DIR/reward.json"
    printf '1.0\n' > "$REWARD_DIR/reward.txt"
  fi
  exit 0
else
  rc=$?
  if [ -w "$REWARD_DIR" ]; then
    printf '{"reward": 0.0}\n' > "$REWARD_DIR/reward.json"
    printf '0.0\n' > "$REWARD_DIR/reward.txt"
  fi
  exit "$rc"
fi
"""
    test_sh_path = root / "tests" / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)
    return root
