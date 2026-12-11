"""Export any VerticalPlugin task instance into a self-contained Harbor / Terminal-Bench task bundle."""

from __future__ import annotations

import json
from pathlib import Path

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner


def export_harbor_bundle(
    plugin: VerticalPlugin,
    output_dir: str | Path,
    *,
    seed: int,
    difficulty: int = 1,
) -> Path:
    """Write a Harbor-format task directory (task.toml, instruction.md, environment/, solution/, tests/)."""
    runner = EnvRunner(plugin)
    obs = runner.reset(seed, difficulty=difficulty)
    spec = runner.world_spec
    world = runner.current_world
    task = runner.current_task

    root = Path(output_dir) / task.task_id
    (root / "environment").mkdir(parents=True, exist_ok=True)
    (root / "solution").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    task_toml = (
        'version = "1.0"\n\n'
        "[metadata]\n"
        f'task_id = "{task.task_id}"\n'
        f'domain = "{spec.domain}"\n'
        f"seed = {seed}\n"
        f"difficulty = {difficulty}\n"
        f"max_steps = {task.max_steps}\n"
        f'state_hash = "{world.state_hash}"\n'
    )
    (root / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction_md = (
        f"# {task.task_id}\n\n"
        f"{obs.message}\n\n"
        "## Visible Initial State\n\n"
        "```json\n"
        f"{json.dumps(obs.visible_state, indent=2, sort_keys=True)}\n"
        "```\n"
    )
    (root / "instruction.md").write_text(instruction_md, encoding="utf-8")

    (root / "environment" / "initial_state.json").write_text(
        json.dumps(world.initial_state, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (root / "environment" / "world_spec.json").write_text(
        json.dumps(spec.model_dump(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (root / "solution" / "oracle.json").write_text(
        json.dumps([a.model_dump() for a in task.oracle_actions], indent=2, sort_keys=True),
        encoding="utf-8",
    )

    verify_py = (
        '"""Harbor deterministic verification entrypoint for exported EnvFactory task."""\n'
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "def main() -> int:\n"
        '    expected_path = Path(__file__).parent / "expected_state_patch.json"\n'
        "    actual_path = Path(sys.argv[1])\n"
        "    expected = json.loads(expected_path.read_text())\n"
        "    actual = json.loads(actual_path.read_text())\n"
        "    for dotted, val in expected.items():\n"
        "        cur = actual\n"
        '        for part in dotted.split("."):\n'
        "            cur = cur[part]\n"
        "        assert cur == val, f'{dotted}: expected {val!r}, got {cur!r}'\n"
        '    print("VERIFIED")\n'
        "    return 0\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n"
    )
    (root / "tests" / "verify.py").write_text(verify_py, encoding="utf-8")
    (root / "tests" / "expected_state_patch.json").write_text(
        json.dumps(task.expected_state_patch, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return root
