"""Cross-process PYTHONHASHSEED determinism verification and exhaustive CLI fuzzing."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest


# ---------------------------------------------------------------------------
# 1. Cross-process determinism across distinct PYTHONHASHSEED values
# ---------------------------------------------------------------------------

_WORKER_SCRIPT = """
import json
from env_factory import EnvRunner, LedgerOpsPlugin
from env_factory.core.state import canonical_hash

tricky_hashes = {
    "set_str": canonical_hash({"alpha", "beta", "gamma", "delta", "epsilon"}),
    "frozenset_mixed": canonical_hash(frozenset({1, 2, 3, "a", "b", "c"})),
    "mixed_dict": canonical_hash({1: "one", True: "bool_t", "1": "str_1", 0.0: "z", "nested": {"x", "y"}}),
    "nonfinite": canonical_hash({"nan": float("nan"), "inf": float("inf"), "ninf": float("-inf"), "nz": -0.0}),
    "sentinel_escape": canonical_hash({"__tuple__": [1, 2], "__set__": [3, 4]}),
}

plugin = LedgerOpsPlugin()
runner = EnvRunner(plugin)
episodes = []
for diff in (1, 2, 3, 4, 5):
    for seed in (0, 17, 42, 999):
        obs = runner.reset(seed=seed, difficulty=diff)
        world = runner.current_world
        task = runner.current_task
        results, ver = runner.replay(task.oracle_actions)
        episodes.append({
            "diff": diff,
            "seed": seed,
            "task_id": task.task_id,
            "instruction": task.instruction,
            "world_hash": world.state_hash,
            "init_vis_hash": canonical_hash(obs.visible_state),
            "oracle_actions": [a.model_dump() for a in task.oracle_actions],
            "step_hashes": [r.info["state_hash"] for r in results],
            "final_hash": ver.state_hash_after,
            "passed": ver.passed,
            "score": ver.score,
            "checks": [(c.check_id, c.passed, c.score) for c in ver.checks],
        })

print(json.dumps({"tricky_hashes": tricky_hashes, "episodes": episodes}, sort_keys=True))
"""


def test_cross_process_determinism_across_six_pythonhashseeds() -> None:
    hash_seeds = ["0", "1", "42", "1337", "99999", "4294967295"]
    outputs: dict[str, str] = {}

    for hseed in hash_seeds:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hseed
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Worker failed for PYTHONHASHSEED={hseed}: {proc.stderr}"
        outputs[hseed] = proc.stdout.strip()

    baseline = outputs[hash_seeds[0]]
    parsed = json.loads(baseline)
    assert len(parsed["episodes"]) == 20
    assert all(ep["passed"] and ep["score"] == 1.0 for ep in parsed["episodes"])

    for hseed in hash_seeds[1:]:
        assert outputs[hseed] == baseline, (
            f"Cross-process determinism mismatch between PYTHONHASHSEED=0 and PYTHONHASHSEED={hseed}"
        )


# ---------------------------------------------------------------------------
# 2. Exhaustive CLI Subprocess Fuzzing (stdout/stderr JSON validity & exit codes)
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "env_factory", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_valid_commands_json_and_exit_codes() -> None:
    p_list = _run_cli("list")
    assert p_list.returncode == 0
    assert "ledger_ops" in json.loads(p_list.stdout)["domains"]

    for smoke_args in [
        ("smoke",),
        ("smoke", "ledger_ops", "--seed", "0", "--difficulty", "1"),
        ("smoke", "ledger_ops", "--seed", "-999", "--difficulty", "5"),
    ]:
        p = _run_cli(*smoke_args)
        assert p.returncode == 0, p.stderr
        data = json.loads(p.stdout)
        assert data["passed"] is True
        assert data["score"] == 1.0

    # Gate admit (no baseline & sweet-spot baseline)
    p_gate = _run_cli("gate", "ledger_ops", "--difficulty", "3")
    assert p_gate.returncode == 0, p_gate.stderr
    g_data = json.loads(p_gate.stdout)
    assert g_data["admitted"] is True
    assert g_data["decision"] == "ADMIT"

    p_sweet = _run_cli("gate", "ledger_ops", "--difficulty", "3", "--simulate-baseline-prob", "0.25")
    assert p_sweet.returncode == 0, p_sweet.stderr
    assert json.loads(p_sweet.stdout)["admitted"] is True

    # Gate non-admit decisions (trivial -> CALIBRATE_HARDER, too hard -> CALIBRATE_EASIER)
    p_triv = _run_cli("gate", "ledger_ops", "--difficulty", "3", "--simulate-baseline-prob", "0.99")
    assert p_triv.returncode == 2
    assert json.loads(p_triv.stdout)["decision"] == "CALIBRATE_HARDER"

    p_hard = _run_cli("gate", "ledger_ops", "--difficulty", "3", "--simulate-baseline-prob", "0.0")
    assert p_hard.returncode == 2
    assert json.loads(p_hard.stdout)["decision"] == "CALIBRATE_EASIER"


@pytest.mark.parametrize(
    ("cli_args", "expect_json_stderr"),
    [
        ((), False),
        (("nonexistent_subcmd",), False),
        (("smoke", "--unknown-flag"), False),
        (("smoke", "unknown_plugin"), True),
        (("gate", "unknown_plugin"), True),
        (("smoke", "ledger_ops", "--seed", "not_an_int"), False),
        (("smoke", "ledger_ops", "--difficulty", "0"), True),
        (("smoke", "ledger_ops", "--difficulty", "-3"), True),
        (("smoke", "ledger_ops", "--difficulty", "99"), True),
        (("gate", "ledger_ops", "--difficulty", "0"), True),
        (("gate", "ledger_ops", "--difficulty", "99"), True),
        (("gate", "ledger_ops", "--simulate-baseline-prob", "-0.1"), True),
        (("gate", "ledger_ops", "--simulate-baseline-prob", "1.5"), True),
        (("gate", "ledger_ops", "--simulate-baseline-prob", "nan"), True),
        (("gate", "ledger_ops", "--simulate-baseline-prob", "inf"), True),
        (("gate", "ledger_ops", "--simulate-baseline-prob=-inf"), True),
        (("gate", "ledger_ops", "--simulate-baseline-prob", "abc"), False),
    ],
)
def test_cli_invalid_inputs_return_exit_2_without_traceback(
    cli_args: tuple[str, ...], expect_json_stderr: bool
) -> None:
    proc = _run_cli(*cli_args)
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    if expect_json_stderr:
        err = json.loads(proc.stderr)
        assert "error" in err and isinstance(err["error"], str) and err["error"]


def test_cli_regression_readonly_dir_returns_config_error_without_traceback(tmp_path: Path) -> None:
    """env-factory regression init into a read-only parent must emit JSON error, never a raw traceback."""
    import stat

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses POSIX read-only directory permissions")

    ro_dir = tmp_path / "readonly_parent"
    ro_dir.mkdir()
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
    try:
        proc = _run_cli("regression", "init", str(ro_dir / "suite"), "--plugin", "ledger_ops")
        assert proc.returncode == 4
        assert "Traceback" not in proc.stderr
        err = json.loads(proc.stderr)
        assert "error" in err and isinstance(err["error"], str) and err["error"]
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)
