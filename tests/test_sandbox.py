"""Direct pytest coverage for env_factory.core.sandbox (OS-level isolated subprocess/container
sandbox), previously only exercised through inline bash heredocs in .github/workflows/ci.yml's
protocol-smoke and harbor-docker jobs (L2). Covers SandboxWorker filesystem/network/subprocess
confinement, stdlib-import compatibility under Landlock, per-call CPU budgeting, zero FD leaks,
SandboxedEnvRunner's full EnvRunner contract, and SandboxedVerifier.
"""

from __future__ import annotations

import copy
import os
import socket
import sys

import pytest

from env_factory import (
    Action,
    EnvRunner,
    LedgerOpsPlugin,
    SandboxConfig,
    SandboxCrashError,
    SandboxResourceError,
    SandboxTimeoutError,
    SandboxWorker,
    SandboxedEnvRunner,
    SandboxedVerifier,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="SandboxWorker OS isolation is Linux-specific.")


def test_sandbox_worker_blocks_filesystem_network_and_subprocess_escapes() -> None:
    with SandboxWorker(SandboxConfig(timeout_s=5.0, memory_limit_mb=384, max_open_files=48, max_processes=0)) as w:
        for label, fn in [
            ("fs_read_etc_hosts", lambda: open("/etc/hosts", "r").read()),
            ("fs_write_outside_sandbox", lambda: open("/tmp/env_factory_sandbox_escape_test.txt", "w").write("x")),
            ("raw_socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
            ("subprocess_fork", lambda: __import__("subprocess").run(["/bin/true"])),
            ("ctypes_dlopen", lambda: __import__("ctypes").CDLL(None).open(b"/etc/hosts", 0)),
        ]:
            with pytest.raises((SandboxResourceError, SandboxCrashError), match=".*"):
                w.run_callable(fn)
        assert not os.path.exists("/tmp/env_factory_sandbox_escape_test.txt")


def test_sandbox_worker_memory_and_cpu_limits_enforced() -> None:
    with SandboxWorker(SandboxConfig(timeout_s=3.0, memory_limit_mb=384, cpu_time_limit_s=1)) as w:
        with pytest.raises((SandboxResourceError, SandboxCrashError)):
            w.run_callable(lambda: bytearray(550 * 1024 * 1024))
    with SandboxWorker(SandboxConfig(timeout_s=1.5, cpu_time_limit_s=1)) as w2:
        with pytest.raises((SandboxResourceError, SandboxTimeoutError)):
            w2.run_callable(lambda: sum(1 for _ in iter(int, 1)))


def test_sandbox_worker_clean_environment_hides_host_secrets() -> None:
    os.environ["CI_SECRET_SENTINEL_TEST_SANDBOX"] = "never-expose-me"
    try:
        with SandboxWorker(SandboxConfig(timeout_s=3.0)) as w:
            keys = w.run_callable(lambda: list(os.environ.keys()))
            assert "CI_SECRET_SENTINEL_TEST_SANDBOX" not in keys
    finally:
        del os.environ["CI_SECRET_SENTINEL_TEST_SANDBOX"]


def test_sandbox_worker_lazy_stdlib_imports_work_under_landlock() -> None:
    """C3: sqlite3/difflib and other lazy stdlib imports must not crash with PermissionError
    just because they were not pre-imported in the sandbox worker bootstrap script."""
    with SandboxWorker(SandboxConfig(timeout_s=5.0)) as w:
        info = w.isolation_info

        def _use_sqlite_and_difflib() -> tuple[str, float]:
            import difflib
            import sqlite3

            con = sqlite3.connect(":memory:")
            con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)")
            con.execute("INSERT INTO t (val) VALUES ('alpha')")
            row = con.execute("SELECT val FROM t").fetchone()[0]
            con.close()
            ratio = difflib.SequenceMatcher(None, "ledger_ops", "ledger_op").ratio()
            return row, round(ratio, 3)

        result = w.run_callable(_use_sqlite_and_difflib)
        assert result[0] == "alpha"
        assert result[1] > 0.9

        # sqlite3 still cannot escape the sandbox to read a real host file.
        with pytest.raises(SandboxResourceError):
            w.run_callable(lambda: __import__("sqlite3").connect("/etc/hosts"))

        if info.landlock_active:
            assert info.landlock_abi >= 1


def test_sandbox_worker_per_call_cpu_budget_survives_persistent_rollout() -> None:
    """C3: a persistent worker with a small cpu_time_limit_s must survive many cheap calls whose
    cumulative CPU time exceeds the limit, while a single call that itself exceeds the per-call
    budget is still killed."""

    def _burn_cpu(target_s: float) -> float:
        import resource

        r0 = resource.getrusage(resource.RUSAGE_SELF)
        start = r0.ru_utime + r0.ru_stime
        x = 0
        while True:
            for i in range(20000):
                x ^= i * 31
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            if (r1.ru_utime + r1.ru_stime) - start >= target_s:
                return (r1.ru_utime + r1.ru_stime) - start

    with SandboxWorker(SandboxConfig(timeout_s=5.0, cpu_time_limit_s=1)) as w:
        total = sum(w.run_callable(_burn_cpu, 0.2) for _ in range(6))
        assert total >= 1.1, f"Persistent worker died before cumulative CPU exceeded the limit (total={total})"
        with pytest.raises((SandboxResourceError, SandboxTimeoutError)):
            w.run_callable(lambda: sum(1 for _ in iter(int, 1)))


def test_sandbox_worker_zero_fd_leak_across_many_workers() -> None:
    fds_before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    for _ in range(5):
        with SandboxWorker(SandboxConfig(timeout_s=3.0)) as w:
            assert w.run_callable(lambda: 1 + 1) == 2
    if fds_before is not None:
        fds_after = len(os.listdir("/proc/self/fd"))
        assert fds_after == fds_before, f"FD leak across SandboxWorker lifecycle: {fds_before} -> {fds_after}"


def test_sandboxed_env_runner_full_env_runner_contract() -> None:
    plugin = LedgerOpsPlugin()
    ref = EnvRunner(plugin)
    ref.reset(42, difficulty=2)
    with SandboxedEnvRunner(plugin, config=SandboxConfig(timeout_s=5.0, cpu_time_limit_s=4)) as sr:
        assert sr.plugin is plugin
        assert sr.world_spec.domain == "ledger_ops"

        obs = sr.reset(42, difficulty=2, world=ref.current_world, task=ref.current_task)
        assert obs.step_index == 0
        assert sr.current_world == ref.current_world
        assert sr.current_task == ref.current_task
        assert not sr.is_done

        sr.step(sr.current_task.oracle_actions[0])
        assert len(sr.trace().steps) == 1

        with sr.clone() as cloned:
            assert cloned.state == sr.state
            assert cloned.trace().initial_visible_state == sr.trace().initial_visible_state
            assert len(cloned.trace().steps) == 1
            _, ver = cloned.replay(sr.current_task.oracle_actions[1:])
            assert ver.passed and ver.score == 1.0
        # Cloned runner's independent replay never advanced the original.
        assert len(sr.trace().steps) == 1

        snap = sr.snapshot()
        sr.restore(snap)


def test_sandboxed_env_runner_timeout_s_per_step() -> None:
    with SandboxedEnvRunner(LedgerOpsPlugin(), config=SandboxConfig(timeout_s=5.0, cpu_time_limit_s=4)) as sr:
        sr.reset(42, difficulty=1)
        with pytest.raises(SandboxTimeoutError):
            sr.step(Action(tool="list_accounts"), timeout_s=0.0001)


def test_sandboxed_verifier_runs_in_isolated_worker() -> None:
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=1, difficulty=1)
    initial_state = copy.deepcopy(runner.state)
    runner.replay(runner.current_task.oracle_actions)
    sandboxed_verifier = SandboxedVerifier(plugin.verifier(), config=SandboxConfig(timeout_s=5.0))
    result = sandboxed_verifier.verify(
        initial_state=initial_state,
        final_state=runner.state,
        trace=runner.trace().steps,
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert result.passed and result.score == 1.0


def test_sandbox_config_fail_if_unisolated_succeeds_when_isolation_available() -> None:
    """C3: fail_if_unisolated=True must not block startup when Landlock/network isolation is
    actually available (as it is on this Linux host), and the reported isolation_info must show
    Landlock engaged with at least ABI v1 and a working network-confinement layer."""
    cfg = SandboxConfig(enable_landlock=True, enable_network_namespace=True, fail_if_unisolated=True)
    with SandboxWorker(cfg) as w:
        info = w.isolation_info
        assert info.landlock_active, "Landlock did not engage even though fail_if_unisolated succeeded"
        assert info.landlock_abi >= 1
        assert info.network_namespace_active or info.landlock_net_active, (
            "Neither unshare netns nor Landlock ABI v4 TCP confinement engaged"
        )
        assert w.run_callable(lambda: 6 * 7) == 42

