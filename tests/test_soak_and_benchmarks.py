"""Extended episode, snapshot/restore, and OpenEnv session soak tests with tracemalloc, FD, and throughput checks."""

from __future__ import annotations

import gc
import os
import time
import tracemalloc

from fastapi.testclient import TestClient

from env_factory import Action, EnvRunner, LedgerOpsPlugin, create_openenv_app


def _open_fd_count() -> int:
    if os.path.isdir("/proc/self/fd"):
        return len(os.listdir("/proc/self/fd"))
    return 0


def test_extended_episode_and_snapshot_restore_soak_memory_fds_and_throughput() -> None:
    """Soak 600 episodes + 1,200 snapshots + 600 branch restores; verify bounded heap, FDs, and stable throughput."""
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)

    # Warm up caches and validators
    for i in range(30):
        runner.reset(seed=i, difficulty=(i % 5) + 1)
        runner.replay(runner.current_task.oracle_actions)

    gc.collect()
    fds_before = _open_fd_count()
    tracemalloc.start()
    snap_start = tracemalloc.take_snapshot()

    total_episodes = 600
    first_100_elapsed = 0.0
    last_100_start = 0.0
    t_all_start = time.perf_counter()

    for i in range(total_episodes):
        if i == total_episodes - 100:
            last_100_start = time.perf_counter()
        diff = (i % 5) + 1
        runner.reset(seed=i, difficulty=diff)
        oracle = runner.current_task.oracle_actions

        # Step 0, snapshot, branch into invalid call, snapshot again, restore to snap0, finish oracle
        runner.step(oracle[0])
        s0 = runner.snapshot()
        runner.step(Action(tool="unknown_branch_probe", arguments={}))
        _ = runner.snapshot()
        runner.restore(s0)
        _, ver = runner.replay(oracle[1:])
        assert ver.passed and ver.score == 1.0

        if i == 99:
            first_100_elapsed = time.perf_counter() - t_all_start

    total_elapsed = time.perf_counter() - t_all_start
    last_100_elapsed = time.perf_counter() - last_100_start

    gc.collect()
    snap_end = tracemalloc.take_snapshot()
    tracemalloc.stop()
    fds_after = _open_fd_count()

    net_diff_kb = sum(s.size_diff for s in snap_end.compare_to(snap_start, "lineno")) / 1024.0
    fd_delta = fds_after - fds_before
    eps_per_sec = total_episodes / total_elapsed

    assert net_diff_kb < 2048.0, f"Memory leak in episode+snapshot soak: +{net_diff_kb:.1f} KB"
    assert fd_delta <= 4, f"File descriptor leak detected: +{fd_delta} FDs ({fds_before} -> {fds_after})"
    assert last_100_elapsed < first_100_elapsed * 2.5 + 1.0, (
        f"Throughput degraded over soak: first100={first_100_elapsed:.2f}s vs last100={last_100_elapsed:.2f}s"
    )
    assert eps_per_sec > 5.0, f"Unexpectedly low throughput under tracemalloc: {eps_per_sec:.1f} ep/s"


def test_openenv_session_eviction_and_ghost_probe_soak_bounded_memory_and_fds() -> None:
    """Soak OpenEnv with 400 ephemeral sessions + 1,000 ghost probes under max_sessions=32."""
    plugin = LedgerOpsPlugin()
    app = create_openenv_app(plugin, max_sessions=32, session_ttl_seconds=60.0)
    client = TestClient(app)

    # Warm up
    for i in range(10):
        sid = client.post("/sessions").json()["session_id"]
        assert client.post("/reset", json={"seed": i, "difficulty": 1}, headers={"X-Session-Id": sid}).status_code == 200
        assert client.delete(f"/sessions/{sid}").status_code == 200

    gc.collect()
    fds_before = _open_fd_count()
    tracemalloc.start()
    snap_start = tracemalloc.take_snapshot()

    # 1. 400 ephemeral sessions churning through create/reset/step/delete. H5 made the server
    # fail closed (503) instead of silently evicting an active non-expired session at capacity,
    # so this soak explicitly deletes each session when done (the realistic lifecycle) rather
    # than relying on the old implicit-eviction behavior to make room.
    for i in range(400):
        sid = client.post("/sessions").json()["session_id"]
        hdr = {"X-Session-Id": sid}
        assert client.post("/reset", json={"seed": i, "difficulty": (i % 3) + 1}, headers=hdr).status_code == 200
        assert client.post("/step", json={"tool": "list_accounts", "arguments": {}}, headers=hdr).status_code == 200
        assert client.delete(f"/sessions/{sid}").status_code == 200
        if i % 50 == 0:
            assert client.get("/sessions").json()["active_sessions"] <= 32

    # 2. 1,000 unknown ghost session probes MUST NOT grow active_sessions or leak heap
    active_before_ghosts = client.get("/sessions").json()["active_sessions"]
    assert active_before_ghosts <= 32
    for g in range(1000):
        ghdr = {"X-Session-Id": f"ghost_soak_{g}"}
        r = client.get("/state", headers=ghdr)
        assert r.status_code == 404
    assert client.get("/sessions").json()["active_sessions"] == active_before_ghosts

    gc.collect()
    snap_end = tracemalloc.take_snapshot()
    tracemalloc.stop()
    fds_after = _open_fd_count()

    net_diff_kb = sum(s.size_diff for s in snap_end.compare_to(snap_start, "lineno")) / 1024.0
    fd_delta = fds_after - fds_before
    assert net_diff_kb < 4096.0, f"Memory leak in OpenEnv soak: +{net_diff_kb:.1f} KB"
    assert fd_delta <= 4, f"File descriptor leak in OpenEnv soak: +{fd_delta} FDs"
