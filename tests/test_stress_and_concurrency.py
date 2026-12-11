"""High-volume multi-seed fuzzing, concurrency, and memory/throughput stress tests."""

from __future__ import annotations

import gc
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from env_factory import Action, EnvRunner, LedgerOpsPlugin, create_openenv_app
from env_factory.core.state import canonical_hash, strict_equal
from env_factory.quality_gate.probes import NoOpAgent, ShortcutProbeAgent


def test_high_volume_multi_seed_fuzzing_all_difficulties() -> None:
    """Fuzz 1,000 episodes (200 seeds x 5 difficulties) for determinism, solvability, leakage, and shortcuts."""
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner_check = EnvRunner(plugin)

    seeds_per_diff = 200
    total_episodes = 0

    for diff in range(1, 6):
        for seed in range(seeds_per_diff):
            obs = runner.reset(seed=seed, difficulty=diff)
            world = runner.current_world
            task = runner.current_task

            # Hash integrity
            assert world.state_hash == canonical_hash(world.initial_state)

            # Information barrier on initial observation
            for tok in task.forbidden_leak_tokens:
                assert tok not in obs.message
                assert tok not in str(obs.visible_state)

            # Oracle 100% pass rate & determinism
            _, ver = runner.replay(task.oracle_actions)
            assert ver.passed and ver.score == 1.0, (
                f"Oracle failed at diff={diff}, seed={seed}: {ver.summary}"
            )
            total_episodes += 1

            # Verify replay determinism + shortcut blocking on every 20th seed (50 seeds total)
            if seed % 20 == 0:
                obs2 = runner_check.reset(seed=seed, difficulty=diff)
                assert strict_equal(obs.visible_state, obs2.visible_state)
                _, ver2 = runner_check.replay(runner_check.current_task.oracle_actions)
                assert ver == ver2
                assert runner.state == runner_check.state

                # NoOp must fail with 0.0
                runner_check.reset(seed=seed, difficulty=diff)
                t_noop = NoOpAgent().run_episode(runner_check)
                assert t_noop.verification is not None
                assert not t_noop.verification.passed and t_noop.verification.score == 0.0

                # Every shortcut probe must fail with 0.0
                for probe_name in task.shortcut_probes:
                    runner_check.reset(seed=seed, difficulty=diff)
                    t_sc = ShortcutProbeAgent(probe_name).run_episode(runner_check)
                    assert t_sc.verification is not None
                    assert not t_sc.verification.passed and t_sc.verification.score == 0.0

    assert total_episodes == 1000


def test_concurrent_env_runners_no_cross_thread_bleed() -> None:
    plugin = LedgerOpsPlugin()

    def _worker(idx: int) -> tuple[int, str]:
        seed = 500 + idx
        diff = (idx % 5) + 1
        r = EnvRunner(plugin)
        r.reset(seed=seed, difficulty=diff)
        _, ver = r.replay(r.current_task.oracle_actions)
        assert ver.passed and ver.score == 1.0
        return seed, ver.state_hash_after

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_worker, range(60)))

    # Re-verify every hash sequentially to prove zero cross-thread corruption
    for idx, (seed, actual_hash) in enumerate(results):
        diff = (idx % 5) + 1
        r = EnvRunner(plugin)
        r.reset(seed=seed, difficulty=diff)
        _, ver = r.replay(r.current_task.oracle_actions)
        assert ver.state_hash_after == actual_hash


def test_openenv_concurrent_multi_session_and_same_session_locking() -> None:
    plugin = LedgerOpsPlugin()
    app = create_openenv_app(plugin)
    client = TestClient(app)

    # 1. 30 concurrent isolated sessions running interleaved reset/step/snapshot/restore/verify
    def _isolated_session(idx: int) -> None:
        seed = 1000 + idx
        diff = (idx % 5) + 1
        sid = client.post("/sessions").json()["session_id"]
        hdr = {"X-Session-Id": sid}

        r_reset = client.post("/reset", json={"seed": seed, "difficulty": diff}, headers=hdr)
        assert r_reset.status_code == 200
        assert r_reset.json()["observation"]["metadata"]["session_id"] == sid

        ref = EnvRunner(plugin)
        ref.reset(seed=seed, difficulty=diff)
        oracle = ref.current_task.oracle_actions

        # Execute first step, snapshot, take wrong step, restore, finish oracle
        assert client.post("/step", json=oracle[0].model_dump(), headers=hdr).status_code == 200
        snap = client.post("/snapshot", headers=hdr).json()
        assert client.post("/step", json={"tool": "bogus_tool", "arguments": {}}, headers=hdr).status_code == 200
        assert client.post("/restore", json=snap, headers=hdr).status_code == 200

        for act in oracle[1:]:
            sr = client.post("/step", json=act.model_dump(), headers=hdr)
            assert sr.status_code == 200

        vr = client.post("/verify", headers=hdr)
        assert vr.status_code == 200
        assert vr.json()["passed"] is True
        assert vr.json()["score"] == 1.0
        assert client.delete(f"/sessions/{sid}").status_code == 200

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(_isolated_session, range(30)))

    # 2. Concurrent hammer on the SAME session verifies per-session RLock prevents race crashes (no 500s)
    shared_sid = client.post("/sessions").json()["session_id"]
    shared_hdr = {"X-Session-Id": shared_sid}
    assert client.post("/reset", json={"seed": 1, "difficulty": 1}, headers=shared_hdr).status_code == 200

    def _hammer_same_session(i: int) -> int:
        if i % 5 == 0:
            resp = client.post("/reset", json={"seed": i, "difficulty": 1}, headers=shared_hdr)
        elif i % 3 == 0:
            resp = client.post("/verify", headers=shared_hdr)
        else:
            resp = client.post("/step", json={"tool": "list_accounts", "arguments": {}}, headers=shared_hdr)
        return resp.status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(_hammer_same_session, range(40)))
    assert all(code in (200, 400) for code in codes), f"Unexpected server error codes: {codes}"
    assert client.delete(f"/sessions/{shared_sid}").status_code == 200


def test_sustained_episode_loop_memory_bounded_and_no_slowdown() -> None:
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)

    # Warm up caches
    for i in range(25):
        runner.reset(seed=i, difficulty=3)
        runner.replay(runner.current_task.oracle_actions)

    gc.collect()
    tracemalloc.start()
    snap_start = tracemalloc.take_snapshot()

    t0 = time.perf_counter()
    for i in range(300):
        runner.reset(seed=i, difficulty=(i % 5) + 1)
        _, ver = runner.replay(runner.current_task.oracle_actions)
        assert ver.passed and ver.score == 1.0
    elapsed = time.perf_counter() - t0

    gc.collect()
    snap_end = tracemalloc.take_snapshot()
    tracemalloc.stop()

    net_diff_kb = sum(s.size_diff for s in snap_end.compare_to(snap_start, "lineno")) / 1024.0
    # Heap growth over 300 episodes should remain strictly bounded (< 2 MB)
    assert net_diff_kb < 2048.0, f"Potential memory leak: +{net_diff_kb:.1f} KB over 300 episodes"
    # Throughput sanity check (generous bound under tracemalloc overhead)
    assert elapsed < 30.0, f"Unexpected slowdown: 300 episodes took {elapsed:.2f}s"
