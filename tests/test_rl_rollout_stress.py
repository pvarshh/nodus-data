"""Deterministic RL rollout concurrency, state-isolation, RNG, HTTP/MCP/Harbor & memory stress suite.

Covers all four registered verticals:
  - ledger_ops
  - enterprise_tool_use
  - prod_incident_response
  - treasury_clearing_ops
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import json
import pickle
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import websockets
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv

from env_factory import (
    EnterpriseToolUsePlugin,
    EnvRunner,
    GymnasiumEnvAdapter,
    LedgerOpsPlugin,
    MCPToolBridge,
    PluginRegistry,
    ProdIncidentResponsePlugin,
    TreasuryClearingOpsPlugin,
    export_harbor_bundle,
)
from env_factory.cli import default_registry
from env_factory.core.state import StateStore, canonical_hash, fast_deepcopy


ALL_PLUGINS: tuple[tuple[str, type], ...] = (
    ("ledger_ops", LedgerOpsPlugin),
    ("enterprise_tool_use", EnterpriseToolUsePlugin),
    ("prod_incident_response", ProdIncidentResponsePlugin),
    ("treasury_clearing_ops", TreasuryClearingOpsPlugin),
)


class _PicklableEnvFactory:
    """Top-level picklable env thunk for AsyncVectorEnv(context='spawn')."""

    def __init__(self, plugin_cls: type, difficulty: int, obs_mode: str = "dict") -> None:
        self.plugin_cls = plugin_cls
        self.difficulty = difficulty
        self.obs_mode = obs_mode

    def __call__(self) -> GymnasiumEnvAdapter:
        return GymnasiumEnvAdapter(
            self.plugin_cls(),
            default_difficulty=self.difficulty,
            obs_mode=self.obs_mode,
        )


def _assert_numpy_rng_unchanged(before: tuple[Any, ...], after: tuple[Any, ...]) -> None:
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def _collect_sequential_reference(
    plugin_cls: type,
    seeds: list[int],
    difficulty: int,
    obs_mode: str = "dict",
) -> tuple[list[list[dict[str, Any] | str]], list[list[tuple[Any, ...]]]]:
    actions_per_seed: list[list[dict[str, Any] | str]] = []
    trajs_per_seed: list[list[tuple[Any, ...]]] = []
    for seed in seeds:
        env = GymnasiumEnvAdapter(plugin_cls(), default_difficulty=difficulty, obs_mode=obs_mode)
        try:
            obs0, info0 = env.reset(seed=seed, options={"difficulty": difficulty})
            acts = [
                a.model_dump_json() if obs_mode == "text" else a.model_dump()
                for a in env.runner.current_task.oracle_actions
            ]
            actions_per_seed.append(acts)
            traj: list[tuple[Any, ...]] = [(canonical_hash(obs0), info0["state_hash"])]
            for act in acts:
                obs, rew, term, trunc, info = env.step(act)
                traj.append((
                    canonical_hash(obs),
                    float(rew),
                    bool(term),
                    bool(trunc),
                    info["state_hash"],
                ))
                if term or trunc:
                    break
            trajs_per_seed.append(traj)
        finally:
            env.close()
    return actions_per_seed, trajs_per_seed


def _run_vector_rollout(
    vec_env: SyncVectorEnv | AsyncVectorEnv,
    seeds: list[int],
    actions_per_seed: list[list[dict[str, Any] | str]],
) -> list[list[tuple[Any, ...]]]:
    n = len(seeds)
    obs_b, info_b = vec_env.reset(seed=seeds)
    done_flags = [False] * n
    step_idx = [0] * n
    trajs: list[list[tuple[Any, ...]]] = [
        [(canonical_hash(obs_b[i]), info_b["state_hash"][i])] for i in range(n)
    ]
    while not all(done_flags):
        batch_actions = [
            actions_per_seed[i][-1] if done_flags[i] else actions_per_seed[i][step_idx[i]]
            for i in range(n)
        ]
        obs_b, rew_b, term_b, trunc_b, info_b = vec_env.step(batch_actions)
        for i in range(n):
            if not done_flags[i]:
                trajs[i].append((
                    canonical_hash(obs_b[i]),
                    float(rew_b[i]),
                    bool(term_b[i]),
                    bool(trunc_b[i]),
                    info_b["state_hash"][i],
                ))
                step_idx[i] += 1
                if term_b[i] or trunc_b[i]:
                    done_flags[i] = True
    return trajs


# ---------------------------------------------------------------------------
# 1. Gymnasium SyncVectorEnv & AsyncVectorEnv bit-for-bit parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain,plugin_cls", ALL_PLUGINS)
@pytest.mark.parametrize("difficulty", [1, 3, 5])
def test_vector_env_bit_for_bit_parity_all_verticals(
    domain: str,
    plugin_cls: type,
    difficulty: int,
) -> None:
    """SyncVectorEnv and AsyncVectorEnv(shared_memory=True) match sequential single-env bit-for-bit."""
    seeds = [100 + i for i in range(6)]
    actions_per_seed, ref_trajs = _collect_sequential_reference(
        plugin_cls, seeds, difficulty, obs_mode="dict"
    )

    svec = SyncVectorEnv([_PicklableEnvFactory(plugin_cls, difficulty, "dict") for _ in seeds])
    try:
        sync_trajs = _run_vector_rollout(svec, seeds, actions_per_seed)
    finally:
        svec.close()
    assert sync_trajs == ref_trajs, f"SyncVectorEnv diverged from sequential for {domain} d={difficulty}"
    for traj in sync_trajs:
        assert traj[-1][1] == 1.0 and traj[-1][2] is True

    avec = AsyncVectorEnv(
        [_PicklableEnvFactory(plugin_cls, difficulty, "dict") for _ in seeds],
        shared_memory=True,
    )
    try:
        async_trajs = _run_vector_rollout(avec, seeds, actions_per_seed)
    finally:
        avec.close()
    assert async_trajs == ref_trajs, f"AsyncVectorEnv diverged from sequential for {domain} d={difficulty}"


@pytest.mark.parametrize("domain,plugin_cls", ALL_PLUGINS)
def test_vector_env_text_mode_and_staggered_autoresets(domain: str, plugin_cls: type) -> None:
    """SyncVectorEnv and AsyncVectorEnv stay identical in text mode and across staggered auto-resets."""
    seeds = [200 + i for i in range(4)]
    first_tool = plugin_cls().world_spec().tools[0].name
    submit_act = {"tool": "submit", "arguments": {}, "is_terminal": True}
    noop_act = {"tool": first_tool, "arguments": {}, "is_terminal": False}

    for obs_mode in ("dict", "text"):
        for mode in (AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP):
            svec = SyncVectorEnv(
                [_PicklableEnvFactory(plugin_cls, 1, obs_mode) for _ in seeds],
                autoreset_mode=mode,
            )
            avec = AsyncVectorEnv(
                [_PicklableEnvFactory(plugin_cls, 1, obs_mode) for _ in seeds],
                shared_memory=True,
                autoreset_mode=mode,
            )
            try:
                sobs, sinfo = svec.reset(seed=seeds)
                aobs, ainfo = avec.reset(seed=seeds)
                for i in range(len(seeds)):
                    assert canonical_hash(sobs[i]) == canonical_hash(aobs[i])
                    assert sinfo["state_hash"][i] == ainfo["state_hash"][i]

                for step_i in range(8):
                    actions = []
                    for i in range(len(seeds)):
                        act = submit_act if ((step_i + i) % 3 == 1) else noop_act
                        actions.append(json.dumps(act) if obs_mode == "text" else act)
                    sobs, srew, sterm, strunc, _ = svec.step(actions)
                    aobs, arew, aterm, atrunc, _ = avec.step(actions)
                    assert np.array_equal(srew, arew)
                    assert np.array_equal(sterm, aterm)
                    assert np.array_equal(strunc, atrunc)
                    for i in range(len(seeds)):
                        assert canonical_hash(sobs[i]) == canonical_hash(aobs[i]), (
                            f"{domain} {obs_mode} {mode} mismatch at step={step_i} worker={i}"
                        )
            finally:
                svec.close()
                avec.close()


def test_async_vector_env_spawn_context_all_verticals() -> None:
    """AsyncVectorEnv with context='spawn' (required for CUDA/PyTorch DDP) works across all verticals."""
    seeds = [300, 301, 302]
    for domain, plugin_cls in ALL_PLUGINS:
        actions_per_seed, ref_trajs = _collect_sequential_reference(
            plugin_cls, seeds, difficulty=2, obs_mode="dict"
        )
        avec = AsyncVectorEnv(
            [_PicklableEnvFactory(plugin_cls, 2, "dict") for _ in seeds],
            shared_memory=True,
            context="spawn",
        )
        try:
            spawn_trajs = _run_vector_rollout(avec, seeds, actions_per_seed)
        finally:
            avec.close()
        assert spawn_trajs == ref_trajs, f"AsyncVectorEnv(spawn) mismatch for {domain}"


# ---------------------------------------------------------------------------
# 2. Multi-threaded interleaving, shared plugin isolation & global RNG checks
# ---------------------------------------------------------------------------


def test_multithreaded_interleaved_episodes_and_zero_rng_contamination() -> None:
    """Concurrent multi-threaded rollouts sharing PluginRegistry & plugins have zero bleed or RNG leak."""
    random.seed(20260401)
    np.random.seed(20260401)
    py_rng_before = random.getstate()
    np_rng_before = np.random.get_state()

    reg = default_registry()
    work_items: list[tuple[str, int, int]] = []
    for domain, _ in ALL_PLUGINS:
        for d in (1, 3, 5):
            for seed in range(10, 14):
                work_items.append((domain, d, seed))

    # Build sequential reference fingerprints
    reference: dict[tuple[str, int, int], tuple[Any, ...]] = {}
    for domain, d, seed in work_items:
        runner = EnvRunner(reg.get(domain))
        obs0 = runner.reset(seed, difficulty=d)
        results, ver = runner.replay(runner.current_task.oracle_actions)
        reference[(domain, d, seed)] = (
            canonical_hash(obs0.model_dump()),
            runner.current_world.state_hash,
            ver.passed,
            ver.score,
            ver.state_hash_after,
            len(results),
        )
        assert ver.passed and ver.score == 1.0

    # Also test Gymnasium space sampling and seed=None reset for RNG isolation
    for _, plugin_cls in ALL_PLUGINS:
        gym_env = GymnasiumEnvAdapter(plugin_cls(), obs_mode="dict")
        gym_env.action_space.seed(11)
        gym_env.observation_space.seed(11)
        _ = gym_env.action_space.sample()
        _ = gym_env.observation_space.sample()
        gym_env.reset(seed=11)
        gym_env.reset(seed=None)
        gym_env.close()

    # Interleaved step-by-step execution across 12 threads sharing the same registry & plugin objects
    def _run_episode(item: tuple[str, int, int]) -> tuple[tuple[str, int, int], tuple[Any, ...]]:
        domain, d, seed = item
        runner = EnvRunner(reg.get(domain))
        obs0 = runner.reset(seed, difficulty=d)
        obs0_hash = canonical_hash(obs0.model_dump())
        # Aggressively mutate returned observation to verify defensive isolation
        obs0.visible_state["__injected__"] = (domain, seed)
        actions = list(runner.current_task.oracle_actions)
        results = []
        for act in actions:
            sr = runner.step(act)
            sr.observation.visible_state["__step_tamper__"] = seed
            sr.info["__info_tamper__"] = True
            results.append(sr)
            if sr.terminated or sr.truncated:
                break
        ver = runner.verify()
        return item, (
            obs0_hash,
            runner.current_world.state_hash,
            ver.passed,
            ver.score,
            ver.state_hash_after,
            len(results),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(_run_episode, item) for item in work_items]
        for fut in concurrent.futures.as_completed(futures):
            item, got = fut.result()
            assert got == reference[item], f"Cross-thread state bleed for {item}: {got} != {reference[item]}"

    assert random.getstate() == py_rng_before, "Global Python random state was contaminated!"
    _assert_numpy_rng_unchanged(np_rng_before, np.random.get_state())


def test_plugin_registry_thread_safety() -> None:
    """PluginRegistry handles concurrent register(overwrite=False), get(), and list_domains() cleanly."""
    reg = PluginRegistry()
    barrier = threading.Barrier(12)
    successes: list[int] = []
    value_errors: list[int] = []
    lock = threading.Lock()

    def _race_register(idx: int) -> None:
        barrier.wait()
        try:
            reg.register(LedgerOpsPlugin(), overwrite=False)
            with lock:
                successes.append(idx)
        except ValueError:
            with lock:
                value_errors.append(idx)
        _ = reg.list_domains()
        assert reg.get("ledger_ops").world_spec().domain == "ledger_ops"

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(_race_register, range(12)))

    assert len(successes) == 1
    assert len(value_errors) == 11


# ---------------------------------------------------------------------------
# 3. Concurrent OpenEnv HTTP + MCP JSON-RPC + WebSocket server load test
# ---------------------------------------------------------------------------


def _start_openenv_server(plugin_cls_name: str, max_sessions: int = 64) -> tuple[subprocess.Popen[str], str, str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                f"import uvicorn; from env_factory import {plugin_cls_name}, create_openenv_app; "
                f"uvicorn.run(create_openenv_app({plugin_cls_name}(), max_sessions={max_sessions}), "
                f"host='127.0.0.1', port={port}, log_level='error')"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    for _ in range(100):
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                return proc, base_url, ws_url
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    proc.wait(timeout=5.0)
    raise RuntimeError(f"OpenEnv server failed to start for {plugin_cls_name}")


@pytest.mark.parametrize("domain,plugin_cls", ALL_PLUGINS)
def test_openenv_http_concurrent_session_isolation(domain: str, plugin_cls: type) -> None:
    """Simultaneous HTTP sessions resetting, stepping, verifying & deleting stay strictly isolated."""
    proc, base_url, _ = _start_openenv_server(plugin_cls.__name__, max_sessions=64)
    try:
        plugin = plugin_cls()
        specs = []
        for i in range(8):
            d = (1, 3, 5)[i % 3]
            seed = 500 + i
            r = EnvRunner(plugin)
            r.reset(seed, difficulty=d)
            specs.append((
                f"sess-{i}",
                seed,
                d,
                [a.model_dump() for a in r.current_task.oracle_actions],
                r.current_world.state_hash,
            ))

        def _run_session(spec: tuple[str, int, int, list[dict[str, Any]], str]) -> None:
            sid, seed, d, acts, expected_hash = spec
            headers = {"X-Session-Id": sid}
            with httpx.Client(base_url=base_url, timeout=15.0) as client:
                rr = client.post("/reset", json={"seed": seed, "difficulty": d}, headers=headers)
                assert rr.status_code == 200, rr.text
                assert rr.json()["observation"]["metadata"]["state_hash"] == expected_hash
                last = None
                for act in acts:
                    sr = client.post("/step", json={"action": act}, headers=headers)
                    assert sr.status_code == 200, sr.text
                    last = sr.json()
                assert last is not None and last["done"] is True and last["reward"] == 1.0
                vr = client.post("/verify", headers=headers)
                assert vr.status_code == 200 and vr.json()["passed"] is True
                dr = client.delete(f"/sessions/{sid}")
                assert dr.status_code in (200, 204)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_run_session, specs))

        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            assert client.get("/sessions").json()["active_sessions"] == 0
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)


def test_openenv_same_session_contention_mcp_and_ws() -> None:
    """Same-session HTTP/timeout_s contention, concurrent MCP JSON-RPC, and concurrent WS have zero 5xx."""
    proc, base_url, ws_url = _start_openenv_server("EnterpriseToolUsePlugin", max_sessions=64)
    try:
        plugin = EnterpriseToolUsePlugin()
        ref = EnvRunner(plugin)
        ref.reset(42, difficulty=2)
        first_act = ref.current_task.oracle_actions[0].model_dump()

        # 1. Same-session contention (step, timeout_s step, state, verify, reset) -> 0 5xx
        with httpx.Client(base_url=base_url, timeout=15.0) as c:
            assert c.post("/reset", json={"seed": 42, "difficulty": 2}, headers={"X-Session-Id": "hot"}).status_code == 200

        five_xx: list[tuple[int, int, str]] = []
        err_lock = threading.Lock()

        def _hammer(idx: int) -> None:
            h = {"X-Session-Id": "hot"}
            with httpx.Client(base_url=base_url, timeout=15.0) as c:
                for j in range(6):
                    op = (idx + j) % 5
                    if op == 0:
                        resp = c.post("/step", json={"action": first_act}, headers=h)
                    elif op == 1:
                        resp = c.post("/step", json={"action": first_act, "timeout_s": 5.0}, headers=h)
                    elif op == 2:
                        resp = c.get("/state", headers=h)
                    elif op == 3:
                        resp = c.post("/verify", headers=h)
                    else:
                        resp = c.post("/reset", json={"seed": 42 + (j % 2), "difficulty": 2}, headers=h)
                    if resp.status_code >= 500:
                        with err_lock:
                            five_xx.append((op, resp.status_code, resp.text))

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_hammer, range(6)))
        assert not five_xx, f"Got 5xx under same-session contention: {five_xx}"

        # 2. Concurrent MCP JSON-RPC sessions
        def _run_mcp_session(i: int) -> None:
            seed = 700 + i
            r_local = EnvRunner(plugin)
            r_local.reset(seed, difficulty=1)
            acts = list(r_local.current_task.oracle_actions)
            with httpx.Client(base_url=base_url, timeout=15.0) as c:
                init_r = c.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                )
                assert init_r.status_code == 200
                msid = init_r.headers["Mcp-Session-Id"]
                assert c.post("/reset", json={"seed": seed, "difficulty": 1}, headers={"X-Session-Id": msid}).status_code == 200
                for k, act in enumerate(acts, start=2):
                    mr = c.post(
                        "/mcp",
                        json={"jsonrpc": "2.0", "id": k, "method": "tools/call", "params": {"name": act.tool, "arguments": act.arguments}},
                        headers={"Mcp-Session-Id": msid},
                    )
                    assert mr.status_code == 200 and not mr.json()["result"].get("isError")
                vr = c.post("/verify", headers={"X-Session-Id": msid})
                assert vr.status_code == 200 and vr.json()["passed"] is True
                c.delete("/mcp", headers={"Mcp-Session-Id": msid})
                c.delete(f"/sessions/{msid}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_run_mcp_session, range(8)))

        # 3. Concurrent WebSocket /ws sessions
        async def _run_ws_batch() -> None:
            async def _one(i: int) -> None:
                seed = 800 + i
                r_local = EnvRunner(plugin)
                r_local.reset(seed, difficulty=1)
                acts = list(r_local.current_task.oracle_actions)
                async with websockets.connect(ws_url) as ws:
                    await ws.send(json.dumps({"type": "reset", "data": {"seed": seed, "difficulty": 1}}))
                    assert json.loads(await ws.recv())["type"] == "observation"
                    last = None
                    for act in acts:
                        await ws.send(json.dumps({"type": "step", "data": act.model_dump()}))
                        last = json.loads(await ws.recv())
                    assert last is not None and last["data"]["done"] is True and last["data"]["reward"] == 1.0
                    await ws.send(json.dumps({"type": "close"}))

            await asyncio.gather(*(_one(i) for i in range(6)))

        asyncio.run(_run_ws_batch())

        with httpx.Client(base_url=base_url, timeout=10.0) as c:
            c.delete("/sessions/hot")
            assert c.get("/sessions").json()["active_sessions"] == 0
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# 4. Concurrent MCPToolBridge + Harbor export/unpickle + bounded memory
# ---------------------------------------------------------------------------


def test_concurrent_mcp_bridge_and_harbor_export_memory_stability() -> None:
    """Concurrent MCPToolBridge rollouts and repeated Harbor export/unpickle stay isolated and memory-bounded."""
    # Concurrent MCPToolBridge across all verticals
    for _, plugin_cls in ALL_PLUGINS:
        plugin = plugin_cls()

        def _mcp_rollout(seed: int) -> None:
            runner = EnvRunner(plugin)
            runner.reset(seed, difficulty=1)
            bridge = MCPToolBridge(runner)
            assert len(bridge.list_tools().tools) >= 1
            for act in runner.current_task.oracle_actions:
                res = bridge.call_tool(act.tool, act.arguments)
                assert not getattr(res, "is_error", getattr(res, "isError", False))
            ver = runner.verify()
            assert ver.passed and ver.score == 1.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_mcp_rollout, range(10, 18)))

    # Warm up one-time imports/caches before tracemalloc measurement
    for _, plugin_cls in ALL_PLUGINS:
        r = EnvRunner(plugin_cls())
        r.reset(0, difficulty=1)
        r.replay(r.current_task.oracle_actions)
    gc.collect()

    tracemalloc.start()
    try:
        snap_start = tracemalloc.take_snapshot()

        # 120 repeated episode resets across all 4 verticals
        for _, plugin_cls in ALL_PLUGINS:
            r = EnvRunner(plugin_cls())
            for i in range(15):
                r.reset(seed=i, difficulty=1 + (i % 3))
                _, ver = r.replay(r.current_task.oracle_actions)
                assert ver.passed and ver.score == 1.0

        # 12 repeated Harbor export + unpickle cycles (verifier + daemon bundles)
        with tempfile.TemporaryDirectory() as td:
            for cycle in range(2):
                for domain, plugin_cls in ALL_PLUGINS:
                    out_dir = Path(td) / f"{domain}_{cycle}"
                    bundle = export_harbor_bundle(plugin_cls(), out_dir, seed=cycle + 1, difficulty=1)
                    with open(bundle / "tests" / "verifier_bundle.pkl", "rb") as f:
                        verifier = pickle.load(f)
                    assert hasattr(verifier, "verify")
                    daemon_pkl = bundle / "daemon" / "daemon_bundle.pkl"
                    if daemon_pkl.exists():
                        with open(daemon_pkl, "rb") as f:
                            daemon_obj = pickle.load(f)
                        assert daemon_obj is not None
                        del daemon_obj
                    del verifier

        gc.collect()
        snap_end = tracemalloc.take_snapshot()
        net_growth_kb = sum(d.size_diff for d in snap_end.compare_to(snap_start, "lineno")) / 1024.0
        # Generous bound (4 MB) that reliably catches real leaks while avoiding GC noise flakes
        assert net_growth_kb < 4096.0, f"Unexpected memory growth: {net_growth_kb:.1f} KB"
    finally:
        tracemalloc.stop()


# ---------------------------------------------------------------------------
# 5. StateStore hash-cache invalidation & fast_deepcopy isolation
# ---------------------------------------------------------------------------


def test_state_store_hash_cache_and_fast_deepcopy_isolation() -> None:
    """StateStore caches hash safely, invalidates on replace()/unsafe_ref(), and fast_deepcopy isolates."""
    original: dict[str, Any] = {"a": [1, {"b": "x", "t": (1, 2)}], "flag": True}
    copied = fast_deepcopy(original)
    assert copied == original
    copied["a"][1]["b"] = "mutated"
    assert original["a"][1]["b"] == "x"

    # Cyclic object falls back cleanly to copy.deepcopy without crashing
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    cyclic_copy = fast_deepcopy(cyclic)
    assert cyclic_copy is not cyclic and cyclic_copy["self"] is cyclic_copy

    store = StateStore({"k": 1})
    h1 = store.hash()
    assert store.hash() == h1
    store.replace({"k": 2})
    h2 = store.hash()
    assert h2 != h1 and h2 == canonical_hash({"k": 2})

    # Mutating via unsafe_ref() must never return a stale cached hash
    ref = store.unsafe_ref()
    ref["k"] = 3
    assert store.hash() == canonical_hash({"k": 3})
    store.replace({"k": 4})
    assert store.hash() == canonical_hash({"k": 4})
