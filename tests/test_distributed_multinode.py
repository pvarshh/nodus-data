"""Multi-node and distributed RL training, networked OpenEnv/MCP serving, and Touchstone coordination tests."""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterator

import httpx
import pytest

from env_factory.regression.adapters import init_suite
from env_factory.regression.store import RegressionStore


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, *, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_s}s")


@contextlib.contextmanager
def _live_openenv_node(*, max_sessions: int = 32) -> Iterator[tuple[str, subprocess.Popen[str]]]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import uvicorn; "
                "from env_factory import LedgerOpsPlugin, create_openenv_app; "
                f"uvicorn.run(create_openenv_app(LedgerOpsPlugin(), max_sessions={max_sessions}), "
                f"host='127.0.0.1', port={port}, log_level='warning')"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_health(base_url)
        yield base_url, proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


_TEST_REGRESSION_API_TOKEN = "distributed-multinode-test-token"


@contextlib.contextmanager
def _live_regression_server(
    workspace_dir: Path,
    *,
    workers: int = 1,
) -> Iterator[str]:
    """Spawn a live `create_regression_app` server and, for the duration of this context, make
    every `httpx.post`/`httpx.get` call automatically carry the matching Authorization bearer
    token (C1 requires authenticated /api/* requests; this avoids touching every call site)."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["ENV_FACTORY_TEST_WS"] = str(workspace_dir)
    env["ENV_FACTORY_REGRESSION_TOKEN"] = _TEST_REGRESSION_API_TOKEN
    if workers > 1:
        # Use a tiny factory module via PYTHONPATH so uvicorn --workers N can import it cleanly.
        factory_dir = workspace_dir / "_uvicorn_factory"
        factory_dir.mkdir(parents=True, exist_ok=True)
        (factory_dir / "reg_asgi.py").write_text(
            "import os\n"
            "from env_factory.regression.server import create_regression_app\n"
            "def app():\n"
            "    return create_regression_app(os.environ['ENV_FACTORY_TEST_WS'])\n",
            encoding="utf-8",
        )
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{factory_dir}{os.pathsep}{prev_pp}" if prev_pp else str(factory_dir)
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "reg_asgi:app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            str(workers),
            "--log-level",
            "warning",
        ]
    else:
        cmd = [
            sys.executable,
            "-c",
            (
                "import uvicorn; "
                "from env_factory.regression.server import create_regression_app; "
                f"uvicorn.run(create_regression_app({str(workspace_dir)!r}), "
                f"host='127.0.0.1', port={port}, log_level='warning')"
            ),
        ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    orig_post, orig_get = httpx.post, httpx.get
    auth_headers = {"Authorization": f"Bearer {_TEST_REGRESSION_API_TOKEN}"}
    httpx.post = functools.partial(orig_post, headers=auth_headers)  # type: ignore[assignment]
    httpx.get = functools.partial(orig_get, headers=auth_headers)  # type: ignore[assignment]
    try:
        _wait_health(base_url)
        yield base_url
    finally:
        httpx.post, httpx.get = orig_post, orig_get
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Multi-node / multi-rank PyTorch Distributed RL training (2 nodes x 2 ranks)
# ---------------------------------------------------------------------------


_DDP_WORKER_SCRIPT = r'''
import json
import os
import httpx
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from env_factory import EnvRunner, GRPOBatchExporter, LedgerOpsPlugin, SkyRLTextEnvAdapter

rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
node_rank = int(os.environ["NODE_RANK"])
world_size = int(os.environ["WORLD_SIZE"])
env_url = os.environ["ENV_URL"]
out_dir = os.environ["OUT_DIR"]

torch.set_num_threads(1)
dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
torch.manual_seed(12345)


class PolicyNet(nn.Module):
    def __init__(self, in_dim: int = 8, num_arms: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.Tanh(),
            nn.Linear(16, num_arms),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


ddp_model = DDP(PolicyNet())
optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.15)
plugin = LedgerOpsPlugin()
local_runner = EnvRunner(plugin)
skyrl_env = SkyRLTextEnvAdapter(plugin, default_difficulty=1)


def encode_task(seed: int, difficulty: int) -> torch.Tensor:
    feats = [((seed >> i) & 1) * 1.0 for i in range(6)] + [difficulty / 3.0, 1.0]
    return torch.tensor(feats, dtype=torch.float32)


def assert_params_synced(step_idx: int) -> None:
    flat = torch.cat([p.detach().flatten() for p in ddp_model.parameters()])
    gathered = [torch.zeros_like(flat) for _ in range(world_size)]
    dist.all_gather(gathered, flat)
    for r in range(1, world_size):
        max_diff = (gathered[0] - gathered[r]).abs().max().item()
        assert max_diff == 0.0, f"Rank {r} params diverged at step {step_idx}: {max_diff}"


assert_params_synced(0)

epoch_rewards: list[float] = []
seen_task_ids: list[str] = []
grpo_signals: list[bool] = []
group_size = 4

with httpx.Client(base_url=env_url, timeout=15.0) as client:
    sid = client.post("/sessions").json()["session_id"]
    try:
        for epoch in range(10):
            seed = 100 + epoch * world_size + rank
            difficulty = 1
            local_runner.reset(seed, difficulty=difficulty)
            oracle = local_runner.current_task.oracle_actions
            task_id = local_runner.current_task.task_id
            seen_task_ids.append(task_id)

            x = encode_task(seed, difficulty)
            logits = ddp_model(x)
            probs = torch.softmax(logits, dim=-1)
            dist_cat = torch.distributions.Categorical(probs=probs)

            arms = [0, 1, 2, 3] if epoch == 0 else [int(dist_cat.sample().item()) for _ in range(group_size)]
            rewards: list[float] = []
            traces = []

            for arm in arms:
                rr = client.post("/reset", json={"seed": seed, "difficulty": difficulty}, headers={"X-Session-Id": sid})
                assert rr.status_code == 200, rr.text
                if arm == 0:
                    last = None
                    for act in oracle:
                        sr = client.post("/step", json={"action": act.model_dump()}, headers={"X-Session-Id": sid})
                        assert sr.status_code == 200, sr.text
                        last = sr.json()
                    r_val = float(last["reward"])
                    if epoch == 0:
                        tr_runner = EnvRunner(plugin)
                        tr_runner.reset(seed, difficulty=difficulty)
                        tr_runner.replay(oracle)
                        traces.append(tr_runner.trace())
                elif arm == 1:
                    client.post("/step", json={"action": oracle[0].model_dump()}, headers={"X-Session-Id": sid}).raise_for_status()
                    sr2 = client.post("/step", json={"action": {"tool": "submit", "arguments": {}, "is_terminal": True}}, headers={"X-Session-Id": sid})
                    sr2.raise_for_status()
                    r_val = float(sr2.json()["reward"])
                    if epoch == 0:
                        tr_runner = EnvRunner(plugin)
                        tr_runner.reset(seed, difficulty=difficulty)
                        tr_runner.step(oracle[0])
                        tr_runner.step(oracle[-1])
                        traces.append(tr_runner.trace())
                elif arm == 2:
                    skyrl_env.init(seed=seed, difficulty=difficulty)
                    out1 = skyrl_env.step("<tool_call>{bad json NaN}</tool_call>")
                    assert "parse_error" in out1["metadata"]
                    out2 = skyrl_env.step(json.dumps({"tool": "submit", "arguments": {}, "is_terminal": True}))
                    r_val = float(out2["reward"])
                else:
                    sr = client.post("/step", json={"action": {"tool": "submit", "arguments": {}, "is_terminal": True}}, headers={"X-Session-Id": sid})
                    sr.raise_for_status()
                    r_val = float(sr.json()["reward"])
                rewards.append(r_val)

            if epoch == 0 and len(traces) >= 2:
                grp = GRPOBatchExporter.build_grpo_group(traces)
                grpo_signals.append(bool(grp["has_grpo_signal"]))

            r_tensor = torch.tensor(rewards, dtype=torch.float32)
            mean_r = r_tensor.mean()
            std_r = r_tensor.std(unbiased=False)
            adv = (r_tensor - mean_r) / (std_r + 1e-8) if std_r.item() > 1e-6 else torch.zeros_like(r_tensor)

            optimizer.zero_grad()
            logits_fresh = ddp_model(x)
            log_probs = torch.log_softmax(logits_fresh, dim=-1)
            chosen_log_probs = torch.stack([log_probs[a] for a in arms])
            loss = -(chosen_log_probs * adv).mean() + 0.0 * logits_fresh.sum()
            loss.backward()
            optimizer.step()

            assert_params_synced(epoch + 1)

            r_sync = mean_r.clone()
            dist.all_reduce(r_sync, op=dist.ReduceOp.SUM)
            epoch_rewards.append((r_sync / world_size).item())
    finally:
        client.delete(f"/sessions/{sid}")

# Asymmetric rank termination / malformed actions / truncation stress (no DDP deadlock)
local_runner.reset(9000 + rank, difficulty=1)
if rank == 0:
    skyrl_env.init(seed=9000 + rank, difficulty=1)
    res = skyrl_env.step(json.dumps({"tool": "submit", "arguments": {}, "is_terminal": True}))
    asym_ok = bool(res["done"])
elif rank == 1:
    skyrl_env.init(seed=9000 + rank, difficulty=1)
    res = {"done": False}
    for _ in range(skyrl_env.max_turns):
        res = skyrl_env.step("<tool_call>not-valid-json</tool_call>")
        if res["done"]:
            break
    asym_ok = bool(res["done"])
elif rank == 2:
    skyrl_env.init(seed=9000 + rank, difficulty=1)
    r1 = skyrl_env.step("x" * 300_000)
    assert "parse_error" in r1["metadata"]
    r2 = skyrl_env.step('{"tool": "submit", "arguments": {"v": NaN}}')
    assert "parse_error" in r2["metadata"]
    r3 = skyrl_env.step(json.dumps({"tool": "submit", "arguments": {}, "is_terminal": True}))
    asym_ok = bool(r3["done"])
else:
    skyrl_env.init(seed=9000 + rank, difficulty=1)
    res = {"done": False}
    for act in local_runner.current_task.oracle_actions:
        res = skyrl_env.step(f"<tool_call>{json.dumps(act.model_dump())}</tool_call>")
    asym_ok = bool(res["done"] and res["reward"] == 1.0)

assert asym_ok, f"Rank {rank} failed asymmetric rollout"
done_t = torch.tensor([1.0], dtype=torch.float32)
dist.all_reduce(done_t, op=dist.ReduceOp.SUM)
assert int(done_t.item()) == world_size

# Verify zero duplicate rollouts across all 4 ranks
all_ids = [None for _ in range(world_size)]
dist.all_gather_object(all_ids, seen_task_ids)
if rank == 0:
    flat_ids = [tid for sub in all_ids for tid in sub]
    assert len(flat_ids) == len(set(flat_ids)), f"Duplicate rollouts across ranks: {len(flat_ids)} vs {len(set(flat_ids))}"

with open(os.path.join(out_dir, f"rank_{rank}.json"), "w", encoding="utf-8") as fh:
    json.dump(
        {
            "rank": rank,
            "node_rank": node_rank,
            "local_rank": local_rank,
            "epoch_rewards": epoch_rewards,
            "unique_tasks": len(set(seen_task_ids)),
            "grpo_signals": grpo_signals,
        },
        fh,
    )

dist.barrier()
dist.destroy_process_group()
'''


def test_multinode_ddp_grpo_training_convergence_and_sync(tmp_path: Path) -> None:
    """2 simulated nodes x 2 local ranks = 4 ranks PyTorch DDP + gloo GRPO training against live OpenEnv."""
    if os.environ.get("REQUIRE_TORCH_DISTRIBUTED") == "1":
        import torch  # noqa: F401
    else:
        pytest.importorskip("torch")

    script_path = tmp_path / "ddp_worker.py"
    script_path.write_text(_DDP_WORKER_SCRIPT, encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    master_port = _free_port()

    with _live_openenv_node(max_sessions=32) as (env_url, _srv):
        procs: list[tuple[int, subprocess.Popen[str]]] = []
        for node_rank in range(2):
            for local_rank in range(2):
                rank = node_rank * 2 + local_rank
                env = dict(os.environ)
                env.update(
                    {
                        "RANK": str(rank),
                        "LOCAL_RANK": str(local_rank),
                        "NODE_RANK": str(node_rank),
                        "WORLD_SIZE": "4",
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": str(master_port),
                        "ENV_URL": env_url,
                        "OUT_DIR": str(out_dir),
                        "GLOO_SOCKET_IFNAME": "lo",
                    }
                )
                procs.append(
                    (
                        rank,
                        subprocess.Popen(
                            [sys.executable, str(script_path)],
                            env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        ),
                    )
                )

        for rank, proc in procs:
            out, err = proc.communicate(timeout=120)
            assert proc.returncode == 0, f"Rank {rank} failed (rc={proc.returncode}):\n{out}\n{err}"

        rank_reports = [json.loads((out_dir / f"rank_{r}.json").read_text(encoding="utf-8")) for r in range(4)]
        rewards = rank_reports[0]["epoch_rewards"]
        assert rewards[0] <= 0.35
        assert rewards[-1] >= 0.90
        for rep in rank_reports:
            assert rep["unique_tasks"] == 10
            assert rep["grpo_signals"] == [True]

        sess = httpx.get(f"{env_url}/sessions", timeout=5.0).json()
        assert sess["active_sessions"] == 0


# ---------------------------------------------------------------------------
# 2. Networked / cross-node OpenEnv HTTP + MCP + WebSocket serving
# ---------------------------------------------------------------------------


_NET_ENV_WORKER_SCRIPT = r'''
import asyncio
import json
import sys
import httpx
import websockets

from env_factory import EnvRunner, LedgerOpsPlugin

rank = int(sys.argv[1])
urls = json.loads(sys.argv[2])
plugin = LedgerOpsPlugin()
runner = EnvRunner(plugin)

for node_idx, base in enumerate(urls):
    ws_url = base.replace("http://", "ws://") + "/ws"

    # 1. Abrupt TCP drop on WebSocket (simulating rank crash/disconnect) followed by clean recovery
    async def abrupt_and_recover() -> None:
        ws = await websockets.connect(ws_url)
        await ws.send(json.dumps({"type": "reset", "data": {"seed": 3000 + rank * 10 + node_idx, "difficulty": 1}}))
        obs = json.loads(await ws.recv())
        assert obs["type"] == "observation"
        ws.transport.abort()

        # Reconnect cleanly and finish an oracle episode
        seed = 4000 + rank * 10 + node_idx
        runner.reset(seed, difficulty=1)
        oracle = runner.current_task.oracle_actions
        async with websockets.connect(ws_url) as ws2:
            await ws2.send(json.dumps({"type": "reset", "data": {"seed": seed, "difficulty": 1}}))
            o2 = json.loads(await ws2.recv())
            assert o2["data"]["observation"]["metadata"]["task_id"] == runner.current_task.task_id
            last = None
            for act in oracle:
                await ws2.send(json.dumps({"type": "step", "data": act.model_dump(), "timeout_s": 5.0}))
                last = json.loads(await ws2.recv())
            assert last["data"]["done"] is True and last["data"]["reward"] == 1.0
            await ws2.send(json.dumps({"type": "close"}))

    asyncio.run(abrupt_and_recover())

    # 2. Concurrent HTTP (/sessions, /reset, /step with timeout_s, /snapshot, /restore, /verify)
    with httpx.Client(base_url=base, timeout=15.0) as client:
        sid = client.post("/sessions").json()["session_id"]
        try:
            seed = 1000 * (node_idx + 1) + rank * 7 + 1
            runner.reset(seed, difficulty=2)
            oracle = runner.current_task.oracle_actions
            expected_tid = runner.current_task.task_id

            rr = client.post("/reset", json={"seed": seed, "difficulty": 2}, headers={"X-Session-Id": sid})
            assert rr.status_code == 200, rr.text
            assert rr.json()["observation"]["metadata"]["task_id"] == expected_tid

            snap = client.post("/snapshot", headers={"X-Session-Id": sid})
            assert snap.status_code == 200, snap.text
            snap_data = snap.json()

            # Take one step, restore snapshot, then replay full oracle to confirm isolation & rollback
            client.post("/step", json={"action": oracle[0].model_dump(), "timeout_s": 5.0}, headers={"X-Session-Id": sid}).raise_for_status()
            client.post("/restore", json=snap_data, headers={"X-Session-Id": sid}).raise_for_status()

            for act in oracle:
                sr = client.post("/step", json={"action": act.model_dump(), "timeout_s": 5.0}, headers={"X-Session-Id": sid})
                assert sr.status_code == 200, sr.text
            vr = client.post("/verify", headers={"X-Session-Id": sid})
            assert vr.status_code == 200 and vr.json()["passed"] is True, vr.text
        finally:
            client.delete(f"/sessions/{sid}")

        # 3. Concurrent MCP Streamable HTTP JSON-RPC
        init_r = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        )
        assert init_r.status_code == 200, init_r.text
        mcp_sid = init_r.headers["Mcp-Session-Id"]
        try:
            seed = 2000 * (node_idx + 1) + rank * 7 + 1
            runner.reset(seed, difficulty=1)
            client.post("/reset", json={"seed": seed, "difficulty": 1}, headers={"X-Session-Id": mcp_sid}).raise_for_status()
            for idx, act in enumerate(runner.current_task.oracle_actions, start=2):
                mr = client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": act.tool, "arguments": act.arguments}},
                    headers={"Mcp-Session-Id": mcp_sid},
                )
                assert mr.status_code == 200 and not mr.json()["result"]["isError"], mr.text
            assert client.post("/verify", headers={"X-Session-Id": mcp_sid}).json()["passed"] is True
        finally:
            client.delete("/mcp", headers={"Mcp-Session-Id": mcp_sid})
'''


def test_multinode_openenv_http_mcp_ws_concurrency_and_isolation(tmp_path: Path) -> None:
    """4 concurrent rank processes hammering 2 remote OpenEnv HTTP/MCP/WS nodes with abrupt disconnects."""
    worker_path = tmp_path / "net_worker.py"
    worker_path.write_text(_NET_ENV_WORKER_SCRIPT, encoding="utf-8")

    with _live_openenv_node(max_sessions=32) as (url_a, srv_a), _live_openenv_node(max_sessions=32) as (url_b, srv_b):
        urls_json = json.dumps([url_a, url_b])
        procs = [
            subprocess.Popen(
                [sys.executable, str(worker_path), str(r), urls_json],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for r in range(4)
        ]
        for r, proc in enumerate(procs):
            out, err = proc.communicate(timeout=90)
            assert proc.returncode == 0, f"Net worker {r} failed:\n{out}\n{err}"

        # Allow brief grace for aborted WebSocket sockets to finish server-side cleanup
        time.sleep(0.3)
        for url, srv in ((url_a, srv_a), (url_b, srv_b)):
            sess = httpx.get(f"{url}/sessions", timeout=5.0).json()
            assert sess["active_sessions"] == 0, f"Leaked sessions on {url}: {sess}"
            if Path(f"/proc/{srv.pid}/fd").is_dir():
                # Bounded FD count (server + bounded step-worker pool)
                assert len(os.listdir(f"/proc/{srv.pid}/fd")) < 64


# ---------------------------------------------------------------------------
# 3. Distributed Touchstone regression & training-gate coordination
# ---------------------------------------------------------------------------


def test_distributed_touchstone_concurrent_checks_and_training_reports(tmp_path: Path) -> None:
    """Multiple distributed workers hitting centralized regression serve concurrently for checks and training reports."""
    ws = tmp_path / "ws"
    with _live_regression_server(ws, workers=1) as base_url:
        r = httpx.post(
            f"{base_url}/api/suites/example",
            json={"suite_id": "dist-gate", "include_starter_cases": True, "overwrite": True},
            timeout=20.0,
        )
        assert r.status_code == 200, r.text
        for case in r.json()["cases"]:
            rv = httpx.post(
                f"{base_url}/api/suites/dist-gate/review",
                json={"case_id": case["id"], "sha256": case["sha256"], "decision": "approve", "reviewer": "lead"},
                timeout=10.0,
            )
            assert rv.status_code == 200, rv.text

        # 4 concurrent workers running /check serialize via lock_timeout_s instead of 409 storms
        def _worker_check(idx: int) -> tuple[int, dict]:
            resp = httpx.post(
                f"{base_url}/api/suites/dist-gate/check",
                json={"experimental": False, "timeout_s": 30.0, "lock_timeout_s": 30.0},
                timeout=60.0,
            )
            return resp.status_code, resp.json()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            check_results = list(ex.map(_worker_check, range(4)))
        assert all(sc == 200 for sc, _ in check_results), check_results
        run_ids = [payload["run_id"] for _, payload in check_results]
        assert len(set(run_ids)) == 4

        # Explicit fail-fast lock_timeout_s=0.0 still returns HTTP 409 when locked
        suite_store = RegressionStore(ws / "suites" / "dist-gate")
        with suite_store.acquire_lock():
            ff = httpx.post(
                f"{base_url}/api/suites/dist-gate/check",
                json={"experimental": False, "lock_timeout_s": 0.0},
                timeout=10.0,
            )
            assert ff.status_code == 409

        # 4 concurrent workers submitting distributed TrainingSessionRecords via HTTP
        def _worker_report(idx: int) -> int:
            resp = httpx.post(
                f"{base_url}/api/suites/dist-gate/training",
                json={
                    "gate_run_id": run_ids[idx],
                    "duration_seconds": 36.0,
                    "gpu_count": 4,
                    "command": ["torchrun", "--nnodes=2", f"--node_rank={idx // 2}", "train.py"],
                    "command_exit_code": 0,
                },
                timeout=15.0,
            )
            return resp.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            report_codes = list(ex.map(_worker_report, range(4)))
        assert report_codes == [200, 200, 200, 200]

        listed = httpx.get(f"{base_url}/api/suites/dist-gate/training", timeout=10.0).json()["sessions"]
        assert len(listed) == 4
        status = httpx.get(f"{base_url}/api/suites/dist-gate/status", timeout=10.0).json()
        assert status["training_summary"]["session_count"] == 4
        # Example suite has planted bug (exit_code=2), so all 4 sessions count toward failing_version_gpu_hours
        assert status["training_summary"]["failing_version_gpu_hours"] == pytest.approx(0.16, abs=1e-4)

        # Validation: unknown gate_run_id -> 404, invalid session_id -> 400
        bad_run = httpx.post(
            f"{base_url}/api/suites/dist-gate/training",
            json={"gate_run_id": "run-does-not-exist", "duration_seconds": 1.0},
            timeout=10.0,
        )
        assert bad_run.status_code == 404
        bad_sid = httpx.post(
            f"{base_url}/api/suites/dist-gate/training",
            json={"gate_run_id": run_ids[0], "session_id": "../escape", "duration_seconds": 1.0},
            timeout=10.0,
        )
        assert bad_sid.status_code == 400


def test_distributed_touchstone_separate_evidence_dirs_no_lost_approvals(tmp_path: Path) -> None:
    """Concurrent workers sharing a suite_dir with separate --evidence-dir paths never lose approvals."""
    suite_dir = tmp_path / "shared-suite"
    init_suite(suite_dir, target_kind="example", suite_id="shared-suite", include_starter_cases=True)
    cases = RegressionStore(suite_dir).build_suite_report()["cases"]
    assert len(cases) >= 2

    def _review(idx: int) -> str:
        ev_dir = tmp_path / f"node-ev-{idx}"
        st = RegressionStore(suite_dir, evidence_dir=ev_dir)
        case = cases[idx]
        st.record_review(case["id"], decision="approve", reviewer=f"node-{idx}", expected_sha256=case["sha256"])
        return str(case["id"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cases)) as ex:
        expected_ids = set(ex.map(_review, range(len(cases))))

    approvals = json.loads((suite_dir / "approvals.json").read_text(encoding="utf-8"))["decisions"]
    assert set(approvals.keys()) == expected_ids


def test_distributed_touchstone_multiworker_uvicorn_locks(tmp_path: Path) -> None:
    """Multi-worker uvicorn (--workers 2) serializes suite overwrites and comparison reviews across processes."""
    ws = tmp_path / "multiworker-ws"
    with _live_regression_server(ws, workers=2) as base_url:
        # 1. Concurrent suite creation with overwrite=True across 2 uvicorn worker processes
        def _create_suite(_idx: int) -> int:
            return httpx.post(
                f"{base_url}/api/suites/example",
                json={"suite_id": "mw-suite", "include_starter_cases": True, "overwrite": True},
                timeout=20.0,
            ).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            codes = list(ex.map(_create_suite, range(6)))
        assert all(c == 200 for c in codes), codes

        # 2. Create a stack comparison and hammer concurrent reviews across 2 uvicorn worker processes
        cmp_r = httpx.post(f"{base_url}/api/comparisons", json={"mode": "cpu_ok"}, timeout=30.0)
        assert cmp_r.status_code == 200, cmp_r.text
        comp_id = cmp_r.json()["comparison_id"]

        def _review_cmp(idx: int) -> int:
            return httpx.post(
                f"{base_url}/api/comparisons/{comp_id}/review",
                json={"reviewer": f"worker-{idx}", "decision": "approve", "note": f"n={idx}"},
                timeout=15.0,
            ).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            rev_codes = list(ex.map(_review_cmp, range(6)))
        assert all(c == 200 for c in rev_codes), rev_codes

        # Verify persisted JSON is valid and intact
        saved = json.loads((ws / "comparisons" / f"{comp_id}.json").read_text(encoding="utf-8"))
        assert saved["status"] == "locally_approved"
        assert saved["review"]["decision"] == "approve"
