"""Multi-node PyTorch DDP + GRPO RL training test on EnterpriseToolUsePlugin via live OpenEnv."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import httpx
import pytest


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _live_enterprise_openenv_node(*, max_sessions: int = 32) -> Iterator[tuple[str, subprocess.Popen[str]]]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import uvicorn; "
                "from env_factory import EnterpriseToolUsePlugin, create_openenv_app; "
                f"uvicorn.run(create_openenv_app(EnterpriseToolUsePlugin(), max_sessions={max_sessions}), "
                f"host='127.0.0.1', port={port}, log_level='warning')"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(100):
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise RuntimeError(f"Enterprise OpenEnv server exited early: {out}\n{err}")
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("Enterprise OpenEnv server failed to start in time")
        yield base_url, proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


_ENTERPRISE_DDP_WORKER_SCRIPT = r'''
import json
import os
from pathlib import Path

import httpx
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from env_factory import EnterpriseToolUsePlugin, EnvRunner, GRPOBatchExporter

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
env_url = os.environ["ENV_URL"]
out_dir = os.environ["OUT_DIR"]

torch.set_num_threads(1)
dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
torch.manual_seed(20260)


class EnterprisePolicyNet(nn.Module):
    def __init__(self, in_dim: int = 8, num_arms: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.Tanh(),
            nn.Linear(16, num_arms),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


ddp_model = DDP(EnterprisePolicyNet())
optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.18)
plugin = EnterpriseToolUsePlugin()
local_runner = EnvRunner(plugin)


def encode_task(seed: int, difficulty: int) -> torch.Tensor:
    feats = [((seed >> i) & 1) * 1.0 for i in range(6)] + [difficulty / 4.0, 1.0]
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
seen_tiers: set[int] = set()
grpo_signals: list[bool] = []
group_size = 4

with httpx.Client(base_url=env_url, timeout=20.0) as client:
    sid = client.post("/sessions").json()["session_id"]
    try:
        for epoch in range(10):
            difficulty = (epoch % 4) + 1  # exercises all 4 tiers: easy, medium, hard, adversarial
            seen_tiers.add(difficulty)
            seed = 60000 + epoch * world_size + rank
            local_runner.reset(seed, difficulty=difficulty)
            oracle = local_runner.current_task.oracle_actions

            x = encode_task(seed, difficulty)
            logits = ddp_model(x)
            probs = torch.softmax(logits, dim=-1)
            dist_cat = torch.distributions.Categorical(probs=probs)

            arms = [0, 1, 2, 3] if epoch == 0 else [int(dist_cat.sample().item()) for _ in range(group_size)]
            rewards: list[float] = []
            traces = []

            for arm in arms:
                rr = client.post(
                    "/reset",
                    json={"seed": seed, "difficulty": difficulty},
                    headers={"X-Session-Id": sid},
                )
                assert rr.status_code == 200, rr.text

                if arm == 0:
                    last = None
                    for act in oracle:
                        sr = client.post(
                            "/step",
                            json={"action": act.model_dump()},
                            headers={"X-Session-Id": sid},
                        )
                        assert sr.status_code == 200, sr.text
                        last = sr.json()
                    r_val = float(last["reward"])
                    if epoch == 0:
                        tr = EnvRunner(plugin)
                        tr.reset(seed, difficulty=difficulty)
                        tr.replay(oracle)
                        traces.append(tr.trace())
                elif arm == 1:
                    client.post(
                        "/step",
                        json={"action": oracle[0].model_dump()},
                        headers={"X-Session-Id": sid},
                    ).raise_for_status()
                    sr2 = client.post(
                        "/step",
                        json={"action": {"tool": "submit", "arguments": {}, "is_terminal": True}},
                        headers={"X-Session-Id": sid},
                    )
                    sr2.raise_for_status()
                    r_val = float(sr2.json()["reward"])
                    if epoch == 0:
                        tr = EnvRunner(plugin)
                        tr.reset(seed, difficulty=difficulty)
                        tr.step(oracle[0])
                        tr.step({"tool": "submit", "arguments": {}, "is_terminal": True})
                        traces.append(tr.trace())
                else:
                    sr_sub = client.post(
                        "/step",
                        json={"action": {"tool": "submit", "arguments": {}, "is_terminal": True}},
                        headers={"X-Session-Id": sid},
                    )
                    sr_sub.raise_for_status()
                    r_val = float(sr_sub.json()["reward"])
                    if epoch == 0:
                        tr = EnvRunner(plugin)
                        tr.reset(seed, difficulty=difficulty)
                        tr.step({"tool": "submit", "arguments": {}, "is_terminal": True})
                        traces.append(tr.trace())

                rewards.append(r_val)

            if epoch == 0:
                batch = GRPOBatchExporter.build_grpo_group(traces)
                grpo_signals.append(bool(batch["has_grpo_signal"]))

            r_t = torch.tensor(rewards, dtype=torch.float32)
            std = r_t.std(unbiased=False)
            adv = (r_t - r_t.mean()) / (std + 1e-6)

            arm_t = torch.tensor(arms, dtype=torch.long)
            log_probs = dist_cat.log_prob(arm_t)
            loss = -(log_probs * adv).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            assert_params_synced(epoch + 1)

            mean_r = torch.tensor([float(r_t.mean().item())], dtype=torch.float32)
            dist.all_reduce(mean_r, op=dist.ReduceOp.SUM)
            epoch_rewards.append(float((mean_r / world_size).item()))
    finally:
        client.delete(f"/sessions/{sid}")

Path(out_dir, f"rank_{rank}.json").write_text(
    json.dumps(
        {
            "rank": rank,
            "epoch_rewards": epoch_rewards,
            "seen_tiers": sorted(seen_tiers),
            "grpo_signals": grpo_signals,
        }
    ),
    encoding="utf-8",
)

dist.barrier()
dist.destroy_process_group()
'''


def test_enterprise_tool_use_multinode_ddp_grpo_convergence(tmp_path: Path) -> None:
    """2 nodes x 2 ranks = 4 ranks PyTorch DDP + gloo GRPO training on EnterpriseToolUsePlugin."""
    if os.environ.get("REQUIRE_TORCH_DISTRIBUTED") == "1":
        import torch  # noqa: F401
    else:
        pytest.importorskip("torch")

    script_path = tmp_path / "enterprise_ddp_worker.py"
    script_path.write_text(_ENTERPRISE_DDP_WORKER_SCRIPT, encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    master_port = _free_port()

    with _live_enterprise_openenv_node(max_sessions=32) as (env_url, _srv):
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

        rank_reports = [
            json.loads((out_dir / f"rank_{r}.json").read_text(encoding="utf-8"))
            for r in range(4)
        ]
        rewards = rank_reports[0]["epoch_rewards"]
        assert rewards[0] <= 0.35, f"Expected initial reward <= 0.35, got {rewards[0]}"
        assert rewards[-1] >= 0.90, f"Expected final reward >= 0.90, got {rewards[-1]}"
        for rep in rank_reports:
            assert rep["seen_tiers"] == [1, 2, 3, 4]
            assert rep["grpo_signals"] == [True]

        sess = httpx.get(f"{env_url}/sessions", timeout=5.0).json()
        assert sess["active_sessions"] == 0
