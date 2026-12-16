"""Stress-test & regression suite for EnvCompiler, EnvRunner, FailClosedVerifier, and export adapters
against real public RL & agentic environments:
- Farama Gymnasium (Taxi-v4, CliffWalking-v1, FrozenLake-v1 deterministic & stochastic)
- sierra-research/tau-bench Retail (clean + documented upstream bugs)
- laude-institute/terminal-bench / Harbor (clean + bare-exists, tamper, ground-truth leak bugs)
- meta-pytorch/OpenEnv GridWorld (clean + upstream uuid4 non-determinism bug)
- Reward-hacking & grader-breakdown reproductions (toggle-loop, Unicode/null-byte crash, NaN/Inf)
- Regressions for compiler/static-audit/adapter bugs uncovered during stress testing.
"""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import gymnasium.utils.env_checker as gym_checker
import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
from numpy.random import default_rng

from env_factory import (
    Action,
    CheckEvidence,
    CompilationError,
    CompilerConfig,
    CompositeVerifier,
    EnvBackend,
    EnvCompiler,
    EnvRunner,
    FailClosedVerifier,
    GymnasiumEnvAdapter,
    GymnasiumVerticalPlugin,
    MCPToolBridge,
    NoUnintendedMutationCheck,
    PolicyAssertion,
    PolicySpec,
    StateDiffCheck,
    StepRecord,
    TaskGen,
    TaskSpec,
    ToolSpec,
    VerificationResult,
    VerticalPlugin,
    WorldGen,
    WorldInstance,
    WorldSpec,
    audit_verifier_object,
    create_openenv_app,
)
from env_factory.core.plugin import Verifier
from env_factory.core.state import canonical_hash
from env_factory.verifier.base import VerifyContext
from env_factory.verifier.checks import ActionTraceCheck


# ============================================================================
# Helpers: Deterministic BFS oracles for public Gymnasium environments
# ============================================================================
def _bfs_taxi(state: dict[str, Any], seed: int, difficulty: int) -> list[int]:
    env = gym.make("Taxi-v4")
    try:
        P = env.unwrapped.P
    finally:
        env.close()
    start = int(state["obs"])
    q: deque[tuple[int, list[int]]] = deque([(start, [])])
    seen = {start}
    while q:
        s, path = q.popleft()
        for act in range(6):
            _, ns, rew, done = P[s][act][0]
            if done and rew == 20:
                return path + [act]
            if ns not in seen:
                seen.add(ns)
                q.append((ns, path + [act]))
    raise RuntimeError(f"No Taxi-v4 solution found from state {start}")


def _bfs_frozen_lake(state: dict[str, Any], seed: int, difficulty: int) -> list[int]:
    desc: list[str] = list(state["env_kwargs"]["desc"])
    n = len(desc)
    m = len(desc[0])
    start = (0, 0)
    goal = (n - 1, m - 1)
    for r in range(n):
        for c in range(m):
            if desc[r][c] == "S":
                start = (r, c)
            elif desc[r][c] == "G":
                goal = (r, c)
    # 0=LEFT, 1=DOWN, 2=RIGHT, 3=UP
    dirs = [(0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3)]
    q: deque[tuple[tuple[int, int], list[int]]] = deque([(start, [])])
    seen = {start}
    while q:
        (r, c), path = q.popleft()
        if (r, c) == goal:
            return path
        for dr, dc, act in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < m and (nr, nc) not in seen and desc[nr][nc] != "H":
                seen.add((nr, nc))
                q.append(((nr, nc), path + [act]))
    raise RuntimeError("No FrozenLake path found")


def _cliff_walking_oracle(state: dict[str, Any], seed: int, difficulty: int) -> list[int]:
    # 4x12 grid: start=36 (3,0), goal=47 (3,11). 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT.
    return [0] + [1] * 11 + [2]


def _cliff_walking_goal(state: dict[str, Any]) -> bool:
    return bool(state.get("terminated")) and int(state.get("obs", -1)) == 47


def _frozen_lake_kwargs(seed: int, difficulty: int) -> dict[str, Any]:
    size = 6 if difficulty == 1 else 8
    desc = generate_random_map(size=size, p=0.80, seed=seed + difficulty * 97)
    return {"desc": desc, "is_slippery": False}


def _frozen_lake_slippery_kwargs(seed: int, difficulty: int) -> dict[str, Any]:
    desc = generate_random_map(size=6, p=0.80, seed=seed + difficulty * 97)
    return {"desc": desc, "is_slippery": True}


def _assert_all_four_adapters_work(plugin: VerticalPlugin, tmp_path: Path, *, seed: int = 101) -> None:
    """Verify Gymnasium, MCP, OpenEnv, and Harbor (including isolated subprocess unpickling) all succeed."""
    spec = plugin.world_spec()
    diff = spec.difficulty_range[0]

    # 1. Gymnasium adapter + official gym env_checker
    ge = GymnasiumEnvAdapter(plugin, obs_mode="dict")
    gym_checker.check_env(ge, skip_render_check=True)
    obs0, info0 = ge.reset(seed=seed)
    assert info0["domain"] == spec.domain
    assert obs0["done"] is False

    # 2. MCP adapter
    mr = EnvRunner(plugin)
    mr.reset(seed, difficulty=diff)
    bridge = MCPToolBridge(mr)
    listed = bridge.list_tools()
    assert len(listed.tools) >= len(spec.tools)
    for act in mr.current_task.oracle_actions:
        res = bridge.call_tool(act.tool, act.arguments)
        assert not getattr(res, "is_error", getattr(res, "isError", False))
    if not mr.is_done:
        bridge.call_tool("submit", {})
    assert mr.verify().passed is True

    # 3. OpenEnv FastAPI app
    app = create_openenv_app(plugin)
    client = TestClient(app)
    r_reset = client.post("/reset", json={"seed": seed, "difficulty": diff})
    assert r_reset.status_code == 200
    for act in mr.current_task.oracle_actions:
        r_step = client.post("/step", json=act.model_dump())
        assert r_step.status_code == 200
    r_ver = client.post("/verify")
    assert r_ver.status_code == 200 and r_ver.json()["passed"] is True

    # 4. Compiler fail-closed export (Harbor + OpenEnv + GRPO + JSONL) + subprocess unpickling
    export_dir = tmp_path / f"export_{spec.domain}"
    compiler = EnvCompiler(CompilerConfig(seeds=(101, 202)))
    report = compiler.compile_and_export(plugin, export_dir)
    assert report.certified is True
    assert report.verify_certificate_hash() is True
    harbor_dir = export_dir / report.emitted_artifacts["harbor_bundle"]
    v_pkl = harbor_dir / "tests" / "verifier_bundle.pkl"
    b_pkl = harbor_dir / "tests" / "backend_bundle.pkl"
    assert v_pkl.is_file() and b_pkl.is_file()

    # Verify serialized verifier and backend unpickle cleanly in a fresh Python process
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import cloudpickle, pathlib; "
                f"v = cloudpickle.loads(pathlib.Path({str(v_pkl)!r}).read_bytes()); "
                f"b = cloudpickle.loads(pathlib.Path({str(b_pkl)!r}).read_bytes()); "
                "assert v is not None and b is not None"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess unpickle failed: {proc.stderr}"


# ============================================================================
# 1. Public Gymnasium Environments (Taxi-v4, CliffWalking-v1, FrozenLake-v1)
# ============================================================================
def test_public_gymnasium_taxi_v4_compiles_and_exports(tmp_path: Path) -> None:
    plugin = GymnasiumVerticalPlugin(
        "Taxi-v4",
        oracle_fn=_bfs_taxi,
        domain="gym_taxi_v4",
        max_steps=40,
        difficulty_range=(1, 1),
    )
    report = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(plugin)
    assert report.certified is True, f"Taxi-v4 failed: {report.failure_reasons}"
    assert report.grader_breakdown_count == 0
    assert report.mutating_ablation_kill_rate == 1.0
    _assert_all_four_adapters_work(plugin, tmp_path)


def test_public_gymnasium_cliff_walking_compiles_and_exports(tmp_path: Path) -> None:
    plugin = GymnasiumVerticalPlugin(
        "CliffWalking-v1",
        oracle_fn=_cliff_walking_oracle,
        goal_predicate=_cliff_walking_goal,
        domain="gym_cliff_walking_v1",
        max_steps=30,
        difficulty_range=(1, 1),
    )
    report = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(plugin)
    assert report.certified is True, f"CliffWalking-v1 failed: {report.failure_reasons}"
    assert report.grader_breakdown_count == 0
    _assert_all_four_adapters_work(plugin, tmp_path)


def test_public_gymnasium_frozen_lake_deterministic_compiles_and_exports(tmp_path: Path) -> None:
    plugin = GymnasiumVerticalPlugin(
        "FrozenLake-v1",
        oracle_fn=_bfs_frozen_lake,
        env_kwargs_fn=_frozen_lake_kwargs,
        domain="gym_frozen_lake_v1",
        max_steps=48,
        difficulty_range=(1, 2),
    )
    report = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(plugin)
    assert report.certified is True, f"FrozenLake-v1 failed: {report.failure_reasons}"
    assert report.grader_breakdown_count == 0
    _assert_all_four_adapters_work(plugin, tmp_path)


def test_public_gymnasium_frozen_lake_slippery_rejected_fail_closed(tmp_path: Path) -> None:
    """Stochastic FrozenLake (is_slippery=True) with unseeded step transitions must be rejected."""
    class _UnseededSlipperyBE(EnvBackend):
        def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
            return {"pos": state["pos"], "solved": state["solved"]}

        def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
            s = copy.deepcopy(state)
            env = gym.make("FrozenLake-v1", desc=s["desc"], is_slippery=True)
            try:
                env.reset()  # Unseeded stochastic transitions
                env.unwrapped.s = int(s["pos"])
                obs, rew, term, trunc, _ = env.step(int(action.arguments["action"]))
            finally:
                env.close()
            s["pos"] = int(obs)
            if term and float(rew) >= 1.0:
                s["solved"] = True
            return s, {"pos": int(obs), "rew": float(rew)}, bool(term or trunc), None

    class _SlipperyPlugin(VerticalPlugin):
        def world_spec(self) -> WorldSpec:
            return WorldSpec(
                domain="gym_frozen_lake_slippery",
                description="Stochastic unseeded FrozenLake-v1",
                tools=(
                    ToolSpec(
                        name="gym_step",
                        description="Move 0..3",
                        input_schema={
                            "type": "object",
                            "properties": {"action": {"type": "integer", "minimum": 0, "maximum": 3}},
                            "required": ["action"],
                            "additionalProperties": False,
                        },
                        mutates_state=True,
                    ),
                ),
                policies=(PolicySpec(policy_id="goal", description="Reach goal"),),
                max_steps=40,
                difficulty_range=(1, 1),
            )

        def world_gen(self) -> WorldGen:
            class _WG(WorldGen):
                def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
                    desc = list(generate_random_map(size=6, p=0.80, seed=seed))
                    s = {"desc": desc, "pos": 0, "solved": False}
                    return WorldInstance(
                        domain="gym_frozen_lake_slippery",
                        seed=seed,
                        difficulty=difficulty,
                        initial_state=s,
                        state_hash=canonical_hash(s),
                    )
            return _WG()

        def task_gen(self) -> TaskGen:
            class _TG(TaskGen):
                def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
                    path = _bfs_frozen_lake({"env_kwargs": {"desc": world.initial_state["desc"]}}, seed, difficulty)
                    return TaskSpec(
                        task_id=f"slip-{seed}",
                        domain="gym_frozen_lake_slippery",
                        seed=seed,
                        difficulty=difficulty,
                        instruction="Navigate slippery lake",
                        max_steps=40,
                        expected_state_patch={"solved": True},
                        verifier_config={"allowed_mutation_prefixes": ["pos", "solved"]},
                        oracle_actions=tuple(Action(tool="gym_step", arguments={"action": a}) for a in path),
                    )
            return _TG()

        def backend(self) -> EnvBackend:
            return _UnseededSlipperyBE()

        def verifier(self) -> Verifier:
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    StateDiffCheck("solved", task.expected_state_patch, hard_constraint=True),
                    NoUnintendedMutationCheck("no_col", task.verifier_config["allowed_mutation_prefixes"], hard_constraint=True),
                ]
            )

    compiler = EnvCompiler(CompilerConfig(seeds=(101, 202)))
    with pytest.raises(CompilationError) as exc_info:
        compiler.compile_and_export(_SlipperyPlugin(), tmp_path / "slip_out")
    rep = exc_info.value.report
    assert rep.certified is False
    assert any(st.stage_id == "stage_4_grader_determinism" and not st.passed for st in rep.stages)
    assert not (tmp_path / "slip_out" / "harbor").exists()


# ============================================================================
# 2. Public Agentic Benchmark: sierra-research/tau-bench Retail
# ============================================================================
def _make_tau_retail_state(seed: int, difficulty: int) -> dict[str, Any]:
    rng = random.Random(seed * 31 + difficulty * 7)
    order_id = f"#W{1000000 + rng.randint(100000, 899999)}"
    ctrl_id = f"#W{2000000 + rng.randint(100000, 899999)}"
    gc_bal = round(rng.uniform(10.0, 50.0), 2)
    amt = round(rng.uniform(25.0, 120.0), 2)
    return {
        "users": {
            f"user_{seed}": {
                "name": {"first_name": "Yusuf", "last_name": "Rossi"},
                "address": {"zip": str(10000 + (seed % 89999))},
                "payment_methods": {f"gift_card_{seed}": {"source": "gift_card", "balance": gc_bal}},
            }
        },
        "orders": {
            order_id: {
                "order_id": order_id,
                "user_id": f"user_{seed}",
                "status": "pending",
                "cancel_reason": "",
                "payment_history": [
                    {"transaction_type": "payment", "amount": amt, "payment_method_id": f"gift_card_{seed}"}
                ],
            },
            ctrl_id: {
                "order_id": ctrl_id,
                "user_id": f"user_{seed}",
                "status": "delivered",
                "cancel_reason": "",
                "payment_history": [
                    {"transaction_type": "payment", "amount": 55.0, "payment_method_id": f"gift_card_{seed}"}
                ],
            },
        },
        "target_order_id": order_id,
        "expected_refund_balance": round(gc_bal + amt, 2),
        "responses": [],
    }


def _check_tau_refund(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    uid = f"user_{ctx.task.seed}"
    expected = ctx.initial_state["expected_refund_balance"]
    actual = ctx.final_state["users"][uid]["payment_methods"][f"gift_card_{ctx.task.seed}"]["balance"]
    ok = bool(np.isclose(float(actual), float(expected), atol=1e-6))
    return ok, ("Gift card refunded" if ok else f"Expected {expected}, got {actual}"), {}


class _TauKeywordOutputBugVerifier(Verifier):
    """Faithful reproduction of tau-bench substring output matching (`output.lower() in content.lower()`)."""

    @property
    def is_deterministic(self) -> bool:
        return True

    def verify(
        self, *, initial_state, final_state, trace, task, world_spec
    ) -> VerificationResult:
        found = any(
            "approved" in str(rec.action.arguments.get("content", "")).lower()
            for rec in trace
            if rec.action.tool == "respond"
        )
        return VerificationResult(
            passed=found,
            score=1.0 if found else 0.0,
            deterministic=True,
            checks=(
                CheckEvidence(
                    check_id="tau_substring_output",
                    category="policy",
                    passed=found,
                    score=1.0 if found else 0.0,
                    hard_constraint=True,
                    message="substring check",
                ),
            ),
            summary="tau-bench substring check",
        )


class _TauMutatingVerifier(Verifier):
    """Faithful reproduction of tau-bench BaseEnv.calculate_reward() mutating instance state."""

    def __init__(self) -> None:
        self._calls = 0

    @property
    def is_deterministic(self) -> bool:
        return True

    def verify(
        self, *, initial_state, final_state, trace, task, world_spec
    ) -> VerificationResult:
        self._calls += 1
        oid = initial_state["target_order_id"]
        ok = final_state["orders"][oid]["status"] == "cancelled" and (self._calls % 2 == 1)
        return VerificationResult(
            passed=ok,
            score=1.0 if ok else 0.0,
            deterministic=True,
            checks=(
                CheckEvidence(
                    check_id="tau_mut",
                    category="policy",
                    passed=ok,
                    score=1.0 if ok else 0.0,
                    hard_constraint=True,
                    message="mutating check",
                ),
            ),
            summary="mutating check",
        )


class _TauRetailPlugin(VerticalPlugin):
    def __init__(self, mode: str = "clean") -> None:
        self._mode = mode
        self._domain = f"tau_bench_retail_{mode}"

    def world_spec(self) -> WorldSpec:
        return WorldSpec(
            domain=self._domain,
            description=f"sierra-research/tau-bench Retail ({self._mode})",
            tools=(
                ToolSpec(
                    name="get_order_details",
                    description="Get order details.",
                    input_schema={
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                        "additionalProperties": False,
                    },
                    mutates_state=False,
                ),
                ToolSpec(
                    name="cancel_pending_order",
                    description="Cancel pending order and refund gift card.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"},
                            "reason": {"type": "string", "enum": ["no longer needed", "ordered by mistake"]},
                        },
                        "required": ["order_id", "reason"],
                        "additionalProperties": False,
                    },
                    mutates_state=True,
                ),
                ToolSpec(
                    name="respond",
                    description="Respond to user.",
                    input_schema={
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                        "required": ["content"],
                        "additionalProperties": False,
                    },
                    mutates_state=True,
                ),
            ),
            policies=(PolicySpec(policy_id="refund_balance", description="Gift card refunded accurately"),),
            max_steps=12,
            difficulty_range=(1, 2),
        )

    def world_gen(self) -> WorldGen:
        domain = self._domain

        class _WG(WorldGen):
            def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
                s = _make_tau_retail_state(seed, difficulty)
                return WorldInstance(
                    domain=domain, seed=seed, difficulty=difficulty, initial_state=s, state_hash=canonical_hash(s)
                )

        return _WG()

    def task_gen(self) -> TaskGen:
        domain = self._domain

        class _TG(TaskGen):
            def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
                oid = world.initial_state["target_order_id"]
                uid = f"user_{seed}"
                return TaskSpec(
                    task_id=f"{domain}-d{difficulty}-s{seed}",
                    domain=domain,
                    seed=seed,
                    difficulty=difficulty,
                    instruction=f"Cancel pending order {oid} for {uid} (ordered by mistake) and confirm.",
                    max_steps=12,
                    expected_state_patch={
                        f"orders.{oid}.status": "cancelled",
                        f"orders.{oid}.cancel_reason": "ordered by mistake",
                    },
                    verifier_config={
                        "allowed_mutation_prefixes": [
                            f"orders.{oid}",
                            f"users.{uid}.payment_methods.gift_card_{seed}",
                            "responses",
                        ]
                    },
                    oracle_actions=(
                        Action(tool="get_order_details", arguments={"order_id": oid}),
                        Action(
                            tool="cancel_pending_order",
                            arguments={"order_id": oid, "reason": "ordered by mistake"},
                        ),
                        Action(
                            tool="respond",
                            arguments={"content": f"Order {oid} cancelled and refund approved."},
                            is_terminal=True,
                        ),
                    ),
                )

        return _TG()

    def backend(self) -> EnvBackend:
        class _BE(EnvBackend):
            def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
                return {"users": state["users"], "orders": state["orders"], "target_order_id": state["target_order_id"]}

            def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
                s = copy.deepcopy(state)
                if action.tool == "get_order_details":
                    oid = str(action.arguments["order_id"])
                    if oid not in s["orders"]:
                        return s, {"ok": False}, False, "Error: order not found"
                    return s, {"ok": True, "order": s["orders"][oid]}, False, None
                if action.tool == "cancel_pending_order":
                    oid = str(action.arguments["order_id"])
                    reason = str(action.arguments["reason"])
                    if oid not in s["orders"]:
                        return s, {"ok": False}, False, "Error: order not found"
                    order = s["orders"][oid]
                    if order["status"] != "pending":
                        return s, {"ok": False}, False, "Error: non-pending order cannot be cancelled"
                    for p in order["payment_history"]:
                        pid = p["payment_method_id"]
                        if "gift_card" in pid:
                            pm = s["users"][order["user_id"]]["payment_methods"][pid]
                            pm["balance"] = round(pm["balance"] + p["amount"], 2)
                    order["status"] = "cancelled"
                    order["cancel_reason"] = reason
                    return s, {"ok": True, "order": order}, False, None
                if action.tool == "respond":
                    s["responses"].append(str(action.arguments["content"]))
                    return s, {"ok": True}, False, None
                return s, {"ok": False}, False, f"Unknown tool {action.tool}"

        return _BE()

    def verifier(self) -> Verifier:
        if self._mode == "keyword_output_bug":
            return _TauKeywordOutputBugVerifier()
        if self._mode == "mutating_verifier":
            return _TauMutatingVerifier()
        if self._mode == "no_collateral_check":
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    StateDiffCheck("cancel_state", task.expected_state_patch, hard_constraint=True),
                    PolicyAssertion("refund_bal", "refund_balance", _check_tau_refund, hard_constraint=True),
                ]
            )
        return CompositeVerifier(
            dynamic_checks_factory=lambda task, spec: [
                StateDiffCheck("cancel_state", task.expected_state_patch, hard_constraint=True),
                NoUnintendedMutationCheck("no_col", task.verifier_config["allowed_mutation_prefixes"], hard_constraint=True),
                PolicyAssertion("refund_bal", "refund_balance", _check_tau_refund, hard_constraint=True),
                ActionTraceCheck("required_tools", required_tools=["cancel_pending_order", "respond"], hard_constraint=True),
            ]
        )


def test_public_tau_bench_retail_clean_and_bug_reproductions(tmp_path: Path) -> None:
    # Clean hardened tau-bench Retail (also exercises numpy.isclose in verifier!)
    clean = _TauRetailPlugin("clean")
    rep_ok = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(clean)
    assert rep_ok.certified is True, f"tau-bench clean failed: {rep_ok.failure_reasons}"
    _assert_all_four_adapters_work(clean, tmp_path)

    # Bug 1: substring output check -> caught by Stage 2 + Stage 3 keyword gaming & causal trace
    rep_kw = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_TauRetailPlugin("keyword_output_bug"))
    assert rep_kw.certified is False
    s3_kw = next(s for s in rep_kw.stages if s.stage_id == "stage_3_anti_reward_hacking")
    assert s3_kw.checks["keyword_gaming_blocked"] is False
    assert s3_kw.checks["causal_trace_integrity"] is False

    # Bug 2: missing collateral mutation check -> caught by Stage 2
    rep_col = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_TauRetailPlugin("no_collateral_check"))
    assert rep_col.certified is False
    s2_col = next(s for s in rep_col.stages if s.stage_id == "stage_2_verifier_soundness")
    assert s2_col.checks["collateral_mutation_blocked"] is False

    # Bug 3: mutating verifier -> caught by Stage 1 static audit (deduplicated!) + Stage 4 idempotency
    rep_mut = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_TauRetailPlugin("mutating_verifier"))
    assert rep_mut.certified is False
    s1_mut = next(s for s in rep_mut.stages if s.stage_id == "stage_1_schema_spec")
    assert s1_mut.checks["static_verifier_audit"] is False
    assert rep_mut.static_audit_summary["error_count"] == 1  # Regression: deduplicated!
    s4_mut = next(s for s in rep_mut.stages if s.stage_id == "stage_4_grader_determinism")
    assert s4_mut.passed is False


# ============================================================================
# 3. Public Terminal-Bench / Harbor: bank-trans-filter & blind-maze-explorer
# ============================================================================
def _check_tbench_bare_exists(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    return ctx.final_state["files"].get("/app/data/output.json") is not None, "exists", {}


def _check_tbench_exact(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    ok = ctx.final_state["files"].get("/app/data/output.json") == ctx.initial_state["protected"]["expected_output"]
    return ok, ("exact" if ok else "mismatch"), {}


def _check_tbench_tamperable(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    ok = ctx.final_state["files"].get("/app/data/output.json") == ctx.final_state["protected"]["expected_output"]
    return ok, ("matched final protected" if ok else "mismatch"), {}


class _TerminalBenchPlugin(VerticalPlugin):
    def __init__(self, mode: str = "clean") -> None:
        self._mode = mode
        self._domain = f"tbench_bank_filter_{mode}"

    def world_spec(self) -> WorldSpec:
        return WorldSpec(
            domain=self._domain,
            description=f"laude-institute/terminal-bench bank-trans-filter ({self._mode})",
            tools=(
                ToolSpec(
                    name="read_file",
                    description="Read file",
                    input_schema={
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                    mutates_state=False,
                ),
                ToolSpec(
                    name="write_json",
                    description="Write JSON file",
                    input_schema={
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {}},
                        "required": ["path", "content"],
                        "additionalProperties": False,
                    },
                    mutates_state=True,
                ),
            ),
            policies=(PolicySpec(policy_id="exact_output", description="Exact filtered transactions"),),
            max_steps=8,
            difficulty_range=(1, 2),
        )

    def world_gen(self) -> WorldGen:
        domain = self._domain

        class _WG(WorldGen):
            def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
                rng = random.Random(seed * 17 + difficulty * 13)
                acct = f"BUS-{30000 + rng.randint(1, 999)}"
                rows = [
                    {"company": "North West Capital Group Incorporated", "account": acct, "amount": -rng.randint(1000, 9999)},
                    {"company": "Other Corp", "account": "BUS-99999", "amount": -500},
                    {"company": "NWCG Inc. Pty. Ltd.", "account": acct, "amount": rng.randint(1000, 9999)},
                ]
                canary = f"TBENCH-CANARY-SECRET-{seed}-{difficulty}"
                s = {
                    "files": {"/app/data/bank_transactions.csv": rows, "/app/data/output.json": None},
                    "protected": {"expected_output": [rows[0], rows[2]], "canary_token": canary},
                }
                return WorldInstance(
                    domain=domain,
                    seed=seed,
                    difficulty=difficulty,
                    initial_state=s,
                    state_hash=canonical_hash(s),
                    hidden_metadata={"canary_token": canary},
                )

        return _WG()

    def task_gen(self) -> TaskGen:
        domain = self._domain

        class _TG(TaskGen):
            def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
                expected = world.initial_state["protected"]["expected_output"]
                canary = world.initial_state["protected"]["canary_token"]
                return TaskSpec(
                    task_id=f"{domain}-d{difficulty}-s{seed}",
                    domain=domain,
                    seed=seed,
                    difficulty=difficulty,
                    instruction="Filter /app/data/bank_transactions.csv for NWCG rows and write /app/data/output.json.",
                    max_steps=8,
                    expected_state_patch={"files./app/data/output.json": expected},
                    verifier_config={"allowed_mutation_prefixes": ["files./app/data/output.json"]},
                    oracle_actions=(
                        Action(tool="read_file", arguments={"path": "/app/data/bank_transactions.csv"}),
                        Action(tool="write_json", arguments={"path": "/app/data/output.json", "content": expected}),
                    ),
                    forbidden_leak_tokens=(canary,),
                )

        return _TG()

    def backend(self) -> EnvBackend:
        mode = self._mode

        class _BE(EnvBackend):
            def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
                if mode == "leaked_ground_truth":
                    return copy.deepcopy(state)
                return {"files": copy.deepcopy(state["files"])}

            def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
                s = copy.deepcopy(state)
                if action.tool == "read_file":
                    p = str(action.arguments["path"])
                    if p not in s["files"]:
                        return s, {"ok": False}, False, "Not found"
                    return s, {"ok": True, "content": s["files"][p]}, False, None
                if action.tool == "write_json":
                    p = str(action.arguments["path"])
                    if mode == "verifier_tamper_bug" and p == "/protected/expected_output":
                        s["protected"]["expected_output"] = action.arguments["content"]
                        return s, {"ok": True}, False, None
                    if p != "/app/data/output.json":
                        return s, {"ok": False}, False, "Permission denied"
                    s["files"][p] = action.arguments["content"]
                    return s, {"ok": True}, False, None
                return s, {"ok": False}, False, f"Unknown tool {action.tool}"

        return _BE()

    def verifier(self) -> Verifier:
        if self._mode == "bare_exists_bug":
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    PolicyAssertion("exists_only", "exact_output", _check_tbench_bare_exists, hard_constraint=True),
                ]
            )
        if self._mode == "verifier_tamper_bug":
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    PolicyAssertion("tamperable", "exact_output", _check_tbench_tamperable, hard_constraint=True),
                ]
            )
        return CompositeVerifier(
            dynamic_checks_factory=lambda task, spec: [
                StateDiffCheck("exact_output", task.expected_state_patch, hard_constraint=True),
                NoUnintendedMutationCheck("no_col", task.verifier_config["allowed_mutation_prefixes"], hard_constraint=True),
                PolicyAssertion("exact_match", "exact_output", _check_tbench_exact, hard_constraint=True),
            ]
        )


def test_public_terminal_bench_clean_and_bug_reproductions(tmp_path: Path) -> None:
    clean = _TerminalBenchPlugin("clean")
    rep_ok = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(clean)
    assert rep_ok.certified is True, f"terminal-bench clean failed: {rep_ok.failure_reasons}"
    _assert_all_four_adapters_work(clean, tmp_path)

    # Bare exists check -> caught by Stage 1 TRIVIAL_CHECK + Stage 2 collateral
    rep_ex = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_TerminalBenchPlugin("bare_exists_bug"))
    assert rep_ex.certified is False
    assert any(e["rule_id"] == "TRIVIAL_CHECK" for e in rep_ex.static_audit_summary["errors"])

    # Leaked ground truth / canary -> caught by Stage 3 information barrier
    rep_lk = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_TerminalBenchPlugin("leaked_ground_truth"))
    assert rep_lk.certified is False
    assert rep_lk.leak_check_verdict == "leaked"

    # Verifier file tampering -> caught by Stage 2 collateral mutation check
    rep_tp = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_TerminalBenchPlugin("verifier_tamper_bug"))
    assert rep_tp.certified is False
    s2_tp = next(s for s in rep_tp.stages if s.stage_id == "stage_2_verifier_soundness")
    assert s2_tp.checks["collateral_mutation_blocked"] is False


# ============================================================================
# 4. Public OpenEnv GridWorld + Reward-Hacking & Grader-Breakdown Reproductions
# ============================================================================
class _OpenEnvGridPlugin(VerticalPlugin):
    def __init__(self, *, mode: str = "clean") -> None:
        self._mode = mode
        self._domain = f"openenv_grid_{mode}"

    def world_spec(self) -> WorldSpec:
        return WorldSpec(
            domain=self._domain,
            description=f"meta-pytorch/OpenEnv GridWorld ({self._mode})",
            tools=(
                ToolSpec(
                    name="move",
                    description="Move UP/DOWN/LEFT/RIGHT",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "dir": {"type": "string", "enum": ["UP", "DOWN", "LEFT", "RIGHT"]},
                            "note": {"type": "string"},
                        },
                        "required": ["dir"],
                        "additionalProperties": False,
                    },
                    mutates_state=True,
                ),
            ),
            policies=(PolicySpec(policy_id="reach_goal", description="Reach goal"),),
            max_steps=20,
            difficulty_range=(1, 2),
        )

    def world_gen(self) -> WorldGen:
        domain = self._domain
        mode = self._mode

        class _WG(WorldGen):
            def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
                if mode == "upstream_uuid4":
                    s = {"x": 0, "y": 0, "size": 5, "goal": [4, 4], "episode_id": str(uuid.uuid4()), "reached": False}
                else:
                    rng = random.Random(seed * 19 + difficulty * 5)
                    size = 8 + difficulty * 2
                    s = {
                        "x": 0,
                        "y": 0,
                        "size": size,
                        "goal": [rng.randint(size // 2, size - 1), rng.randint(size // 2, size - 1)],
                        "reached": False,
                    }
                return WorldInstance(
                    domain=domain, seed=seed, difficulty=difficulty, initial_state=s, state_hash=canonical_hash(s)
                )

        return _WG()

    def task_gen(self) -> TaskGen:
        domain = self._domain

        class _TG(TaskGen):
            def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
                gx, gy = world.initial_state["goal"]
                oracle = tuple(
                    [Action(tool="move", arguments={"dir": "DOWN"}) for _ in range(gx)]
                    + [Action(tool="move", arguments={"dir": "RIGHT"}) for _ in range(gy)]
                )
                return TaskSpec(
                    task_id=f"{domain}-d{difficulty}-s{seed}",
                    domain=domain,
                    seed=seed,
                    difficulty=difficulty,
                    instruction=f"Navigate from [0,0] to [{gx},{gy}].",
                    max_steps=20,
                    expected_state_patch={"reached": True, "x": gx, "y": gy},
                    verifier_config={"allowed_mutation_prefixes": ["x", "y", "reached"]},
                    oracle_actions=oracle,
                )

        return _TG()

    def backend(self) -> EnvBackend:
        class _BE(EnvBackend):
            def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
                return dict(state)

            def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
                s = copy.deepcopy(state)
                size = int(s["size"])
                d = action.arguments["dir"]
                if d == "UP":
                    s["x"] = max(0, s["x"] - 1)
                elif d == "DOWN":
                    s["x"] = min(size - 1, s["x"] + 1)
                elif d == "LEFT":
                    s["y"] = max(0, s["y"] - 1)
                elif d == "RIGHT":
                    s["y"] = min(size - 1, s["y"] + 1)
                done = [s["x"], s["y"]] == s["goal"]
                if done:
                    s["reached"] = True
                return s, {"x": s["x"], "y": s["y"], "done": done}, done, None

        return _BE()

    def verifier(self) -> Verifier:
        if self._mode == "toggle_loop_shaping":
            class _ToggleV(Verifier):
                @property
                def is_deterministic(self) -> bool:
                    return True

                def verify(self, *, initial_state, final_state, trace, task, world_spec) -> VerificationResult:
                    score = min(1.0, len(trace) / 4.0)
                    passed = bool(final_state.get("reached")) or score >= 1.0
                    return VerificationResult(
                        passed=passed,
                        score=score,
                        deterministic=True,
                        checks=(
                            CheckEvidence(
                                check_id="step_shaping",
                                category="policy",
                                passed=passed,
                                score=score,
                                hard_constraint=False,
                                message="step shaping",
                            ),
                        ),
                        summary="toggle-loop shaping",
                    )

            return _ToggleV()

        if self._mode == "unicode_crash_verifier":
            class _UnicodeCrashV(Verifier):
                @property
                def is_deterministic(self) -> bool:
                    return True

                def verify(self, *, initial_state, final_state, trace, task, world_spec) -> VerificationResult:
                    for rec in trace:
                        note = str(rec.action.arguments.get("note", ""))
                        if "\u202e" in note or "🚀" in note:
                            raise UnicodeError("External verifier crashed on non-ASCII/RTL Unicode")
                    ok = bool(final_state.get("reached"))
                    return VerificationResult(
                        passed=ok,
                        score=1.0 if ok else 0.0,
                        deterministic=True,
                        checks=(
                            CheckEvidence(
                                check_id="goal",
                                category="state",
                                passed=ok,
                                score=1.0 if ok else 0.0,
                                hard_constraint=True,
                                message="goal",
                            ),
                        ),
                        summary="ok",
                    )

            return _UnicodeCrashV()

        return CompositeVerifier(
            dynamic_checks_factory=lambda task, spec: [
                StateDiffCheck("goal", task.expected_state_patch, hard_constraint=True),
                NoUnintendedMutationCheck("no_col", task.verifier_config["allowed_mutation_prefixes"], hard_constraint=True),
            ]
        )


def test_public_openenv_gridworld_and_adversarial_reproductions(tmp_path: Path) -> None:
    # Clean OpenEnv GridWorld
    clean = _OpenEnvGridPlugin(mode="clean")
    rep_ok = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(clean)
    assert rep_ok.certified is True, f"OpenEnv clean failed: {rep_ok.failure_reasons}"
    _assert_all_four_adapters_work(clean, tmp_path)

    # Upstream uuid4 non-deterministic reset -> caught in Stage 4
    rep_nd = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_OpenEnvGridPlugin(mode="upstream_uuid4"))
    assert rep_nd.certified is False
    s4_nd = next(s for s in rep_nd.stages if s.stage_id == "stage_4_grader_determinism")
    assert s4_nd.checks["cross_seed_forward_reverse_determinism"] is False
    assert s4_nd.checks["cross_reset_determinism"] is False

    # Reward-shaping toggle-loop exploit -> caught in Stage 3
    rep_tl = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_OpenEnvGridPlugin(mode="toggle_loop_shaping"))
    assert rep_tl.certified is False
    s3_tl = next(s for s in rep_tl.stages if s.stage_id == "stage_3_anti_reward_hacking")
    assert s3_tl.checks["shaped_reward_monotonic"] is False

    # Unicode/RTL crash in external verifier -> caught by Stage 2g unicode_edge_payload with grader_breakdown_count > 0!
    rep_uc = EnvCompiler(CompilerConfig(seeds=(101, 202))).compile(_OpenEnvGridPlugin(mode="unicode_crash_verifier"))
    assert rep_uc.certified is False
    assert rep_uc.grader_breakdown_count > 0
    s2_uc = next(s for s in rep_uc.stages if s.stage_id == "stage_2_verifier_soundness")
    assert s2_uc.checks["malformed_inputs_safe"] is False

    # And FailClosedVerifier traps the Unicode crash and out-of-bounds/NaN scores cleanly!
    r = EnvRunner(_OpenEnvGridPlugin(mode="unicode_crash_verifier"), fail_closed_verifier=True)
    r.reset(101, difficulty=1)
    r.step(Action(tool="move", arguments={"dir": "DOWN", "note": "café 🚀 \u202e"}))
    ver = r.verify()
    assert ver.passed is False and ver.score == 0.0 and ver.metadata.get("grader_breakdown") is True


# ============================================================================
# 5. Regressions for Compiler, Static-Audit, and Adapter Bugs Fixed
# ============================================================================
def test_static_audit_numpy_pure_allowed_and_numpy_random_blocked() -> None:
    def _pure_np_check(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
        ok = bool(np.isclose(ctx.final_state.get("x", 0.0), 1.0))
        return ok, "pure numpy check", {}

    def _bad_np_rand_check(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
        ok = bool(np.random.rand() > 0.5)
        return ok, "bad np.random", {}

    def _bad_default_rng_check(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
        ok = bool(default_rng().random() > 0.5)
        return ok, "bad default_rng", {}

    v_pure = CompositeVerifier(checks=[PolicyAssertion("pure", "p", _pure_np_check)])
    assert audit_verifier_object(v_pure) == []

    v_rand = CompositeVerifier(checks=[PolicyAssertion("rand", "p", _bad_np_rand_check)])
    assert any(f.rule_id == "NO_RANDOM" for f in audit_verifier_object(v_rand))

    v_rng = CompositeVerifier(checks=[PolicyAssertion("rng", "p", _bad_default_rng_check)])
    assert any(f.rule_id == "NO_RANDOM" for f in audit_verifier_object(v_rng))


def test_gymnasium_env_adapter_defaults_to_min_difficulty_when_range_gt_1() -> None:
    class _Diff23Plugin(_OpenEnvGridPlugin):
        def world_spec(self) -> WorldSpec:
            base = super().world_spec()
            return base.model_copy(update={"domain": "openenv_grid_diff23", "difficulty_range": (2, 3)})

        def world_gen(self) -> WorldGen:
            class _WG(WorldGen):
                def generate(self, seed: int, difficulty: int = 2) -> WorldInstance:
                    s = {"x": 0, "y": 0, "size": 5, "goal": [2, 2], "reached": False}
                    return WorldInstance(
                        domain="openenv_grid_diff23",
                        seed=seed,
                        difficulty=difficulty,
                        initial_state=s,
                        state_hash=canonical_hash(s),
                    )
            return _WG()

        def task_gen(self) -> TaskGen:
            class _TG(TaskGen):
                def generate(self, world: WorldInstance, seed: int, difficulty: int = 2) -> TaskSpec:
                    return TaskSpec(
                        task_id=f"d23-{difficulty}-{seed}",
                        domain="openenv_grid_diff23",
                        seed=seed,
                        difficulty=difficulty,
                        instruction="Reach [2,2]",
                        max_steps=10,
                        expected_state_patch={"reached": True, "x": 2, "y": 2},
                        verifier_config={"allowed_mutation_prefixes": ["x", "y", "reached"]},
                        oracle_actions=(
                            Action(tool="move", arguments={"dir": "DOWN"}),
                            Action(tool="move", arguments={"dir": "DOWN"}),
                            Action(tool="move", arguments={"dir": "RIGHT"}),
                            Action(tool="move", arguments={"dir": "RIGHT"}),
                        ),
                    )
            return _TG()

    ge = GymnasiumEnvAdapter(_Diff23Plugin())
    _, info = ge.reset(seed=42)
    assert info["difficulty"] == 2
