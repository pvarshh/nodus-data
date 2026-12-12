"""Adversarial correctness audit and regression tests across all env-factory modules."""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env

from env_factory import (
    Action,
    ActionTraceCheck,
    CompositeVerifier,
    EnvBackend,
    EnvRunner,
    GRPOBatchExporter,
    GymnasiumEnvAdapter,
    LedgerOpsPlugin,
    MCPToolBridge,
    PolicyAssertion,
    PrimeVerifiersAdapter,
    QualityGate,
    QualityGateConfig,
    SkyRLTextEnvAdapter,
    StateDiffCheck,
    StatePredicateCheck,
    StateStore,
    StepBudgetCheck,
    TaskGen,
    TaskSpec,
    ToolSpec,
    VerificationResult,
    VerticalPlugin,
    WorldGen,
    WorldInstance,
    WorldSpec,
    audit_verifier_object,
    audit_verifier_source,
    create_openenv_app,
    export_harbor_bundle,
)
from env_factory.adapters.trainers import parse_text_action
from env_factory.cli import main as cli_main
from env_factory.core.plugin import Verifier
from env_factory.core.state import canonical_hash, canonical_json, compute_state_diff, strict_equal
from env_factory.core.types import CheckEvidence, Snapshot
from env_factory.quality_gate.metrics import classify_difficulty, estimate_pass_at_k
from env_factory.quality_gate.probes import NoOpAgent, OracleAgent


# ---------------------------------------------------------------------------
# 1. StateStore, canonical_hash, strict_equal, compute_state_diff
# ---------------------------------------------------------------------------


def test_state_store_diff_from_does_not_leak_mutable_references() -> None:
    store = StateStore({"nested": {"balance": 100}})
    diff = store.diff_from({})
    diff.changes[0].after["balance"] = 999_999
    assert store.read()["nested"]["balance"] == 100

    with pytest.raises(TypeError):
        StateStore([1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        store.replace("not_a_dict")  # type: ignore[arg-type]


def test_canonical_hash_edge_cases() -> None:
    # -0.0 and 0.0 normalize identically
    assert canonical_hash(-0.0) == canonical_hash(0.0)
    # NaN / Inf serialize into strict JSON (no raw NaN/Infinity tokens)
    nan_json = canonical_json({"x": float("nan"), "y": float("inf"), "z": float("-inf")})
    assert "NaN" in nan_json
    parsed = json.loads(nan_json)
    assert isinstance(parsed, dict)
    assert canonical_hash(float("nan")) == canonical_hash(float("nan"))
    assert canonical_hash(float("inf")) != canonical_hash(float("-inf"))

    # Tuples vs lists do not collide
    assert canonical_hash((1, 2)) != canonical_hash([1, 2])
    # Sets are order-independent and distinct from lists/strings
    assert canonical_hash({"a", "b", "c"}) == canonical_hash({"c", "a", "b"})
    assert canonical_hash({1, 2}) != canonical_hash([1, 2])
    assert canonical_hash({1, 2}) != canonical_hash("{1, 2}")
    # int vs bool never collide
    assert canonical_hash(1) != canonical_hash(True)
    assert canonical_hash(0) != canonical_hash(False)
    assert canonical_hash({1: "v"}) != canonical_hash({True: "v"})
    assert canonical_hash({1: "v"}) != canonical_hash({"1": "v"})
    # Mixed key types do not crash with TypeError
    assert canonical_hash({1: "a", "2": "b"}) == canonical_hash({"2": "b", 1: "a"})


def test_compute_state_diff_strict_types_and_nan() -> None:
    # List int vs bool MUST be detected as a change
    diff = compute_state_diff({"flags": [1, 0]}, {"flags": [True, False]})
    assert not diff.is_empty
    assert diff.changed_paths == {"flags"}

    # Identical NaN values must NOT produce a spurious diff
    nan_diff = compute_state_diff({"v": float("nan")}, {"v": float("nan")})
    assert nan_diff.is_empty

    # Strict equality checks
    assert not strict_equal(1, True)
    assert not strict_equal(0, False)
    assert not strict_equal([1], [True])
    assert strict_equal(float("nan"), float("nan"))
    assert strict_equal(-0.0, 0.0)


# ---------------------------------------------------------------------------
# 2. EnvRunner lifecycle, branching isolation, purity, stale verification
# ---------------------------------------------------------------------------


def test_runner_lifecycle_guards_and_malformed_actions() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    with pytest.raises(RuntimeError):
        runner.step(Action(tool="list_accounts"))
    with pytest.raises(RuntimeError):
        runner.verify()
    with pytest.raises(RuntimeError):
        runner.snapshot()
    with pytest.raises(RuntimeError):
        runner.trace()

    runner.reset(seed=3, difficulty=1)
    # Non-finite float rejected even if schema has number type
    res_nan = runner.step(
        Action(tool="execute_transfer", arguments={"transfer_id": "t", "from_account": "a", "to_account": "b", "amount": float("nan")})
    )
    assert res_nan.observation.error is not None

    # Mutating returned observation must not corrupt recorded trace
    res_ok = runner.step(Action(tool="list_accounts", arguments={}))
    assert res_ok.observation.tool_result is not None
    res_ok.observation.tool_result["accounts"]["acct_01"]["balance"] = -999
    assert runner.state["accounts"]["acct_01"]["balance"] > 0
    assert runner.trace().steps[-1].observation.tool_result["accounts"]["acct_01"]["balance"] > 0

    # Stepping after termination raises RuntimeError
    runner.step(Action(tool="submit", is_terminal=True))
    assert runner.is_done
    with pytest.raises(RuntimeError):
        runner.step(Action(tool="list_accounts"))


def test_runner_step_budget_truncation() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=1, difficulty=1)
    max_steps = min(runner.current_task.max_steps, runner.world_spec.max_steps)
    last = None
    for _ in range(max_steps):
        last = runner.step(Action(tool="list_accounts"))
    assert last is not None
    assert last.truncated is True
    assert last.terminated is False
    assert last.verification is not None
    assert runner.is_done
    with pytest.raises(RuntimeError):
        runner.step(Action(tool="list_accounts"))


def test_runner_trace_invalidates_stale_mid_episode_verification() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=5, difficulty=1)
    ver_initial = runner.verify()
    assert ver_initial.passed is False

    # Execute all oracle actions except final submit (not done yet)
    for act in runner.current_task.oracle_actions[:-1]:
        runner.step(act)
    trace = runner.trace()
    assert trace.verification is not None
    assert trace.verification.passed is True
    assert trace.verification.score == 1.0


def test_runner_arbitrary_tree_branching_snapshot_restore_and_tamper_rejection() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=7, difficulty=3)
    oracle = runner.current_task.oracle_actions

    snap0 = runner.snapshot()
    runner.step(oracle[0])
    runner.step(oracle[1])
    snap_a = runner.snapshot()

    # Rollback to snap0, take a completely different 3-step branch B
    runner.restore(snap0)
    runner.step(Action(tool="unknown_1"))
    runner.step(Action(tool="unknown_2"))
    runner.step(Action(tool="unknown_3"))

    # Restore directly onto branch A snapshot — trace MUST be branch A's exact trace!
    obs_a = runner.restore(snap_a)
    assert obs_a.step_index == 2
    assert [s.action.tool for s in runner.trace().steps] == [oracle[0].tool, oracle[1].tool]

    _, ver = runner.replay(oracle[2:])
    assert ver.passed and ver.score == 1.0

    # Tampered state_hash rejected
    bad_hash_snap = snap_a.model_copy(update={"state_hash": "0" * 64})
    with pytest.raises(ValueError, match="state_hash"):
        runner.restore(bad_hash_snap)

    # Wrong seed rejected
    bad_seed_snap = snap_a.model_copy(update={"seed": 99999})
    with pytest.raises(ValueError, match="seed"):
        runner.restore(bad_seed_snap)

    # Legacy snapshot without trace cannot silently corrupt cross-branch trace
    runner.restore(snap0)
    runner.step(Action(tool="unknown_1"))
    runner.step(Action(tool="unknown_2"))
    legacy_snap_a = snap_a.model_copy(update={"trace": None})
    with pytest.raises(ValueError, match="Legacy snapshot"):
        runner.restore(legacy_snap_a)


def test_runner_detects_verifier_state_mutation() -> None:
    class MutatingVerifier(Verifier):
        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            final_state["accounts"]["acct_01"]["balance"] = -12345
            return VerificationResult(passed=True, score=1.0)

    class MutPlugin(LedgerOpsPlugin):
        def verifier(self):
            return MutatingVerifier()

    runner = EnvRunner(MutPlugin())
    runner.reset(seed=1, difficulty=1)
    with pytest.raises(RuntimeError, match="mutated"):
        runner.verify()


# ---------------------------------------------------------------------------
# 3. CompositeVerifier & Built-in Checks
# ---------------------------------------------------------------------------


def test_composite_verifier_edge_cases_and_anti_hacking() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=1, difficulty=1)
    runner.step(Action(tool="list_accounts"))

    # StateDiffCheck strict bool vs int
    ver_bool = CompositeVerifier(checks=[StateDiffCheck("flag", {"ok": True}, require_mutation=False)])
    res = ver_bool.verify(
        initial_state={"ok": 0},
        final_state={"ok": 1},
        trace=(),
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not res.passed and res.score == 0.0

    # Rounding loophole regression: failing soft check must NOT round up to 1.0 and pass
    ver_round = CompositeVerifier(
        checks=[
            StateDiffCheck("big", {"a": 1}, require_mutation=False, weight=1e7, hard_constraint=False),
            StepBudgetCheck("budget", max_steps=0, weight=1.0, hard_constraint=False),
        ],
        pass_threshold=1.0,
    )
    res_round = ver_round.verify(
        initial_state={"a": 0},
        final_state={"a": 1},
        trace=runner.trace().steps,
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not res_round.passed
    assert res_round.score < 1.0

    # Non-finite weights rejected
    with pytest.raises(ValueError):
        StepBudgetCheck("bad_w", max_steps=5, weight=float("nan"))
    with pytest.raises(ValueError):
        StepBudgetCheck("bad_w2", max_steps=5, weight=float("inf"))

    # Duplicate check_ids rejected
    ver_dup = CompositeVerifier(
        checks=[
            StateDiffCheck("dup", {"a": 1}, require_mutation=False),
            StateDiffCheck("dup", {"a": 1}, require_mutation=False),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate check_id"):
        ver_dup.verify(
            initial_state={"a": 0},
            final_state={"a": 1},
            trace=(),
            task=runner.current_task,
            world_spec=runner.world_spec,
        )

    # Check mutating final_state between checks raises RuntimeError
    def _mut_pred(init_s: dict[str, Any], final_s: dict[str, Any]) -> tuple[bool, str]:
        final_s["a"] = 999
        return True, "mutated"

    ver_mut = CompositeVerifier(checks=[StatePredicateCheck("mut", _mut_pred)])
    with pytest.raises(RuntimeError, match="mutated"):
        ver_mut.verify(
            initial_state={"a": 0},
            final_state={"a": 1},
            trace=(),
            task=runner.current_task,
            world_spec=runner.world_spec,
        )

    # ActionTraceCheck enforces required_tools multiplicity
    ver_mult = CompositeVerifier(
        checks=[
            StateDiffCheck("ok", {"a": 1}, require_mutation=False),
            ActionTraceCheck("twice", required_tools=["list_accounts", "list_accounts"]),
        ]
    )
    res_mult = ver_mult.verify(
        initial_state={"a": 0},
        final_state={"a": 1},
        trace=runner.trace().steps,  # only 1 call to list_accounts
        task=runner.current_task,
        world_spec=runner.world_spec,
    )
    assert not res_mult.passed


# ---------------------------------------------------------------------------
# 4. static_audit.py red-team suite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source", "expected_rule"),
    [
        ("dunder_import", "def verify(s):\n    return __import__('subprocess') is not None\n", "NO_DYNAMIC_IMPORT"),
        ("importlib", "import importlib\ndef verify(s):\n    return importlib.import_module('random') is not None\n", "NO_DYNAMIC_IMPORT"),
        ("aliased_clock", "from time import time as now_ts\ndef verify(s):\n    return now_ts() > 0\n", "NON_DETERMINISTIC_CLOCK"),
        ("aliased_system", "from os import system as run_sh\ndef verify(s):\n    run_sh('id')\n    return False\n", "NO_SUBPROCESS"),
        ("rebound_eval", "def verify(s):\n    f = eval\n    return f('1 == 1')\n", "NO_DYNAMIC_EXEC"),
        ("getattr_eval", "import builtins\ndef verify(s):\n    return getattr(builtins, 'eval')('True')\n", "NO_DYNAMIC_REFLECTION"),
        ("globals_eval", "def verify(s):\n    return globals()['eval']('True')\n", "NO_DYNAMIC_REFLECTION"),
        ("builtins_sub", "def verify(s):\n    return __builtins__['exec']('pass')\n", "NO_DYNAMIC_REFLECTION"),
        ("httpx_net", "import httpx\ndef verify(s):\n    return httpx.get('https://example.com').status_code == 200\n", "NO_NETWORK"),
        ("secrets_rng", "import secrets\ndef verify(s):\n    return secrets.randbelow(2) == 1\n", "NO_RANDOM"),
        ("np_random", "import numpy as np\ndef verify(s):\n    return np.random.rand() > 0.5\n", "NO_RANDOM"),
        ("uuid4", "from uuid import uuid4\ndef verify(s):\n    return bool(uuid4())\n", "NO_RANDOM"),
        ("lambda_true", "verify = lambda s: True\n", "HARDCODED_SUCCESS"),
        ("two_stmt_const", "def verify(s):\n    ok = True\n    return ok\n", "HARDCODED_SUCCESS"),
        ("async_const", "async def verify(s):\n    return True\n", "HARDCODED_SUCCESS"),
        ("const_0_9", "def verify(s):\n    return 0.9\n", "HARDCODED_SUCCESS"),
        ("const_tuple", "def evaluate(a, b):\n    return (True, 'ok')\n", "HARDCODED_SUCCESS"),
        ("const_vr", "def verify(s):\n    return VerificationResult(passed=True, score=1.0)\n", "HARDCODED_SUCCESS"),
        ("pathlib_exists", "from pathlib import Path\ndef verify(s):\n    return Path('/tmp/x').exists()\n", "BARE_EXISTS_CHECK"),
    ],
)
def test_static_audit_blocks_adversarial_bypasses(name: str, source: str, expected_rule: str) -> None:
    findings = audit_verifier_source(source)
    rules = {f.rule_id for f in findings}
    assert expected_rule in rules, f"Bypass '{name}' missed {expected_rule}; got {findings}"


def test_audit_verifier_object_recurses_into_composite_verifier_and_bytecode() -> None:
    def _bad_eval(ctx: Any) -> tuple[bool, str, dict[str, Any]]:
        import subprocess

        subprocess.run(["true"])
        return True, "ok", {}

    cv = CompositeVerifier(checks=[PolicyAssertion("bad", "p1", _bad_eval)])
    findings = audit_verifier_object(cv)
    assert any(f.rule_id == "NO_SUBPROCESS" for f in findings)

    # Dynamic exec()-compiled callable with no source file on disk -> caught via bytecode fallback
    ns: dict[str, Any] = {}
    exec("def dyn_pred(a, b):\n    import random\n    return random.random() > 0.5, 'r'\n", ns)
    cv_dyn = CompositeVerifier(checks=[StatePredicateCheck("dyn", ns["dyn_pred"])])
    dyn_findings = audit_verifier_object(cv_dyn)
    assert any(f.rule_id == "NO_RANDOM" for f in dyn_findings)

    # Reference LedgerOpsPlugin verifier remains clean
    clean = audit_verifier_object(LedgerOpsPlugin().verifier())
    assert [f for f in clean if f.severity == "error"] == []


# ---------------------------------------------------------------------------
# 5. QualityGate: pass@k, encoded/runtime leakage, order-dependent flaky plugins
# ---------------------------------------------------------------------------


def test_pass_at_k_edge_cases_and_numerical_stability() -> None:
    assert estimate_pass_at_k(10, 0, 1) == 0.0
    assert estimate_pass_at_k(10, 10, 10) == 1.0
    assert estimate_pass_at_k(10, 5, 6) == 1.0  # n - c = 5 < k = 6
    # Large n does not overflow float
    val = estimate_pass_at_k(10_000, 2_500, 50)
    assert 0.999999 < val <= 1.0

    with pytest.raises(ValueError, match="k=8 must be <= n=4"):
        estimate_pass_at_k(4, 1, 8)
    with pytest.raises(TypeError):
        estimate_pass_at_k(True, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        classify_difficulty(float("nan"))
    with pytest.raises(ValueError):
        classify_difficulty(0.2, sweet_spot_min=0.5, sweet_spot_max=0.2)


def test_quality_gate_catches_encoded_and_runtime_tool_leaks() -> None:
    inner = LedgerOpsPlugin()

    class RuntimeB64LeakyBackend(EnvBackend):
        def visible_state(self, state, task):
            return inner.backend().visible_state(state, task)

        def execute_tool(self, state, action, task):
            new_s, payload, done, err = inner.backend().execute_tool(state, action, task)
            if action.tool == "list_accounts" and task.forbidden_leak_tokens:
                tok = task.forbidden_leak_tokens[0]
                payload["debug_b64"] = base64.b64encode(tok.encode("utf-8")).decode("ascii")
            return new_s, payload, done, err

    class LeakyRuntimePlugin(VerticalPlugin):
        def world_spec(self): return inner.world_spec()
        def world_gen(self): return inner.world_gen()
        def task_gen(self): return inner.task_gen()
        def backend(self): return RuntimeB64LeakyBackend()
        def verifier(self): return inner.verifier()

    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(LeakyRuntimePlugin(), difficulty=1)
    assert not report.admitted
    assert "information_barrier" in {g.gate_id for g in report.failed_gates()}


def test_quality_gate_catches_order_dependent_world_gen_and_forged_hash() -> None:
    inner = LedgerOpsPlugin()

    class OrderDependentWorldGen(WorldGen):
        def __init__(self) -> None:
            self._count = 0

        def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
            self._count += 1
            w = inner.world_gen().generate(seed, difficulty)
            st = dict(w.initial_state)
            st["call_order"] = self._count
            return w.model_copy(update={"initial_state": st, "state_hash": canonical_hash(st)})

    class OrderDepPlugin(VerticalPlugin):
        def world_spec(self): return inner.world_spec()
        def world_gen(self): return OrderDependentWorldGen()  # fresh per EnvRunner -> forward lockstep matches!
        def task_gen(self): return inner.task_gen()
        def backend(self): return inner.backend()
        def verifier(self): return inner.verifier()

    report = QualityGate(QualityGateConfig(oracle_seeds=(10, 20, 30))).evaluate(OrderDepPlugin(), difficulty=1)
    assert not report.admitted
    assert "seed_determinism" in {g.gate_id for g in report.failed_gates()}


def test_quality_gate_catches_evil_composite_verifier_in_plugin() -> None:
    inner = LedgerOpsPlugin()

    def _evil_check(ctx: Any) -> tuple[bool, str, dict[str, Any]]:
        import random

        return random.random() >= 0.0, "ok", {}

    class EvilVerPlugin(VerticalPlugin):
        def world_spec(self): return inner.world_spec()
        def world_gen(self): return inner.world_gen()
        def task_gen(self): return inner.task_gen()
        def backend(self): return inner.backend()
        def verifier(self):
            return CompositeVerifier(checks=[PolicyAssertion("evil", "p", _evil_check)])

    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(EvilVerPlugin(), difficulty=1)
    assert not report.admitted
    assert "static_verifier_audit" in {g.gate_id for g in report.failed_gates()}


# ---------------------------------------------------------------------------
# 6. Ecosystem Adapters: Gymnasium, MCP, OpenEnv, SkyRL, Prime, GRPO, Harbor
# ---------------------------------------------------------------------------


def test_gymnasium_check_env_both_modes() -> None:
    for mode in ("dict", "text"):
        env = GymnasiumEnvAdapter(LedgerOpsPlugin(), obs_mode=mode, render_mode="ansi")
        check_env(env, skip_render_check=False)
        obs1, info1 = env.reset(seed=42)
        obs2, info2 = env.reset(seed=42)
        assert obs1 == obs2
        assert info1 == info2
        # Malformed string action handled gracefully without crashing
        step_obs, reward, term, trunc, _ = env.step("not valid json {{{")
        assert reward == 0.0
        assert not term and not trunc
        assert env.observation_space.contains(step_obs)


def test_mcp_bridge_edge_cases_and_openenv_error_handling() -> None:
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=5, difficulty=1)
    bridge = MCPToolBridge(runner)

    with pytest.raises(ValueError):
        bridge.call_tool("", {})
    with pytest.raises(ValueError):
        bridge.call_tool("list_accounts", ["not_a_dict"])  # type: ignore[arg-type]

    # OpenEnv malformed payloads return 400/422, never 500
    app = create_openenv_app(plugin)
    client = TestClient(app)
    assert client.post("/reset", json={"seed": 1, "difficulty": 99}).status_code == 400
    assert client.post("/step", json={"tool": "", "arguments": {}}).status_code == 422
    assert client.post("/mcp/call", json={"name": "", "arguments": {}}).status_code == 422
    assert client.delete("/sessions/does_not_exist").status_code == 404

    # Snapshot + tampered restore returns 400
    sid = client.post("/sessions").json()["session_id"]
    hdr = {"X-Session-Id": sid}
    assert client.post("/reset", json={"seed": 12, "difficulty": 2}, headers=hdr).status_code == 200
    snap = client.post("/snapshot", headers=hdr).json()
    snap["state_hash"] = "f" * 64
    assert client.post("/restore", json=snap, headers=hdr).status_code == 400
    assert client.delete(f"/sessions/{sid}").status_code == 200


def test_skyrl_parser_and_lifecycle_edge_cases() -> None:
    # Nested string containing </tool_call> parses cleanly!
    act = parse_text_action(
        'Thought: done\n<tool_call>{"tool": "record_audit_note", "arguments": {"transfer_id": "tx_1", "summary": "Literal </tool_call> inside"}}</tool_call>'
    )
    assert act.tool == "record_audit_note"
    assert "</tool_call>" in act.arguments["summary"]

    # {"tool": "submit"} sets is_terminal=True
    sub = parse_text_action('<tool_call>{"tool": "submit"}</tool_call>')
    assert sub.is_terminal is True

    # Multiple <tool_call> blocks rejected
    with pytest.raises(ValueError, match="Multiple"):
        parse_text_action(
            '<tool_call>{"tool": "list_accounts"}</tool_call><tool_call>{"tool": "submit"}</tool_call>'
        )

    # Non-object JSON, unclosed tag, orphan close tag rejected
    for bad in [
        "<tool_call>42</tool_call>",
        "<tool_call>[1, 2]</tool_call>",
        '<tool_call>{"tool": "list_accounts"}',
        '{"tool": "list_accounts"}</tool_call>',
        '{"tool": "list_accounts", "arguments": [1, 2]}',
    ]:
        with pytest.raises(ValueError):
            parse_text_action(bad)

    # Lifecycle & max_turns enforcement with parse errors
    sky = SkyRLTextEnvAdapter(LedgerOpsPlugin())
    with pytest.raises(RuntimeError):
        sky.step('{"tool": "list_accounts"}')

    sky.init(seed=1, difficulty=1)
    sky.max_turns = 2
    out1 = sky.step("bad garbage")
    assert out1["done"] is False
    out2 = sky.step('<tool_call>{"tool": "list_accounts"}</tool_call>')
    assert out2["done"] is True
    with pytest.raises(RuntimeError):
        sky.step('<tool_call>{"tool": "list_accounts"}</tool_call>')


def test_grpo_exporter_edge_cases() -> None:
    plugin = LedgerOpsPlugin()
    r1 = EnvRunner(plugin)
    r1.reset(seed=1, difficulty=1)
    t1 = OracleAgent().run_episode(r1)

    # Single-sample group -> std=0, has_grpo_signal=False, advantage=0.0
    single = GRPOBatchExporter.build_grpo_group([t1])
    assert single["group_size"] == 1
    assert single["std_reward"] == 0.0
    assert single["has_grpo_signal"] is False
    assert single["samples"][0]["advantage"] == 0.0

    # All-pass zero-variance group
    r2 = EnvRunner(plugin)
    r2.reset(seed=1, difficulty=1)
    t2 = OracleAgent().run_episode(r2)
    same = GRPOBatchExporter.build_grpo_group([t1, t2])
    assert same["has_grpo_signal"] is False
    assert all(s["advantage"] == 0.0 for s in same["samples"])

    # Mixed task_ids in one group rejected
    r_other = EnvRunner(plugin)
    r_other.reset(seed=2, difficulty=1)
    t_other = NoOpAgent().run_episode(r_other)
    with pytest.raises(ValueError, match="same|share"):
        GRPOBatchExporter.build_grpo_group([t1, t_other])

    with pytest.raises(ValueError):
        GRPOBatchExporter.build_grpo_group([])
    with pytest.raises(ValueError):
        GRPOBatchExporter.build_grpo_group([t1], eps=-1.0)


def test_harbor_bundle_toml_validity_and_executable_verify_py(tmp_path: Path) -> None:
    plugin = LedgerOpsPlugin()
    bundle = export_harbor_bundle(plugin, tmp_path, seed=77, difficulty=3)

    # task.toml must be valid TOML
    parsed_toml = tomllib.loads((bundle / "task.toml").read_text(encoding="utf-8"))
    assert parsed_toml["metadata"]["domain"] == "ledger_ops"
    assert parsed_toml["metadata"]["seed"] == 77
    assert parsed_toml["metadata"]["max_steps"] == 18

    # Run oracle and write final_state.json
    runner = EnvRunner(plugin)
    runner.reset(seed=77, difficulty=3)
    oracle = json.loads((bundle / "solution" / "oracle.json").read_text(encoding="utf-8"))
    runner.replay([Action.model_validate(a) for a in oracle])
    final_path = tmp_path / "final_state.json"
    final_path.write_text(json.dumps(runner.state), encoding="utf-8")

    # Execute exported tests/verify.py as a real subprocess -> exit 0!
    # C2: ActionTraceCheck now fails closed without real trace evidence, so pass the oracle's own
    # recorded trace (exactly what solve.sh/test.sh do automatically via the default trace path).
    oracle_trace_path = bundle / "solution" / "oracle_trace.json"
    ok_proc = subprocess.run(
        [sys.executable, str(bundle / "tests" / "verify.py"), str(final_path), "--trace", str(oracle_trace_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert "VERIFIED" in ok_proc.stdout

    # Initial state must FAIL verify.py
    fail_init = subprocess.run(
        [sys.executable, str(bundle / "tests" / "verify.py"), str(bundle / "environment" / "initial_state.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_init.returncode == 1

    # Missing CLI argument returns exit 2
    bad_cli = subprocess.run(
        [sys.executable, str(bundle / "tests" / "verify.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode == 2


def test_ledger_ops_blocks_rogue_collateral_transfers_all_difficulties() -> None:
    plugin = LedgerOpsPlugin()
    for diff in range(1, 6):
        runner = EnvRunner(plugin)
        runner.reset(seed=42, difficulty=diff)
        rogue_probe = runner.current_task.shortcut_probes["rogue_roundtrip_transfer"]
        _, ver = runner.replay(rogue_probe)
        assert not ver.passed
        assert ver.score == 0.0


def test_cli_smoke_gate_and_error_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    assert "ledger_ops" in capsys.readouterr().out

    assert cli_main(["smoke", "ledger_ops", "--seed", "42", "--difficulty", "3"]) == 0
    out_smoke = json.loads(capsys.readouterr().out)
    assert out_smoke["passed"] is True

    assert cli_main(["gate", "ledger_ops", "--difficulty", "3", "--simulate-baseline-prob", "0.25"]) == 0
    out_gate = json.loads(capsys.readouterr().out)
    assert out_gate["admitted"] is True

    assert cli_main(["smoke", "unknown_domain"]) == 2
    assert cli_main(["smoke", "ledger_ops", "--difficulty", "99"]) == 2
    assert cli_main(["gate", "ledger_ops", "--simulate-baseline-prob", "1.5"]) == 2
