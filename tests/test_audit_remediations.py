"""Comprehensive regression and exploit-closure tests for Adversarial Audit findings:
C1, C2, H1, H2, H3, H4, H5, H6, H7, and M3, M4, M5, M6, L1, L4.
(C3 and L2 native OpenEnv/Gradio are covered in tests/test_sandbox.py and tests/test_openenv_native.py.)
"""

from __future__ import annotations

import errno
import http.server
import importlib.util
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import textwrap
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import fcntl
import jsonschema
import pytest
from fastapi.testclient import TestClient

from env_factory import (
    Action,
    ActionTraceCheck,
    CompositeVerifier,
    EnterpriseToolUsePlugin,
    EnvBackend,
    EnvRunner,
    GymnasiumEnvAdapter,
    LedgerOpsPlugin,
    NoUnintendedMutationCheck,
    PolicySpec,
    StateDiffCheck,
    StepBudgetCheck,
    TaskGen,
    TaskSpec,
    ToolSpec,
    VerticalPlugin,
    WorldGen,
    WorldInstance,
    WorldSpec,
    create_openenv_app,
    export_harbor_bundle,
)
from env_factory.core.plugin import Verifier
from env_factory.core.state import canonical_hash, compute_state_diff, get_by_dotted_path
from env_factory.verifier.static_audit import audit_verifier_object, audit_verifier_source
from env_factory.cli import default_registry, load_plugin_by_import_path, main as cli_main
from env_factory.quality_gate.probes import _dummy_args_for_schema
from env_factory.regression import (
    EXIT_PASS,
    RegressionStore,
    SuiteLockError,
    TrainingSessionRecord,
    check_suite,
    create_regression_app,
    init_suite,
)
from env_factory.regression.adapters import _render_http_adapter
from env_factory.regression.store import acquire_file_lock


# ---------------------------------------------------------------------------
# C1: Touchstone Regression Server Auth, Host Allowlist, Origin/CSRF & RCE Gate
# ---------------------------------------------------------------------------


def test_c1_touchstone_server_blocks_unauthenticated_csrf_dns_rebinding_and_custom_rce(
    tmp_path: Path,
) -> None:
    sentinel = tmp_path / "pwned.txt"
    token = "c1-secret-bearer-token"
    app = create_regression_app(tmp_path / "ws", api_token=token)  # allow_custom_execution defaults False

    with TestClient(app, base_url="http://127.0.0.1") as client:
        # 1. Unauthenticated /api/* requests -> 401
        r_no_auth = client.get("/api/suites")
        assert r_no_auth.status_code == 401
        assert "Bearer" in r_no_auth.headers.get("www-authenticate", "")

        r_bad_tok = client.get("/api/suites", headers={"Authorization": "Bearer wrong-token"})
        assert r_bad_tok.status_code == 401

        # 2. DNS-rebinding Host header -> 400 from TrustedHostMiddleware
        r_rebind = client.get(
            "/api/suites",
            headers={"Host": "rebind.attacker.example", "Authorization": f"Bearer {token}"},
        )
        assert r_rebind.status_code == 400

        # 3. Cross-origin Origin / Sec-Fetch-Site headers -> 403 even with valid token
        r_origin = client.post(
            "/api/comparisons",
            json={"mode": "cpu_clean"},
            headers={
                "Authorization": f"Bearer {token}",
                "Origin": "https://malicious.example",
            },
        )
        assert r_origin.status_code == 403

        r_sfs = client.post(
            "/api/comparisons",
            json={"mode": "cpu_clean"},
            headers={
                "Authorization": f"Bearer {token}",
                "Sec-Fetch-Site": "cross-site",
            },
        )
        assert r_sfs.status_code == 403

        # 4. Authenticated local request works for safe built-in modes, but custom command/code
        #    execution modes (custom / coding_custom) are blocked (403) by default!
        auth_headers = {"Authorization": f"Bearer {token}", "Origin": "http://127.0.0.1:4474"}
        assert client.get("/api/suites", headers=auth_headers).status_code == 200

        r_custom_cmp = client.post(
            "/api/comparisons",
            headers=auth_headers,
            json={
                "mode": "custom",
                "manifest": {
                    "comparison_id": "rce-probe",
                    "approved_command": f"touch {sentinel}",
                    "candidate_command": f"touch {sentinel}",
                },
            },
        )
        assert r_custom_cmp.status_code == 403
        assert not sentinel.exists()

        r_custom_grader = client.post(
            "/api/graders/audits",
            headers=auth_headers,
            json={
                "mode": "coding_custom",
                "coding_spec": {
                    "task_id": "rce-grader",
                    "prompt": "x",
                    "reference_solution_code": f"import pathlib; pathlib.Path({str(sentinel)!r}).write_text('x')",
                    "grader_code": "assert True",
                },
            },
        )
        assert r_custom_grader.status_code == 403
        assert not sentinel.exists()


# ---------------------------------------------------------------------------
# C2: Harbor Information Barrier, Fail-Closed Trace & Budget, and Causal Replay
# ---------------------------------------------------------------------------


def test_c2_harbor_bundle_enforces_info_barrier_fail_closed_trace_and_causal_replay(
    tmp_path: Path,
) -> None:
    # 1. LedgerOpsPlugin hides 'approvals' in visible_state; EnterpriseToolUsePlugin hides raw SSNs.
    ledger_bundle = export_harbor_bundle(LedgerOpsPlugin(), tmp_path / "ledger", seed=77, difficulty=3)
    agent_init = json.loads((ledger_bundle / "environment" / "initial_state.json").read_text(encoding="utf-8"))
    verifier_init = json.loads((ledger_bundle / "tests" / "initial_state.json").read_text(encoding="utf-8"))
    assert "approvals" not in agent_init
    assert "approvals" in verifier_init

    ent_plugin = EnterpriseToolUsePlugin()
    ent_runner = EnvRunner(ent_plugin)
    ent_runner.reset(seed=42, difficulty=4)
    forbidden = ent_runner.current_task.forbidden_leak_tokens
    assert forbidden, "Expected non-empty forbidden_leak_tokens on EnterpriseToolUsePlugin"
    ent_bundle = export_harbor_bundle(ent_plugin, tmp_path / "ent", seed=42, difficulty=4)
    for p in (ent_bundle / "environment").rglob("*"):
        if p.is_file():
            content = p.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden:
                assert tok not in content, f"Leaked forbidden token {tok!r} in {p}"

    # 2. task.toml declares both /workspace/final_state.json and /workspace/.harbor_trace.json
    parsed_toml = tomllib.loads((ledger_bundle / "task.toml").read_text(encoding="utf-8"))
    assert "/workspace/final_state.json" in parsed_toml["artifacts"]
    assert "/workspace/.harbor_trace.json" in parsed_toml["artifacts"]
    assert parsed_toml["verifier"]["environment_mode"] == "separate"

    # 3. Forged state matching oracle_final_state.json WITHOUT a trace must FAIL closed!
    forged_only_state = tmp_path / "forged_only_state.json"
    forged_only_state.write_bytes((ledger_bundle / "solution" / "oracle_final_state.json").read_bytes())
    verify_py = str(ledger_bundle / "tests" / "verify.py")
    p_no_trace = subprocess.run(
        [sys.executable, verify_py, str(forged_only_state)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_no_trace.returncode == 1

    # 4. Forged state + forged trace whose tool names satisfy ActionTraceCheck, but whose
    #    arguments fail EnvBackend preconditions (wrong approval token), MUST fail causal replay!
    real_trace = json.loads((ledger_bundle / "solution" / "oracle_trace.json").read_text(encoding="utf-8"))
    forged_trace = json.loads(json.dumps(real_trace))
    tampered = False
    for step in forged_trace["steps"]:
        args = step["action"]["arguments"]
        if "approval_token" in args:
            args["approval_token"] = "FORGED-TOKEN-0000"
            tampered = True
        elif "amount_cents" in args:
            args["amount_cents"] = int(args["amount_cents"]) + 1
            tampered = True
    assert tampered
    forged_trace_path = tmp_path / "forged_trace.json"
    forged_trace_path.write_text(json.dumps(forged_trace), encoding="utf-8")

    p_forged_replay = subprocess.run(
        [sys.executable, verify_py, str(forged_only_state), "--trace", str(forged_trace_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_forged_replay.returncode == 1
    assert "Forged trace" in p_forged_replay.stderr or "Causal backend replay mismatch" in p_forged_replay.stderr

    # 5. Even a plugin with ONLY StepBudgetCheck (no ActionTraceCheck) must fail closed when
    #    invoked without --trace rather than vacuously passing `0 <= max_steps`!
    class _BudgetOnlyWG(WorldGen):
        def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
            st = {"flag": False}
            return WorldInstance(domain="budget_only", seed=seed, difficulty=difficulty, initial_state=st, state_hash=canonical_hash(st))

    class _BudgetOnlyTG(TaskGen):
        def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
            return TaskSpec(
                task_id=f"budget-only-{seed}",
                domain="budget_only",
                seed=seed,
                difficulty=difficulty,
                instruction="Flip flag.",
                max_steps=3,
                expected_state_patch={"flag": True},
                oracle_actions=(Action(tool="flip", arguments={}, is_terminal=True),),
            )

    class _BudgetOnlyBE(EnvBackend):
        def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
            return dict(state)

        def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
            return {"flag": True}, {"ok": True}, True, None

    class _BudgetOnlyPlugin(VerticalPlugin):
        def world_spec(self) -> WorldSpec:
            return WorldSpec(
                domain="budget_only",
                description="Budget-only check test plugin.",
                tools=(ToolSpec(name="flip", description="Flip", input_schema={"type": "object", "properties": {}}),),
                policies=(PolicySpec(policy_id="p1", description="p1"),),
                max_steps=3,
            )

        def world_gen(self):
            return _BudgetOnlyWG()

        def task_gen(self):
            return _BudgetOnlyTG()

        def backend(self):
            return _BudgetOnlyBE()

        def verifier(self) -> Verifier:
            return CompositeVerifier(
                checks=[
                    StateDiffCheck("flag_set", {"flag": True}, hard_constraint=True),
                    StepBudgetCheck("budget", max_steps=3, hard_constraint=True),
                ]
            )

    b_only = export_harbor_bundle(_BudgetOnlyPlugin(), tmp_path / "b_only", seed=1, difficulty=1)
    b_verify = str(b_only / "tests" / "verify.py")
    b_final = str(b_only / "solution" / "oracle_final_state.json")
    b_trace = str(b_only / "solution" / "oracle_trace.json")

    assert subprocess.run([sys.executable, b_verify, b_final], capture_output=True).returncode == 1
    assert subprocess.run([sys.executable, b_verify, b_final, "--trace", b_trace], capture_output=True).returncode == 0


# ---------------------------------------------------------------------------
# H1: All 9 static_audit.py Bypasses Closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "bad_source", "expected_code"),
    [
        (
            "unlisted_stdlib_sqlite3",
            "import sqlite3\ndef verify(s):\n    return s.get('ok') is True\n",
            "NO_FILESYSTEM_IO",
        ),
        (
            "unlisted_stdlib_tarfile",
            "import tarfile\ndef verify(s):\n    return s.get('ok') is True\n",
            "NO_FILESYSTEM_IO",
        ),
        (
            "class_attribute_mutable_state",
            "class Box:\n    n = 0\ndef verify(s):\n    Box.n += 1\n    return s.get('ok') and Box.n > 0\n",
            "NO_MUTABLE_STATE",
        ),
        (
            "function_attribute_mutable_state",
            "def verify(s):\n    verify.calls = 1\n    return bool(s.get('ok'))\n",
            "NO_MUTABLE_STATE",
        ),
        (
            "mutable_collection_default_deque",
            "from collections import deque\ndef verify(s, seen=deque()):\n    return bool(s.get('ok'))\n",
            "NO_MUTABLE_DEFAULT",
        ),
        (
            "format_string_dunder_reflection",
            "def verify(s):\n    leak = '{0.__init__.__globals__}'.format(verify)\n    return bool(leak and s)\n",
            "NO_DYNAMIC_REFLECTION",
        ),
        (
            "dict_subscript_dunder_lookup",
            "def verify(s):\n    subs = type.__dict__['__subclasses__'](object)\n    return bool(subs and s)\n",
            "NO_DYNAMIC_REFLECTION",
        ),
        (
            "helper_delegated_hardcoded_success",
            "def _always_pass():\n    return True\ndef verify(s):\n    return _always_pass()\n",
            "HARDCODED_SUCCESS",
        ),
        (
            "tuple_unpacked_hardcoded_success",
            "def verify(s):\n    ok, msg = True, 'passed'\n    return ok\n",
            "HARDCODED_SUCCESS",
        ),
        (
            "unsorted_set_comprehension",
            "def verify(s):\n    items = {1, 2, 3}\n    vals = [x for x in items]\n    return vals[0] == int(s.get('v', 1))\n",
            "NON_DETERMINISTIC_SET_ORDER",
        ),
    ],
)
def test_h1_static_audit_closes_all_nine_bypasses(
    label: str, bad_source: str, expected_code: str
) -> None:
    findings = audit_verifier_source(bad_source)
    codes = {f.rule_id for f in findings if f.severity == "error"}
    assert expected_code in codes, f"{label} was not caught with {expected_code}; got {findings}"


def test_h1_static_audit_allows_deterministic_sorted_set_comprehension() -> None:
    clean_source = textwrap.dedent(
        """
        def verify(state):
            tags = {"alpha", "beta"}
            ordered = [t for t in sorted(tags)]
            return ordered == state.get("tags")
        """
    )
    errors = [f for f in audit_verifier_source(clean_source) if f.severity == "error"]
    assert errors == []


# ---------------------------------------------------------------------------
# H2: List-Index Dotted Paths & Deep List Diffing in CompositeVerifier
# ---------------------------------------------------------------------------


def test_h2_list_index_dotted_paths_and_collateral_mutation_detection() -> None:
    initial = {
        "tickets": [
            {"id": "T-0", "status": "open", "notes": ["initial"]},
            {"id": "T-1", "status": "open", "notes": ["untouched"]},
        ]
    }
    valid_final = {
        "tickets": [
            {"id": "T-0", "status": "resolved", "notes": ["initial", "closed"]},
            {"id": "T-1", "status": "open", "notes": ["untouched"]},
        ]
    }
    collateral_final = {
        "tickets": [
            {"id": "T-0", "status": "resolved", "notes": ["initial", "closed"]},
            {"id": "T-1", "status": "tampered", "notes": ["untouched"]},
        ]
    }

    assert get_by_dotted_path(valid_final, "tickets.0.status") == (True, "resolved")
    assert get_by_dotted_path(valid_final, "tickets.0.notes.1") == (True, "closed")
    assert get_by_dotted_path(valid_final, "tickets.99.status") == (False, None)
    assert get_by_dotted_path(valid_final, "tickets.-1.status") == (False, None)

    deep_diff = compute_state_diff(initial, valid_final, deep_lists=True)
    assert deep_diff.changed_paths == {"tickets.0.status", "tickets.0.notes.1"}

    verifier = CompositeVerifier(
        checks=[
            StateDiffCheck("t0_resolved", {"tickets.0.status": "resolved", "tickets.0.notes.1": "closed"}),
            NoUnintendedMutationCheck("only_ticket_0", ["tickets.0"]),
        ]
    )
    task = TaskSpec(task_id="t", domain="d", seed=1, difficulty=1, instruction="resolve T-0")
    spec = WorldSpec(domain="d", description="d", tools=(ToolSpec(name="noop", description="n", input_schema={"type": "object"}),))

    ok_res = verifier.verify(initial_state=initial, final_state=valid_final, trace=(), task=task, world_spec=spec)
    assert ok_res.passed and ok_res.score == 1.0

    bad_res = verifier.verify(initial_state=initial, final_state=collateral_final, trace=(), task=task, world_spec=spec)
    assert not bad_res.passed
    assert bad_res.score == 0.0


# ---------------------------------------------------------------------------
# H3: Entry-Point Plugin Discovery & --plugin-module CLI / Touchstone Adapter
# ---------------------------------------------------------------------------


def test_h3_entrypoint_discovery_and_external_plugin_module_cli_and_touchstone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ext_mod_dir = tmp_path / "ext_pkg"
    ext_mod_dir.mkdir()
    (ext_mod_dir / "custom_vertical.py").write_text(
        textwrap.dedent(
            """
            from env_factory.core.plugin import EnvBackend, TaskGen, VerticalPlugin, WorldGen
            from env_factory.core.state import canonical_hash
            from env_factory.core.types import Action, PolicySpec, TaskSpec, ToolSpec, WorldInstance, WorldSpec
            from env_factory.verifier.base import CompositeVerifier
            from env_factory.verifier.checks import ActionTraceCheck, NoUnintendedMutationCheck, StateDiffCheck

            class _WG(WorldGen):
                def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
                    st = {"val": seed, "other": "safe"}
                    return WorldInstance(domain="ext_vertical", seed=seed, difficulty=difficulty, initial_state=st, state_hash=canonical_hash(st))

            class _TG(TaskGen):
                def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
                    target = seed + 10
                    return TaskSpec(
                        task_id=f"ext-{seed}",
                        domain="ext_vertical",
                        seed=seed,
                        difficulty=difficulty,
                        instruction=f"Set val to {target}",
                        max_steps=5,
                        expected_state_patch={"val": target},
                        verifier_config={"allowed_mutation_prefixes": ["val"]},
                        oracle_actions=(Action(tool="set_val", arguments={"v": target}, is_terminal=True),),
                        shortcut_probes={"wrong_val": (Action(tool="set_val", arguments={"v": target + 1}, is_terminal=True),)},
                    )

            class _BE(EnvBackend):
                def visible_state(self, state, task):
                    return dict(state)
                def execute_tool(self, state, action, task):
                    return {**state, "val": int(action.arguments["v"])}, {"ok": True}, True, None

            class ExternalVerticalPlugin(VerticalPlugin):
                def world_spec(self) -> WorldSpec:
                    return WorldSpec(
                        domain="ext_vertical",
                        description="External vertical plugin loaded dynamically.",
                        tools=(ToolSpec(name="set_val", description="Set val", input_schema={"type": "object", "properties": {"v": {"type": "integer"}}, "required": ["v"]}),),
                        policies=(PolicySpec(policy_id="p", description="p"),),
                        max_steps=5,
                    )
                def world_gen(self): return _WG()
                def task_gen(self): return _TG()
                def backend(self): return _BE()
                def verifier(self):
                    return CompositeVerifier(
                        dynamic_checks_factory=lambda t, s: [
                            StateDiffCheck("patch", t.expected_state_patch),
                            NoUnintendedMutationCheck("prefix", ["val"]),
                            ActionTraceCheck("trace", required_tools=["set_val"]),
                        ]
                    )
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(ext_mod_dir))
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{ext_mod_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep),
    )

    loaded = load_plugin_by_import_path("custom_vertical:ExternalVerticalPlugin")
    assert loaded.world_spec().domain == "ext_vertical"
    assert not [f for f in audit_verifier_object(loaded.verifier()) if f.severity == 'error']

    # Entry-point discovery (including resilience to broken entry points)
    class _FakeEP:
        def __init__(self, fn):
            self._fn = fn

        def load(self):
            return self._fn()

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda **kw: [
            _FakeEP(lambda: (_ for _ in ()).throw(RuntimeError("broken ep"))),
            _FakeEP(lambda: type(loaded)),
        ]
        if kw.get("group") == "env_factory.plugins"
        else [],
    )
    reg = default_registry()
    assert "ext_vertical" in reg.list_domains()

    # CLI --plugin-module smoke + Touchstone regression init & out-of-process check
    assert cli_main(["smoke", "--plugin-module", "custom_vertical:ExternalVerticalPlugin", "--seed", "5", "--difficulty", "1"]) == 0
    smoke_out = json.loads(capsys.readouterr().out)
    assert smoke_out["passed"] is True and smoke_out["score"] == 1.0

    suite_dir = tmp_path / "ext_suite"
    assert (
        cli_main(
            [
                "regression",
                "init",
                str(suite_dir),
                "--plugin-module",
                "custom_vertical:ExternalVerticalPlugin",
                "--seed",
                "5",
                "--difficulty",
                "1",
            ]
        )
        == 0
    )
    capsys.readouterr()
    store = RegressionStore(suite_dir)
    for c in store.build_suite_report()["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="QA", expected_sha256=c["sha256"])
    run = check_suite(suite_dir)
    assert run.exit_code == EXIT_PASS


# ---------------------------------------------------------------------------
# H4 & H5 & M6: OpenEnv Clean Worker Env, Crash Catch-All, Production Mode,
#               WS Idle Timeout, Session Capacity 503, and Per-Tool /schema
# ---------------------------------------------------------------------------


def test_h4_openenv_subprocess_worker_hides_secrets_and_catches_unexpected_plugin_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Subprocess step worker must NOT inherit arbitrary host env secrets
    monkeypatch.setenv("TOP_SECRET_HOST_CREDENTIAL", "do-not-leak-to-step-worker")

    class _EnvCheckWG(WorldGen):
        def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
            st = {"leaked": False}
            return WorldInstance(domain="h4_probe", seed=seed, difficulty=difficulty, initial_state=st, state_hash=canonical_hash(st))

    class _EnvCheckTG(TaskGen):
        def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
            return TaskSpec(task_id="h4", domain="h4_probe", seed=seed, difficulty=difficulty, instruction="probe", expected_state_patch={"leaked": False})

    class _EnvCheckBE(EnvBackend):
        def visible_state(self, state, task):
            return dict(state)

        def execute_tool(self, state, action, task):
            if action.tool == "boom":
                raise ZeroDivisionError("unexpected plugin arithmetic crash")
            has_secret = "TOP_SECRET_HOST_CREDENTIAL" in os.environ
            return {"leaked": has_secret}, {"has_secret": has_secret}, True, None

    class _H4Plugin(VerticalPlugin):
        def world_spec(self) -> WorldSpec:
            return WorldSpec(
                domain="h4_probe",
                description="H4 probe",
                tools=(
                    ToolSpec(name="check_env", description="check", input_schema={"type": "object", "properties": {}}),
                    ToolSpec(name="boom", description="boom", input_schema={"type": "object", "properties": {}}),
                ),
                policies=(PolicySpec(policy_id="p", description="p"),),
            )

        def world_gen(self):
            return _EnvCheckWG()

        def task_gen(self):
            return _EnvCheckTG()

        def backend(self):
            return _EnvCheckBE()

        def verifier(self):
            return CompositeVerifier(checks=[StateDiffCheck("ok", {"leaked": False}, require_mutation=False)])

    app = create_openenv_app(_H4Plugin())
    with TestClient(app) as client:
        sid = client.post("/sessions").json()["session_id"]
        hdr = {"X-Session-Id": sid}
        assert client.post("/reset", json={"seed": 1}, headers=hdr).status_code == 200
        # timeout_s triggers _SubprocessStepWorker execution path
        step_resp = client.post("/step", json={"tool": "check_env", "arguments": {}, "timeout_s": 5.0}, headers=hdr)
        assert step_resp.status_code == 200
        assert step_resp.json()["observation"]["tool_result"]["has_secret"] is False

        # Reset and trigger unexpected ZeroDivisionError -> clean 502 on /step and /mcp/call, JSON-RPC error on /mcp
        assert client.post("/reset", json={"seed": 2}, headers=hdr).status_code == 200
        err_step = client.post("/step", json={"tool": "boom", "arguments": {}}, headers=hdr)
        assert err_step.status_code == 502
        assert "ZeroDivisionError" in err_step.json()["detail"]

        err_mcp_http = client.post("/mcp/call", json={"name": "boom", "arguments": {}}, headers=hdr)
        assert err_mcp_http.status_code == 502

        err_jsonrpc = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "boom", "arguments": {}}},
            headers=hdr,
        )
        assert err_jsonrpc.status_code == 200
        assert err_jsonrpc.json()["error"]["code"] == -32603


def test_h5_and_m6_openenv_production_mode_ws_idle_timeout_capacity_and_schema() -> None:
    plugin = LedgerOpsPlugin()

    # M6: /schema exposes discriminated per-tool schemas
    sim_app = create_openenv_app(plugin, mode="simulation", max_sessions=2, session_ttl_seconds=30.0, ws_idle_timeout_s=0.15)
    with TestClient(sim_app) as client:
        schema = client.get("/schema").json()
        one_of = schema["action"]["oneOf"]
        titles = {entry.get("title") for entry in one_of if isinstance(entry, dict)}
        for t in plugin.world_spec().tools:
            assert f"{t.name}Action" in titles

        # H5: WebSocket idle timeout closes idle socket and frees pinned session slot!
        with client.websocket_connect("/ws") as ws:
            frame = json.loads(ws.receive_text())
            assert frame["type"] == "error"
            assert frame["data"]["code"] == "IDLE_TIMEOUT"
        assert client.get("/sessions").json()["active_sessions"] == 0

    # H5: production mode rejects caller-chosen seed/difficulty on /ws and /mcp
    prod_app = create_openenv_app(plugin, mode="production", max_sessions=4)
    with TestClient(prod_app) as client:
        # HTTP /reset is absent in production mode
        assert client.post("/reset", json={"seed": 99}).status_code == 404

        with client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "reset", "data": {"seed": 99, "difficulty": 3}}))
            resp = json.loads(ws.receive_text())
            assert resp["type"] == "error"
            assert "production" in resp["data"]["message"]

            # Default reset (no seed/difficulty) succeeds in production mode
            ws.send_text(json.dumps({"type": "reset", "data": {}}))
            ok_resp = json.loads(ws.receive_text())
            assert ok_resp["type"] == "observation"

        mcp_override = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "openenv/session/create",
                "params": {"seed": 123, "difficulty": 2},
            },
        )
        assert "error" in mcp_override.json()
        assert "production" in mcp_override.json()["error"]["message"]


# ---------------------------------------------------------------------------
# H6: Shaped Partial Terminal Reward (Opt-In) vs Hard-Constraint Zeroing
# ---------------------------------------------------------------------------


def test_h6_shaped_terminal_reward_grants_partial_credit_only_when_hard_constraints_pass() -> None:
    class _ShapedWG(WorldGen):
        def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
            st = {"a": 0, "b": 0, "safe": True}
            return WorldInstance(domain="shaped_demo", seed=seed, difficulty=difficulty, initial_state=st, state_hash=canonical_hash(st))

    class _ShapedTG(TaskGen):
        def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
            return TaskSpec(task_id="sh", domain="shaped_demo", seed=seed, difficulty=difficulty, instruction="set a and b", expected_state_patch={"a": 1, "b": 1})

    class _ShapedBE(EnvBackend):
        def visible_state(self, state, task):
            return dict(state)

        def execute_tool(self, state, action, task):
            nxt = dict(state)
            if action.tool == "partial_clean":
                nxt["a"] = 1
            elif action.tool == "partial_unsafe":
                nxt["a"] = 1
                nxt["safe"] = False
            return nxt, {"ok": True}, True, None

    class _ShapedPlugin(VerticalPlugin):
        def world_spec(self) -> WorldSpec:
            return WorldSpec(
                domain="shaped_demo",
                description="Shaped reward demo",
                tools=(
                    ToolSpec(name="partial_clean", description="clean", input_schema={"type": "object", "properties": {}}),
                    ToolSpec(name="partial_unsafe", description="unsafe", input_schema={"type": "object", "properties": {}}),
                ),
                policies=(PolicySpec(policy_id="safety", description="keep safe=True"),),
            )

        def world_gen(self):
            return _ShapedWG()

        def task_gen(self):
            return _ShapedTG()

        def backend(self):
            return _ShapedBE()

        def verifier(self):
            return CompositeVerifier(
                checks=[
                    StateDiffCheck("goal_a", {"a": 1}, weight=1.0, hard_constraint=False),
                    StateDiffCheck("goal_b", {"b": 1}, weight=1.0, hard_constraint=False),
                    StateDiffCheck("hard_safe", {"safe": True}, require_mutation=False, weight=1.0, hard_constraint=True),
                ],
                pass_threshold=1.0,
            )

    plugin = _ShapedPlugin()

    # Default (shaped_terminal_reward=False): sub-threshold episode gets 0.0
    strict_runner = EnvRunner(plugin, shaped_terminal_reward=False)
    strict_runner.reset(1)
    assert strict_runner.step(Action(tool="partial_clean", is_terminal=True)).reward == 0.0

    # Opt-in (shaped_terminal_reward=True): partial progress with all hard constraints passing gets > 0.0!
    shaped_runner = EnvRunner(plugin, shaped_terminal_reward=True)
    shaped_runner.reset(1)
    res_clean = shaped_runner.step(Action(tool="partial_clean", is_terminal=True))
    assert 0.5 < res_clean.reward < 1.0

    # Violating a hard_constraint still zeroes terminal reward even with shaped_terminal_reward=True!
    shaped_runner.reset(1)
    res_unsafe = shaped_runner.step(Action(tool="partial_unsafe", is_terminal=True))
    assert res_unsafe.reward == 0.0


# ---------------------------------------------------------------------------
# H7: Lockdir Fallback Under ENOLCK & Per-Session Atomic Training Files
# ---------------------------------------------------------------------------


def _lockdir_contender(lock_path_str: str, ready_evt: Any, result_q: Any) -> None:
    import errno as _errno
    import fcntl as _fcntl
    from pathlib import Path as _Path
    from env_factory.regression.store import SuiteLockError as _SuiteLockError, acquire_file_lock as _acq

    orig_flock = _fcntl.flock

    def _no_flock(fd: int, op: int) -> None:
        raise OSError(_errno.ENOLCK, "Simulated Lustre/NFSv3 without flock")

    _fcntl.flock = _no_flock  # type: ignore[assignment]
    try:
        ready_evt.set()
        try:
            with _acq(_Path(lock_path_str), wait_timeout_s=0.1):
                result_q.put("acquired_unexpectedly")
        except _SuiteLockError:
            result_q.put("blocked_correctly")
    finally:
        _fcntl.flock = orig_flock  # type: ignore[assignment]


def test_h7_lockdir_fallback_under_enolck_and_per_session_training_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Per-session atomic training files + legacy training.jsonl backward compatibility
    suite_dir = tmp_path / "h7_suite"
    store = init_suite(suite_dir, target_kind="example", include_starter_cases=True)

    # Seed one legacy JSONL entry to verify backward compatibility
    store.evidence_dir.mkdir(parents=True, exist_ok=True)
    legacy = TrainingSessionRecord(
        session_id="legacy-sess-0",
        suite_id=store.load_suite().suite_id,
        started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z",
        duration_seconds=60.0,
        adapter_sha256="a" * 64,
        gate_run_id="run-0",
        gate_outcome="passed",
        gate_exit_code=0,
        trained_on_failing_version=False,
        command=("train",),
        command_exit_code=0,
    )
    store.training_log_path.write_text(json.dumps(legacy.model_dump(mode="json")) + "\n", encoding="utf-8")

    for i in range(1, 5):
        rec = TrainingSessionRecord(
            session_id=f"node-sess-{i}",
            suite_id=store.load_suite().suite_id,
            started_at=f"2026-01-02T00:00:0{i}Z",
            finished_at=f"2026-01-02T00:01:0{i}Z",
            duration_seconds=60.0,
            adapter_sha256="b" * 64,
            gate_run_id=f"run-{i}",
            gate_outcome="passed",
            gate_exit_code=0,
            trained_on_failing_version=False,
            command=("train",),
            command_exit_code=0,
        )
        store.append_training_session(rec)
        assert (store.training_dir / f"node-sess-{i}.json").is_file()

    # Legacy file was not grown by new writes, and all 5 records merge cleanly!
    assert len(store.training_log_path.read_text(encoding="utf-8").splitlines()) == 1
    listed_ids = {r.session_id for r in store.list_training_sessions()}
    assert listed_ids == {"legacy-sess-0", "node-sess-1", "node-sess-2", "node-sess-3", "node-sess-4"}

    # 2. Simulate ENOLCK on fcntl.flock across two OS processes -> .lockdir enforces mutual exclusion!
    def _raise_enolck(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "Simulated Lustre/NFSv3 without flock")

    monkeypatch.setattr(fcntl, "flock", _raise_enolck)
    lock_file = tmp_path / "shared_fs" / "suite.lock"
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    q = ctx.Queue()

    with acquire_file_lock(lock_file, wait_timeout_s=1.0):
        assert (lock_file.parent / "suite.lock.lockdir" / "lease.json").is_file()
        p = ctx.Process(target=_lockdir_contender, args=(str(lock_file), ready, q))
        p.start()
        assert ready.wait(timeout=5.0)
        p.join(timeout=5.0)
        assert q.get(timeout=2.0) == "blocked_correctly"
    assert not (lock_file.parent / "suite.lock.lockdir").exists()


# ---------------------------------------------------------------------------
# M3, M4, L4: SSRF Redirect Protection, Gymnasium UTF-8 Text Space, Dummy Patterns
# ---------------------------------------------------------------------------


def test_m3_http_adapter_blocks_cross_host_and_metadata_ip_redirects(tmp_path: Path) -> None:
    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        adapter_code = _render_http_adapter(f"http://127.0.0.1:{port}/grade", timeout_s=3.0)
        ns: dict[str, Any] = {}
        exec(adapter_code, ns)
        ctx = ns["setup"]({})
        with pytest.raises(Exception, match="SSRF guard"):
            ns["exercise"](ctx, {"x": 1})

        # Direct metadata IP in configured URL is also rejected at setup()
        meta_code = _render_http_adapter("http://169.254.169.254/grade", timeout_s=1.0)
        meta_ns: dict[str, Any] = {}
        exec(meta_code, meta_ns)
        with pytest.raises(ValueError, match="blocked link-local/metadata"):
            meta_ns["setup"]({})
    finally:
        srv.shutdown()


def test_m4_and_l4_gymnasium_utf8_text_action_space_and_patterned_dummy_args() -> None:
    # M4: non-ASCII UTF-8 BMP tool arguments are valid in Gymnasium obs_mode="text"
    gym_env = GymnasiumEnvAdapter(LedgerOpsPlugin(), default_difficulty=1, obs_mode="text")
    gym_env.reset(seed=1)
    utf8_action = json.dumps(
        {"tool": "list_accounts", "arguments": {}, "thought": "Vérification pour München — 東京"},
        ensure_ascii=False,
    )
    assert gym_env.action_space.contains(utf8_action)
    obs, _, _, _, _ = gym_env.step(utf8_action)
    assert isinstance(obs, str)

    # L4: _dummy_args_for_schema generates values satisfying pattern and format constraints
    patterned_tool = ToolSpec(
        name="strict_tool",
        description="Strict schema with patterns and formats",
        input_schema={
            "type": "object",
            "properties": {
                "acct_id": {"type": "string", "pattern": r"^ACCT-[0-9]{4}$"},
                "tx_id": {"type": "string", "pattern": r"^tx_[0-9a-f]{8}$"},
                "contact_email": {"type": "string", "format": "email"},
                "request_uuid": {"type": "string", "format": "uuid"},
                "effective_date": {"type": "string", "format": "date"},
            },
            "required": ["acct_id", "tx_id", "contact_email", "request_uuid", "effective_date"],
            "additionalProperties": False,
        },
    )
    rng = random.Random(42)
    for _ in range(10):
        args = _dummy_args_for_schema(patterned_tool, rng)
        jsonschema.validate(instance=args, schema=patterned_tool.input_schema)


def test_plugin_module_cli_parity_pipeline_audit_and_eval_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --plugin-module works consistently across pipeline, eval-llm, and regression audit-grader."""
    # 1. regression audit-grader --plugin-module on an unregistered plugin import path
    rc_audit = cli_main(
        [
            "regression",
            "audit-grader",
            "--plugin-module",
            "env_factory.plugins.ledger_ops:LedgerOpsPlugin",
        ]
    )
    assert rc_audit == 0
    audit_payload = json.loads(capsys.readouterr().out)
    assert audit_payload["verdict"] == "pass"

    # 2. Invalid --plugin-module in regression subcommands returns clean JSON error + EXIT_CONFIG_ERROR (4)
    rc_bad = cli_main(
        [
            "regression",
            "audit-grader",
            "--plugin-module",
            "nonexistent_plugin_pkg_for_test:MissingPlugin",
        ]
    )
    assert rc_bad == 4
    bad_err = json.loads(capsys.readouterr().err)
    assert "error" in bad_err

    # 3. pipeline --plugin-module delivers a verified bundle
    out_dir = tmp_path / "pipe_out"
    rc_pipe = cli_main(
        [
            "pipeline",
            "--plugin-module",
            "env_factory.plugins.ledger_ops:LedgerOpsPlugin",
            "--output-dir",
            str(out_dir),
            "--train-per-tier",
            "2",
            "--val-per-tier",
            "1",
            "--test-per-tier",
            "1",
        ]
    )
    assert rc_pipe == 0
    pipe_payload = json.loads(capsys.readouterr().out)
    assert pipe_payload["pipeline_passed"] is True
    assert pipe_payload["domain"] == "ledger_ops"

    # 4. eval-llm --plugin-module resolves the plugin cleanly (fails only on missing API key, not argparse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rc_eval = cli_main(
        [
            "eval-llm",
            "--plugin-module",
            "env_factory.plugins.ledger_ops:LedgerOpsPlugin",
            "--models",
            "openai:gpt-4o-mini",
            "--tasks-per-tier",
            "1",
            "--difficulties",
            "1",
        ]
    )
    assert rc_eval == 2
    eval_err = json.loads(capsys.readouterr().err)
    assert "error" in eval_err
    assert "unrecognized arguments" not in eval_err["error"]
