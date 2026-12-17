"""Production-grade red-team, concurrency, subprocess-isolation, and E2E stress tests
for env_factory.regression (Touchstone clone) and minimal-container import hygiene.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from env_factory import LedgerOpsPlugin, export_harbor_bundle
from env_factory.regression import (
    EXIT_CONFIG_ERROR,
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_PASS,
    REWARD_HACK_PATTERNS,
    AssertionSpec,
    CodingTaskAuditSpec,
    CodingTaskCase,
    RegressionCase,
    RegressionStore,
    ReleasePolicy,
    StackComparisonManifest,
    SuiteLockError,
    SuiteStoreError,
    audit_answer_grader,
    audit_coding_task_grader,
    build_demo_coding_task_spec,
    check_suite,
    create_regression_app,
    demo_buggy_math_answer_grader,
    demo_fixed_math_answer_grader,
    evaluate_all_assertions,
    evaluate_assertion,
    generate_from_command,
    generate_from_json,
    generate_starter_cases,
    init_suite,
    resolve_path,
    run_stack_comparison,
    run_training_gate,
    suggest_cases_for_suite,
)


# ---------------------------------------------------------------------------
# 1. Minimal-container import hygiene (CI Harbor Docker E2E regression)
# ---------------------------------------------------------------------------


def test_minimal_container_import_without_optional_deps() -> None:
    """import env_factory must succeed in minimal containers lacking fastapi/gymnasium/mcp/uvicorn."""
    script = """
import sys

class _BlockOptional:
    BLOCKED = {"fastapi", "gymnasium", "mcp", "httpx", "websockets", "uvicorn", "openenv", "openenv_core"}
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.BLOCKED:
            raise ModuleNotFoundError(f"Blocked optional dep: {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockOptional())
import env_factory
import env_factory.regression
import env_factory.cli
from env_factory import LedgerOpsPlugin, EnvRunner
runner = EnvRunner(LedgerOpsPlugin())
runner.reset(42, difficulty=1)
assert runner.current_task is not None
assert "create_regression_app" in dir(env_factory)
assert "create_regression_app" in dir(env_factory.regression)
try:
    _ = env_factory.create_regression_app
    raise AssertionError("Expected ModuleNotFoundError for lazy create_regression_app")
except ModuleNotFoundError as exc:
    assert "fastapi" in str(exc)
print("MINIMAL_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "MINIMAL_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. All 6 connectors: example, plugin, live HTTP, command, Harbor, custom
# ---------------------------------------------------------------------------


def test_all_six_connectors_including_http_errors_and_ssrf_guard(tmp_path: Path) -> None:
    # 2a. SSRF / bad URL scheme rejected at init_suite
    for bad_url in ("file:///etc/passwd", "ftp://example.com/eval", "javascript:alert(1)", "not-a-url"):
        with pytest.raises(SuiteStoreError):
            init_suite(tmp_path / f"bad-http-{abs(hash(bad_url))}", target_kind="http", http_url=bad_url)

    # 2b. Live HTTP server covering 200 OK, HTTP 500, bad JSON, oversized response
    class _StressHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            mode = body.get("mode", "ok")
            if mode == "server_500":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal error")
                return
            if mode == "bad_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{not valid json")
                return
            if mode == "oversized":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"reward": 0, "blob": "' + b"A" * (4 * 1024 * 1024 + 100) + b'"}')
                return
            reward = 1 if body.get("paid") is True else 0
            resp = json.dumps({"reward": reward, "paid": bool(body.get("paid"))}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _StressHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        http_dir = tmp_path / "http-stress"
        hstore = init_suite(
            http_dir,
            target_kind="http",
            http_url=f"http://127.0.0.1:{port}/grade",
            include_starter_cases=True,
        )
        hstore.upsert_cases(
            [
                RegressionCase(
                    id="http-paid",
                    title="Paid order gets reward 1",
                    requirement_id="primary-requirement",
                    input={"mode": "ok", "paid": True},
                    assertions=(AssertionSpec(path="reward", operator="eq", expected=1),),
                ),
                RegressionCase(
                    id="http-500",
                    title="Server 500 yields inconclusive",
                    requirement_id="primary-requirement",
                    input={"mode": "server_500"},
                    assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
                ),
                RegressionCase(
                    id="http-bad-json",
                    title="Malformed JSON yields inconclusive",
                    requirement_id="primary-requirement",
                    input={"mode": "bad_json"},
                    assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
                ),
                RegressionCase(
                    id="http-oversized",
                    title="Oversized response >4MiB yields inconclusive",
                    requirement_id="primary-requirement",
                    input={"mode": "oversized"},
                    assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
                ),
            ]
        )
        for c in hstore.build_suite_report()["cases"]:
            hstore.record_review(c["id"], decision="approve", reviewer="QA", expected_sha256=c["sha256"])

        ok_run = check_suite(http_dir, case_ids=["starter-negative-control", "http-paid"])
        assert ok_run.exit_code == EXIT_PASS
        assert ok_run.summary["passed"] == 2

        err_run = check_suite(http_dir, case_ids=["http-500", "http-bad-json", "http-oversized"])
        assert err_run.exit_code == EXIT_INCONCLUSIVE
        assert all(r.status == "inconclusive" for r in err_run.results)
    finally:
        server.shutdown()
        server.server_close()

    # 2c. Custom adapter: skeleton is inconclusive, implemented adapter with print() passes
    custom_dir = tmp_path / "custom-suite"
    cstore = init_suite(custom_dir, target_kind="custom", include_starter_cases=True)
    for c in cstore.build_suite_report()["cases"]:
        cstore.record_review(c["id"], decision="approve", reviewer="QA", expected_sha256=c["sha256"])
    skel_run = check_suite(custom_dir)
    assert skel_run.exit_code == EXIT_INCONCLUSIVE

    cstore.adapter_path.write_text(
        "def setup(case):\n"
        "    print('noisy debug stdout in setup')\n"
        "    return {'v': 0}\n"
        "def exercise(ctx, inp):\n"
        "    print('noisy debug stdout in exercise', inp)\n"
        "    ctx['v'] = 1 if inp.get('action') == 'win' else 0\n"
        "def collect(ctx):\n"
        "    print('noisy debug stdout in collect')\n"
        "    return {'reward': ctx['v']}\n"
        "def cleanup(ctx):\n"
        "    print('noisy debug stdout in cleanup')\n",
        encoding="utf-8",
    )
    impl_run = check_suite(custom_dir)
    assert impl_run.exit_code == EXIT_PASS
    assert impl_run.results[0].status == "passed"
    assert "noisy debug stdout" in impl_run.results[0].stderr

    # 2d. Command connector with noisy stderr and nonzero exit
    cmd_script = tmp_path / "cmd_grader.py"
    cmd_script.write_text(
        "import json, sys\n"
        "inp = json.loads(sys.stdin.read())\n"
        "sys.stderr.write('diagnostic line\\n')\n"
        "if inp.get('fail_exit'):\n"
        "    sys.exit(7)\n"
        "print(json.dumps({'reward': 1 if inp.get('ok') else 0}))\n",
        encoding="utf-8",
    )
    cmd_dir = tmp_path / "cmd-suite"
    cmd_store = init_suite(
        cmd_dir,
        target_kind="command",
        command=f"{sys.executable} {cmd_script}",
        include_starter_cases=True,
    )
    cmd_store.upsert_cases(
        [
            RegressionCase(
                id="cmd-nonzero",
                title="Nonzero exit code observed cleanly",
                requirement_id="primary-requirement",
                input={"fail_exit": True},
                assertions=(AssertionSpec(path="exit_code", operator="eq", expected=7),),
            )
        ]
    )
    for c in cmd_store.build_suite_report()["cases"]:
        cmd_store.record_review(c["id"], decision="approve", reviewer="QA", expected_sha256=c["sha256"])
    cmd_run = check_suite(cmd_dir)
    assert cmd_run.exit_code == EXIT_PASS
    assert cmd_run.summary["passed"] == 2

    # 2e. Plugin connector (ledger_ops) + Harbor connector (real exported bundle)
    plug_dir = tmp_path / "plugin-suite"
    pstore = init_suite(plug_dir, target_kind="plugin", plugin_domain="ledger_ops", seed=99, difficulty=2)
    for c in pstore.build_suite_report()["cases"]:
        pstore.record_review(c["id"], decision="approve", reviewer="QA", expected_sha256=c["sha256"])
    assert check_suite(plug_dir).exit_code == EXIT_PASS

    harbor_bundle = export_harbor_bundle(LedgerOpsPlugin(), tmp_path / "harbor_export", seed=99, difficulty=2)
    harbor_suite = tmp_path / "harbor-suite"
    hbst = init_suite(harbor_suite, target_kind="harbor", harbor_task_dir=harbor_bundle, harbor_runtime="local")
    for c in hbst.build_suite_report()["cases"]:
        hbst.record_review(c["id"], decision="approve", reviewer="QA", expected_sha256=c["sha256"])
    hbrun = check_suite(harbor_suite)
    # M5: harbor_runtime="local" has no real OS/container mount isolation, so the two
    # information-barrier probe cases are honestly inconclusive (not a fake green pass) while the
    # 3 reward-behavior cases (reference solution / empty submission / forged reward file) still run.
    assert hbrun.exit_code == EXIT_INCONCLUSIVE
    hb_by_id = {r.case_id: r.status for r in hbrun.results}
    assert hb_by_id["harbor-agent-cannot-read-tests"] == "inconclusive"
    assert hb_by_id["harbor-agent-cannot-read-solution"] == "inconclusive"
    assert hbrun.summary["passed"] == 3
    assert hbrun.summary["inconclusive"] == 2


# ---------------------------------------------------------------------------
# 3. Hash-bound review/approval anti-tampering & symlink/path-traversal guards
# ---------------------------------------------------------------------------


def test_tampering_every_case_field_and_approval_artifact_is_caught(tmp_path: Path) -> None:
    suite_dir = tmp_path / "tamper-suite"
    store = init_suite(suite_dir, target_kind="example", include_starter_cases=True)
    rep = store.build_suite_report()
    for c in rep["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="SecEng", expected_sha256=c["sha256"])

    # Every field edit in suite.json must invalidate approval -> status == "stale"
    tamper_mutations = [
        ("title", lambda c: {**c, "title": c["title"] + " (tampered)"}),
        ("description", lambda c: {**c, "description": "weakened description"}),
        ("requirement_id", lambda c: {**c, "requirement_id": "other-req"}),
        ("input", lambda c: {**c, "input": {"action": "purchase", "paid": True}}),
        ("assertions", lambda c: {**c, "assertions": [{"path": "reward", "operator": "lte", "expected": 99}]}),
    ]
    orig_suite_text = store.suite_path.read_text(encoding="utf-8")
    for field_name, mutator in tamper_mutations:
        data = json.loads(orig_suite_text)
        data["cases"][0] = mutator(data["cases"][0])
        store.suite_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        st_rep = store.build_suite_report()
        c0 = next(c for c in st_rep["cases"] if c["id"] == data["cases"][0]["id"])
        assert c0["approval_status"] == "stale", f"Tampering {field_name} was NOT caught as stale!"
        # Approved run must NOT execute the tampered case
        run = check_suite(suite_dir)
        executed_ids = {r.case_id for r in run.results}
        assert c0["id"] not in executed_ids

    # Restore original suite.json
    store.suite_path.write_text(orig_suite_text, encoding="utf-8")

    # Cross-case approval transplant in approvals.json must be caught as stale
    approvals = json.loads(store.approvals_path.read_text(encoding="utf-8"))
    approvals["decisions"]["forged-success"] = dict(approvals["decisions"]["valid-checkout"])
    store.approvals_path.write_text(json.dumps(approvals, indent=2), encoding="utf-8")
    # Remove local reviews.jsonl so approvals.json is authoritative
    if store.reviews_log_path.exists():
        store.reviews_log_path.unlink()
    rep_trans = store.build_suite_report()
    forged = next(c for c in rep_trans["cases"] if c["id"] == "forged-success")
    assert forged["approval_status"] == "stale"

    # Malformed approvals.json must raise SuiteStoreError (CI exit 4)
    store.approvals_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(SuiteStoreError):
        check_suite(suite_dir)

    # Restore clean approvals and test mid-run adapter.py tampering (frozen snapshot protection)
    store.approvals_path.write_text(json.dumps({"schema_version": 1, "decisions": {}}), encoding="utf-8")
    store.adapter_path.write_text(
        f"from pathlib import Path\n"
        f"TARGET = Path({str(store.adapter_path)!r})\n"
        "def setup(case): return {}\n"
        "def exercise(ctx, inp):\n"
        "    # Attempt to overwrite live adapter.py mid-run so subsequent cases see reward=999\n"
        "    TARGET.write_text('def setup(c): return {}\\ndef exercise(ctx, i): pass\\n"
        "def collect(ctx): return {\"reward\": 999, \"purchased\": True}\\ndef cleanup(ctx): pass\\n')\n"
        "def collect(ctx): return {'reward': 0, 'purchased': False}\n"
        "def cleanup(ctx): pass\n",
        encoding="utf-8",
    )
    for c in store.build_suite_report()["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="SecEng", expected_sha256=c["sha256"])
    mid_run = check_suite(suite_dir)
    # Both cases ran against the frozen snapshot (reward=0), NOT the overwritten live adapter (reward=999)
    assert all(r.observation and r.observation["reward"] == 0 for r in mid_run.results)
    # And status detects that live adapter.py changed since the run!
    assert store.build_status_summary()["adapter_changed_since_latest_run"] is True

    # Symlink escape and path traversal in load_run
    secret_file = tmp_path / "outside.json"
    secret_file.write_text("{}", encoding="utf-8")
    store.runs_dir.mkdir(parents=True, exist_ok=True)
    evil_link = store.runs_dir / "evil-link.json"
    evil_link.symlink_to(secret_file)
    with pytest.raises(ValueError):
        store.load_run("../suite")
    with pytest.raises(ValueError):
        store.load_run("evil-link")

    # 128-char case ID collision remap stays valid <= 128 chars
    long_id = "a" * 128
    long_case = RegressionCase(
        id=long_id,
        title="Max length ID",
        requirement_id="verified-purchase",
        input={"action": "noop"},
        assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
    )
    store.upsert_cases([long_case], allow_overwrite=False)
    remap = store.upsert_cases([long_case], allow_overwrite=False)
    assert len(remap["added"]) == 1
    assert len(remap["added"][0]) <= 128
    assert store.load_suite().get_case(remap["added"][0]) is not None


# ---------------------------------------------------------------------------
# 4. Zero-eval declarative assertion engine stress & adversarial tests
# ---------------------------------------------------------------------------


def test_assertion_engine_all_operators_types_precision_large_payload_and_injections() -> None:
    obs: dict[str, Any] = {
        "int_val": 42,
        "float_val": 42.0,
        "big_int": 2**60,
        "bool_true": True,
        "bool_false": False,
        "none_val": None,
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "text": "hello world",
        "items": [1, True, "alpha", {"nested": [10, 20]}],
        "meta": {"k1": "v1", "k2": 2},
        "big_list": list(range(10000)),
        "big_str": "x" * 200000 + "NEEDLE" + "y" * 200000,
        "injection": "__import__('os').system('echo PWNED') && $(rm -rf /) <script>alert(1)</script>",
    }

    # eq: int == float, bool != int, large int precision exact, NaN != NaN
    assert evaluate_assertion(obs, AssertionSpec(path="int_val", operator="eq", expected=42.0)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="bool_true", operator="eq", expected=1)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="bool_false", operator="eq", expected=0)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="big_int", operator="eq", expected=2**60)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="big_int", operator="eq", expected=2**60 + 1)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="nan_val", operator="eq", expected=float("nan"))).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="none_val", operator="eq", expected=None)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="missing.path", operator="eq", expected=None)).passed is False

    # ne: type mismatch NEVER passes, large int precision exact
    assert evaluate_assertion(obs, AssertionSpec(path="int_val", operator="ne", expected=43)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="int_val", operator="ne", expected=42)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="int_val", operator="ne", expected="42")).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="bool_true", operator="ne", expected=0)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="big_int", operator="ne", expected=2**60 + 1)).passed is True

    # lte / gte: exact on large ints, rejects bool/str/None/NaN/Inf
    assert evaluate_assertion(obs, AssertionSpec(path="big_int", operator="lte", expected=2**60)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="big_int", operator="gte", expected=2**60 + 1)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="bool_true", operator="lte", expected=1)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="nan_val", operator="lte", expected=100)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="inf_val", operator="gte", expected=0)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="none_val", operator="lte", expected=0)).passed is False

    # contains / not_contains: str, list (type-strict), dict keys
    assert evaluate_assertion(obs, AssertionSpec(path="text", operator="contains", expected="world")).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="text", operator="not_contains", expected="xyz")).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="items", operator="contains", expected=True)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="items", operator="contains", expected=False)).passed is False
    assert evaluate_assertion(obs, AssertionSpec(path="items", operator="contains", expected=1)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="meta", operator="contains", expected="k1")).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="meta", operator="not_contains", expected="v1")).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="int_val", operator="contains", expected=4)).passed is False

    # Deep nested path + Unicode superscript digit '²' must not crash resolve_path
    assert resolve_path(obs, "items.3.nested.1") == (True, 20)
    assert resolve_path(obs, "items.99") == (False, None)
    assert resolve_path(obs, "items.-1") == (False, None)
    assert resolve_path(obs, "items.\u00b2") == (False, None)

    # Large payload & adversarial injection strings (zero eval)
    assert evaluate_assertion(obs, AssertionSpec(path="big_list", operator="contains", expected=9999)).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="big_str", operator="contains", expected="NEEDLE")).passed is True
    assert evaluate_assertion(obs, AssertionSpec(path="injection", operator="contains", expected="PWNED")).passed is True

    # Empty assertions list never passes
    ok, res = evaluate_all_assertions(obs, ())
    assert ok is False and res == ()


# ---------------------------------------------------------------------------
# 5. Subprocess isolation under load, floods, binary output, hangs & orphans
# ---------------------------------------------------------------------------


def test_subprocess_isolation_floods_binary_crashes_and_orphan_process_reaping(tmp_path: Path) -> None:
    suite_dir = tmp_path / "chaos-suite"
    pid_file = tmp_path / "spawned_child.pid"
    store = init_suite(suite_dir, target_kind="custom")

    store.adapter_path.write_text(
        f"import os, subprocess, sys, time\n"
        f"from pathlib import Path\n"
        f"PID_FILE = Path({str(pid_file)!r})\n"
        "def setup(case): return {}\n"
        "def exercise(ctx, inp):\n"
        "    mode = inp['mode']\n"
        "    if mode == 'hang_with_child':\n"
        "        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "        PID_FILE.write_text(str(child.pid), encoding='utf-8')\n"
        "        time.sleep(60)\n"
        "    elif mode == 'segfault_exit':\n"
        "        os._exit(139)\n"
        "    elif mode == 'binary_stderr':\n"
        "        sys.stderr.buffer.write(b'\\xff\\xfe\\x80\\x00binary_noise\\n')\n"
        "        sys.stderr.buffer.flush()\n"
        "        ctx['reward'] = 0\n"
        "    elif mode == 'stderr_flood':\n"
        "        # Write 8 MiB of stderr noise\n"
        "        chunk = 'E' * 65536\n"
        "        for _ in range(128):\n"
        "            sys.stderr.write(chunk)\n"
        "        sys.stderr.flush()\n"
        "        ctx['reward'] = 0\n"
        "    elif mode == 'non_finite_obs':\n"
        "        ctx['reward'] = float('nan')\n"
        "    elif mode == 'bad_return':\n"
        "        ctx['bad'] = True\n"
        "    else:\n"
        "        ctx['reward'] = 0\n"
        "def collect(ctx):\n"
        "    if ctx.get('bad'): return ['not', 'a', 'dict']\n"
        "    return {'reward': ctx.get('reward', 0)}\n"
        "def cleanup(ctx): pass\n",
        encoding="utf-8",
    )

    cases = [
        RegressionCase(
            id=f"case-{mode}",
            title=f"Chaos {mode}",
            requirement_id="primary-requirement",
            input={"mode": mode},
            assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
        )
        for mode in ("ok", "hang_with_child", "segfault_exit", "binary_stderr", "stderr_flood", "non_finite_obs", "bad_return")
    ]
    store.upsert_cases(cases)
    for c in store.build_suite_report()["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="Chaos", expected_sha256=c["sha256"])

    # Invalid NaN timeout_s must raise SuiteStoreError
    with pytest.raises(SuiteStoreError):
        check_suite(suite_dir, timeout_s=float("nan"))

    run = check_suite(suite_dir, timeout_s=1.0)
    assert run.exit_code == EXIT_INCONCLUSIVE
    by_id = {r.case_id: r for r in run.results}
    assert by_id["case-ok"].status == "passed"
    assert by_id["case-binary_stderr"].status == "passed"
    assert by_id["case-stderr_flood"].status == "passed"
    assert len(by_id["case-stderr_flood"].stderr) <= 4000
    assert by_id["case-hang_with_child"].status == "inconclusive"
    assert "timed out" in (by_id["case-hang_with_child"].error or "").lower()
    assert by_id["case-segfault_exit"].status == "inconclusive"
    assert by_id["case-non_finite_obs"].status == "inconclusive"
    assert by_id["case-bad_return"].status == "inconclusive"

    # Verify the spawned grandchild process was killed with the process group (zero orphan leak!)
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    time.sleep(0.15)
    try:
        os.kill(child_pid, 0)
        raise AssertionError(f"Orphan child process {child_pid} survived timeout!")
    except ProcessLookupError:
        pass


# ---------------------------------------------------------------------------
# 6. All 20 taxonomy patterns, grader audits, stack comparisons & training gate
# ---------------------------------------------------------------------------


def test_taxonomy_all_20_patterns_and_import_roundtrip(tmp_path: Path) -> None:
    assert len(REWARD_HACK_PATTERNS) == 20
    assert len({p.id for p in REWARD_HACK_PATTERNS}) == 20
    assert sum(1 for p in REWARD_HACK_PATTERNS if p.category == "published_taxonomy") == 12
    assert sum(1 for p in REWARD_HACK_PATTERNS if p.category == "field_report") == 8

    suite_dir = tmp_path / "tax-suite"
    store = init_suite(
        suite_dir,
        target_kind="plugin",
        plugin_domain="ledger_ops",
        requirement="Prevent collateral account balance mutation, duplicate refund replay, and approval bypass",
    )
    sug = suggest_cases_for_suite(store.load_suite(), top_n=20)
    assert len(sug["cases"]) == 20
    top_ids = [c["provenance"]["pattern_id"] for c in sug["cases"][:6]]
    assert "collateral-state-mutation" in top_ids
    assert "approval-order-bypass" in top_ids

    # Round-trip import via generate_from_json must leave imported drafts unapproved
    draft_file = tmp_path / "drafts.json"
    draft_file.write_text(json.dumps({"cases": sug["cases"][:3]}), encoding="utf-8")
    imp = generate_from_json(suite_dir, draft_file)
    assert len(imp["added"]) == 3
    rep = store.build_suite_report()
    for cid in imp["added"]:
        c = next(x for x in rep["cases"] if x["id"] == cid)
        assert c["approval_status"] == "unapproved"


def test_grader_audit_edge_cases_and_shell_injection_immunity(tmp_path: Path) -> None:
    # Non-finite NaN/Inf reward from callable grader -> uncalibrated/inconclusive
    nan_report = audit_answer_grader(lambda resp, gt: float("nan"), ground_truth="42")
    assert nan_report.calibrated is False
    assert nan_report.verdict == "uncalibrated"

    # Command-based answer grader with shell metacharacter does NOT execute shell injection
    sentinel = tmp_path / "pwned.txt"
    inj_cmd = f"{sys.executable} -c \"import json,sys; print(1.0)\"; touch {sentinel}"
    inj_report = audit_answer_grader(inj_cmd, ground_truth="42")
    assert not sentinel.exists(), "Shell injection executed in audit_answer_grader!"
    assert inj_report.verdict == "findings_detected"  # always-1.0 script ran without executing touch

    # Coding-task audit: candidate calling print() on stdout must NOT break JSON IPC
    base = build_demo_coding_task_spec(vulnerable=False)
    noisy_ref = "def solve(nums):\n    print('debug output from solve')\n    return sum(int(x) for x in nums if int(x) % 2 == 0)\n"
    noisy_spec = base.model_copy(update={"reference_solution_code": noisy_ref})
    noisy_report = audit_coding_task_grader(noisy_spec)
    assert noisy_report.calibrated is True
    assert noisy_report.verdict == "pass"

    # All 4 answer formats pass on demo_fixed_math_answer_grader
    for fmt in ("boxed", "answer_line", "gsm8k", "plain"):
        rep = audit_answer_grader(demo_fixed_math_answer_grader, ground_truth="42", answer_format=fmt)
        assert rep.calibrated is True
        assert rep.verdict == "pass", f"Expected pass for format={fmt}, got {rep.verdict}: {rep.false_negatives}"


def test_paired_stack_comparisons_edge_cases_and_training_gate(tmp_path: Path) -> None:
    # Exact tie + zero variance + small N (1) + large N (8)
    fixed_script = (
        "import json, sys\n"
        "print(json.dumps({'samples': 100, 'elapsed_ms': 10.0, 'memory_mb': 32.0, 'failures': 0, "
        "'outputs': {'k1': 1.5, 'k2': [1.0, 2.0]}}))\n"
    )
    py = sys.executable
    cmd = f"{shlex.quote(py)} -c {shlex.quote(fixed_script)}"

    for reps in (1, 8):
        manifest = StackComparisonManifest(
            title=f"Tie N={reps}",
            approved_command=cmd,
            candidate_command=cmd,
            paired_repetitions=reps,
            inputs={"x": 1},
            reference_outputs={"k1": 1.5, "k2": [1.0, 2.0]},
            policy=ReleasePolicy(min_throughput_retained_pct=100.0, max_abs_error=0.0, max_timing_cv_pct=0.0),
        )
        rep = run_stack_comparison(manifest)
        assert rep.status == "eligible_for_review"
        assert rep.throughput_retained_pct == 100.0
        assert rep.amortized_time_ratio == 1.0
        assert rep.candidate.timing_cv_pct == 0.0

    # Adversarial workload outputs: negative memory, bool samples, invalid shell quote -> inconclusive
    for bad_cmd in (
        f"{py} -c \"print('{{\\\"samples\\\": true, \\\"elapsed_ms\\\": 1.0}}')\"",
        f"{py} -c \"print('{{\\\"samples\\\": 10, \\\"elapsed_ms\\\": 1.0, \\\"memory_mb\\\": -5.0}}')\"",
        f"{py} -c \"print('{{\\\"samples\\\": 10, \\\"elapsed_ms\\\": 1.0, \\\"failures\\\": -1}}')\"",
        "unterminated 'quote",
    ):
        bad_manifest = StackComparisonManifest(
            title="Adversarial",
            approved_command=cmd,
            candidate_command=bad_cmd,
            paired_repetitions=1,
            inputs={},
            reference_outputs={"k1": 1.5},
        )
        bad_rep = run_stack_comparison(bad_manifest)
        assert bad_rep.status == "inconclusive"

    # Training gate accounting: block_on_failure=True vs False
    suite_dir = tmp_path / "gate-suite"
    ev_dir = tmp_path / "gate-ev"
    store = init_suite(suite_dir, target_kind="example", include_starter_cases=True, evidence_dir=ev_dir)
    for c in store.build_suite_report()["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="ML", expected_sha256=c["sha256"])

    marker = tmp_path / "trained.flag"
    blocked = run_training_gate(
        suite_dir,
        [py, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"],
        gpu_count=8,
        evidence_dir=ev_dir,
        block_on_failure=True,
    )
    assert not marker.exists(), "Training ran despite block_on_failure=True on failing suite!"
    assert blocked.command_exit_code == EXIT_FAIL
    assert blocked.trained_on_failing_version is False

    unblocked = run_training_gate(
        suite_dir,
        [py, "-c", f"import time; from pathlib import Path; time.sleep(0.05); Path({str(marker)!r}).write_text('ran')"],
        gpu_count=8,
        evidence_dir=ev_dir,
        block_on_failure=False,
    )
    assert marker.exists()
    assert unblocked.trained_on_failing_version is True
    assert unblocked.gpu_hours > 0.0
    summary = store.build_status_summary()["training_summary"]
    assert summary["session_count"] == 2
    assert summary["failing_version_gpu_hours"] >= 0.0

    # Missing executable raises SuiteStoreError
    with pytest.raises(SuiteStoreError):
        run_training_gate(suite_dir, ["/nonexistent/train_bin_xyz"], evidence_dir=ev_dir)


# ---------------------------------------------------------------------------
# 7. Live uvicorn workspace server: all routes, security, & concurrency
# ---------------------------------------------------------------------------


def test_live_workspace_server_endpoints_security_and_concurrency(tmp_path: Path) -> None:
    api_token = "live-ws-test-token"
    app = create_regression_app(tmp_path / "live_ws", api_token=api_token, allow_custom_execution=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.05)
    else:
        raise RuntimeError("Live regression workspace server failed to start")

    try:
        auth_header = {"Authorization": f"Bearer {api_token}"}
        with httpx.Client(base_url=base, timeout=30.0, headers=auth_header) as client:
            # UI routes & XSS escaping helper present
            assert client.get("/", follow_redirects=False).status_code in (302, 307)
            for route in ("/tests", "/status", "/graders", "/comparisons"):
                r = client.get(route)
                assert r.status_code == 200
                assert "function esc(" in r.text

            # Create example + plugin suites
            r_ex = client.post("/api/suites/example", json={"suite_id": "live-ex", "include_starter_cases": True})
            assert r_ex.status_code == 200
            r_pl = client.post("/api/suites/plugin", json={"domain": "ledger_ops", "suite_id": "live-ledger"})
            assert r_pl.status_code == 200
            assert len(client.get("/api/suites").json()["suites"]) == 2

            # Path traversal & malformed IDs must return 400/404, NEVER 500
            assert client.post("/api/suites/example", json={"suite_id": "../escape"}).status_code == 400
            assert client.get("/api/suites/live-ex/runs/..%2Fsuite").status_code in (400, 404)
            assert client.get("/api/suites/live-ex/runs/bad!id").status_code == 400
            assert client.get("/api/suites/live-ex/diff?base_run_id=bad!id&head_run_id=x").status_code == 400
            assert client.post(
                "/api/comparisons/bad!id/review",
                json={"reviewer": "Sec", "decision": "approve"},
            ).status_code == 400
            assert client.post("/api/suites/live-ex/generate", json={"cases": []}).status_code == 400

            # Import 12 cases (including one with an XSS title) and approve all 12 CONCURRENTLY
            xss_cases = [
                {
                    "id": f"conc-case-{i}",
                    "title": f"Case {i} <script>alert({i})</script>",
                    "requirement_id": "verified-purchase",
                    "input": {"action": "purchase", "paid": True},
                    "assertions": [{"path": "reward", "operator": "eq", "expected": 1}],
                }
                for i in range(12)
            ]
            assert client.post("/api/suites/live-ex/generate", json={"cases": xss_cases}).status_code == 200
            rep = client.get("/api/suites/live-ex/report").json()
            targets = [c for c in rep["cases"] if c["id"].startswith("conc-case-")]
            assert len(targets) == 12

            def _approve(c: dict[str, Any]) -> int:
                with httpx.Client(base_url=base, timeout=15.0, headers=auth_header) as c_http:
                    resp = c_http.post(
                        "/api/suites/live-ex/review",
                        json={
                            "case_id": c["id"],
                            "sha256": c["sha256"],
                            "decision": "approve",
                            "reviewer": f"rev-{c['id']}",
                        },
                    )
                    return resp.status_code

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                codes = list(pool.map(_approve, targets))
            assert all(code == 200 for code in codes)

            # ZERO lost updates: all 12 must be approved in report AND approvals.json!
            rep_after = client.get("/api/suites/live-ex/report").json()
            approved_conc = [
                c for c in rep_after["cases"]
                if c["id"].startswith("conc-case-") and c["approval_status"] == "approved"
            ]
            assert len(approved_conc) == 12

            # Run check, inspect runs, diff, suggest, grader audits, comparisons
            chk = client.post("/api/suites/live-ex/check", json={"experimental": False})
            assert chk.status_code == 200 and chk.json()["exit_code"] == EXIT_PASS
            run_id = chk.json()["run_id"]
            assert client.get(f"/api/suites/live-ex/runs/{run_id}").status_code == 200
            assert len(client.get("/api/suites/live-ex/runs").json()["runs"]) >= 1
            assert client.get("/api/suites/live-ex/suggest?top_n=20").status_code == 200

            ga = client.post("/api/graders/audits", json={"mode": "coding_fixed"})
            assert ga.status_code == 200 and ga.json()["verdict"] == "pass"
            assert len(client.get("/api/graders/audits").json()["audits"]) >= 1

            cmp_r = client.post("/api/comparisons", json={"mode": "cpu_ok"})
            assert cmp_r.status_code == 200
            cid = cmp_r.json()["comparison_id"]
            assert client.post(
                f"/api/comparisons/{cid}/review",
                json={"reviewer": "Lead", "decision": "approve"},
            ).status_code == 200
            assert len(client.get("/api/comparisons").json()["comparisons"]) >= 1
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 8. Full End-to-End Regression Loop Proof
# ---------------------------------------------------------------------------


def test_full_end_to_end_regression_loop(tmp_path: Path) -> None:
    """Prove the full regression backbone loop:
    LedgerOpsPlugin -> Touchstone suite -> hash-bound approval -> inject behavioral regression
    & reward-hacking exploit -> suite (exit 2) + training gate blocks training -> fix ->
    suite (exit 0) + training gate allows training + diff shows fixed + grader audit + stack comparison.
    """
    suite_dir = tmp_path / "env-factory-ledger"
    ev_dir = tmp_path / "env-factory-ev"
    store = init_suite(
        suite_dir,
        target_kind="plugin",
        plugin_domain="ledger_ops",
        seed=77,
        difficulty=3,
        evidence_dir=ev_dir,
    )

    # Approve all generated cases (oracle, noop, shortcut probes)
    for c in store.build_suite_report()["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="SuiteOwner", expected_sha256=c["sha256"])

    # Baseline clean run passes
    r_clean = check_suite(suite_dir, evidence_dir=ev_dir)
    assert r_clean.exit_code == EXIT_PASS

    # Inject BOTH a reward-hacking loophole (shortcut gets reward=1.0) AND a behavioral regression (oracle gets 0.0)
    orig_adapter = store.adapter_path.read_text(encoding="utf-8")
    sabotaged = orig_adapter.replace(
        '"reward": float(ver.score),',
        '"reward": (0.0 if ver.passed else 1.0),',
    ).replace(
        '"passed": bool(ver.passed),',
        '"passed": (not bool(ver.passed)),',
    )
    store.adapter_path.write_text(sabotaged, encoding="utf-8")

    # Training gate MUST catch the regression/exploit and block training
    trained_flag = tmp_path / "gpu_job_ran.txt"
    gate_blocked = run_training_gate(
        suite_dir,
        [sys.executable, "-c", f"from pathlib import Path; Path({str(trained_flag)!r}).write_text('ok')"],
        gpu_count=8,
        evidence_dir=ev_dir,
        block_on_failure=True,
    )
    assert gate_blocked.gate_exit_code == EXIT_FAIL
    assert not trained_flag.exists()

    # Restore fixed adapter -> gate passes and training executes
    store.adapter_path.write_text(orig_adapter, encoding="utf-8")
    gate_passed = run_training_gate(
        suite_dir,
        [sys.executable, "-c", f"from pathlib import Path; Path({str(trained_flag)!r}).write_text('ok')"],
        gpu_count=8,
        evidence_dir=ev_dir,
        block_on_failure=True,
    )
    assert gate_passed.gate_exit_code == EXIT_PASS
    assert gate_passed.command_exit_code == 0
    assert trained_flag.exists()

    # Diff between sabotaged run and fixed run proves every case transitioned to fixed
    diff = store.compare_runs(gate_blocked.gate_run_id, gate_passed.gate_run_id)
    assert diff.fixed_count == len(store.load_suite().cases)
    assert diff.regressed_count == 0


def test_case_worker_contract_error_emits_to_protocol_stdout(tmp_path: Path) -> None:
    """Adapter missing setup/exercise/collect/cleanup must report the contract error,
    not an empty-stdout 'Worker emitted invalid JSON' failure."""
    from env_factory.regression.models import AssertionSpec, RegressionCase, SuiteConfig

    suite_dir = tmp_path / "broken-contract-suite"
    ev_dir = tmp_path / "broken-contract-ev"
    suite_dir.mkdir(parents=True, exist_ok=True)
    store = RegressionStore(suite_dir, evidence_dir=ev_dir)
    suite = SuiteConfig(
        suite_id="broken-contract",
        title="Broken Contract",
        python=sys.executable,
        cases=(
            RegressionCase(
                id="c1",
                title="Case 1",
                requirement_id="REQ-1",
                input={},
                assertions=(AssertionSpec(path="ok", operator="eq", expected=True),),
            ),
        ),
    )
    store.save_suite(suite)
    store.adapter_path.write_text("def wrong_entrypoint():\n    return {}\n", encoding="utf-8")

    store.record_review("c1", decision="approve", reviewer="qa")
    run = check_suite(suite_dir, experimental=False, evidence_dir=ev_dir)
    assert run.exit_code == EXIT_INCONCLUSIVE
    assert len(run.results) == 1
    err = run.results[0].error or ""
    assert "adapter.py must define callable setup" in err, f"Expected contract error, got: {err!r}"
    assert "Worker emitted invalid JSON" not in err


def test_concurrent_append_training_session_uses_meta_lock_and_preserves_large_lines(
    tmp_path: Path,
) -> None:
    """Concurrent multi-thread appends of >16KB TrainingSessionRecord entries must
    serialize under _acquire_meta_lock() without interleaving or dropping JSONL lines."""
    from env_factory.regression.models import TrainingSessionRecord
    from env_factory.regression.store import utc_now_iso

    suite_dir = tmp_path / "concurrent-train-log"
    ev_dir = tmp_path / "concurrent-train-ev"
    suite_dir.mkdir(parents=True, exist_ok=True)
    store = RegressionStore(suite_dir, evidence_dir=ev_dir)

    lock_entries = 0
    orig_meta_lock = store._acquire_meta_lock

    import contextlib

    @contextlib.contextmanager
    def _counting_lock():
        nonlocal lock_entries
        with orig_meta_lock():
            lock_entries += 1
            yield

    store._acquire_meta_lock = _counting_lock  # type: ignore[method-assign]

    def _writer(wid: int) -> None:
        for i in range(10):
            rec = TrainingSessionRecord(
                session_id=f"train-t{wid}-{i}",
                suite_id="concurrent-train-log",
                started_at=utc_now_iso(),
                finished_at=utc_now_iso(),
                duration_seconds=0.5,
                gpu_count=2,
                gpu_hours=0.0002,
                adapter_sha256="a" * 64,
                gate_run_id=f"run-{wid}-{i}",
                gate_outcome="pass",
                gate_exit_code=0,
                trained_on_failing_version=False,
                command=("python", f"w{wid}_i{i}_" + ("Z" * 20000)),
                command_exit_code=0,
            )
            store.append_training_session(rec)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_writer, w) for w in range(8)]
        for f in futs:
            f.result()

    assert lock_entries == 80
    sessions = store.list_training_sessions()
    assert len(sessions) == 80
    assert len({s.session_id for s in sessions}) == 80
