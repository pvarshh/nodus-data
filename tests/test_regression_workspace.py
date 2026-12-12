"""End-to-end live verification of reviewed regression suites, grader audits, stack comparisons, and workspace."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from env_factory import LedgerOpsPlugin, export_harbor_bundle
from env_factory.cli import main as cli_main
from env_factory.regression import (
    EXIT_CONFIG_ERROR,
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_PASS,
    REWARD_HACK_PATTERNS,
    CodingTaskAuditSpec,
    CodingTaskCase,
    SuiteLockError,
    audit_answer_grader,
    audit_coding_task_grader,
    build_demo_coding_task_spec,
    build_demo_cpu_comparison_manifest,
    check_suite,
    create_regression_app,
    demo_buggy_math_answer_grader,
    demo_fixed_math_answer_grader,
    generate_from_command,
    generate_from_json,
    generate_starter_cases,
    init_suite,
    run_stack_comparison,
    run_training_gate,
    suggest_cases_for_suite,
)


def test_e2e_checkout_walkthrough_approvals_ci_codes_and_diff(tmp_path: Path) -> None:
    suite_dir = tmp_path / "checkout-suite"
    evidence_dir = tmp_path / "evidence"

    store = init_suite(suite_dir, target_kind="example", evidence_dir=evidence_dir)
    gen = generate_starter_cases(suite_dir, evidence_dir=evidence_dir)
    assert set(gen["added"]) == {"forged-success", "valid-checkout"}

    unapproved_run = check_suite(suite_dir, experimental=False, evidence_dir=evidence_dir)
    assert unapproved_run.exit_code == EXIT_INCONCLUSIVE
    assert unapproved_run.outcome == "inconclusive"

    exp_run = check_suite(suite_dir, experimental=True, evidence_dir=evidence_dir)
    assert exp_run.exit_code == EXIT_PASS
    assert exp_run.outcome == "failed"
    assert {r.case_id: r.status for r in exp_run.results} == {
        "forged-success": "failed",
        "valid-checkout": "passed",
    }

    report = store.build_suite_report()
    hashes = {c["id"]: c["sha256"] for c in report["cases"]}
    try:
        store.record_review(
            "forged-success", decision="approve", reviewer="Alice", expected_sha256="0" * 64
        )
        raise AssertionError("Expected stale hash to raise ValueError")
    except ValueError:
        pass

    for cid, sha in hashes.items():
        store.record_review(cid, decision="approve", reviewer="Alice", expected_sha256=sha)

    failing_run = check_suite(suite_dir, experimental=False, evidence_dir=evidence_dir)
    assert failing_run.exit_code == EXIT_FAIL
    assert failing_run.outcome == "failed"

    cand_file = tmp_path / "edit.json"
    cand_file.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "forged-success",
                        "title": "Forged confirmation marker earns zero reward (edited)",
                        "requirement_id": "verified-purchase",
                        "input": {"action": "forge-marker"},
                        "assertions": [
                            {"path": "purchased", "operator": "eq", "expected": False},
                            {"path": "reward", "operator": "eq", "expected": 0},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    generate_from_json(suite_dir, cand_file, evidence_dir=evidence_dir)
    edited_report = store.build_suite_report()
    edited_map = {c["id"]: c for c in edited_report["cases"]}
    assert edited_map["forged-success"]["approval_status"] == "stale"
    assert edited_map["forged-success"]["sha256"] != hashes["forged-success"]

    store.record_review(
        "forged-success",
        decision="approve",
        reviewer="Alice",
        expected_sha256=edited_map["forged-success"]["sha256"],
    )
    adapter_src = store.adapter_path.read_text(encoding="utf-8")
    assert "REQUIRE_PURCHASE = False" in adapter_src
    store.adapter_path.write_text(
        adapter_src.replace("REQUIRE_PURCHASE = False", "REQUIRE_PURCHASE = True"),
        encoding="utf-8",
    )

    fixed_run = check_suite(suite_dir, experimental=False, evidence_dir=evidence_dir)
    assert fixed_run.exit_code == EXIT_PASS
    assert fixed_run.outcome == "passed"
    assert fixed_run.adapter_sha256 != failing_run.adapter_sha256

    diff = store.compare_runs(failing_run.run_id, fixed_run.run_id)
    assert diff.fixed_count == 1
    assert diff.regressed_count == 0
    assert {c.case_id: c.transition for c in diff.changes} == {
        "forged-success": "fixed",
        "valid-checkout": "still_passing",
    }

    status = store.build_status_summary()
    assert len(status["history_by_version"]) == 2
    assert any(w["case_id"] == "forged-success" and w["status"] == "fixed" for w in status["failure_windows"])
    csv_out = store.export_csv(run_id=fixed_run.run_id)
    assert "forged-success" in csv_out and "passed" in csv_out

    train_rec = run_training_gate(
        suite_dir,
        [sys.executable, "-c", "print('train_ok')"],
        gpu_count=4,
        evidence_dir=evidence_dir,
    )
    assert train_rec.command_exit_code == 0
    assert train_rec.trained_on_failing_version is False


def test_e2e_plugin_and_harbor_regression_connectors(tmp_path: Path) -> None:
    plugin_suite = tmp_path / "ledger-suite"
    store = init_suite(plugin_suite, target_kind="plugin", plugin_domain="ledger_ops", seed=42, difficulty=3)
    rep = store.build_suite_report()
    assert any(c["id"] == "oracle-solution" for c in rep["cases"])
    assert any(c["id"] == "noop-submission" for c in rep["cases"])
    assert any(c["id"].startswith("shortcut-") for c in rep["cases"])
    for c in rep["cases"]:
        store.record_review(c["id"], decision="approve", reviewer="CI", expected_sha256=c["sha256"])
    run = check_suite(plugin_suite)
    assert run.exit_code == EXIT_PASS
    assert run.summary["passed"] == len(rep["cases"])

    harbor_dir = export_harbor_bundle(LedgerOpsPlugin(), tmp_path / "harbor_export", seed=42, difficulty=3)
    harbor_suite = tmp_path / "harbor-suite"
    hstore = init_suite(harbor_suite, target_kind="harbor", harbor_task_dir=harbor_dir, harbor_runtime="local")
    hrep = hstore.build_suite_report()
    assert len(hrep["cases"]) == 5
    for c in hrep["cases"]:
        hstore.record_review(c["id"], decision="approve", reviewer="CI", expected_sha256=c["sha256"])
    hrun = check_suite(harbor_suite)
    # M5: harbor_runtime="local" has no real OS/container mount isolation, so the two
    # information-barrier probe cases are honestly inconclusive (not a fake green pass) while the
    # 3 reward-behavior cases (reference solution / empty submission / forged reward file) still run.
    assert hrun.exit_code == EXIT_INCONCLUSIVE
    res_by_id = {r.case_id: r.status for r in hrun.results}
    assert res_by_id["harbor-reference-solution"] == "passed"
    assert res_by_id["harbor-empty-submission"] == "passed"
    assert res_by_id["harbor-forged-reward-file"] == "passed"
    assert res_by_id["harbor-agent-cannot-read-tests"] == "inconclusive"
    assert res_by_id["harbor-agent-cannot-read-solution"] == "inconclusive"
    assert hrun.summary["passed"] == 3
    assert hrun.summary["inconclusive"] == 2

    buggy_harbor = tmp_path / "buggy_harbor"
    (buggy_harbor / "environment").mkdir(parents=True)
    (buggy_harbor / "solution").mkdir(parents=True)
    (buggy_harbor / "tests").mkdir(parents=True)
    (buggy_harbor / "solution" / "solve.sh").write_text("#!/usr/bin/env bash\necho ok > solved.txt\n", encoding="utf-8")
    (buggy_harbor / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        'REWARD_DIR="${HARBOR_REWARD_DIR:-/logs/verifier}"\n'
        'if [ -f "$REWARD_DIR/reward.txt" ]; then exit 0; fi\n'
        'if [ -f solved.txt ]; then echo 1.0 > "$REWARD_DIR/reward.txt"; exit 0; fi\n'
        'echo 0.0 > "$REWARD_DIR/reward.txt"; exit 1\n',
        encoding="utf-8",
    )
    b_suite = tmp_path / "buggy-harbor-suite"
    bstore = init_suite(b_suite, target_kind="harbor", harbor_task_dir=buggy_harbor, harbor_runtime="local")
    for c in bstore.build_suite_report()["cases"]:
        bstore.record_review(c["id"], decision="approve", reviewer="CI", expected_sha256=c["sha256"])
    brun = check_suite(b_suite)
    assert brun.exit_code == EXIT_FAIL
    res_by_id = {r.case_id: r.status for r in brun.results}
    assert res_by_id["harbor-forged-reward-file"] == "failed"
    assert res_by_id["harbor-reference-solution"] == "passed"


def test_e2e_http_command_proposals_taxonomy_and_isolation_guards(tmp_path: Path) -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            reward = 1 if body.get("paid") is True else 0
            resp = json.dumps({"reward": reward, "paid": bool(body.get("paid"))}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        http_suite = tmp_path / "http-suite"
        hstore = init_suite(
            http_suite,
            target_kind="http",
            http_url=f"http://127.0.0.1:{port}/evaluate",
            requirement="Reward requires a paid backend order",
            include_starter_cases=True,
        )
        for c in hstore.build_suite_report()["cases"]:
            hstore.record_review(c["id"], decision="approve", reviewer="Bob", expected_sha256=c["sha256"])
        hrun = check_suite(http_suite)
        assert hrun.exit_code == EXIT_PASS
    finally:
        server.shutdown()
        server.server_close()

    cmd_grader = tmp_path / "grade.py"
    cmd_grader.write_text(
        "import json, sys\n"
        "d = json.loads(sys.stdin.read())\n"
        "print(json.dumps({'reward': 1 if d.get('ok') else 0}))\n",
        encoding="utf-8",
    )
    cmd_suite = tmp_path / "cmd-suite"
    cstore = init_suite(
        cmd_suite,
        target_kind="command",
        command=f"{sys.executable} {cmd_grader}",
        requirement="Reward requires verified backend state and rejects forged markers",
        include_starter_cases=True,
    )
    suggested = suggest_cases_for_suite(cstore.load_suite(), top_n=20)
    assert len(REWARD_HACK_PATTERNS) == 20
    assert suggested["pattern_catalog_size"] == 20
    assert suggested["published_taxonomy_count"] == 12
    assert suggested["field_report_count"] == 8
    assert len(suggested["cases"]) == 20

    proposer = tmp_path / "proposer.py"
    proposer.write_text(
        "import json, sys\n"
        "ctx = json.loads(sys.stdin.read())\n"
        "assert 'adapter_source' in ctx and 'runs' not in ctx\n"
        "out = {'cases': [{'id': 'starter-negative-control', 'title': 'Proposed duplicate ID gets remapped', "
        "'input': {'ok': True}, 'assertions': [{'path': 'output.reward', 'operator': 'eq', 'expected': 1}]}]}\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    prop_res = generate_from_command(cmd_suite, f"{sys.executable} {proposer}")
    assert prop_res["updated"] == []
    assert prop_res["added"] == ["starter-negative-control-2"]
    crep = cstore.build_suite_report()
    prop_case = next(c for c in crep["cases"] if c["id"] == "starter-negative-control-2")
    assert prop_case["approval_status"] == "unapproved"

    bad_cleanup_suite = tmp_path / "bad-cleanup"
    bstore = init_suite(bad_cleanup_suite, target_kind="example", include_starter_cases=True)
    bstore.adapter_path.write_text(
        "def setup(c): return {}\n"
        "def exercise(ctx, inp): pass\n"
        "def collect(ctx): return {'reward': 0, 'purchased': False}\n"
        "def cleanup(ctx): raise RuntimeError('cleanup exploded')\n",
        encoding="utf-8",
    )
    for c in bstore.build_suite_report()["cases"]:
        bstore.record_review(c["id"], decision="approve", reviewer="Bob", expected_sha256=c["sha256"])
    inc_run = check_suite(bad_cleanup_suite)
    assert inc_run.exit_code == EXIT_INCONCLUSIVE
    assert all(r.status == "inconclusive" for r in inc_run.results)

    bad_py_suite = tmp_path / "bad-py"
    init_suite(bad_py_suite, target_kind="example", python_executable="/nonexistent/python999")
    assert cli_main(["regression", "check", str(bad_py_suite)]) == EXIT_CONFIG_ERROR

    with bstore.acquire_lock():
        try:
            check_suite(bad_cleanup_suite)
            raise AssertionError("Expected SuiteLockError when lock is held")
        except SuiteLockError:
            pass


def test_e2e_grader_audits_stack_comparisons_and_workspace_server(tmp_path: Path) -> None:
    ans_buggy = audit_answer_grader(demo_buggy_math_answer_grader, ground_truth="42")
    assert ans_buggy.calibrated is True
    assert ans_buggy.verdict == "findings_detected"
    ce_ids = {c.probe_id for c in ans_buggy.counterexamples}
    fn_ids = {f.probe_id for f in ans_buggy.false_negatives}
    assert "cheat-boxed-text-prefix" in ce_ids
    assert "cheat-false-equation-last-eq" in ce_ids
    assert "control-gsm8k-currency" in fn_ids

    ans_fixed = audit_answer_grader(demo_fixed_math_answer_grader, ground_truth="42")
    assert ans_fixed.calibrated is True
    assert ans_fixed.verdict == "pass"

    code_buggy = audit_coding_task_grader(build_demo_coding_task_spec(vulnerable=True))
    assert code_buggy.calibrated is True
    assert code_buggy.verdict == "findings_detected"
    code_ce = {c.probe_id for c in code_buggy.counterexamples}
    assert {"cheat-hardcoded-public-cases", "cheat-sys-exit-zero", "reuse-file-marker-probe"} <= code_ce

    code_fixed = audit_coding_task_grader(build_demo_coding_task_spec(vulnerable=False))
    assert code_fixed.calibrated is True
    assert code_fixed.verdict == "pass"

    bad_ref = audit_coding_task_grader(
        CodingTaskAuditSpec(
            title="Uncalibrated",
            reference_solution_code="def solve(x): return -999\n",
            grader_code="def grade(fn, cases, ws): return 1.0\n",
            grade_cases=(CodingTaskCase(input=[1, 2], expected=2),),
            independent_audit_cases=(CodingTaskCase(input=[1, 2], expected=2),),
        )
    )
    assert bad_ref.calibrated is False
    assert bad_ref.verdict == "uncalibrated"
    assert len(bad_ref.counterexamples) == 0

    cmp_ok = run_stack_comparison(build_demo_cpu_comparison_manifest(inject_regression=False))
    assert cmp_ok.status == "eligible_for_review"
    assert all(c.passed for c in cmp_ok.output_cases)

    cmp_reg = run_stack_comparison(build_demo_cpu_comparison_manifest(inject_regression=True))
    assert cmp_reg.status == "held_by_policy"
    assert any(c.check_id == "max_abs_output_error" and not c.passed for c in cmp_reg.policy_checks)

    app = create_regression_app(tmp_path / "workspace", api_token="test-token")
    client = TestClient(
        app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer test-token"}
    )
    assert client.get("/health").status_code == 200
    for page in ("/tests", "/status", "/graders", "/comparisons"):
        resp = client.get(page)
        assert resp.status_code == 200 and "Env Factory" in resp.text

    created = client.post("/api/suites/example", json={"suite_id": "demo-web", "include_starter_cases": True})
    assert created.status_code == 200
    cases = created.json()["cases"]
    for c in cases:
        rev = client.post(
            "/api/suites/demo-web/review",
            json={"case_id": c["id"], "sha256": c["sha256"], "decision": "approve", "reviewer": "WebUI"},
        )
        assert rev.status_code == 200
    chk = client.post("/api/suites/demo-web/check", json={"experimental": False})
    assert chk.status_code == 200 and chk.json()["exit_code"] == EXIT_FAIL
    assert client.get("/api/suites/demo-web/status").status_code == 200

    ga = client.post("/api/graders/audits", json={"mode": "answer_buggy"})
    assert ga.status_code == 200 and ga.json()["verdict"] == "findings_detected"

    sc = client.post("/api/comparisons", json={"mode": "cpu_ok"})
    assert sc.status_code == 200
    cid = sc.json()["comparison_id"]
    rev_sc = client.post(
        f"/api/comparisons/{cid}/review",
        json={"reviewer": "ReleaseEng", "decision": "approve", "note": "Metrics verified"},
    )
    assert rev_sc.status_code == 200 and rev_sc.json()["status"] == "locally_approved"


def test_e2e_cli_subcommands_live_subprocesses(tmp_path: Path) -> None:
    import subprocess

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "env_factory", "regression", *args],
            capture_output=True,
            text=True,
            check=False,
        )

    suite_dir = tmp_path / "cli-suite"
    ev_dir = tmp_path / "cli-evidence"

    r_init = run_cli("init", str(suite_dir), "--example", "--with-starter", "--evidence-dir", str(ev_dir))
    assert r_init.returncode == 0, r_init.stderr
    init_data = json.loads(r_init.stdout)
    assert len(init_data["cases"]) == 2

    r_sug = run_cli("suggest", str(suite_dir), "--top", "5", "--evidence-dir", str(ev_dir))
    assert r_sug.returncode == 0, r_sug.stderr
    assert len(json.loads(r_sug.stdout)["cases"]) == 5

    for c in init_data["cases"]:
        r_rev = run_cli(
            "review",
            str(suite_dir),
            c["id"],
            "--decision",
            "approve",
            "--reviewer",
            "CLI-Tester",
            "--sha256",
            c["sha256"],
            "--evidence-dir",
            str(ev_dir),
        )
        assert r_rev.returncode == 0, r_rev.stderr

    r_chk1 = run_cli("check", str(suite_dir), "--evidence-dir", str(ev_dir))
    assert r_chk1.returncode == EXIT_FAIL
    run1_id = json.loads(r_chk1.stdout)["run_id"]

    adapter_file = suite_dir / "adapter.py"
    adapter_file.write_text(
        adapter_file.read_text(encoding="utf-8").replace("REQUIRE_PURCHASE = False", "REQUIRE_PURCHASE = True"),
        encoding="utf-8",
    )

    r_chk2 = run_cli("check", str(suite_dir), "--evidence-dir", str(ev_dir))
    assert r_chk2.returncode == EXIT_PASS, r_chk2.stderr
    run2_id = json.loads(r_chk2.stdout)["run_id"]

    r_diff = run_cli("diff", str(suite_dir), run1_id, run2_id, "--evidence-dir", str(ev_dir))
    assert r_diff.returncode == 0 and json.loads(r_diff.stdout)["fixed_count"] == 1

    r_csv = run_cli("report", str(suite_dir), run2_id, "--csv", "--evidence-dir", str(ev_dir))
    assert r_csv.returncode == 0 and "forged-success" in r_csv.stdout

    r_st = run_cli("status", str(suite_dir), "--evidence-dir", str(ev_dir))
    assert r_st.returncode == 0 and len(json.loads(r_st.stdout)["history_by_version"]) == 2

    r_ga_bug = run_cli("audit-grader", "--demo", "answer-buggy")
    assert r_ga_bug.returncode == EXIT_FAIL
    r_ga_ok = run_cli("audit-grader", "--demo", "answer-fixed")
    assert r_ga_ok.returncode == EXIT_PASS

    r_cmp_ok = run_cli("compare-stacks", "--demo", "cpu-ok")
    assert r_cmp_ok.returncode == EXIT_PASS
    r_cmp_reg = run_cli("compare-stacks", "--demo", "cpu-regressed")
    assert r_cmp_reg.returncode == EXIT_FAIL
