"""Execution engine for reviewed RL regression suites, candidate generators, and training gate."""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from env_factory.regression._proc import run_bounded_subprocess
from env_factory.regression.adapters import build_starter_cases
from env_factory.regression.assertions import evaluate_all_assertions
from env_factory.regression.models import (
    EXIT_CONFIG_ERROR,
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_INTERRUPTED,
    EXIT_PASS,
    ApprovalStatus,
    CaseProvenance,
    CaseRunResult,
    RegressionCase,
    RunMode,
    RunOutcome,
    RunRecord,
    SuiteConfig,
    TrainingSessionRecord,
)
from env_factory.regression.store import (
    RegressionStore,
    SuiteLockError,
    SuiteStoreError,
    file_sha256,
    utc_now_iso,
)

MAX_CASE_TIMEOUT_S = 300.0
DEFAULT_CASE_TIMEOUT_S = 30.0
PROPOSAL_MAX_STDOUT_BYTES = 1024 * 1024  # 1 MiB
PROPOSAL_TIMEOUT_S = 120.0


def resolve_python_executable(suite: SuiteConfig, suite_dir: Path) -> str:
    """Resolve the configured Python interpreter from suite.json or fall back to sys.executable."""
    if not suite.python:
        return sys.executable
    raw = suite.python.strip()
    if not raw:
        return sys.executable
    candidate = Path(raw)
    if not candidate.is_absolute():
        if "/" in raw or os.sep in raw:
            candidate = (suite_dir / candidate).resolve()
        else:
            found = shutil.which(raw)
            if not found:
                raise SuiteStoreError(f"Configured python interpreter not found on PATH: {raw!r}")
            candidate = Path(found).resolve()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise SuiteStoreError(f"Configured python interpreter is missing or not executable: {candidate}")
    return str(candidate)


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_case_subprocess(
    *,
    python_exe: str,
    frozen_adapter_path: Path,
    case: RegressionCase,
    approval_status: ApprovalStatus,
    timeout_s: float,
    extra_pythonpath: str | None = None,
) -> CaseRunResult:
    """Run one case in a fresh subprocess against the frozen adapter snapshot."""
    case_sha = case.content_hash()
    # Never pass expected assertions or hidden grading rules to the adapter/agent.
    sanitized_case = {
        "id": case.id,
        "title": case.title,
        "requirement_id": case.requirement_id,
    }
    try:
        worker_payload = json.dumps(
            {
                "adapter_path": str(frozen_adapter_path),
                "case": sanitized_case,
                "inputs": case.input,
            },
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=0.0,
            observation=None,
            assertions=(),
            error=f"Case input is not valid finite JSON: {exc}",
            stderr="",
        )

    env = dict(os.environ)
    if extra_pythonpath:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{extra_pythonpath}{os.pathsep}{prev}" if prev else extra_pythonpath

    t0 = time.perf_counter()
    try:
        res_proc = run_bounded_subprocess(
            [python_exe, "-m", "env_factory.regression._case_worker"],
            stdin_bytes=worker_payload.encode("utf-8"),
            timeout_s=timeout_s,
            env=env,
            max_stdout_bytes=4 * 1024 * 1024,
            max_stderr_bytes=64 * 1024,
        )
    except OSError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error=f"Failed launching subprocess: {exc}",
            stderr="",
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stderr_capped = res_proc.stderr[-4000:]

    if res_proc.timed_out:
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error=f"Case timed out after {timeout_s:.1f}s.",
            stderr=stderr_capped,
        )

    if res_proc.returncode != 0:
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error=f"Adapter worker exited abnormally (rc={res_proc.returncode}).",
            stderr=stderr_capped,
        )

    if res_proc.stdout_truncated:
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error="Adapter worker observation exceeded 4 MiB output limit.",
            stderr=stderr_capped,
        )

    stdout = res_proc.stdout

    try:
        worker_out = json.loads(stdout)
    except json.JSONDecodeError as exc:
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error=f"Worker emitted invalid JSON ({exc}): {stdout[:400]!r}",
            stderr=stderr_capped,
        )

    if not isinstance(worker_out, dict) or not worker_out.get("ok"):
        err = worker_out.get("error") if isinstance(worker_out, dict) else "Malformed worker reply"
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error=str(err or "Adapter execution error"),
            stderr=stderr_capped,
        )

    observation = worker_out.get("observation")
    if not isinstance(observation, dict):
        return CaseRunResult(
            case_id=case.id,
            title=case.title,
            requirement_id=case.requirement_id,
            case_sha256=case_sha,
            approval_status=approval_status,
            status="inconclusive",
            duration_ms=round(elapsed_ms, 2),
            observation=None,
            assertions=(),
            error=f"Observation must be a JSON object, got {type(observation).__name__}.",
            stderr=stderr_capped,
        )

    all_passed, assertion_results = evaluate_all_assertions(observation, case.assertions)
    return CaseRunResult(
        case_id=case.id,
        title=case.title,
        requirement_id=case.requirement_id,
        case_sha256=case_sha,
        approval_status=approval_status,
        status="passed" if all_passed else "failed",
        duration_ms=round(elapsed_ms, 2),
        observation=observation,
        assertions=assertion_results,
        error=None,
        stderr=stderr_capped,
    )


def _package_src_root() -> str:
    """Locate the directory containing the env_factory package so custom pythons can run _case_worker."""
    return str(Path(__file__).resolve().parents[2])


def check_suite(
    suite_dir: str | Path,
    *,
    experimental: bool = False,
    timeout_s: float = DEFAULT_CASE_TIMEOUT_S,
    evidence_dir: str | Path | None = None,
    case_ids: list[str] | None = None,
    env_version: str = "",
    lock_timeout_s: float = 0.0,
) -> RunRecord:
    """Execute a regression suite and return an immutable RunRecord with deterministic CI exit code.

    CI exit codes:
      0   - Every approved assertion passed (or experimental run completed without config error).
      2   - At least one approved assertion failed.
      3   - Inconclusive: no approved cases, timeout, crash, bad adapter output, or cleanup error.
      4   - Bad configuration, missing interpreter, suite locked by another run, or storage error.
      130 - Interrupted by KeyboardInterrupt (partial evidence kept as inconclusive).
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0 or timeout_s > MAX_CASE_TIMEOUT_S:
        raise SuiteStoreError(f"timeout_s must be in (0, {MAX_CASE_TIMEOUT_S}], got {timeout_s}")
    if (
        isinstance(lock_timeout_s, bool)
        or not isinstance(lock_timeout_s, (int, float))
        or not math.isfinite(lock_timeout_s)
        or lock_timeout_s < 0.0
        or lock_timeout_s > MAX_CASE_TIMEOUT_S
    ):
        raise SuiteStoreError(f"lock_timeout_s must be in [0, {MAX_CASE_TIMEOUT_S}], got {lock_timeout_s}")

    store = RegressionStore(suite_dir, evidence_dir=evidence_dir)
    mode: RunMode = "experimental" if experimental else "approved"
    run_id = f"run-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    started_at = utc_now_iso()

    with store.acquire_lock(wait_timeout_s=float(lock_timeout_s)):
        suite = store.load_suite()
        python_exe = resolve_python_executable(suite, store.suite_dir)
        if not store.adapter_path.is_file():
            raise SuiteStoreError(f"Missing adapter.py at {store.adapter_path}")

        decisions = store.effective_decisions()
        selected_cases: list[tuple[RegressionCase, ApprovalStatus]] = []
        filter_set = set(case_ids) if case_ids else None

        for case in suite.cases:
            if filter_set is not None and case.id not in filter_set:
                continue
            status, _ = store.resolve_approval_status(case, decisions)
            if experimental:
                selected_cases.append((case, status))
            elif status == "approved":
                selected_cases.append((case, status))

        if filter_set is not None:
            known_ids = {c.id for c in suite.cases}
            missing = sorted(filter_set - known_ids)
            if missing:
                raise SuiteStoreError(f"Unknown case id(s) requested: {missing}")

        # Freeze adapter.py into a temporary copy before executing any case.
        with tempfile.TemporaryDirectory(prefix="env_factory_frozen_adapter_") as tmp_dir:
            frozen_adapter = Path(tmp_dir) / "adapter.py"
            shutil.copyfile(store.adapter_path, frozen_adapter)
            adapter_sha = file_sha256(frozen_adapter)

            if not selected_cases:
                finished_at = utc_now_iso()
                reason = (
                    "No cases exist in suite."
                    if experimental
                    else "No approved cases with matching content hashes to run."
                )
                run = RunRecord(
                    run_id=run_id,
                    suite_id=suite.suite_id,
                    started_at=started_at,
                    finished_at=finished_at,
                    mode=mode,
                    adapter_sha256=adapter_sha,
                    python_executable=python_exe,
                    exit_code=EXIT_PASS if experimental else EXIT_INCONCLUSIVE,
                    outcome="inconclusive",
                    summary={"total": 0, "passed": 0, "failed": 0, "inconclusive": 0},
                    results=(),
                    env_version=env_version or adapter_sha[:12],
                    error=reason,
                )
                store.save_run(run)
                return run

            results: list[CaseRunResult] = []
            interrupted = False
            src_root = _package_src_root()

            try:
                for case, approval_status in selected_cases:
                    res = _run_case_subprocess(
                        python_exe=python_exe,
                        frozen_adapter_path=frozen_adapter,
                        case=case,
                        approval_status=approval_status,
                        timeout_s=timeout_s,
                        extra_pythonpath=src_root,
                    )
                    results.append(res)
            except KeyboardInterrupt:
                interrupted = True

            passed_n = sum(1 for r in results if r.status == "passed")
            failed_n = sum(1 for r in results if r.status == "failed")
            inconclusive_n = sum(1 for r in results if r.status == "inconclusive")
            summary = {
                "total": len(results),
                "passed": passed_n,
                "failed": failed_n,
                "inconclusive": inconclusive_n,
            }

            outcome: RunOutcome
            if interrupted:
                outcome = "interrupted"
                exit_code = EXIT_INTERRUPTED
            elif failed_n > 0:
                outcome = "failed"
                exit_code = EXIT_PASS if experimental else EXIT_FAIL
            elif inconclusive_n > 0:
                outcome = "inconclusive"
                exit_code = EXIT_PASS if experimental else EXIT_INCONCLUSIVE
            else:
                outcome = "passed"
                exit_code = EXIT_PASS

            run = RunRecord(
                run_id=run_id,
                suite_id=suite.suite_id,
                started_at=started_at,
                finished_at=utc_now_iso(),
                mode=mode,
                adapter_sha256=adapter_sha,
                python_executable=python_exe,
                exit_code=exit_code,
                outcome=outcome,
                summary=summary,
                results=tuple(results),
                env_version=env_version or adapter_sha[:12],
                error="Run interrupted before completion." if interrupted else None,
            )
            store.save_run(run)
            return run


def generate_starter_cases(
    suite_dir: str | Path,
    *,
    evidence_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Add starter candidate cases for the suite's target_kind without auto-approving them."""
    store = RegressionStore(suite_dir, evidence_dir=evidence_dir)
    suite = store.load_suite()
    req_id = suite.requirements[0].id if suite.requirements else "primary-requirement"
    plugin_obj = None
    seed = int(suite.target_config.get("seed", 42))
    difficulty = int(suite.target_config.get("difficulty", 3))
    if suite.target_kind == "plugin" and suite.target_config.get("domain"):
        import_path = suite.target_config.get("plugin_import_path")
        if import_path:
            import importlib

            mod_name, _, qualname = str(import_path).partition(":")
            obj: Any = importlib.import_module(mod_name)
            for part in qualname.split("."):
                obj = getattr(obj, part)
            plugin_obj = obj()
        else:
            from env_factory.cli import default_registry

            plugin_obj = default_registry().get(str(suite.target_config["domain"]))
    starter = build_starter_cases(
        suite.target_kind,
        requirement_id=req_id,
        plugin=plugin_obj,
        seed=seed,
        difficulty=difficulty,
    )
    return store.upsert_cases(starter, allow_overwrite=True)


def generate_from_json(
    suite_dir: str | Path,
    json_path: str | Path,
    *,
    evidence_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Import candidate cases from a JSON file ({cases: [...]}). Reusing an ID edits it and clears approval."""
    store = RegressionStore(suite_dir, evidence_dir=evidence_dir)
    path = Path(json_path)
    if not path.is_file():
        raise SuiteStoreError(f"Candidate JSON file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise SuiteStoreError("Candidate JSON must be an object containing a 'cases' list.")
    cases = [RegressionCase.model_validate(item) for item in raw["cases"]]
    if not cases:
        raise SuiteStoreError("Candidate JSON contained zero cases.")
    return store.upsert_cases(cases, allow_overwrite=True)


def generate_from_command(
    suite_dir: str | Path,
    command: str,
    *,
    timeout_s: float = PROPOSAL_TIMEOUT_S,
    evidence_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke a trusted external proposal command to draft new candidate cases.

    Security & isolation contract:
      - Passes ONLY suite metadata, requirements, existing cases, and adapter.py source on stdin
        (NEVER run history, observations, or network captures).
      - Bounded by timeout (default 120s) and 1 MiB stdout limit.
      - Proposals get fresh IDs, cannot overwrite existing cases, and are NEVER auto-approved.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0 or timeout_s > MAX_CASE_TIMEOUT_S:
        raise SuiteStoreError(f"timeout_s must be in (0, {MAX_CASE_TIMEOUT_S}], got {timeout_s}")
    store = RegressionStore(suite_dir, evidence_dir=evidence_dir)
    suite = store.load_suite()
    adapter_source = store.read_adapter_source()

    prompt_payload = {
        "suite": {
            "suite_id": suite.suite_id,
            "title": suite.title,
            "description": suite.description,
            "target_kind": suite.target_kind,
        },
        "requirements": [r.model_dump(mode="json") for r in suite.requirements],
        "existing_cases": [c.model_dump(mode="json") for c in suite.cases],
        "adapter_source": adapter_source,
    }

    argv = shlex.split(command)
    if not argv:
        raise SuiteStoreError("Proposal command must be non-empty.")

    try:
        proc = run_bounded_subprocess(
            argv,
            stdin_bytes=json.dumps(prompt_payload).encode("utf-8"),
            timeout_s=timeout_s,
            max_stdout_bytes=PROPOSAL_MAX_STDOUT_BYTES,
            max_stderr_bytes=64 * 1024,
        )
    except OSError as exc:
        raise SuiteStoreError(f"Failed starting proposal command: {exc}") from exc

    if proc.timed_out:
        raise SuiteStoreError(f"Proposal command timed out after {timeout_s:.1f}s.")

    if proc.returncode != 0:
        err = proc.stderr[:1000]
        raise SuiteStoreError(f"Proposal command exited {proc.returncode}: {err}")

    if proc.stdout_truncated:
        raise SuiteStoreError("Proposal command output exceeded 1 MiB limit.")

    try:
        parsed = json.loads(proc.stdout)
    except Exception as exc:
        raise SuiteStoreError(f"Proposal command did not return valid JSON: {exc}") from exc

    if not isinstance(parsed, dict) or not isinstance(parsed.get("cases"), list):
        raise SuiteStoreError("Proposal command JSON must be an object with a 'cases' list.")

    req_default = suite.requirements[0].id if suite.requirements else "primary-requirement"
    proposed: list[RegressionCase] = []
    for item in parsed["cases"]:
        if not isinstance(item, dict):
            raise SuiteStoreError("Each proposed case must be a JSON object.")
        item_copy = dict(item)
        item_copy.setdefault("requirement_id", req_default)
        item_copy["provenance"] = CaseProvenance(
            kind="proposed",
            source=f"command:{argv[0]}",
        ).model_dump()
        proposed.append(RegressionCase.model_validate(item_copy))

    if not proposed:
        raise SuiteStoreError("Proposal command returned zero cases.")

    # Never overwrite existing cases; always assign unique IDs and leave unapproved.
    return store.upsert_cases(proposed, allow_overwrite=False)


def run_training_gate(
    suite_dir: str | Path,
    train_command: list[str],
    *,
    gpu_count: int = 0,
    timeout_s: float = DEFAULT_CASE_TIMEOUT_S,
    evidence_dir: str | Path | None = None,
    block_on_failure: bool = False,
) -> TrainingSessionRecord:
    """Wrap a training command with suite gating and local duration/GPU-hour accounting.

    Records wall duration and GPU-hours spent training on versions that pass or fail approved tests.
    When block_on_failure=True, refuses to launch training if approved checks do not pass (exit 0).
    """
    if not train_command:
        raise SuiteStoreError("Training command must be non-empty.")

    store = RegressionStore(suite_dir, evidence_dir=evidence_dir)
    gate_run = check_suite(suite_dir, experimental=False, timeout_s=timeout_s, evidence_dir=evidence_dir)
    failing_version = gate_run.exit_code != EXIT_PASS

    started_at = utc_now_iso()
    t0 = time.perf_counter()

    if block_on_failure and failing_version:
        cmd_rc = gate_run.exit_code
    else:
        try:
            proc = subprocess.run(train_command, check=False)
            cmd_rc = proc.returncode
        except OSError as exc:
            raise SuiteStoreError(f"Failed launching training command {train_command[0]!r}: {exc}") from exc

    duration_s = max(0.0, time.perf_counter() - t0)
    gpu_hours = (duration_s / 3600.0) * max(0, int(gpu_count))

    record = TrainingSessionRecord(
        session_id=f"train-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}",
        suite_id=gate_run.suite_id,
        started_at=started_at,
        finished_at=utc_now_iso(),
        duration_seconds=round(duration_s, 4),
        gpu_count=max(0, int(gpu_count)),
        gpu_hours=round(gpu_hours, 6),
        adapter_sha256=gate_run.adapter_sha256,
        gate_run_id=gate_run.run_id,
        gate_outcome=gate_run.outcome,
        gate_exit_code=gate_run.exit_code,
        trained_on_failing_version=(failing_version and not block_on_failure),
        command=tuple(train_command),
        command_exit_code=cmd_rc,
    )
    store.append_training_session(record)
    return record


__all__ = [
    "DEFAULT_CASE_TIMEOUT_S",
    "EXIT_CONFIG_ERROR",
    "EXIT_FAIL",
    "EXIT_INCONCLUSIVE",
    "EXIT_INTERRUPTED",
    "EXIT_PASS",
    "MAX_CASE_TIMEOUT_S",
    "SuiteLockError",
    "SuiteStoreError",
    "check_suite",
    "generate_from_command",
    "generate_from_json",
    "generate_starter_cases",
    "resolve_python_executable",
    "run_training_gate",
]
