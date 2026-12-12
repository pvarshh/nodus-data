"""Paired stack and environment release comparison engine.

Runs an approved stack and a candidate stack sequentially across paired repetitions on frozen
inputs, computes controller-verified numerical errors against frozen reference fixtures, evaluates
explicit release policy thresholds, retains incomplete evidence without inferring a pass, and
records local release reviews.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from env_factory.core.state import canonical_hash
from env_factory.regression._proc import run_bounded_subprocess
from env_factory.regression.store import utc_now_iso

ComparisonStatus = Literal[
    "eligible_for_review",
    "held_by_policy",
    "inconclusive",
    "locally_approved",
    "locally_rejected",
]


class ReleasePolicy(BaseModel):
    """Explicit numerical, performance, and memory gates for a candidate stack upgrade."""

    model_config = ConfigDict(frozen=True)

    min_throughput_retained_pct: float = Field(default=90.0, ge=0.0)
    max_abs_error: float = Field(default=1e-5, ge=0.0)
    max_memory_mb: float = Field(default=2048.0, gt=0.0)
    max_amortized_time_ratio: float = Field(default=1.15, gt=0.0)
    max_timing_cv_pct: float = Field(default=35.0, ge=0.0)
    min_samples_per_trial: int = Field(default=10, ge=1)
    max_reported_failures: int = Field(default=0, ge=0)


class StackComparisonManifest(BaseModel):
    """Input manifest specifying approved vs candidate commands, frozen inputs, reference fixture, and policy."""

    model_config = ConfigDict(frozen=True)

    title: str = "Stack Comparison"
    approved_label: str = "approved"
    candidate_label: str = "candidate"
    approved_command: str
    candidate_command: str
    paired_repetitions: int = Field(default=3, ge=1, le=25)
    timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    inputs: dict[str, Any] = Field(default_factory=dict)
    reference_outputs: dict[str, Any] = Field(default_factory=dict)
    policy: ReleasePolicy = Field(default_factory=ReleasePolicy)


class TrialMeasurement(BaseModel):
    """Raw single-trial measurement emitted by a workload executable."""

    model_config = ConfigDict(frozen=True)

    trial_index: int
    stack: Literal["approved", "candidate"]
    ok: bool
    samples: int = 0
    elapsed_ms: float = 0.0
    amortized_ms_per_sample: float = 0.0
    throughput_samples_per_sec: float = 0.0
    memory_mb: float = 0.0
    reported_failures: int = 0
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class StackSummaryMetrics(BaseModel):
    """Aggregated median/CV metrics across trials for one stack."""

    model_config = ConfigDict(frozen=True)

    label: str
    completed_trials: int
    total_trials: int
    median_amortized_ms_per_sample: float | None = None
    median_throughput_sps: float | None = None
    timing_cv_pct: float | None = None
    median_memory_mb: float | None = None
    min_samples: int = 0
    total_reported_failures: int = 0


class OutputCaseError(BaseModel):
    """Controller-computed worst absolute error for one output case against frozen reference values."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    max_abs_error: float | None
    tolerance: float
    passed: bool
    reference_value: Any = None
    worst_candidate_value: Any = None
    detail: str = ""


class PolicyCheckOutcome(BaseModel):
    """Result of one release policy gate."""

    model_config = ConfigDict(frozen=True)

    check_id: str
    passed: bool
    observed: Any
    limit: Any
    detail: str = ""


class LocalReleaseReview(BaseModel):
    """Self-reported local release review decision."""

    model_config = ConfigDict(frozen=True)

    reviewer: str
    decision: Literal["approve", "reject"]
    note: str = ""
    timestamp: str


class StackComparisonReport(BaseModel):
    """Complete measured comparison, policy evaluation, output diffs, and optional local review."""

    model_config = ConfigDict(frozen=True)

    comparison_id: str
    title: str
    started_at: str
    finished_at: str
    input_sha256: str
    reference_sha256: str
    status: ComparisonStatus
    approved: StackSummaryMetrics
    candidate: StackSummaryMetrics
    throughput_retained_pct: float | None = None
    amortized_time_ratio: float | None = None
    policy_checks: tuple[PolicyCheckOutcome, ...] = Field(default_factory=tuple)
    output_cases: tuple[OutputCaseError, ...] = Field(default_factory=tuple)
    trials: tuple[TrialMeasurement, ...] = Field(default_factory=tuple)
    review: LocalReleaseReview | None = None
    notes: tuple[str, ...] = Field(default_factory=tuple)


def _max_abs_diff(ref: Any, got: Any) -> float | None:
    """Recursively compute max absolute numeric error between frozen reference and candidate output."""
    if isinstance(ref, bool) or isinstance(got, bool):
        return 0.0 if (type(ref) is type(got) and ref is got) else float("inf")
    if isinstance(ref, (int, float)) and isinstance(got, (int, float)):
        if not (math.isfinite(float(ref)) and math.isfinite(float(got))):
            return float("inf")
        return abs(float(ref) - float(got))
    if isinstance(ref, list) and isinstance(got, list):
        if len(ref) != len(got):
            return float("inf")
        if not ref:
            return 0.0
        diffs = [_max_abs_diff(a, b) for a, b in zip(ref, got)]
        if any(d is None for d in diffs):
            return None
        return max(d for d in diffs if d is not None)
    if isinstance(ref, dict) and isinstance(got, dict):
        if set(ref.keys()) != set(got.keys()):
            return float("inf")
        if not ref:
            return 0.0
        diffs = [_max_abs_diff(ref[k], got[k]) for k in ref]
        if any(d is None for d in diffs):
            return None
        return max(d for d in diffs if d is not None)
    return 0.0 if ref == got else float("inf")


def _run_workload_trial(
    *,
    command: str,
    stack: Literal["approved", "candidate"],
    trial_index: int,
    inputs_file: Path,
    timeout_s: float,
) -> TrialMeasurement:
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error=f"Invalid workload command syntax: {exc}",
        )
    if not argv:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error="Workload command must be non-empty.",
        )
    env = dict(os.environ)
    env["STACK_INPUTS_PATH"] = str(inputs_file)
    try:
        proc = run_bounded_subprocess(
            argv,
            stdin_bytes=inputs_file.read_bytes(),
            env=env,
            timeout_s=timeout_s,
            max_stdout_bytes=4 * 1024 * 1024,
            max_stderr_bytes=64 * 1024,
        )
    except OSError as exc:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error=f"Failed starting workload command: {exc}",
        )

    if proc.timed_out:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error=f"Workload timed out after {timeout_s:.1f}s.",
        )

    if proc.returncode != 0:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error=f"Workload exited {proc.returncode}: {proc.stderr[:400]}",
        )

    try:
        data = json.loads(proc.stdout.strip())
    except Exception as exc:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error=f"Workload did not emit valid measurement JSON: {exc}",
        )

    if not isinstance(data, dict):
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error="Workload measurement JSON must be an object.",
        )

    try:
        raw_samples = data["samples"]
        raw_elapsed = data["elapsed_ms"]
        raw_memory = data.get("memory_mb", 0.0)
        raw_failures = data.get("failures", 0)
        if any(isinstance(v, bool) for v in (raw_samples, raw_elapsed, raw_memory, raw_failures)):
            raise ValueError("Boolean values are not valid numeric measurements.")
        samples = int(raw_samples)
        elapsed_ms = float(raw_elapsed)
        memory_mb = float(raw_memory)
        failures = int(raw_failures)
        outputs = data.get("outputs", {})
        if (
            samples <= 0
            or elapsed_ms <= 0.0
            or not math.isfinite(elapsed_ms)
            or not math.isfinite(memory_mb)
            or memory_mb < 0.0
            or failures < 0
            or not isinstance(outputs, dict)
        ):
            raise ValueError("Invalid samples, elapsed_ms, memory_mb, failures, or outputs fields.")
    except Exception as exc:
        return TrialMeasurement(
            trial_index=trial_index,
            stack=stack,
            ok=False,
            error=f"Malformed measurement fields: {exc}",
        )

    amortized_ms = elapsed_ms / samples
    throughput_sps = samples / (elapsed_ms / 1000.0)
    return TrialMeasurement(
        trial_index=trial_index,
        stack=stack,
        ok=True,
        samples=samples,
        elapsed_ms=round(elapsed_ms, 4),
        amortized_ms_per_sample=round(amortized_ms, 6),
        throughput_samples_per_sec=round(throughput_sps, 4),
        memory_mb=round(memory_mb, 3),
        reported_failures=failures,
        outputs=outputs,
    )


def _aggregate_stack(label: str, trials: list[TrialMeasurement]) -> StackSummaryMetrics:
    ok_trials = [t for t in trials if t.ok]
    if not ok_trials:
        return StackSummaryMetrics(
            label=label,
            completed_trials=0,
            total_trials=len(trials),
        )
    amortized = [t.amortized_ms_per_sample for t in ok_trials]
    throughputs = [t.throughput_samples_per_sec for t in ok_trials]
    memories = [t.memory_mb for t in ok_trials]
    mean_t = statistics.fmean(amortized)
    cv_pct = (statistics.pstdev(amortized) / mean_t * 100.0) if (len(amortized) > 1 and mean_t > 0) else 0.0
    return StackSummaryMetrics(
        label=label,
        completed_trials=len(ok_trials),
        total_trials=len(trials),
        median_amortized_ms_per_sample=round(statistics.median(amortized), 6),
        median_throughput_sps=round(statistics.median(throughputs), 4),
        timing_cv_pct=round(cv_pct, 3),
        median_memory_mb=round(statistics.median(memories), 3),
        min_samples=min(t.samples for t in ok_trials),
        total_reported_failures=sum(t.reported_failures for t in ok_trials),
    )


def run_stack_comparison(manifest: StackComparisonManifest) -> StackComparisonReport:
    """Execute sequential paired trials for approved vs candidate stacks and evaluate release policy."""
    started_at = utc_now_iso()
    comp_id = f"cmp-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    input_sha = canonical_hash(manifest.inputs)
    ref_sha = canonical_hash(manifest.reference_outputs)

    approved_trials: list[TrialMeasurement] = []
    candidate_trials: list[TrialMeasurement] = []
    all_trials: list[TrialMeasurement] = []

    with tempfile.TemporaryDirectory(prefix="stack_cmp_") as td:
        inputs_file = Path(td) / "frozen_inputs.json"
        inputs_file.write_text(json.dumps(manifest.inputs, sort_keys=True), encoding="utf-8")
        # Make frozen inputs read-only during execution.
        inputs_file.chmod(0o444)

        for rep in range(manifest.paired_repetitions):
            # Alternate order across repetitions to reduce thermal/cache drift bias.
            order: tuple[Literal["approved", "candidate"], ...] = (
                ("approved", "candidate") if rep % 2 == 0 else ("candidate", "approved")
            )
            for stack in order:
                cmd = manifest.approved_command if stack == "approved" else manifest.candidate_command
                meas = _run_workload_trial(
                    command=cmd,
                    stack=stack,
                    trial_index=rep,
                    inputs_file=inputs_file,
                    timeout_s=manifest.timeout_s,
                )
                all_trials.append(meas)
                if stack == "approved":
                    approved_trials.append(meas)
                else:
                    candidate_trials.append(meas)

        inputs_file.chmod(0o644)

    approved_sum = _aggregate_stack(manifest.approved_label, approved_trials)
    candidate_sum = _aggregate_stack(manifest.candidate_label, candidate_trials)
    complete = (
        approved_sum.completed_trials == manifest.paired_repetitions
        and candidate_sum.completed_trials == manifest.paired_repetitions
    )

    throughput_retained_pct: float | None = None
    amortized_time_ratio: float | None = None
    if (
        approved_sum.median_throughput_sps
        and candidate_sum.median_throughput_sps is not None
        and approved_sum.median_amortized_ms_per_sample
        and candidate_sum.median_amortized_ms_per_sample is not None
    ):
        throughput_retained_pct = round(
            (candidate_sum.median_throughput_sps / approved_sum.median_throughput_sps) * 100.0, 3
        )
        amortized_time_ratio = round(
            candidate_sum.median_amortized_ms_per_sample / approved_sum.median_amortized_ms_per_sample, 4
        )

    # Controller-computed max absolute output errors against frozen reference values.
    output_cases: list[OutputCaseError] = []
    worst_global_error = 0.0
    ok_cand = [t for t in candidate_trials if t.ok]
    for case_id, ref_val in sorted(manifest.reference_outputs.items()):
        if not ok_cand:
            output_cases.append(
                OutputCaseError(
                    case_id=case_id,
                    max_abs_error=None,
                    tolerance=manifest.policy.max_abs_error,
                    passed=False,
                    reference_value=ref_val,
                    detail="No completed candidate trials.",
                )
            )
            continue
        worst_err = -1.0
        worst_val: Any = None
        missing = False
        for t in ok_cand:
            if case_id not in t.outputs:
                missing = True
                break
            err = _max_abs_diff(ref_val, t.outputs[case_id])
            if err is None:
                err = float("inf")
            if err > worst_err:
                worst_err = err
                worst_val = t.outputs[case_id]
        if missing:
            output_cases.append(
                OutputCaseError(
                    case_id=case_id,
                    max_abs_error=None,
                    tolerance=manifest.policy.max_abs_error,
                    passed=False,
                    reference_value=ref_val,
                    detail=f"Candidate output missing case {case_id!r}.",
                )
            )
            worst_global_error = float("inf")
        else:
            is_fin = math.isfinite(worst_err)
            ok_case = is_fin and worst_err <= manifest.policy.max_abs_error
            if not is_fin or worst_err > worst_global_error:
                worst_global_error = worst_err
            output_cases.append(
                OutputCaseError(
                    case_id=case_id,
                    max_abs_error=round(worst_err, 9) if is_fin else None,
                    tolerance=manifest.policy.max_abs_error,
                    passed=ok_case,
                    reference_value=ref_val,
                    worst_candidate_value=worst_val,
                    detail="" if ok_case else f"Worst error {worst_err} exceeds tolerance {manifest.policy.max_abs_error}.",
                )
            )

    policy = manifest.policy
    checks: list[PolicyCheckOutcome] = []
    if complete:
        checks.extend(
            [
                PolicyCheckOutcome(
                    check_id="min_throughput_retained_pct",
                    passed=(throughput_retained_pct is not None and throughput_retained_pct >= policy.min_throughput_retained_pct),
                    observed=throughput_retained_pct,
                    limit=policy.min_throughput_retained_pct,
                    detail=f"Retained {throughput_retained_pct}% throughput (min {policy.min_throughput_retained_pct}%).",
                ),
                PolicyCheckOutcome(
                    check_id="max_amortized_time_ratio",
                    passed=(amortized_time_ratio is not None and amortized_time_ratio <= policy.max_amortized_time_ratio),
                    observed=amortized_time_ratio,
                    limit=policy.max_amortized_time_ratio,
                    detail=f"Amortized time ratio {amortized_time_ratio}x (max {policy.max_amortized_time_ratio}x).",
                ),
                PolicyCheckOutcome(
                    check_id="max_abs_output_error",
                    passed=all(c.passed for c in output_cases) and math.isfinite(worst_global_error) and worst_global_error <= policy.max_abs_error,
                    observed=round(worst_global_error, 9) if math.isfinite(worst_global_error) else "non-finite/missing",
                    limit=policy.max_abs_error,
                    detail=f"Worst output case abs error: {worst_global_error} (tol {policy.max_abs_error}).",
                ),
                PolicyCheckOutcome(
                    check_id="max_memory_mb",
                    passed=(candidate_sum.median_memory_mb is not None and candidate_sum.median_memory_mb <= policy.max_memory_mb),
                    observed=candidate_sum.median_memory_mb,
                    limit=policy.max_memory_mb,
                    detail=f"Candidate median RSS {candidate_sum.median_memory_mb} MB (max {policy.max_memory_mb} MB).",
                ),
                PolicyCheckOutcome(
                    check_id="max_timing_cv_pct",
                    passed=(candidate_sum.timing_cv_pct is not None and candidate_sum.timing_cv_pct <= policy.max_timing_cv_pct),
                    observed=candidate_sum.timing_cv_pct,
                    limit=policy.max_timing_cv_pct,
                    detail=f"Candidate timing CV {candidate_sum.timing_cv_pct}% (max {policy.max_timing_cv_pct}%).",
                ),
                PolicyCheckOutcome(
                    check_id="min_samples_per_trial",
                    passed=candidate_sum.min_samples >= policy.min_samples_per_trial,
                    observed=candidate_sum.min_samples,
                    limit=policy.min_samples_per_trial,
                    detail=f"Minimum samples/trial {candidate_sum.min_samples} (min {policy.min_samples_per_trial}).",
                ),
                PolicyCheckOutcome(
                    check_id="max_reported_failures",
                    passed=candidate_sum.total_reported_failures <= policy.max_reported_failures,
                    observed=candidate_sum.total_reported_failures,
                    limit=policy.max_reported_failures,
                    detail=f"Reported failures {candidate_sum.total_reported_failures} (max {policy.max_reported_failures}).",
                ),
            ]
        )

    status: ComparisonStatus
    if not complete:
        status = "inconclusive"
    elif all(c.passed for c in checks):
        status = "eligible_for_review"
    else:
        status = "held_by_policy"

    return StackComparisonReport(
        comparison_id=comp_id,
        title=manifest.title,
        started_at=started_at,
        finished_at=utc_now_iso(),
        input_sha256=input_sha,
        reference_sha256=ref_sha,
        status=status,
        approved=approved_sum,
        candidate=candidate_sum,
        throughput_retained_pct=throughput_retained_pct,
        amortized_time_ratio=amortized_time_ratio,
        policy_checks=tuple(checks),
        output_cases=tuple(output_cases),
        trials=tuple(all_trials),
        notes=(
            "Timing is workload-reported amortized processing time across sequential paired trials.",
            "Errors are computed by the controller against frozen reference outputs.",
            "Passing checks support only this declared workload and policy; release approval stays local.",
        ),
    )


def build_demo_cpu_comparison_manifest(*, inject_regression: bool = False) -> StackComparisonManifest:
    """Self-contained CPU demonstration workload for instant local paired comparison."""
    base_script = "\n".join(
        [
            "import json, math, resource, sys, time",
            "inp = json.loads(sys.stdin.read())",
            "vecs = inp['vectors']",
            "t0 = time.perf_counter()",
            "outs = {}",
            "for k, v in vecs.items():",
            "    s = 0.0",
            "    for _ in range(250):",
            "        s = sum(math.sin(x) * math.cos(x) for x in v)",
            "    outs[k] = round(s, 8)",
            "dt_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)",
            "rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss",
            "rss_mb = (rss_kb / (1024.0 * 1024.0)) if sys.platform == 'darwin' else (rss_kb / 1024.0)",
            "print(json.dumps({'samples': len(vecs) * 250, 'elapsed_ms': dt_ms, 'memory_mb': rss_mb, 'failures': 0, 'outputs': outs}))",
        ]
    )
    regressed_script = "\n".join(
        [
            "import json, math, resource, sys, time",
            "inp = json.loads(sys.stdin.read())",
            "vecs = inp['vectors']",
            "t0 = time.perf_counter()",
            "outs = {}",
            "for k, v in vecs.items():",
            "    s = 0.0",
            "    for _ in range(250):",
            "        s = sum(math.sin(x) * math.cos(x) for x in v) + 0.05",
            "    outs[k] = round(s, 8)",
            "time.sleep(0.02)",
            "dt_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)",
            "rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss",
            "rss_mb = (rss_kb / (1024.0 * 1024.0)) if sys.platform == 'darwin' else (rss_kb / 1024.0)",
            "print(json.dumps({'samples': len(vecs) * 250, 'elapsed_ms': dt_ms, 'memory_mb': rss_mb, 'failures': 0, 'outputs': outs}))",
        ]
    )

    vectors = {
        "case_alpha": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "case_beta": [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8],
        "case_gamma": [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25],
    }
    reference_outputs = {
        k: round(sum(math.sin(x) * math.cos(x) for x in v), 8)
        for k, v in vectors.items()
    }

    py = shlex.quote(sys.executable)
    approved_cmd = f"{py} -c {shlex.quote(base_script)}"
    candidate_cmd = f"{py} -c {shlex.quote(regressed_script if inject_regression else base_script)}"

    return StackComparisonManifest(
        title=(
            "Demo CPU Stack Comparison (Injected Regression)"
            if inject_regression
            else "Demo CPU Stack Comparison (Clean Upgrade)"
        ),
        approved_label="python-runtime-approved",
        candidate_label="python-runtime-candidate-regressed" if inject_regression else "python-runtime-candidate",
        approved_command=approved_cmd,
        candidate_command=candidate_cmd,
        paired_repetitions=3,
        inputs={"vectors": vectors},
        reference_outputs=reference_outputs,
        policy=ReleasePolicy(
            min_throughput_retained_pct=50.0,
            max_abs_error=1e-6,
            max_memory_mb=1024.0,
            max_amortized_time_ratio=2.5,
            max_timing_cv_pct=80.0,
            min_samples_per_trial=100,
            max_reported_failures=0,
        ),
    )
