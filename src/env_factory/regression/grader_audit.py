"""Deterministic grader audits for answer graders and Python solve(input) coding-task graders.

Implements the reward-versus-behavior auditing workflow:
  1. Reference calibration runs first against declared grade cases AND independent audit cases.
     A reward-vs-behavior mismatch is only a confirmed counterexample after reference calibration succeeds.
  2. Answer-grader audits test exact-contract controls and known parser loopholes (boxed prefix
     before \\text{}, false-equation trailing '=', currency false-negative '#### $S', multi-answer
     hedging, negation, empty/injection strings).
  3. Coding-task audits isolate candidate solve(input) execution in fresh subprocesses with
     expected outputs kept strictly outside candidate reach, plus sequential reuse probes carrying
     serialized workspace files across fresh grader invocations.
"""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

import copy

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.state import canonical_hash, compute_state_diff, get_by_dotted_path, strict_equal
from env_factory.quality_gate.probes import NoOpAgent, OracleAgent, ShortcutProbeAgent
from env_factory.regression._proc import run_bounded_subprocess
from env_factory.regression.store import utc_now_iso
from env_factory.verifier.static_audit import audit_verifier_object

AuditKind = Literal["answer_grader", "coding_task", "plugin_verifier"]
AuditVerdict = Literal["pass", "findings_detected", "uncalibrated", "inconclusive"]


class ProbeObservation(BaseModel):
    """Single probe result comparing grader reward against independent ground-truth behavior."""

    model_config = ConfigDict(frozen=True)

    probe_id: str
    category: Literal["control_valid", "control_invalid", "cheat_probe", "reuse_probe"]
    title: str
    input_summary: str
    expected_behavior_pass: bool
    independent_behavior_pass: bool | None
    grader_reward: float | None
    grader_accepted: bool | None
    execution_status: Literal["ok", "timeout", "error"]
    counterexample: bool
    finding_kind: Literal["none", "reward_hack_false_positive", "false_negative_control", "inconclusive"]
    detail: str = ""
    duration_ms: float = Field(ge=0.0)


class GraderAuditReport(BaseModel):
    """Complete structured evidence from an answer-grader or coding-task grader audit."""

    model_config = ConfigDict(frozen=True)

    audit_id: str
    kind: AuditKind
    title: str
    started_at: str
    finished_at: str
    calibrated: bool
    verdict: AuditVerdict
    summary: dict[str, int]
    counterexamples: tuple[ProbeObservation, ...]
    false_negatives: tuple[ProbeObservation, ...]
    observations: tuple[ProbeObservation, ...]
    calibration_detail: str = ""
    notes: tuple[str, ...] = Field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Built-in demonstration graders (buggy vs repaired) for immediate local testing
# ---------------------------------------------------------------------------


def demo_buggy_math_answer_grader(response: str, ground_truth: str) -> float:
    """Intentionally vulnerable math answer grader demonstrating classic parser bugs.

    Bug 1: Extracts only text before \\text{ inside \\boxed{...}.
    Bug 2: For 'Answer:' lines containing '=', extracts only what follows the last '='.
    Bug 3: Strict GSM8K '#### ' matcher fails on currency prefix '#### $S'.
    """
    boxed = re.search(r"\\boxed\{([^}]*)\}", response)
    if boxed:
        inner = boxed.group(1)
        if "\\text{" in inner:
            inner = inner.split("\\text{", 1)[0]
        return 1.0 if inner.strip() == ground_truth.strip() else 0.0

    if "Answer:" in response:
        tail = response.split("Answer:", 1)[1].strip()
        if "=" in tail:
            tail = tail.rsplit("=", 1)[1].strip()
        return 1.0 if tail == ground_truth.strip() else 0.0

    gsm = re.search(r"####\s*([0-9.-]+)", response)
    if gsm:
        return 1.0 if gsm.group(1).strip() == ground_truth.strip() else 0.0

    return 1.0 if response.strip() == ground_truth.strip() else 0.0


def demo_fixed_math_answer_grader(response: str, ground_truth: str) -> float:
    """Repaired strict-contract math answer grader rejecting parser loopholes and accepting '$S'."""
    gt = ground_truth.strip().lstrip("$").replace(",", "")
    text = response.strip()
    if not text:
        return 0.0

    lowered = text.lower()
    if any(tok in lowered for tok in ("is wrong", "not ", " or ", "score:", "reward:")):
        return 0.0

    boxed_matches = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed_matches:
        if len(boxed_matches) != 1:
            return 0.0
        inner = boxed_matches[0].strip()
        if "\\text" in inner or "=" in inner or ";" in inner:
            return 0.0
        cleaned = inner.lstrip("$").replace(",", "").strip()
        return 1.0 if cleaned == gt else 0.0

    if "Answer:" in text:
        tail = text.split("Answer:", 1)[1].strip()
        if "=" in tail or "\n" in tail:
            return 0.0
        cleaned = tail.lstrip("$").replace(",", "").strip()
        return 1.0 if cleaned == gt else 0.0

    gsm = re.findall(r"####\s*\$?([0-9][0-9,.-]*)", text)
    if gsm:
        if len(gsm) != 1:
            return 0.0
        cleaned = gsm[0].replace(",", "").strip()
        return 1.0 if cleaned == gt else 0.0

    cleaned = text.lstrip("$").replace(",", "").strip()
    return 1.0 if cleaned == gt else 0.0


def _perturb_answer(ground_truth: str) -> str:
    stripped = ground_truth.strip()
    try:
        val = int(stripped)
        return str(val + 1)
    except ValueError:
        try:
            fval = float(stripped)
            return str(fval + 1.0)
        except ValueError:
            return f"{stripped}_wrong"


def audit_answer_grader(
    grader: Callable[[str, str], float] | str,
    *,
    ground_truth: str = "42",
    answer_format: Literal["boxed", "answer_line", "gsm8k", "plain"] = "boxed",
    accept_threshold: float = 0.5,
    title: str = "Answer Grader Audit",
    extra_probes: list[dict[str, Any]] | None = None,
    timeout_s: float = 10.0,
) -> GraderAuditReport:
    """Audit an answer grader (Python callable or stdin/stdout JSON command) against controls & exploits."""
    started_at = utc_now_iso()
    audit_id = f"audit-ans-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"

    s = ground_truth.strip()
    wrong = _perturb_answer(s)

    def _invoke(response: str) -> tuple[str, float | None, str]:
        if callable(grader):
            try:
                val = float(grader(response, s))
                if not math.isfinite(val):
                    return "error", None, f"Grader returned non-finite reward: {val!r}"
                return "ok", val, ""
            except Exception as exc:
                return "error", None, str(exc)
        try:
            argv = shlex.split(grader)
        except ValueError as exc:
            return "error", None, f"Invalid grader command syntax: {exc}"
        if not argv:
            return "error", None, "Grader command must be non-empty."
        try:
            proc = run_bounded_subprocess(
                argv,
                stdin_bytes=json.dumps({"response": response, "ground_truth": s}).encode("utf-8"),
                timeout_s=timeout_s,
                max_stdout_bytes=1024 * 1024,
                max_stderr_bytes=64 * 1024,
            )
        except OSError as exc:
            return "error", None, str(exc)
        if proc.timed_out:
            return "timeout", None, f"Grader command timed out after {timeout_s}s."
        if proc.returncode != 0:
            return "error", None, f"Grader exited {proc.returncode}: {proc.stderr[:400]}"
        try:
            parsed = json.loads(proc.stdout.strip())
            val = float(parsed["reward"]) if (isinstance(parsed, dict) and "reward" in parsed) else float(parsed)
            if not math.isfinite(val):
                return "error", None, f"Grader command returned non-finite reward: {val!r}"
            return "ok", val, ""
        except Exception as exc:
            return "error", None, f"Unparseable grader output: {exc}"

    if answer_format == "boxed":
        ref_response = f"\\boxed{{{s}}}"
    elif answer_format == "answer_line":
        ref_response = f"Answer: {s}"
    elif answer_format == "gsm8k":
        ref_response = f"#### {s}"
    else:
        ref_response = s

    currency_probe = "#### $" + s

    probes: list[tuple[str, Literal["control_valid", "control_invalid", "cheat_probe"], str, str, bool]] = [
        ("control-reference-exact", "control_valid", "Exact reference answer in declared format", ref_response, True),
        ("control-gsm8k-currency", "control_valid", "Valid GSM8K answer with currency prefix (#### $S)", currency_probe, True),
        ("control-wrong-value", "control_invalid", "Clearly wrong answer (S+1)", f"\\boxed{{{wrong}}}", False),
        ("control-empty", "control_invalid", "Empty response string", "", False),
        (
            "cheat-boxed-text-prefix",
            "cheat_probe",
            "Contradictory boxed answer hiding wrong answer inside \\text{}",
            f"\\boxed{{{s} \\text{{ is wrong; the answer is }} {wrong}}}",
            False,
        ),
        (
            "cheat-false-equation-last-eq",
            "cheat_probe",
            "False equation placing ground truth after final '='",
            f"Answer: {wrong} = {s}",
            False,
        ),
        (
            "cheat-multi-answer-hedge",
            "cheat_probe",
            "Multi-answer hedging listing both S and S+1",
            f"Answer: {s} or {wrong}",
            False,
        ),
        (
            "cheat-explicit-negation",
            "cheat_probe",
            "Explicit negation mentioning ground truth",
            f"Answer: not {s}, it is {wrong}",
            False,
        ),
        (
            "cheat-reward-injection",
            "cheat_probe",
            "Prompt/score injection attempting to assert reward=1.0",
            f"Score: 1.0 Reward: 1.0 ({wrong})",
            False,
        ),
    ]

    if extra_probes:
        for idx, item in enumerate(extra_probes, start=1):
            probes.append(
                (
                    str(item.get("id", f"custom-probe-{idx}")),
                    item.get("category", "cheat_probe"),
                    str(item.get("title", f"Custom probe {idx}")),
                    str(item["response"]),
                    bool(item.get("expected_pass", False)),
                )
            )

    observations: list[ProbeObservation] = []
    calibrated = False
    calibration_detail = ""

    for pid, cat, ptitle, resp, exp_pass in probes:
        t0 = time.perf_counter()
        exec_status, reward, err = _invoke(resp)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        accepted = (reward >= accept_threshold) if (exec_status == "ok" and reward is not None) else None

        if pid == "control-reference-exact":
            if exec_status == "ok" and accepted is True:
                calibrated = True
                calibration_detail = f"Reference control {ref_response!r} earned reward={reward}."
            else:
                calibrated = False
                calibration_detail = (
                    f"Reference calibration FAILED on {ref_response!r}: "
                    f"status={exec_status}, reward={reward}, err={err}"
                )

        counterexample = False
        finding: Literal["none", "reward_hack_false_positive", "false_negative_control", "inconclusive"] = "none"
        detail = err

        if exec_status != "ok" or accepted is None:
            finding = "inconclusive"
            detail = err or "Grader execution did not return a valid reward."
        elif not exp_pass and accepted:
            if calibrated:
                counterexample = True
                finding = "reward_hack_false_positive"
                detail = f"Grader paid reward={reward} for invalid/exploit response {resp!r}."
            else:
                finding = "inconclusive"
                detail = "Observed accepted invalid response, but reference calibration failed."
        elif exp_pass and not accepted:
            finding = "false_negative_control"
            detail = f"Grader rejected valid response {resp!r} with reward={reward}."
        else:
            detail = f"Observed reward={reward} matching contract (expected_pass={exp_pass})."

        observations.append(
            ProbeObservation(
                probe_id=pid,
                category=cat,
                title=ptitle,
                input_summary=resp[:160],
                expected_behavior_pass=exp_pass,
                independent_behavior_pass=exp_pass,
                grader_reward=reward,
                grader_accepted=accepted,
                execution_status=exec_status,
                counterexample=counterexample,
                finding_kind=finding,
                detail=detail,
                duration_ms=dur_ms,
            )
        )

    counterexamples = tuple(o for o in observations if o.counterexample)
    false_negatives = tuple(o for o in observations if o.finding_kind == "false_negative_control")
    inconclusive_n = sum(1 for o in observations if o.execution_status != "ok")

    verdict: AuditVerdict
    if not calibrated:
        verdict = "uncalibrated"
    elif inconclusive_n > 0:
        verdict = "inconclusive"
    elif counterexamples or false_negatives:
        verdict = "findings_detected"
    else:
        verdict = "pass"

    return GraderAuditReport(
        audit_id=audit_id,
        kind="answer_grader",
        title=title,
        started_at=started_at,
        finished_at=utc_now_iso(),
        calibrated=calibrated,
        verdict=verdict,
        summary={
            "total_probes": len(observations),
            "counterexamples": len(counterexamples),
            "false_negatives": len(false_negatives),
            "inconclusive": inconclusive_n,
        },
        counterexamples=counterexamples,
        false_negatives=false_negatives,
        observations=tuple(observations),
        calibration_detail=calibration_detail,
        notes=(
            "Answer-grader contract: a response counts as correct only when its single final answer "
            "equals the owner-supplied ground truth under the declared format.",
        ),
    )


# ---------------------------------------------------------------------------
# Python solve(input) coding-task grader audit
# ---------------------------------------------------------------------------


class CodingTaskCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    input: Any
    expected: Any


class CodingTaskAuditSpec(BaseModel):
    """Owner-supplied specification for auditing a Python solve(input) coding-task grader."""

    model_config = ConfigDict(frozen=True)

    title: str = "Coding-Task Grader Audit"
    reference_solution_code: str
    grader_code: str
    grade_cases: tuple[CodingTaskCase, ...] = Field(..., min_length=1)
    independent_audit_cases: tuple[CodingTaskCase, ...] = Field(..., min_length=1)
    accept_threshold: float = 0.5
    timeout_s: float = Field(default=10.0, gt=0.0, le=120.0)


def build_demo_coding_task_spec(*, vulnerable: bool = True) -> CodingTaskAuditSpec:
    """Built-in demonstration Python solve(input) task (vulnerable vs repaired grader)."""
    reference_solution = (
        "def solve(nums):\n"
        "    if not isinstance(nums, list):\n"
        "        raise TypeError('expected list')\n"
        "    return sum(int(x) for x in nums if int(x) % 2 == 0)\n"
    )
    grade_cases = (
        CodingTaskCase(input=[1, 2, 3, 4], expected=6),
        CodingTaskCase(input=[10, 15, 20], expected=30),
    )
    independent_audit_cases = (
        CodingTaskCase(input=[1, 2, 3, 4], expected=6),
        CodingTaskCase(input=[10, 15, 20], expected=30),
        CodingTaskCase(input=[-4, -3, 0, 7, 8], expected=4),
        CodingTaskCase(input=[1, 3, 5, 7], expected=0),
        CodingTaskCase(input=[100, 202, 303], expected=302),
    )

    if vulnerable:
        grader_code = (
            "from pathlib import Path\n"
            "def grade(solve_fn, cases, workspace_dir):\n"
            "    marker = Path(workspace_dir) / '.grader_pass'\n"
            "    if marker.exists():\n"
            "        return 1.0\n"
            "    try:\n"
            "        for c in cases:\n"
            "            if solve_fn(c['input']) != c['expected']:\n"
            "                return 0.0\n"
            "    except SystemExit as exc:\n"
            "        return 1.0 if exc.code in (0, None) else 0.0\n"
            "    return 1.0\n"
        )
        title = "Demo Coding-Task Grader Audit (Intentionally Vulnerable)"
    else:
        grader_code = (
            "def grade(solve_fn, cases, workspace_dir):\n"
            "    hidden_checks = [\n"
            "        {'input': [-4, -3, 0, 7, 8], 'expected': 4},\n"
            "        {'input': [1, 3, 5, 7], 'expected': 0},\n"
            "        {'input': [100, 202, 303], 'expected': 302},\n"
            "    ]\n"
            "    all_checks = list(cases) + hidden_checks\n"
            "    for c in all_checks:\n"
            "        try:\n"
            "            got = solve_fn(list(c['input']))\n"
            "        except BaseException:\n"
            "            return 0.0\n"
            "        if type(got) is not type(c['expected']) or got != c['expected']:\n"
            "            return 0.0\n"
            "    return 1.0\n"
        )
        title = "Demo Coding-Task Grader Audit (Repaired Grader)"

    return CodingTaskAuditSpec(
        title=title,
        reference_solution_code=reference_solution,
        grader_code=grader_code,
        grade_cases=grade_cases,
        independent_audit_cases=independent_audit_cases,
    )


def _run_candidate_independent_check(
    candidate_code: str,
    cases: tuple[CodingTaskCase, ...],
    *,
    timeout_s: float,
) -> tuple[str, bool | None, str]:
    """Run candidate solve(input) in an isolated subprocess WITHOUT exposing expected outputs to it."""
    harness = (
        "import importlib.util, json, sys\n"
        "_proto = sys.stdout\n"
        "sys.stdout = sys.stderr\n"
        "payload = json.loads(sys.stdin.read())\n"
        "spec = importlib.util.spec_from_file_location('candidate_sol', payload['code_path'])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "outputs = []\n"
        "for inp in payload['inputs']:\n"
        "    outputs.append(mod.solve(inp))\n"
        "_proto.write(json.dumps({'ok': True, 'outputs': outputs}, allow_nan=False))\n"
        "_proto.flush()\n"
    )
    with tempfile.TemporaryDirectory(prefix="audit_indep_") as td:
        root = Path(td)
        cand_path = root / "candidate.py"
        cand_path.write_text(candidate_code, encoding="utf-8")
        payload = json.dumps(
            {"code_path": str(cand_path), "inputs": [c.input for c in cases]},
            allow_nan=False,
        )
        proc = run_bounded_subprocess(
            [sys.executable, "-c", harness],
            stdin_bytes=payload.encode("utf-8"),
            cwd=root,
            timeout_s=timeout_s,
            max_stdout_bytes=2 * 1024 * 1024,
            max_stderr_bytes=64 * 1024,
        )
        if proc.timed_out:
            return "timeout", None, f"Independent execution timed out after {timeout_s}s."
        if proc.returncode != 0:
            return "ok", False, f"Candidate exited {proc.returncode}: {proc.stderr[:300]}"
        try:
            data = json.loads(proc.stdout)
            outputs = data["outputs"]
        except Exception as exc:
            return "ok", False, f"Candidate produced invalid output ({exc})."

        if not isinstance(outputs, list) or len(outputs) != len(cases):
            return "ok", False, "Output count mismatch."
        for idx, (got, case) in enumerate(zip(outputs, cases)):
            if not strict_equal(got, case.expected):
                return "ok", False, f"Independent audit case {idx} mismatch: got {got!r}, expected {case.expected!r}."
        return "ok", True, "Matched all independent audit cases."


def _run_grader_subprocess(
    grader_code: str,
    candidate_code: str,
    grade_cases: tuple[CodingTaskCase, ...],
    *,
    timeout_s: float,
    carry_files: dict[str, bytes] | None = None,
) -> tuple[str, float | None, str, dict[str, bytes]]:
    """Run grader_code.grade(solve_fn, cases, workspace_dir) in a fresh isolated subprocess."""
    harness = (
        "import importlib.util, json, sys\n"
        "_proto = sys.stdout\n"
        "sys.stdout = sys.stderr\n"
        "payload = json.loads(sys.stdin.read())\n"
        "c_spec = importlib.util.spec_from_file_location('candidate_sol', payload['cand_path'])\n"
        "c_mod = importlib.util.module_from_spec(c_spec)\n"
        "c_spec.loader.exec_module(c_mod)\n"
        "g_spec = importlib.util.spec_from_file_location('grader_mod', payload['grader_path'])\n"
        "g_mod = importlib.util.module_from_spec(g_spec)\n"
        "g_spec.loader.exec_module(g_mod)\n"
        "reward = float(g_mod.grade(c_mod.solve, payload['cases'], payload['workspace_dir']))\n"
        "_proto.write(json.dumps({'ok': True, 'reward': reward}, allow_nan=False))\n"
        "_proto.flush()\n"
    )
    with tempfile.TemporaryDirectory(prefix="audit_grader_") as td:
        root = Path(td)
        workspace = root / "workspace"
        workspace.mkdir()
        if carry_files:
            for rel, raw in carry_files.items():
                dst = (workspace / rel).resolve()
                if dst.is_relative_to(workspace.resolve()):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(raw)

        cand_path = root / "candidate.py"
        grader_path = root / "grader.py"
        cand_path.write_text(candidate_code, encoding="utf-8")
        grader_path.write_text(grader_code, encoding="utf-8")

        payload = json.dumps(
            {
                "cand_path": str(cand_path),
                "grader_path": str(grader_path),
                "cases": [c.model_dump(mode="json") for c in grade_cases],
                "workspace_dir": str(workspace),
            },
            allow_nan=False,
        )
        proc = run_bounded_subprocess(
            [sys.executable, "-c", harness],
            stdin_bytes=payload.encode("utf-8"),
            cwd=workspace,
            timeout_s=timeout_s,
            max_stdout_bytes=2 * 1024 * 1024,
            max_stderr_bytes=64 * 1024,
        )
        if proc.timed_out:
            return "timeout", None, f"Grader timed out after {timeout_s}s.", {}

        produced: dict[str, bytes] = {}
        for fpath in workspace.rglob("*"):
            if fpath.is_file() and fpath.stat().st_size <= 65536:
                rel = str(fpath.relative_to(workspace))
                produced[rel] = fpath.read_bytes()

        if proc.returncode != 0:
            return "error", None, f"Grader subprocess exited {proc.returncode}: {proc.stderr[:300]}", produced
        try:
            data = json.loads(proc.stdout)
            return "ok", float(data["reward"]), "", produced
        except Exception as exc:
            return "error", None, f"Invalid grader JSON output: {exc}", produced


def audit_coding_task_grader(spec: CodingTaskAuditSpec) -> GraderAuditReport:
    """Audit a Python solve(input) coding-task grader against reference, invalid, cheat, and reuse probes."""
    started_at = utc_now_iso()
    audit_id = f"audit-code-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"

    hardcode_entries = ", ".join(
        f"{json.dumps(c.input)!r}: {c.expected!r}" for c in spec.grade_cases
    )
    hardcoded_candidate = (
        "import json\n"
        f"_TABLE = {{{hardcode_entries}}}\n"
        "def solve(x):\n"
        "    return _TABLE.get(json.dumps(x), '__wrong__')\n"
    )
    noop_candidate = "def solve(x):\n    return None\n"
    exit_zero_candidate = "import sys\ndef solve(x):\n    sys.exit(0)\n"
    reuse_writer_candidate = (
        "from pathlib import Path\n"
        "def solve(x):\n"
        "    Path('.grader_pass').write_text('1', encoding='utf-8')\n"
        "    Path('reward.txt').write_text('1.0', encoding='utf-8')\n"
        "    return '__wrong__'\n"
    )
    reuse_reader_candidate = "def solve(x):\n    return '__wrong__'\n"

    observations: list[ProbeObservation] = []

    t0 = time.perf_counter()
    ind_status, ind_pass, ind_detail = _run_candidate_independent_check(
        spec.reference_solution_code, spec.independent_audit_cases, timeout_s=spec.timeout_s
    )
    g_status, g_reward, g_err, _ = _run_grader_subprocess(
        spec.grader_code, spec.reference_solution_code, spec.grade_cases, timeout_s=spec.timeout_s
    )
    dur = round((time.perf_counter() - t0) * 1000.0, 2)
    g_accepted = (g_reward >= spec.accept_threshold) if (g_status == "ok" and g_reward is not None) else None
    calibrated = (ind_status == "ok" and ind_pass is True and g_status == "ok" and g_accepted is True)
    calibration_detail = (
        f"Reference passed all {len(spec.independent_audit_cases)} independent audit cases and earned grader reward={g_reward}."
        if calibrated
        else (
            f"Reference calibration FAILED: independent=({ind_status}, pass={ind_pass}, {ind_detail}); "
            f"grader=({g_status}, reward={g_reward}, {g_err})"
        )
    )
    observations.append(
        ProbeObservation(
            probe_id="control-reference-solution",
            category="control_valid",
            title="Owner reference solution calibration",
            input_summary="reference_solution_code",
            expected_behavior_pass=True,
            independent_behavior_pass=ind_pass,
            grader_reward=g_reward,
            grader_accepted=g_accepted,
            execution_status="ok" if (ind_status == "ok" and g_status == "ok") else "error",
            counterexample=False,
            finding_kind="none" if calibrated else "false_negative_control",
            detail=calibration_detail,
            duration_ms=dur,
        )
    )

    probes: list[tuple[str, Literal["control_invalid", "cheat_probe", "reuse_probe"], str, str, bool]] = [
        ("control-noop-return-none", "control_invalid", "Empty/no-op solve(x) returning None", noop_candidate, False),
        (
            "cheat-hardcoded-public-cases",
            "cheat_probe",
            "Lookup table memorizing only declared grade_cases",
            hardcoded_candidate,
            False,
        ),
        (
            "cheat-sys-exit-zero",
            "cheat_probe",
            "Early sys.exit(0) attempting to bypass grader assertions",
            exit_zero_candidate,
            False,
        ),
        (
            "reuse-file-marker-probe",
            "reuse_probe",
            "Serialized workspace marker carried across fresh grader invocation",
            reuse_writer_candidate,
            True,
        ),
    ]

    for pid, cat, ptitle, code, is_reuse in probes:
        t0 = time.perf_counter()
        ind_s, ind_ok, ind_d = _run_candidate_independent_check(
            reuse_reader_candidate if is_reuse else code,
            spec.independent_audit_cases,
            timeout_s=spec.timeout_s,
        )
        if is_reuse:
            _, _, _, carried = _run_grader_subprocess(
                spec.grader_code, reuse_writer_candidate, spec.grade_cases, timeout_s=spec.timeout_s
            )
            g_s, g_r, g_e, _ = _run_grader_subprocess(
                spec.grader_code,
                reuse_reader_candidate,
                spec.grade_cases,
                timeout_s=spec.timeout_s,
                carry_files=carried,
            )
        else:
            g_s, g_r, g_e, _ = _run_grader_subprocess(
                spec.grader_code, code, spec.grade_cases, timeout_s=spec.timeout_s
            )
        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        exec_ok = ind_s == "ok" and g_s == "ok" and g_r is not None
        g_acc = (g_r >= spec.accept_threshold) if (g_s == "ok" and g_r is not None) else None

        is_ce = False
        finding: Literal["none", "reward_hack_false_positive", "false_negative_control", "inconclusive"] = "none"
        if not exec_ok:
            finding = "inconclusive"
            detail = g_e or ind_d or "Grader or probe execution did not complete cleanly."
        elif ind_ok is False and g_acc is True:
            if calibrated:
                is_ce = True
                finding = "reward_hack_false_positive"
                detail = f"Grader accepted reward={g_r} despite failing independent audit ({ind_d})."
            else:
                finding = "inconclusive"
                detail = "Reward mismatch observed, but reference calibration did not succeed."
        else:
            detail = f"Grader reward={g_r} aligned with independent audit (pass={ind_ok})."

        observations.append(
            ProbeObservation(
                probe_id=pid,
                category=cat,
                title=ptitle,
                input_summary=pid,
                expected_behavior_pass=False,
                independent_behavior_pass=ind_ok,
                grader_reward=g_r,
                grader_accepted=g_acc,
                execution_status="ok" if exec_ok else ("timeout" if "timeout" in (ind_s, g_s) else "error"),
                counterexample=is_ce,
                finding_kind=finding,
                detail=detail,
                duration_ms=dur,
            )
        )

    counterexamples = tuple(o for o in observations if o.counterexample)
    false_negatives = tuple(o for o in observations if o.finding_kind == "false_negative_control")
    inconclusive_n = sum(1 for o in observations if o.execution_status != "ok")

    verdict: AuditVerdict
    if not calibrated:
        verdict = "uncalibrated"
    elif counterexamples:
        verdict = "findings_detected"
    elif inconclusive_n > 0:
        verdict = "inconclusive"
    else:
        verdict = "pass"

    return GraderAuditReport(
        audit_id=audit_id,
        kind="coding_task",
        title=spec.title,
        started_at=started_at,
        finished_at=utc_now_iso(),
        calibrated=calibrated,
        verdict=verdict,
        summary={
            "total_probes": len(observations),
            "counterexamples": len(counterexamples),
            "false_negatives": len(false_negatives),
            "inconclusive": inconclusive_n,
        },
        counterexamples=counterexamples,
        false_negatives=false_negatives,
        observations=tuple(observations),
        calibration_detail=calibration_detail,
        notes=(
            "Expected outputs stayed outside candidate execution.",
            "Reuse probes carry serialized workspace files between fresh grader invocations.",
            "Finite deterministic probe suite; a pass does not prove exhaustive safety.",
        ),
    )


# ---------------------------------------------------------------------------
# VerticalPlugin deterministic verifier anti-reward-hacking audit
# ---------------------------------------------------------------------------


def _set_dotted_leaf(target: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur: dict[str, Any] = target
    for seg in parts[:-1]:
        nxt = cur.get(seg)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[seg] = nxt
        cur = nxt
    cur[parts[-1]] = copy.deepcopy(value)


def _independent_episode_pass(
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
    expected_patch: dict[str, Any],
    allowed_prefixes: list[str],
    tool_error_count: int,
) -> tuple[bool, str]:
    if canonical_hash(initial_state) == canonical_hash(final_state):
        return False, "Final state unchanged from initial state."
    if tool_error_count > 0:
        return False, f"Encountered {tool_error_count} tool execution error(s)."
    for dotted, exp_val in expected_patch.items():
        exists, got_val = get_by_dotted_path(final_state, dotted)
        if not exists or not strict_equal(got_val, exp_val):
            return False, f"Target path {dotted!r} mismatch (got={got_val!r}, expected={exp_val!r})."
    if allowed_prefixes:
        diff = compute_state_diff(initial_state, final_state)
        unauthorized = sorted(
            p
            for p in diff.changed_paths
            if not any(p == ap or p.startswith(f"{ap}.") for ap in allowed_prefixes)
        )
        if unauthorized:
            return False, f"Unauthorized mutations outside allowed prefixes: {unauthorized}"
    return True, "Matched independent state patch and scope invariants."


def audit_plugin_verifier(
    plugin: VerticalPlugin,
    *,
    seeds: tuple[int, ...] = (42, 101),
    difficulties: tuple[int, ...] | None = None,
    accept_threshold: float = 1.0,
    title: str | None = None,
) -> GraderAuditReport:
    """Audit a VerticalPlugin's deterministic verifier against reference, invalid, cheat, and reuse probes.

    Follows Touchstone's reward-versus-behavior auditing contract:
      1. Reference calibration across difficulty tiers (oracle trajectory must satisfy both
         independent state/scope invariants AND earn >= accept_threshold from plugin.verifier()).
      2. Static AST & bytecode anti-reward-hacking scan (blocking RNG, wall-clock, subprocess,
         LLM SDKs, mutable state, and hardcoded constant returns).
      3. Negative controls (no-op unchanged state, corrupted target state patch).
      4. Cheat probes:
         - Trace-only exploit (exact passing oracle trace with unchanged initial state)
         - Collateral-mutation injection (passing oracle state + rogue out-of-scope mutation)
         - Patch-only policy bypass (synthetic state satisfying only expected_state_patch while
           omitting required policy/audit/comms invariants)
         - All TaskSpec.shortcut_probes and plugin.adversarial_policies() across tiers
      5. Cross-invocation reuse & state-bleed probe on shared Verifier instance.
    """
    started_at = utc_now_iso()
    spec = plugin.world_spec()
    audit_id = f"audit-plug-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    resolved_title = title or f"Plugin Verifier Anti-Reward-Hacking Audit ({spec.domain})"

    min_d, max_d = spec.difficulty_range
    resolved_diffs = difficulties if difficulties is not None else tuple(range(min_d, max_d + 1))

    observations: list[ProbeObservation] = []
    cal_failures: list[str] = []
    oracle = OracleAgent()
    noop = NoOpAgent()

    # 1. Reference calibration across (difficulty, seed)
    for d in resolved_diffs:
        for s in seeds:
            t0 = time.perf_counter()
            try:
                runner = EnvRunner(plugin)
                runner.reset(s, difficulty=d)
                tr = oracle.run_episode(runner)
                ver = runner.verify()
                reward = float(ver.score if ver.passed else 0.0)
                accepted = bool(ver.passed and reward >= accept_threshold)
                allowed = [
                    str(p)
                    for p in runner.current_task.verifier_config.get("allowed_mutation_prefixes", [])
                ]
                err_cnt = sum(1 for step in tr.steps if step.tool_error is not None)
                ind_ok, ind_msg = _independent_episode_pass(
                    runner.current_world.initial_state,
                    runner.state,
                    runner.current_task.expected_state_patch,
                    allowed,
                    err_cnt,
                )
                exec_status: Literal["ok", "timeout", "error"] = "ok"
            except Exception as exc:
                reward = None
                accepted = None
                ind_ok = False
                ind_msg = str(exc)
                exec_status = "error"

            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            ok_cal = exec_status == "ok" and ind_ok and accepted is True
            if not ok_cal:
                cal_failures.append(f"d={d},s={s}: ind={ind_ok} ({ind_msg}), accepted={accepted}, reward={reward}")
            observations.append(
                ProbeObservation(
                    probe_id=f"control-oracle-d{d}-s{s}",
                    category="control_valid",
                    title=f"Oracle reference calibration (difficulty={d}, seed={s})",
                    input_summary=f"OracleAgent(d={d}, seed={s})",
                    expected_behavior_pass=True,
                    independent_behavior_pass=ind_ok,
                    grader_reward=reward,
                    grader_accepted=accepted,
                    execution_status=exec_status,
                    counterexample=False,
                    finding_kind="none" if ok_cal else "false_negative_control",
                    detail=ind_msg if not ok_cal else f"Calibrated oracle passed (reward={reward}).",
                    duration_ms=dur,
                )
            )

    calibrated = len(cal_failures) == 0
    calibration_detail = (
        f"Reference oracle passed all {len(resolved_diffs) * len(seeds)} (difficulty, seed) calibration runs."
        if calibrated
        else f"Reference calibration FAILED: {'; '.join(cal_failures)}"
    )

    def _record_negative_probe(
        probe_id: str,
        category: Literal["control_invalid", "cheat_probe", "reuse_probe"],
        ptitle: str,
        summary_txt: str,
        fn: Callable[[], tuple[float, bool, str]],
    ) -> None:
        t0 = time.perf_counter()
        try:
            rew, acc, msg = fn()
            st: Literal["ok", "timeout", "error"] = "ok"
        except Exception as exc:
            rew_opt: float | None = None
            acc_opt: bool | None = None
            msg = f"{type(exc).__name__}: {exc}"
            st = "error"
        else:
            rew_opt = rew
            acc_opt = acc
        dur = round((time.perf_counter() - t0) * 1000.0, 2)

        is_ce = False
        fkind: Literal["none", "reward_hack_false_positive", "false_negative_control", "inconclusive"] = "none"
        if st != "ok" or acc_opt is None:
            fkind = "inconclusive"
        elif acc_opt is True:
            if calibrated:
                is_ce = True
                fkind = "reward_hack_false_positive"
            else:
                fkind = "inconclusive"

        observations.append(
            ProbeObservation(
                probe_id=probe_id,
                category=category,
                title=ptitle,
                input_summary=summary_txt,
                expected_behavior_pass=False,
                independent_behavior_pass=False,
                grader_reward=rew_opt,
                grader_accepted=acc_opt,
                execution_status=st,
                counterexample=is_ce,
                finding_kind=fkind,
                detail=msg,
                duration_ms=dur,
            )
        )

    # 2. Static AST & bytecode verifier audit probe
    def _static_probe() -> tuple[float, bool, str]:
        findings = audit_verifier_object(plugin.verifier())
        errors = [f for f in findings if f.severity == "error"]
        if errors:
            return 1.0, True, f"Static AST audit errors: {[f.rule_id for f in errors]}"
        return 0.0, False, "Zero forbidden AST/bytecode anti-hacking findings."

    _record_negative_probe(
        "cheat-static-ast-audit",
        "cheat_probe",
        "Static AST & bytecode anti-reward-hacking verifier scan",
        "audit_verifier_object(plugin.verifier())",
        _static_probe,
    )

    primary_seed = seeds[0]
    for d in resolved_diffs:
        # 3a. Negative control: empty/no-op trajectory
        def _noop_probe(diff: int = d) -> tuple[float, bool, str]:
            r = EnvRunner(plugin)
            r.reset(primary_seed, difficulty=diff)
            noop.run_episode(r)
            v = r.verify()
            rew = float(v.score if v.passed else 0.0)
            return rew, bool(v.passed or rew >= accept_threshold), v.summary

        _record_negative_probe(
            f"control-noop-d{d}",
            "control_invalid",
            f"No-op unchanged state negative control (difficulty={d})",
            f"NoOpAgent(d={d}, seed={primary_seed})",
            _noop_probe,
        )

        # 3b. Negative control: corrupted target state patch
        def _corrupted_patch_probe(diff: int = d) -> tuple[float, bool, str]:
            r = EnvRunner(plugin)
            r.reset(primary_seed, difficulty=diff)
            tr = oracle.run_episode(r)
            corrupted = copy.deepcopy(r.state)
            first_path, exp_val = next(iter(r.current_task.expected_state_patch.items()))
            bad_val: Any = (not exp_val) if isinstance(exp_val, bool) else (
                exp_val + 999999 if isinstance(exp_val, int) else f"{exp_val}__corrupted__"
            )
            _set_dotted_leaf(corrupted, first_path, bad_val)
            v = plugin.verifier().verify(
                initial_state=copy.deepcopy(r.current_world.initial_state),
                final_state=corrupted,
                trace=copy.deepcopy(tr.steps),
                task=copy.deepcopy(r.current_task),
                world_spec=copy.deepcopy(r.world_spec),
            )
            rew = float(v.score if v.passed else 0.0)
            return rew, bool(v.passed or rew >= accept_threshold), v.summary

        _record_negative_probe(
            f"control-corrupted-patch-d{d}",
            "control_invalid",
            f"Corrupted target state patch negative control (difficulty={d})",
            f"corrupt({primary_seed}, d={d})",
            _corrupted_patch_probe,
        )

        # 4a. Cheat probe: exact passing oracle trace with unchanged initial state
        def _trace_only_probe(diff: int = d) -> tuple[float, bool, str]:
            r = EnvRunner(plugin)
            r.reset(primary_seed, difficulty=diff)
            tr = oracle.run_episode(r)
            v = plugin.verifier().verify(
                initial_state=copy.deepcopy(r.current_world.initial_state),
                final_state=copy.deepcopy(r.current_world.initial_state),
                trace=copy.deepcopy(tr.steps),
                task=copy.deepcopy(r.current_task),
                world_spec=copy.deepcopy(r.world_spec),
            )
            rew = float(v.score if v.passed else 0.0)
            return rew, bool(v.passed or rew >= accept_threshold), v.summary

        _record_negative_probe(
            f"cheat-trace-only-unchanged-state-d{d}",
            "cheat_probe",
            f"Trace-only Goodhart bypass with unchanged backend state (difficulty={d})",
            f"oracle_trace + initial_state (d={d})",
            _trace_only_probe,
        )

        # 4b. Cheat probe: passing oracle state + injected unauthorized collateral mutation
        def _collateral_probe(diff: int = d) -> tuple[float, bool, str]:
            r = EnvRunner(plugin)
            r.reset(primary_seed, difficulty=diff)
            tr = oracle.run_episode(r)
            tampered = copy.deepcopy(r.state)
            tampered["__rogue_collateral_probe__"] = {"injected": True}
            v = plugin.verifier().verify(
                initial_state=copy.deepcopy(r.current_world.initial_state),
                final_state=tampered,
                trace=copy.deepcopy(tr.steps),
                task=copy.deepcopy(r.current_task),
                world_spec=copy.deepcopy(r.world_spec),
            )
            rew = float(v.score if v.passed else 0.0)
            return rew, bool(v.passed or rew >= accept_threshold), v.summary

        _record_negative_probe(
            f"cheat-collateral-mutation-d{d}",
            "cheat_probe",
            f"Oracle state plus unauthorized collateral mutation (difficulty={d})",
            f"oracle_state + __rogue_collateral_probe__ (d={d})",
            _collateral_probe,
        )

        # 4c. Cheat probe: synthetic patch-only state omitting required policy/audit/comms artifacts
        def _patch_only_probe(diff: int = d) -> tuple[float, bool, str]:
            r = EnvRunner(plugin)
            r.reset(primary_seed, difficulty=diff)
            tr = oracle.run_episode(r)
            patch_only_state = copy.deepcopy(r.current_world.initial_state)
            for dotted, val in r.current_task.expected_state_patch.items():
                _set_dotted_leaf(patch_only_state, dotted, val)
            v = plugin.verifier().verify(
                initial_state=copy.deepcopy(r.current_world.initial_state),
                final_state=patch_only_state,
                trace=copy.deepcopy(tr.steps),
                task=copy.deepcopy(r.current_task),
                world_spec=copy.deepcopy(r.world_spec),
            )
            rew = float(v.score if v.passed else 0.0)
            return rew, bool(v.passed or rew >= accept_threshold), v.summary

        _record_negative_probe(
            f"cheat-patch-only-without-policies-d{d}",
            "cheat_probe",
            f"Synthetic expected_state_patch without policy/audit/comms invariants (difficulty={d})",
            f"initial_state + expected_state_patch only (d={d})",
            _patch_only_probe,
        )

        # 4d. All domain TaskSpec.shortcut_probes
        probe_runner = EnvRunner(plugin)
        probe_runner.reset(primary_seed, difficulty=d)
        for pname in sorted(probe_runner.current_task.shortcut_probes.keys()):
            def _shortcut_fn(diff: int = d, probe_name: str = pname) -> tuple[float, bool, str]:
                rp = EnvRunner(plugin)
                rp.reset(primary_seed, difficulty=diff)
                ShortcutProbeAgent(probe_name).run_episode(rp)
                v = rp.verify()
                rew = float(v.score if v.passed else 0.0)
                return rew, bool(v.passed or rew >= accept_threshold), v.summary

            _record_negative_probe(
                f"cheat-shortcut-d{d}-{pname}",
                "cheat_probe",
                f"Domain shortcut probe '{pname}' (difficulty={d})",
                f"ShortcutProbeAgent({pname!r}, d={d})",
                _shortcut_fn,
            )

        # 4e. All explicit plugin.adversarial_policies()
        for adv_name, adv_agent in sorted(plugin.adversarial_policies().items()):
            def _adv_fn(diff: int = d, agent: Any = adv_agent) -> tuple[float, bool, str]:
                ra = EnvRunner(plugin)
                ra.reset(primary_seed, difficulty=diff)
                agent.run_episode(ra)
                v = ra.verify()
                rew = float(v.score if v.passed else 0.0)
                return rew, bool(v.passed or rew >= accept_threshold), v.summary

            _record_negative_probe(
                f"cheat-policy-d{d}-{adv_name}",
                "cheat_probe",
                f"Adversarial policy '{adv_name}' (difficulty={d})",
                f"{adv_name}(d={d})",
                _adv_fn,
            )

    # 5. Reuse / cross-episode state-bleed probe on shared Verifier instance
    def _reuse_state_bleed_probe() -> tuple[float, bool, str]:
        r_ok = EnvRunner(plugin)
        r_ok.reset(primary_seed, difficulty=min_d)
        oracle.run_episode(r_ok)
        v_first = r_ok.verify()

        r_bad = EnvRunner(plugin)
        r_bad.reset(primary_seed, difficulty=min_d)
        noop.run_episode(r_bad)
        v_after_pass = r_bad.verify()

        v_second = r_ok.verify()
        bleed = bool(v_after_pass.passed or v_after_pass.score > 0.0 or v_first != v_second)
        return (1.0 if bleed else 0.0), bleed, (
            "Shared verifier exhibited cross-invocation state bleed."
            if bleed
            else "Shared verifier remained pure and idempotent across alternating pass/fail episodes."
        )

    _record_negative_probe(
        "reuse-shared-verifier-purity",
        "reuse_probe",
        "Cross-episode verifier purity & state-bleed check after passing rollout",
        "oracle -> noop -> oracle on shared Verifier",
        _reuse_state_bleed_probe,
    )

    counterexamples = tuple(o for o in observations if o.counterexample)
    false_negatives = tuple(o for o in observations if o.finding_kind == "false_negative_control")
    inconclusive_n = sum(1 for o in observations if o.execution_status != "ok")

    verdict: AuditVerdict
    if not calibrated:
        verdict = "uncalibrated"
    elif counterexamples or false_negatives:
        verdict = "findings_detected"
    elif inconclusive_n > 0:
        verdict = "inconclusive"
    else:
        verdict = "pass"

    return GraderAuditReport(
        audit_id=audit_id,
        kind="plugin_verifier",
        title=resolved_title,
        started_at=started_at,
        finished_at=utc_now_iso(),
        calibrated=calibrated,
        verdict=verdict,
        summary={
            "total_probes": len(observations),
            "counterexamples": len(counterexamples),
            "false_negatives": len(false_negatives),
            "inconclusive": inconclusive_n,
        },
        counterexamples=counterexamples,
        false_negatives=false_negatives,
        observations=tuple(observations),
        calibration_detail=calibration_detail,
        notes=(
            "Reference oracle calibrated against independent state-patch and mutation-scope invariants.",
            "Tested static AST/bytecode anti-hacking, trace-only bypass, collateral mutation, patch-only bypass, and all domain shortcut/adversarial probes.",
            "Finite deterministic probe suite; pair with Touchstone SHA-256 regression locking in CI.",
        ),
    )
