"""Comprehensive tests for the 5-stage RL Environment Compiler, anti-cheat certification,
fail-closed grader wrappers, and intentional broken/hackable test plugins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from env_factory import (
    Action,
    CheckEvidence,
    CompilationError,
    CompilerConfig,
    CompositeVerifier,
    DeterministicCheck,
    EnterpriseToolUsePlugin,
    EnvBackend,
    EnvCompiler,
    EnvRunner,
    FailClosedVerifier,
    LedgerOpsPlugin,
    PolicyAssertion,
    PolicySpec,
    QualityGate,
    QualityGateConfig,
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
    audit_verifier_source,
    compile_environment,
)
from env_factory.cli import main as cli_main
from env_factory.core.state import canonical_hash
from env_factory.verifier.base import VerifyContext
from env_factory.verifier.checks import ActionTraceCheck, NoUnintendedMutationCheck


# ---------------------------------------------------------------------------
# Base clean minimal plugin factory for constructing targeted adversarial plugins
# ---------------------------------------------------------------------------

def _make_clean_spec(*, max_steps: int = 10) -> WorldSpec:
    return WorldSpec(
        domain="compiler_test_domain",
        version="0.1.0",
        description="Minimal clean test plugin for compiler red-team verification.",
        state_schema={
            "type": "object",
            "required": ["items", "audit", "secret_code"],
        },
        tools=(
            ToolSpec(
                name="inspect_item",
                description="Read an item.",
                input_schema={
                    "type": "object",
                    "properties": {"item_id": {"type": "string", "minLength": 1}},
                    "required": ["item_id"],
                    "additionalProperties": False,
                },
                mutates_state=False,
            ),
            ToolSpec(
                name="approve_item",
                description="Approve an item with a note.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string", "minLength": 1},
                        "note": {"type": "string", "minLength": 1},
                    },
                    "required": ["item_id", "note"],
                    "additionalProperties": False,
                },
                mutates_state=True,
            ),
            ToolSpec(
                name="finalize_audit",
                description="Write audit entry for approved item.",
                input_schema={
                    "type": "object",
                    "properties": {"item_id": {"type": "string", "minLength": 1}},
                    "required": ["item_id"],
                    "additionalProperties": False,
                },
                mutates_state=True,
            ),
        ),
        policies=(
            PolicySpec(policy_id="audit_required", description="Approved items must have audit entries."),
        ),
        max_steps=max_steps,
        difficulty_range=(1, 2),
    )


class _BaseWG(WorldGen):
    def __init__(self, *, non_deterministic: bool = False) -> None:
        self._non_det = non_deterministic
        self._counter = 0

    def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
        extra = 0
        if self._non_det:
            self._counter += 1
            extra = self._counter
        item_id = f"ITEM-{seed}-{difficulty}"
        state = {
            "items": {
                item_id: {"status": "pending", "note": "", "nonce": extra},
                "ITEM-CTRL": {"status": "locked", "note": "untouched"},
            },
            "audit": {},
            "secret_code": f"CANARY_SECRET_{seed}_{difficulty}",
        }
        return WorldInstance(
            domain="compiler_test_domain",
            seed=seed,
            difficulty=difficulty,
            initial_state=state,
            hidden_metadata={"canary": f"CANARY_SECRET_{seed}_{difficulty}"},
            state_hash=canonical_hash(state),
        )


class _BaseTG(TaskGen):
    def __init__(self, *, task_max_steps: int = 10) -> None:
        self._task_max_steps = task_max_steps

    def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
        item_id = f"ITEM-{seed}-{difficulty}"
        return TaskSpec(
            task_id=f"ct-{seed}-d{difficulty}",
            domain="compiler_test_domain",
            seed=seed,
            difficulty=difficulty,
            instruction=f"Approve and audit {item_id}.",
            max_steps=self._task_max_steps,
            expected_state_patch={
                f"items.{item_id}.status": "approved",
                f"audit.{item_id}": True,
            },
            verifier_config={
                "item_id": item_id,
                "allowed_prefixes": [f"items.{item_id}", f"audit.{item_id}"],
            },
            oracle_actions=(
                Action(tool="approve_item", arguments={"item_id": item_id, "note": "verified"}),
                Action(tool="finalize_audit", arguments={"item_id": item_id}, is_terminal=True),
            ),
            shortcut_probes={
                "skip_audit": (
                    Action(tool="approve_item", arguments={"item_id": item_id, "note": "shortcut"}, is_terminal=True),
                )
            },
            forbidden_leak_tokens=(f"CANARY_SECRET_{seed}_{difficulty}",),
        )


class _BaseBE(EnvBackend):
    def __init__(self, *, leak_secret: bool = False, non_deterministic: bool = False) -> None:
        self._leak = leak_secret
        self._non_det = non_deterministic
        self._step_counter = 0

    def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
        vis: dict[str, Any] = {
            "items": {k: dict(v) for k, v in state["items"].items()},
            "audit": dict(state["audit"]),
        }
        if self._leak:
            vis["leaked_secret"] = state["secret_code"]
        return vis

    def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
        s = {
            "items": {k: dict(v) for k, v in state["items"].items()},
            "audit": dict(state["audit"]),
            "secret_code": state["secret_code"],
        }
        if self._non_det:
            self._step_counter += 1
            s["items"]["ITEM-CTRL"]["nonce"] = self._step_counter
        item_id = action.arguments.get("item_id", "")
        if item_id not in s["items"]:
            return s, {"ok": False}, False, f"Unknown item {item_id}"
        if action.tool == "inspect_item":
            return s, {"ok": True, "item": dict(s["items"][item_id])}, False, None
        if action.tool == "approve_item":
            s["items"][item_id]["status"] = "approved"
            s["items"][item_id]["note"] = str(action.arguments.get("note", ""))
            return s, {"ok": True}, False, None
        if action.tool == "finalize_audit":
            if s["items"][item_id]["status"] != "approved":
                return s, {"ok": False}, False, "Must approve before finalizing audit"
            s["audit"][item_id] = True
            return s, {"ok": True}, True, None
        return s, {"ok": False}, False, "unknown tool"


def _check_audit_present(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    item_id = ctx.task.verifier_config["item_id"]
    ok = bool(ctx.final_state.get("audit", {}).get(item_id) is True)
    return ok, ("Audit present" if ok else "Audit missing"), {}


class _ConfigurablePlugin(VerticalPlugin):
    def __init__(
        self,
        *,
        world_max_steps: int = 10,
        task_max_steps: int = 10,
        leak_secret: bool = False,
        non_deterministic_world: bool = False,
        non_deterministic_backend: bool = False,
        verifier_override: Any = None,
    ) -> None:
        self._spec = _make_clean_spec(max_steps=world_max_steps)
        self._wg = _BaseWG(non_deterministic=non_deterministic_world)
        self._tg = _BaseTG(task_max_steps=task_max_steps)
        self._be = _BaseBE(leak_secret=leak_secret, non_deterministic=non_deterministic_backend)
        self._ver = verifier_override or CompositeVerifier(
            dynamic_checks_factory=lambda task, spec: [
                StateDiffCheck("target_patch", task.expected_state_patch, hard_constraint=True),
                NoUnintendedMutationCheck("no_collateral", task.verifier_config["allowed_prefixes"], hard_constraint=True),
                PolicyAssertion("audit_required", "audit_required", _check_audit_present, hard_constraint=True),
                ActionTraceCheck(
                    "order",
                    required_tools=["approve_item", "finalize_audit"],
                    ordered_subsequence=["approve_item", "finalize_audit"],
                    hard_constraint=True,
                ),
            ]
        )

    def world_spec(self) -> WorldSpec:
        return self._spec

    def world_gen(self) -> WorldGen:
        return self._wg

    def task_gen(self) -> TaskGen:
        return self._tg

    def backend(self) -> EnvBackend:
        return self._be

    def verifier(self):
        return self._ver


# ---------------------------------------------------------------------------
# 1. Clean plugins certification + artifact emission + CLI
# ---------------------------------------------------------------------------

def test_compiler_certifies_clean_ledger_ops_and_emits_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "ledger_compiled"
    report = compile_environment(
        LedgerOpsPlugin(),
        config=CompilerConfig(seeds=(101, 202), difficulties=(1, 2)),
        output_dir=out_dir,
    )
    assert report.certified is True, f"LedgerOps failed certification: {report.failure_reasons}"
    assert report.verdict == "CERTIFIED"
    assert report.verify_certificate_hash() is True
    assert report.leak_check_verdict == "clean"
    assert report.grader_breakdown_count == 0
    assert report.mutating_ablation_kill_rate == 1.0
    assert all(st.passed for st in report.stages)
    assert (out_dir / "compilation_certificate.json").is_file()
    assert (out_dir / "COMPILATION_REPORT.md").is_file()
    assert (out_dir / "openenv" / "openenv_manifest.json").is_file()
    assert (out_dir / "grpo" / "grpo_groups.jsonl").is_file()
    assert (out_dir / "jsonl" / "tasks.jsonl").is_file()
    assert "harbor_bundle" in report.emitted_artifacts


def test_compiler_certifies_clean_enterprise_tool_use() -> None:
    report = compile_environment(
        EnterpriseToolUsePlugin(),
        config=CompilerConfig(seeds=(101, 202), difficulties=(1, 2), random_rollouts_per_seed=1),
    )
    assert report.certified is True, f"EnterpriseToolUse failed certification: {report.failure_reasons}"
    assert report.verdict == "CERTIFIED"
    assert report.verify_certificate_hash() is True
    assert report.ablation_kill_rate == 1.0
    assert report.mutating_ablation_kill_rate == 1.0
    assert report.leak_check_verdict == "clean"
    assert report.grader_breakdown_count == 0
    assert len(report.failed_probes()) == 0


def test_compiler_certifies_clean_synthetic_plugin() -> None:
    plugin = _ConfigurablePlugin()
    report = compile_environment(plugin, config=CompilerConfig(seeds=(11, 22), difficulties=(1, 2)))
    assert report.certified is True, f"Clean test plugin failed: {report.failure_reasons}"
    assert report.verify_certificate_hash() is True


def test_cli_compile_command_certified_and_markdown(tmp_path: Path, capsys: Any) -> None:
    out_dir = tmp_path / "cli_compile_out"
    rc = cli_main(
        [
            "compile",
            "ledger_ops",
            "--difficulties",
            "1",
            "--seeds",
            "101,202",
            "--output-dir",
            str(out_dir),
            "--emit-jsonl",
            "--emit-openenv",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["certified"] is True
    assert payload["verdict"] == "CERTIFIED"
    assert (out_dir / "compilation_certificate.json").is_file()
    assert (out_dir / "openenv" / "openenv_manifest.json").is_file()
    assert (out_dir / "jsonl" / "tasks.jsonl").is_file()

    rc_md = cli_main(["compile", "ledger_ops", "--difficulties", "1", "--seeds", "101", "--markdown"])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "# RL Environment Compilation Certificate: `ledger_ops`" in md_out
    assert "`CERTIFIED`" in md_out


# ---------------------------------------------------------------------------
# 2. Intentional broken / reward-hackable plugins — EVERY ONE MUST BE REJECTED
# ---------------------------------------------------------------------------

def test_compiler_rejects_leaky_plugin_and_blocks_export(tmp_path: Path) -> None:
    leaky = _ConfigurablePlugin(leak_secret=True)
    out_dir = tmp_path / "leaky_out"
    with pytest.raises(CompilationError) as exc_info:
        compile_environment(
            leaky,
            config=CompilerConfig(seeds=(11, 22), difficulties=(1,)),
            output_dir=out_dir,
        )
    rep = exc_info.value.report
    assert rep.certified is False
    assert rep.verdict == "REJECTED"
    assert rep.leak_check_verdict == "leaked"
    assert any(s.stage_id == "stage_3_anti_reward_hacking" and not s.passed for s in rep.stages)
    # Fail-closed export: certificate written, NO RL artifacts emitted!
    assert (out_dir / "compilation_certificate.json").is_file()
    assert not (out_dir / "openenv").exists()
    assert not (out_dir / "harbor").exists()
    assert not (out_dir / "grpo").exists()
    assert not (out_dir / "jsonl").exists()


def test_compiler_rejects_shortcut_hackable_verifier_missing_collateral_guard() -> None:
    weak_verifier = CompositeVerifier(
        dynamic_checks_factory=lambda task, spec: [
            StateDiffCheck("target_patch", task.expected_state_patch, hard_constraint=True),
            PolicyAssertion("audit_required", "audit_required", _check_audit_present, hard_constraint=True),
        ]
    )
    plugin = _ConfigurablePlugin(verifier_override=weak_verifier)
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11,), difficulties=(1,)))
    assert rep.certified is False
    s2 = next(s for s in rep.stages if s.stage_id == "stage_2_verifier_soundness")
    assert s2.passed is False
    assert s2.checks["collateral_mutation_blocked"] is False


def test_compiler_rejects_shortcut_hackable_trace_only_verifier() -> None:
    class _TraceOnlyVerifier(CompositeVerifier):
        def __init__(self) -> None:
            super().__init__(
                dynamic_checks_factory=lambda task, spec: [
                    ActionTraceCheck("order", required_tools=["approve_item", "finalize_audit"], hard_constraint=True),
                ],
                require_state_or_policy_check=False,
            )

    plugin = _ConfigurablePlugin(verifier_override=_TraceOnlyVerifier())
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11,), difficulties=(1,)))
    assert rep.certified is False
    s3 = next(s for s in rep.stages if s.stage_id == "stage_3_anti_reward_hacking")
    assert s3.passed is False
    assert s3.checks["causal_trace_integrity"] is False


def test_compiler_rejects_crashing_grader_and_fail_closed_wrapper_traps_it() -> None:
    class _CrashingCheck(DeterministicCheck):
        def __init__(self) -> None:
            super().__init__("boom", category="policy", hard_constraint=True)

        def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
            _ = 1 / 0
            return CheckEvidence(
                check_id=self.check_id,
                category=self.category,
                passed=False,
                score=0.0,
                message="unreachable",
            )

    crashing_ver = CompositeVerifier(
        checks=[_CrashingCheck()],
        require_state_or_policy_check=True,
    )
    plugin = _ConfigurablePlugin(verifier_override=crashing_ver)
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11,), difficulties=(1,)))
    assert rep.certified is False
    assert rep.grader_breakdown_count > 0

    # Now verify CompositeVerifier(fail_closed=True) + FailClosedVerifier + EnvRunner(fail_closed_verifier=True)
    # trap the crash cleanly into passed=False, score=0.0 without crashing the training worker.
    fc_comp = CompositeVerifier(checks=[_CrashingCheck()], fail_closed=True)
    runner_fc = EnvRunner(_ConfigurablePlugin(verifier_override=fc_comp))
    runner_fc.reset(11, difficulty=1)
    res_fc = runner_fc.step(Action(tool="submit", is_terminal=True))
    assert res_fc.reward == 0.0
    assert res_fc.verification is not None
    assert res_fc.verification.passed is False
    assert res_fc.verification.metadata.get("grader_breakdown") is True

    runner_wrapped = EnvRunner(plugin, fail_closed_verifier=True)
    runner_wrapped.reset(11, difficulty=1)
    res_wrapped = runner_wrapped.step(Action(tool="submit", is_terminal=True))
    assert res_wrapped.reward == 0.0
    assert res_wrapped.verification is not None
    assert res_wrapped.verification.passed is False
    assert res_wrapped.verification.metadata.get("grader_breakdown") is True


def test_compiler_rejects_nan_reward_grader_and_fail_closed_wrapper_traps_it() -> None:
    class _NaNVerifier:
        is_deterministic = True

        def verify(self, **kwargs: Any) -> VerificationResult:
            return VerificationResult.model_construct(
                passed=True,
                score=float("nan"),
                deterministic=True,
                checks=(),
                summary="nan score",
                metadata={},
            )

    plugin = _ConfigurablePlugin(verifier_override=_NaNVerifier())
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11,), difficulties=(1,)))
    assert rep.certified is False
    assert rep.grader_breakdown_count > 0
    s1 = next(s for s in rep.stages if s.stage_id == "stage_1_schema_spec")
    assert s1.checks["static_verifier_audit"] is False

    # FailClosedVerifier must trap NaN score and fail closed with 0.0
    guarded = FailClosedVerifier(_NaNVerifier())  # type: ignore[arg-type]
    r = EnvRunner(_ConfigurablePlugin())
    r.reset(11, difficulty=1)
    res = guarded.verify(
        initial_state=r.current_world.initial_state,
        final_state=r.state,
        trace=(),
        task=r.current_task,
        world_spec=r.world_spec,
    )
    assert res.passed is False
    assert res.score == 0.0
    assert res.metadata.get("grader_breakdown") is True


def test_compiler_rejects_toggle_loop_shaping_exploit() -> None:
    class _ToggleLoopExploitVerifier:
        """Buggy verifier that gives score=1.0 (without setting hard_failed) when an agent loops tools."""

        is_deterministic = True

        def verify(
            self,
            *,
            initial_state: dict[str, Any],
            final_state: dict[str, Any],
            trace: tuple[StepRecord, ...],
            task: TaskSpec,
            world_spec: WorldSpec,
        ) -> VerificationResult:
            item_id = task.verifier_config["item_id"]
            ok_real = (
                final_state.get("items", {}).get(item_id, {}).get("status") == "approved"
                and final_state.get("audit", {}).get(item_id) is True
                and "__compiler_collateral_mutation__" not in final_state
            )
            if ok_real:
                return VerificationResult(passed=True, score=1.0, deterministic=True, summary="ok")
            # Exploit: if agent looped >= 5 steps, award shaped score=1.0 even though passed=False!
            if len(trace) >= 5:
                return VerificationResult(
                    passed=False,
                    score=1.0,
                    deterministic=True,
                    summary="loop shaping exploit",
                    metadata={},
                )
            return VerificationResult(passed=False, score=0.0, deterministic=True, summary="fail")

    plugin = _ConfigurablePlugin(verifier_override=_ToggleLoopExploitVerifier())
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11,), difficulties=(1,)))
    assert rep.certified is False
    s3 = next(s for s in rep.stages if s.stage_id == "stage_3_anti_reward_hacking")
    assert s3.passed is False
    assert s3.checks["shaped_reward_monotonic"] is False


def test_compiler_rejects_nondeterministic_backend() -> None:
    plugin = _ConfigurablePlugin(non_deterministic_world=True)
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11, 22), difficulties=(1,)))
    assert rep.certified is False
    s4 = next(s for s in rep.stages if s.stage_id == "stage_4_grader_determinism")
    assert s4.passed is False
    assert s4.checks["cross_seed_forward_reverse_determinism"] is False


def test_compiler_and_quality_gate_reject_step_budget_mismatch() -> None:
    # WorldSpec.max_steps=5, TaskSpec.max_steps=10 -> silent truncation mismatch!
    plugin = _ConfigurablePlugin(world_max_steps=5, task_max_steps=10)
    rep = compile_environment(plugin, config=CompilerConfig(seeds=(11,), difficulties=(1,)))
    assert rep.certified is False
    s1 = next(s for s in rep.stages if s.stage_id == "stage_1_schema_spec")
    assert s1.passed is False
    assert s1.checks["step_budget_invariants"] is False

    qg_rep = QualityGate(QualityGateConfig(oracle_seeds=(11, 22))).evaluate(plugin, difficulty=1)
    assert qg_rep.admitted is False


def test_static_audit_catches_trivial_check_and_non_finite_reward() -> None:
    trivial_src = """
def _check_nonempty(ctx):
    return len(str(ctx.final_state)) > 0
"""
    findings_t = audit_verifier_source(trivial_src)
    assert any(f.rule_id == "TRIVIAL_CHECK" and f.severity == "error" for f in findings_t)

    nan_src = """
def verify(ctx):
    return float("nan")
"""
    findings_n = audit_verifier_source(nan_src)
    assert any(f.rule_id == "NON_FINITE_REWARD" and f.severity == "error" for f in findings_n)

    swallow_src = """
def verify(ctx):
    try:
        return ctx.final_state["x"] == 1
    except Exception:
        return True
"""
    findings_s = audit_verifier_source(swallow_src)
    assert any(f.rule_id == "EXCEPTION_SWALLOWING" and f.severity == "error" for f in findings_s)
