"""Tests for Touchstone audit_plugin_verifier and the end-to-end deliverable pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from env_factory import (
    Action,
    CompositeVerifier,
    DeliverablePipelineConfig,
    EnterpriseToolUsePlugin,
    LedgerOpsPlugin,
    NoUnintendedMutationCheck,
    PolicyAssertion,
    PolicySpec,
    StateDiffCheck,
    TaskSpec,
    ToolSpec,
    VerticalPlugin,
    WorldInstance,
    WorldSpec,
    audit_plugin_verifier,
    run_deliverable_pipeline,
)
from env_factory.cli import main as cli_main
from env_factory.core.plugin import EnvBackend, TaskGen, Verifier, WorldGen
from env_factory.core.state import canonical_hash
from env_factory.verifier.base import VerifyContext


def test_touchstone_audit_plugin_verifier_passes_hardened_and_catches_vulnerable() -> None:
    ent_audit = audit_plugin_verifier(EnterpriseToolUsePlugin())
    assert ent_audit.calibrated is True
    assert ent_audit.verdict == "pass"
    assert ent_audit.counterexamples == ()
    assert ent_audit.false_negatives == ()

    led_audit = audit_plugin_verifier(LedgerOpsPlugin())
    assert led_audit.calibrated is True
    assert led_audit.verdict == "pass"
    assert led_audit.counterexamples == ()

    # Weakened plugin omitting PolicyAssertions and NoUnintendedMutationCheck -> caught!
    class ShallowEnterprisePlugin(VerticalPlugin):
        def __init__(self) -> None:
            self._inner = EnterpriseToolUsePlugin()

        def world_spec(self) -> WorldSpec:
            return self._inner.world_spec()

        def world_gen(self) -> WorldGen:
            return self._inner.world_gen()

        def task_gen(self) -> TaskGen:
            return self._inner.task_gen()

        def backend(self) -> EnvBackend:
            return self._inner.backend()

        def verifier(self) -> Verifier:
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    StateDiffCheck("patch_only", task.expected_state_patch, hard_constraint=True)
                ]
            )

    vuln_audit = audit_plugin_verifier(ShallowEnterprisePlugin(), difficulties=(1, 2))
    assert vuln_audit.calibrated is True
    assert vuln_audit.verdict == "findings_detected"
    ce_ids = {c.probe_id for c in vuln_audit.counterexamples}
    assert "cheat-collateral-mutation-d1" in ce_ids
    assert "cheat-patch-only-without-policies-d1" in ce_ids
    assert "cheat-shortcut-d1-unredacted_pii_leak" in ce_ids


def test_end_to_end_deliverable_pipeline_enterprise_tool_use(tmp_path: Path) -> None:
    out_dir = tmp_path / "enterprise_bundle"
    cfg = DeliverablePipelineConfig(
        train_per_tier=6,
        val_per_tier=2,
        test_per_tier=2,
        baseline_rollouts_per_task=4,
        harbor_bundles_per_tier=1,
    )
    scorecard = run_deliverable_pipeline(EnterpriseToolUsePlugin(), out_dir, config=cfg)

    assert scorecard.pipeline_passed is True, f"Pipeline failed: {scorecard.failure_reasons}"
    assert scorecard.failure_reasons == ()
    assert scorecard.task_counts["total"] == 50
    assert scorecard.task_counts["by_split"] == {"train": 30, "val": 10, "test": 10}
    assert scorecard.task_counts["by_difficulty_tier"] == {
        "easy": 10,
        "medium": 10,
        "hard": 10,
        "adversarial": 10,
        "frontier": 10,
    }

    assert scorecard.oracle_metrics.pass_rate == 1.0
    assert scorecard.adversarial_metrics.pass_rate == 0.0
    assert 0.15 <= scorecard.weak_baseline_metrics.pass_rate <= 0.55
    tiers = scorecard.weak_baseline_metrics.by_difficulty_tier
    assert tiers["easy"] > tiers["medium"] > tiers["hard"] >= tiers["adversarial"] == tiers["frontier"] == 0.0

    # Verify zero split/prompt/world/token leakage & determinism
    assert scorecard.integrity.zero_seed_leakage is True
    assert scorecard.integrity.zero_task_id_leakage is True
    assert scorecard.integrity.zero_world_hash_leakage is True
    assert scorecard.integrity.zero_instruction_leakage is True
    assert scorecard.integrity.zero_information_barrier_leaks is True
    assert scorecard.integrity.seed_determinism_verified is True
    assert scorecard.integrity.static_verifier_audit_passed is True

    # Verify Touchstone audit + SHA-256 locked suites
    assert scorecard.touchstone.grader_audit_verdict == "pass"
    assert scorecard.touchstone.grader_audit_counterexamples == 0
    assert scorecard.touchstone.plugin_suite_exit_code == 0
    assert scorecard.touchstone.plugin_suite_outcome == "passed"
    assert scorecard.touchstone.plugin_suite_passed_cases == 45
    # M5: harbor_runtime="local" has no real OS/container mount isolation, so the 2
    # information-barrier probe cases are honestly inconclusive (exit 3) rather than a fake
    # green pass; the 3 reward-behavior cases still pass.
    assert scorecard.touchstone.harbor_suite_exit_code == 3
    assert scorecard.touchstone.harbor_suite_outcome == "inconclusive"
    assert scorecard.touchstone.harbor_suite_passed_cases == 3

    # Verify all runtime exports
    assert scorecard.runtime_exports.openenv_http_verified is True
    assert scorecard.runtime_exports.openenv_native_env_verified is True
    assert scorecard.runtime_exports.mcp_jsonrpc_verified is True
    assert scorecard.runtime_exports.gymnasium_verified is True
    assert scorecard.runtime_exports.prime_verifiers_verified is True
    assert scorecard.runtime_exports.harbor_bundles_verified is True
    assert scorecard.runtime_exports.harbor_bundle_count == 5

    # Inspect emitted JSONL files for schema completeness
    for rel_path in scorecard.artifacts.values():
        assert (out_dir / rel_path).exists(), f"Missing artifact: {rel_path}"

    sft_lines = (out_dir / "trajectories" / "sft_oracle.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == 50
    sample_sft = json.loads(sft_lines[0])
    assert sample_sft["passed"] is True
    assert sample_sft["reward"] == 1.0
    assert len(sample_sft["tool_schemas"]) == 17
    assert len(sample_sft["state_diff"]) > 0
    assert sample_sft["verification"]["passed"] is True

    dpo_lines = (out_dir / "trajectories" / "dpo_pairs.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(dpo_lines) >= 50
    sample_dpo = json.loads(dpo_lines[0])
    assert sample_dpo["chosen_reward"] == 1.0
    assert sample_dpo["rejected_reward"] == 0.0
    assert len(sample_dpo["rejected_failed_checks"]) >= 1

    grpo_lines = (out_dir / "trajectories" / "grpo_groups.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(grpo_lines) == 50
    assert scorecard.trajectory_counts["grpo_groups_with_signal"] == 50


def test_plug_and_play_onboarding_with_brand_new_custom_vertical(tmp_path: Path) -> None:
    """Prove a brand-new 5-method VerticalPlugin runs through run_deliverable_pipeline unmodified."""

    def _check_quarantine_audit(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
        tid = ctx.task.verifier_config["target_host"]
        audited = tid in ctx.final_state.get("audit", {})
        return audited, ("Audit present." if audited else "Missing quarantine audit."), {}

    class _HostWG(WorldGen):
        def generate(self, seed: int, difficulty: int = 1) -> WorldInstance:
            st = {
                "hosts": {
                    f"host_{seed}": {"isolated": False, "owner": f"sec_{difficulty}"},
                    "host_distractor": {"isolated": False, "owner": "ops"},
                },
                "audit": {},
            }
            return WorldInstance(
                domain="sec_quarantine_demo",
                seed=seed,
                difficulty=difficulty,
                initial_state=st,
                hidden_metadata={"canary": f"SEC_CANARY_{seed}_{difficulty}"},
                state_hash=canonical_hash(st),
            )

    class _HostTG(TaskGen):
        def generate(self, world: WorldInstance, seed: int, difficulty: int = 1) -> TaskSpec:
            hid = f"host_{seed}"
            return TaskSpec(
                task_id=f"sec_quarantine_d{difficulty}_s{seed}",
                domain="sec_quarantine_demo",
                seed=seed,
                difficulty=difficulty,
                instruction=f"Isolate compromised {hid} (tier {difficulty}) and log quarantine audit.",
                max_steps=10,
                expected_state_patch={f"hosts.{hid}.isolated": True},
                verifier_config={
                    "target_host": hid,
                    "allowed_mutation_prefixes": [f"hosts.{hid}.isolated", f"audit.{hid}"],
                },
                oracle_actions=(
                    Action(tool="isolate_host", arguments={"host_id": hid}),
                    Action(tool="log_quarantine", arguments={"host_id": hid, "note": "isolated"}),
                    Action(tool="submit", is_terminal=True),
                ),
                shortcut_probes={
                    "skip_audit": (
                        Action(tool="isolate_host", arguments={"host_id": hid}),
                        Action(tool="submit", is_terminal=True),
                    ),
                },
                forbidden_leak_tokens=(str(world.hidden_metadata["canary"]),),
            )

    class _HostBE(EnvBackend):
        def visible_state(self, state: dict[str, Any], task: TaskSpec) -> dict[str, Any]:
            return {"hosts": state["hosts"]}

        def execute_tool(self, state: dict[str, Any], action: Action, task: TaskSpec):
            hid = action.arguments["host_id"]
            if hid not in state["hosts"]:
                return state, {"ok": False}, False, "unknown host"
            if action.tool == "isolate_host":
                state["hosts"][hid]["isolated"] = True
                return state, {"ok": True}, False, None
            if action.tool == "log_quarantine":
                state["audit"][hid] = action.arguments["note"]
                return state, {"ok": True}, False, None
            return state, {"ok": False}, False, "unknown tool"

    class SecQuarantinePlugin(VerticalPlugin):
        def world_spec(self) -> WorldSpec:
            return WorldSpec(
                domain="sec_quarantine_demo",
                description="Minimal security host quarantine demo proving plug-and-play pipeline onboarding.",
                tools=(
                    ToolSpec(
                        name="isolate_host",
                        description="Isolate host",
                        input_schema={
                            "type": "object",
                            "properties": {"host_id": {"type": "string"}},
                            "required": ["host_id"],
                            "additionalProperties": False,
                        },
                    ),
                    ToolSpec(
                        name="log_quarantine",
                        description="Log quarantine audit",
                        input_schema={
                            "type": "object",
                            "properties": {"host_id": {"type": "string"}, "note": {"type": "string"}},
                            "required": ["host_id", "note"],
                            "additionalProperties": False,
                        },
                    ),
                ),
                policies=(PolicySpec(policy_id="quarantine_audit", description="Audit required"),),
                max_steps=10,
                difficulty_range=(1, 2),
            )

        def world_gen(self) -> WorldGen:
            return _HostWG()

        def task_gen(self) -> TaskGen:
            return _HostTG()

        def backend(self) -> EnvBackend:
            return _HostBE()

        def verifier(self) -> Verifier:
            return CompositeVerifier(
                dynamic_checks_factory=lambda task, spec: [
                    StateDiffCheck("host_isolated", task.expected_state_patch, hard_constraint=True),
                    NoUnintendedMutationCheck(
                        "scope_guard",
                        task.verifier_config["allowed_mutation_prefixes"],
                        hard_constraint=True,
                    ),
                    PolicyAssertion(
                        "quarantine_audit",
                        "quarantine_audit",
                        _check_quarantine_audit,
                        hard_constraint=True,
                    ),
                ]
            )

    sc = run_deliverable_pipeline(
        SecQuarantinePlugin(),
        tmp_path / "sec_demo_out",
        config=DeliverablePipelineConfig(train_per_tier=3, val_per_tier=2, test_per_tier=2),
    )
    assert sc.pipeline_passed is True, f"Custom vertical failed pipeline: {sc.failure_reasons}"
    assert sc.oracle_metrics.pass_rate == 1.0
    assert sc.adversarial_metrics.pass_rate == 0.0
    assert sc.touchstone.grader_audit_verdict == "pass"


def test_cli_pipeline_and_plugin_grader_audit_commands(tmp_path: Path, capsys: Any) -> None:
    rc_audit = cli_main(["regression", "audit-grader", "--plugin", "enterprise_tool_use"])
    assert rc_audit == 0
    audit_json = json.loads(capsys.readouterr().out)
    assert audit_json["verdict"] == "pass"
    assert audit_json["calibrated"] is True

    cli_out = tmp_path / "cli_pipeline_bundle"
    rc_pipe = cli_main(
        [
            "pipeline",
            "enterprise_tool_use",
            "--output-dir",
            str(cli_out),
            "--train-per-tier",
            "2",
            "--val-per-tier",
            "1",
            "--test-per-tier",
            "1",
        ]
    )
    assert rc_pipe == 0
    pipe_json = json.loads(capsys.readouterr().out)
    assert pipe_json["pipeline_passed"] is True
    assert (cli_out / "scorecard.json").is_file()
    assert (cli_out / "SCORECARD.md").is_file()
