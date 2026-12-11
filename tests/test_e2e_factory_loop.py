"""End-to-end integration test proving the complete Unified Environment Factory loop."""

from env_factory import (
    CalibratedBaselinePolicy,
    DifficultyTier,
    EnvRunner,
    GRPOBatchExporter,
    LedgerOpsPlugin,
    PluginRegistry,
    QualityGate,
    QualityGateConfig,
)


def test_full_factory_loop_worldgen_to_grpo_batch() -> None:
    # 1. Register plugin in factory registry.
    registry = PluginRegistry()
    registry.register(LedgerOpsPlugin())
    plugin = registry.get("ledger_ops")

    # 2. WorldGen -> TaskGen -> EnvRunner -> Verifier across seeds.
    runner = EnvRunner(plugin)
    obs = runner.reset(seed=2026, difficulty=3)
    assert "ledger_ops" == runner.world_spec.domain
    assert "tx_2026_1" in obs.message

    _, ver = runner.replay(runner.current_task.oracle_actions)
    assert ver.passed
    assert ver.score == 1.0

    # 3. QualityGate admission (L1-L5, oracle solvability, anti-hacking, pass@k calibration).
    baseline = CalibratedBaselinePolicy(difficulty_pass_probs={3: 0.25}, seed=42)
    gate = QualityGate(
        QualityGateConfig(
            oracle_seeds=(1, 2, 3, 4, 5),
            calibration_seeds=(51, 52, 53, 54, 55),
            rollouts_per_seed=8,
            sweet_spot_min=0.10,
            sweet_spot_max=0.40,
        )
    )
    report = gate.evaluate(plugin, difficulty=3, baseline_agent=baseline)
    assert report.admitted is True
    assert report.decision == "ADMIT"
    assert report.calibration is not None
    assert report.calibration.tier == DifficultyTier.SWEET_SPOT

    # 4. Collect K rollouts on an admitted task and export a GRPO training group with non-zero signal.
    traces = []
    for k in range(8):
        r = EnvRunner(plugin)
        r.reset(seed=51, difficulty=3)
        traces.append(baseline.run_episode(r, rollout_idx=k))

    batch = GRPOBatchExporter.build_grpo_group(traces)
    assert batch["group_size"] == 8
    assert batch["has_grpo_signal"] is True
    assert any(s["passed"] for s in batch["samples"])
    assert any(not s["passed"] for s in batch["samples"])
