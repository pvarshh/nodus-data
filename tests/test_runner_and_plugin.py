import pytest

from env_factory import Action, EnvRunner, LedgerOpsPlugin, PluginRegistry


def test_plugin_registry_register_and_lookup() -> None:
    reg = PluginRegistry()
    reg.register(LedgerOpsPlugin())
    assert reg.list_domains() == ["ledger_ops"]
    assert reg.get("ledger_ops").world_spec().domain == "ledger_ops"
    with pytest.raises(ValueError):
        reg.register(LedgerOpsPlugin())
    with pytest.raises(KeyError):
        reg.get("missing_domain")


def test_runner_oracle_succeeds_across_all_difficulty_levels() -> None:
    plugin = LedgerOpsPlugin()
    for difficulty in range(1, 6):
        runner = EnvRunner(plugin)
        obs = runner.reset(seed=42, difficulty=difficulty)
        assert obs.step_index == 0
        assert not obs.done
        _, ver = runner.replay(runner.current_task.oracle_actions)
        assert ver.passed, f"Oracle failed at difficulty {difficulty}: {ver.summary}"
        assert ver.score == 1.0
        assert ver.deterministic is True
        assert ver.state_hash_before != ver.state_hash_after


def test_runner_snapshot_and_restore_branching() -> None:
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=7, difficulty=3)
    oracle = runner.current_task.oracle_actions

    # Execute first two actions, then snapshot.
    runner.step(oracle[0])
    runner.step(oracle[1])
    snap = runner.snapshot()
    assert snap.step_index == 2

    # Branch A: take an invalid action and submit -> fails.
    runner.step(Action(tool="unknown_tool", arguments={}))
    runner.step(Action(tool="submit", is_terminal=True))
    assert not runner.verify().passed

    # Restore snapshot and execute remaining oracle actions -> passes.
    restored_obs = runner.restore(snap)
    assert restored_obs.step_index == 2
    assert not runner.is_done
    _, ver = runner.replay(oracle[2:])
    assert ver.passed
    assert ver.score == 1.0


def test_runner_validates_tool_json_schema() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=1, difficulty=1)
    res = runner.step(Action(tool="execute_transfer", arguments={"transfer_id": "tx_bad"}))
    assert res.observation.error is not None
    assert "Invalid arguments" in res.observation.error
    assert res.reward == 0.0
