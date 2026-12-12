import json
from pathlib import Path

from fastapi.testclient import TestClient

from env_factory import (
    Action,
    EnvRunner,
    GRPOBatchExporter,
    GymnasiumEnvAdapter,
    LedgerOpsPlugin,
    MCPToolBridge,
    PrimeVerifiersAdapter,
    SkyRLTextEnvAdapter,
    create_openenv_app,
    export_harbor_bundle,
)
from env_factory.adapters.trainers import parse_text_action
from env_factory.quality_gate.probes import NoOpAgent, OracleAgent


def test_gymnasium_adapter_full_episode() -> None:
    env = GymnasiumEnvAdapter(LedgerOpsPlugin(), default_difficulty=2)
    obs, info = env.reset(seed=15, options={"difficulty": 2})
    assert info["domain"] == "ledger_ops"
    assert obs["step_index"] == 0

    total_reward = 0.0
    terminated = False
    for act in env.runner.current_task.oracle_actions:
        obs, reward, terminated, truncated, step_info = env.step(act.model_dump())
        total_reward += reward
        assert not truncated
    assert terminated is True
    assert total_reward == 1.0
    assert "ledger_ops" in env.render()


def test_mcp_tool_bridge_and_openenv_fastapi_server() -> None:
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=21, difficulty=2)
    bridge = MCPToolBridge(runner)

    tools_res = bridge.list_tools()
    tool_names = {t.name for t in tools_res.tools}
    assert {"list_accounts", "unfreeze_account", "execute_transfer", "record_audit_note", "submit"} <= tool_names

    for act in runner.current_task.oracle_actions:
        res = bridge.call_tool(act.tool, act.arguments)
        assert not res.is_error and res.structured_content is not None
    assert runner.verify().passed

    # Exercise OpenEnv-compatible HTTP/FastAPI server end to end.
    app = create_openenv_app(plugin)
    client = TestClient(app)

    spec_resp = client.get("/spec")
    assert spec_resp.status_code == 200
    assert spec_resp.json()["domain"] == "ledger_ops"

    reset_resp = client.post("/reset", json={"seed": 33, "difficulty": 1})
    assert reset_resp.status_code == 200

    mcp_tools_resp = client.get("/mcp/tools")
    assert mcp_tools_resp.status_code == 200
    assert len(mcp_tools_resp.json()["tools"]) == 6  # 5 tools + submit

    # Replay oracle via HTTP /step.
    ref_runner = EnvRunner(plugin)
    ref_runner.reset(33, difficulty=1)
    for act in ref_runner.current_task.oracle_actions:
        step_resp = client.post("/step", json=act.model_dump())
        assert step_resp.status_code == 200

    ver_resp = client.post("/verify")
    assert ver_resp.status_code == 200
    assert ver_resp.json()["passed"] is True
    assert ver_resp.json()["score"] == 1.0


def test_skyrl_prime_verifiers_and_grpo_batch_adapters() -> None:
    plugin = LedgerOpsPlugin()

    # SkyRL BaseTextEnv adapter.
    sky = SkyRLTextEnvAdapter(plugin)
    msgs, meta = sky.init(seed=5, difficulty=1)
    assert len(msgs) == 2
    assert meta["seed"] == 5

    ref = EnvRunner(plugin)
    ref.reset(5, difficulty=1)
    last_out = {}
    for act in ref.current_task.oracle_actions:
        text_call = f"<tool_call>{json.dumps(act.model_dump())}</tool_call>"
        last_out = sky.step(text_call)
    assert last_out["done"] is True
    assert last_out["reward"] == 1.0
    assert sky.get_metrics()["passed"] == 1.0
    sky.close()

    # Prime Verifiers Taskset + Rubric adapter.
    pv = PrimeVerifiersAdapter(plugin)
    rows = pv.export_taskset_rows(seeds=[1, 2, 3], difficulty=2)
    assert len(rows) == 3
    assert rows[0]["domain"] == "ledger_ops"
    r_run = EnvRunner(plugin)
    r_run.reset(1, difficulty=2)
    OracleAgent().run_episode(r_run)
    scalar_reward, metrics = pv.rubric_score(r_run)
    assert scalar_reward == 1.0
    assert metrics["passed"] == 1.0

    # veRL / TRL GRPO batch exporter (mixed pass/fail group -> non-zero advantage variance!).
    traces = []
    for agent in [OracleAgent(), NoOpAgent(), NoOpAgent(), NoOpAgent()]:
        tr_runner = EnvRunner(plugin)
        tr_runner.reset(9, difficulty=3)
        traces.append(agent.run_episode(tr_runner))

    group = GRPOBatchExporter.build_grpo_group(traces)
    assert group["group_size"] == 4
    assert group["mean_reward"] == 0.25
    assert group["has_grpo_signal"] is True
    assert group["samples"][0]["advantage"] > 0.0
    assert group["samples"][1]["advantage"] < 0.0


def test_grpo_trace_to_messages_round_trips_through_skyrl_parse_text_action_with_zero_information_loss() -> None:
    """L3: GRPOBatchExporter.trace_to_messages() must emit a prompt an actual SkyRL-style
    text-in/text-out training loop can replay through parse_text_action() with no information
    loss, not just a format that happens to look plausible. Drive a full oracle episode, export
    it to a training-format message list, re-parse every assistant turn's tool/arguments/
    is_terminal/thought back out with parse_text_action(), and assert each replayed Action is
    byte-for-byte identical to the one that actually produced the trace (H6 + L3)."""
    plugin = LedgerOpsPlugin()
    runner = EnvRunner(plugin)
    runner.reset(seed=11, difficulty=3)
    oracle_actions = list(runner.current_task.oracle_actions)
    for act in oracle_actions:
        runner.step(act)
    assert runner.is_done
    trace = runner.trace()
    assert trace.verification is not None and trace.verification.passed

    messages = GRPOBatchExporter.trace_to_messages(trace)

    # The system message must carry the plugin's real tool JSON schemas (H6), not a stub.
    assert messages[0]["role"] == "system"
    tool_schema_payload = json.loads(messages[0]["content"].removeprefix("Available tools: "))
    assert {t["name"] for t in tool_schema_payload} == {t.name for t in trace.tools}

    # The first user turn must carry the exact pre-step-0 visible_state (H6), not just the
    # bare instruction string.
    assert messages[1]["role"] == "user"
    first_turn = json.loads(messages[1]["content"])
    assert first_turn["instruction"] == trace.instruction
    assert first_turn["visible_state"] == trace.initial_visible_state

    # Every assistant turn round-trips through parse_text_action() back into the identical
    # Action that was actually executed against the live runner, including `thought`.
    assistant_contents = [m["content"] for m in messages if m["role"] == "assistant"]
    assert len(assistant_contents) == len(oracle_actions)
    for original_action, assistant_text in zip(oracle_actions, assistant_contents, strict=True):
        replayed = parse_text_action(assistant_text)
        assert replayed.tool == original_action.tool
        assert replayed.arguments == original_action.arguments
        assert replayed.is_terminal == original_action.is_terminal
        assert replayed.thought == original_action.thought

    # Every tool-response turn carries the real post-step visible_state and tool_result/error
    # the live episode actually produced (H6), not just a stripped-down summary.
    tool_contents = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    assert len(tool_contents) == len(trace.steps)
    for step, tool_turn in zip(trace.steps, tool_contents, strict=True):
        assert tool_turn["visible_state"] == step.observation.visible_state
        assert tool_turn["tool_result"] == step.observation.tool_result
        assert tool_turn["error"] == step.tool_error

    # A completely fresh runner replaying only the re-parsed actions reaches the identical
    # verified, passing terminal state the original trace did -- proving the export/re-parse
    # cycle lost nothing a trainer needs to reconstruct and reward the rollout.
    replayed_runner = EnvRunner(plugin)
    replayed_runner.reset(seed=11, difficulty=3)
    replayed_actions = [parse_text_action(c) for c in assistant_contents]
    _, replay_ver = replayed_runner.replay(replayed_actions)
    assert replay_ver.passed and replay_ver.score == trace.verification.score


def test_harbor_bundle_export_and_verify(tmp_path: Path) -> None:
    plugin = LedgerOpsPlugin()
    bundle_dir = export_harbor_bundle(plugin, tmp_path, seed=77, difficulty=2)
    assert (bundle_dir / "task.toml").exists()
    assert (bundle_dir / "instruction.md").exists()
    assert (bundle_dir / "environment" / "initial_state.json").exists()
    assert (bundle_dir / "solution" / "oracle.json").exists()
    assert (bundle_dir / "tests" / "verify.py").exists()

    # Execute exported oracle on runner and verify final state against exported expected patch.
    oracle_raw = json.loads((bundle_dir / "solution" / "oracle.json").read_text())
    runner = EnvRunner(plugin)
    runner.reset(77, difficulty=2)
    _, ver = runner.replay([Action.model_validate(a) for a in oracle_raw])
    assert ver.passed

    expected_patch = json.loads((bundle_dir / "tests" / "expected_state_patch.json").read_text())
    final_state = runner.state
    for dotted, expected_val in expected_patch.items():
        cur = final_state
        for part in dotted.split("."):
            cur = cur[part]
        assert cur == expected_val
