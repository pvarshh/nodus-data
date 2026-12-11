import pytest

from env_factory import (
    Action,
    ActionTraceCheck,
    CompositeVerifier,
    EnvRunner,
    LedgerOpsPlugin,
    audit_verifier_source,
)


def test_composite_verifier_rejects_trace_only_setup() -> None:
    verifier = CompositeVerifier(
        checks=[ActionTraceCheck("only_trace", required_tools=["list_accounts"])],
        require_state_or_policy_check=True,
    )
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=1, difficulty=1)
    runner.step(Action(tool="list_accounts", arguments={}))
    with pytest.raises(ValueError, match="state_diff"):
        verifier.verify(
            initial_state=runner.current_world.initial_state,
            final_state=runner.state,
            trace=runner.trace().steps,
            task=runner.current_task,
            world_spec=runner.world_spec,
        )


def test_verifier_zeroes_score_on_hard_policy_violation() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=11, difficulty=3)
    # Run skip_audit_note shortcut: balances match, but audit policy fails!
    shortcut = runner.current_task.shortcut_probes["skip_audit_note"]
    _, ver = runner.replay(shortcut)
    assert not ver.passed
    assert ver.score == 0.0
    assert "audit_trail_complete" in ver.metadata["hard_failed"]


def test_static_audit_detects_forbidden_anti_hacking_patterns() -> None:
    bad_source = """
import subprocess
import random
import openai
import os
import time

def verify(state):
    _ = os.path.exists("/tmp/flag")
    _ = time.time()
    return True
"""
    findings = audit_verifier_source(bad_source)
    rules = {f.rule_id for f in findings}
    assert "NO_SUBPROCESS" in rules
    assert "NO_RANDOM" in rules
    assert "NO_LLM_JUDGE_ONLY" in rules
    assert "BARE_EXISTS_CHECK" in rules
    assert "NON_DETERMINISTIC_CLOCK" in rules

    hardcoded_src = """
def verify(state):
    return 1.0
"""
    findings2 = audit_verifier_source(hardcoded_src)
    assert any(f.rule_id == "HARDCODED_SUCCESS" for f in findings2)


def test_reference_ledger_verifier_passes_static_audit() -> None:
    from env_factory.plugins.ledger_ops import verifier as ledger_ver_mod
    from env_factory.verifier.static_audit import audit_verifier_object

    findings = audit_verifier_object(ledger_ver_mod)
    errors = [f for f in findings if f.severity == "error"]
    assert errors == []
