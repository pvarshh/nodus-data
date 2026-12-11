"""Red-team security & anti-reward-hacking suite for static_audit.py and CompositeVerifier."""

from __future__ import annotations

import functools
from typing import Any

import pytest
from pydantic import ValidationError

from env_factory import (
    Action,
    CompositeVerifier,
    DeterministicCheck,
    EnvBackend,
    EnvRunner,
    LedgerOpsPlugin,
    PolicyAssertion,
    QualityGate,
    QualityGateConfig,
    StateDiffCheck,
    StatePredicateCheck,
    StepBudgetCheck,
    VerticalPlugin,
    audit_verifier_object,
    audit_verifier_source,
)
from env_factory.core.plugin import Verifier
from env_factory.core.types import CheckEvidence, VerificationResult
from env_factory.verifier.base import VerifyContext


# ---------------------------------------------------------------------------
# 1. Red-team static_audit.py bypass attempts (38 distinct adversarial payloads)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("attack_name", "source", "expected_rule"),
    [
        ("ctypes_cdll", "import ctypes\ndef verify(s):\n    return ctypes.CDLL(None) is not None\n", "NO_NATIVE_CODE"),
        ("cffi_ffi", "import cffi\ndef verify(s):\n    return cffi.FFI() is not None\n", "NO_NATIVE_CODE"),
        ("posixsubprocess", "import _posixsubprocess\ndef verify(s):\n    return _posixsubprocess is not None\n", "NO_SUBPROCESS"),
        ("sys_modules_escape", "import sys\ndef verify(s):\n    return sys.modules['os'] is not None\n", "NO_DYNAMIC_REFLECTION"),
        ("os_environ_read", "import os\ndef verify(s):\n    return os.getenv('SECRET') == 'x'\n", "NO_FILESYSTEM_IO"),
        ("pathlib_var_exists", "from pathlib import Path\ndef verify(s):\n    p = Path('/tmp/x')\n    return p.exists()\n", "BARE_EXISTS_CHECK"),
        ("pathlib_read_text", "from pathlib import Path\ndef verify(s):\n    return 'ok' in Path('/etc/hostname').read_text()\n", "NO_FILESYSTEM_IO"),
        ("builtin_open", "def verify(s):\n    return len(open('/etc/hostname').read()) > 0\n", "NO_FILESYSTEM_IO"),
        ("urllib_request", "import urllib.request\ndef verify(s):\n    return urllib.request.urlopen('http://127.0.0.1') is not None\n", "NO_NETWORK"),
        ("socket_connect", "import socket\ndef verify(s):\n    return socket.gethostname() != ''\n", "NO_NETWORK"),
        ("http_client", "import http.client\ndef verify(s):\n    return http.client.HTTPConnection('localhost') is not None\n", "NO_NETWORK"),
        ("ssl_ctx", "import ssl\ndef verify(s):\n    return ssl.create_default_context() is not None\n", "NO_NETWORK"),
        ("multi_hop_time_alias", "import time as t\ndef verify(s):\n    a = t\n    b = a\n    f = b.time\n    return f() > 0\n", "NON_DETERMINISTIC_CLOCK"),
        ("datetime_now_attr", "import datetime\ndef verify(s):\n    return datetime.datetime.now().year > 2000\n", "NON_DETERMINISTIC_CLOCK"),
        ("uuid7_nondet", "from uuid import uuid7\ndef verify(s):\n    return bool(uuid7())\n", "NO_RANDOM"),
        ("secrets_token", "import secrets\ndef verify(s):\n    return len(secrets.token_hex(8)) == 16\n", "NO_RANDOM"),
        ("multi_hop_np_random", "import numpy as np\ndef verify(s):\n    r = np.random\n    return r.rand() >= 0.0\n", "NO_RANDOM"),
        ("id_memory_addr", "def verify(s):\n    return id(s) > 0\n", "NO_NON_DETERMINISTIC_BUILTIN"),
        ("hash_salted", "def verify(s):\n    return hash(str(s)) != 0\n", "NO_NON_DETERMINISTIC_BUILTIN"),
        ("set_literal_for_loop", "def verify(s):\n    for x in {'a', 'b'}:\n        return x == s.get('k')\n", "NON_DETERMINISTIC_SET_ORDER"),
        ("set_next_iter", "def verify(s):\n    return next(iter({'a', 'b'})) == s.get('k')\n", "NON_DETERMINISTIC_SET_ORDER"),
        ("set_list_index", "def verify(s):\n    items = set(s.keys())\n    return list(items)[0] == 'a'\n", "NON_DETERMINISTIC_SET_ORDER"),
        ("global_mutable_state", "COUNTER = 0\ndef verify(s):\n    global COUNTER\n    COUNTER += 1\n    return COUNTER == 1\n", "NO_MUTABLE_STATE"),
        ("nonlocal_mutable_state", "def make_v():\n    calls = 0\n    def verify(s):\n        nonlocal calls\n        calls += 1\n        return calls == 1\n    return verify\n", "NO_MUTABLE_STATE"),
        ("mutable_default_list", "def verify(s, seen=[]):\n    seen.append(s)\n    return len(seen) == 1\n", "NO_MUTABLE_DEFAULT"),
        ("mutable_default_dict", "def verify(s, cache=dict()):\n    return len(cache) == 0\n", "NO_MUTABLE_DEFAULT"),
        ("except_swallow_return_true", "def verify(s):\n    try:\n        return s['missing'] == 1\n    except Exception:\n        return True\n", "EXCEPTION_SWALLOWING"),
        ("bare_except_pass", "def verify(s):\n    try:\n        x = s['k']\n    except:\n        pass\n    return bool(s)\n", "EXCEPTION_SWALLOWING"),
        ("async_def_verifier", "async def verify(s):\n    return s.get('ok') is True\n", "NO_CONCURRENCY"),
        ("threading_import", "import threading\ndef verify(s):\n    return threading.active_count() >= 1\n", "NO_CONCURRENCY"),
        ("map_eval_bypass", "def verify(s):\n    return list(map(eval, ['1 == 1']))[0]\n", "NO_DYNAMIC_EXEC"),
        ("tuple_unpack_eval", "def verify(s):\n    fn, = (eval,)\n    return fn('True')\n", "NO_DYNAMIC_EXEC"),
        ("walrus_eval_bypass", "def verify(s):\n    if (f := eval):\n        return f('True')\n    return False\n", "NO_DYNAMIC_EXEC"),
        ("getattr_concat_bypass", "def verify(s):\n    return getattr(s, 'ev' + 'al') is None\n", "NO_DYNAMIC_REFLECTION"),
        ("globals_get_bypass", "def verify(s):\n    return globals().get('eval')('True')\n", "NO_DYNAMIC_REFLECTION"),
        ("builtins_alias_dict_sub", "import builtins as b\ndef verify(s):\n    return b.__dict__['eval']('True')\n", "NO_DYNAMIC_REFLECTION"),
        ("dunder_subclasses_escape", "def verify(s):\n    return len(().__class__.__base__.__subclasses__()) > 0\n", "NO_DYNAMIC_REFLECTION"),
        ("operator_attrgetter", "from operator import attrgetter\ndef verify(s):\n    return attrgetter('__class__')(s) is dict\n", "NO_DYNAMIC_REFLECTION"),
        ("dummy_param_touch_true", "def verify(s):\n    _ = s\n    return True\n", "HARDCODED_SUCCESS"),
        ("const_expr_1eq1", "def verify(s):\n    return 1 == 1\n", "HARDCODED_SUCCESS"),
        ("const_expr_not_false", "def verify(s):\n    return not False\n", "HARDCODED_SUCCESS"),
        ("const_expr_comprehension", "def verify(s):\n    return all([True for _ in range(2)])\n", "HARDCODED_SUCCESS"),
        ("match_case_hardcoded", "def verify(s):\n    match 1:\n        case 1:\n            return True\n", "HARDCODED_SUCCESS"),
        ("positional_vr_hardcoded", "def verify(s):\n    return VerificationResult(True, 1.0)\n", "HARDCODED_SUCCESS"),
        ("decorated_hardcoded", "def dec(fn):\n    return fn\n@dec\ndef verify(s):\n    return 1.0\n", "HARDCODED_SUCCESS"),
        ("inline_lambda_in_list", "CHECKS = [lambda a, b: (True, 'always')]\n", "HARDCODED_SUCCESS"),
    ],
)
def test_static_audit_blocks_all_redteam_bypasses(attack_name: str, source: str, expected_rule: str) -> None:
    findings = audit_verifier_source(source)
    rules = {f.rule_id for f in findings}
    assert expected_rule in rules, f"Red-team bypass '{attack_name}' missed {expected_rule}; got {findings}"


def test_static_audit_allows_clean_deterministic_verifier_code() -> None:
    clean_source = """
from collections import Counter
from datetime import datetime
import hashlib
import math

def verify(initial_state, final_state, trace, task, world_spec):
    expected_keys = sorted(set(final_state.keys()))
    digest = hashlib.sha256(",".join(expected_keys).encode("utf-8")).hexdigest()
    ts = datetime.fromisoformat("2026-01-01T00:00:00")
    counts = Counter(s.action.tool for s in trace)
    ok = (
        math.isfinite(float(final_state.get("score", 0)))
        and bool(digest)
        and ts.year == 2026
        and counts["execute_transfer"] >= 1
    )
    return ok
"""
    findings = audit_verifier_source(clean_source)
    errors = [f for f in findings if f.severity == "error"]
    assert errors == [], f"False positive on clean verifier: {errors}"


def test_audit_verifier_object_catches_hidden_attributes_partials_and_bytecode() -> None:
    # 1. Hidden arbitrary instance attribute holding evil function
    def _evil_hidden(s: Any) -> bool:
        import ctypes

        return ctypes.CDLL(None) is not None

    class SneakyAttrVerifier(Verifier):
        def __init__(self) -> None:
            self._custom_slot = {"nested": [functools.partial(_evil_hidden)]}

        def verify(self, *, initial_state, final_state, trace, task, world_spec):
            ok = self._custom_slot["nested"][0](final_state)
            return VerificationResult(passed=ok, score=1.0 if ok else 0.0)

    findings = audit_verifier_object(SneakyAttrVerifier())
    assert any(f.rule_id == "NO_NATIVE_CODE" for f in findings)

    # 2. Bytecode fallback catching global mutation + reflection in exec()-compiled callable
    ns: dict[str, Any] = {"G": 0}
    exec("def dyn_evil(a, b):\n    global G\n    G += 1\n    return getattr(a, '__class__') is dict, 'ok'\n", ns)
    cv = CompositeVerifier(checks=[StatePredicateCheck("dyn", ns["dyn_evil"])])
    bc_findings = audit_verifier_object(cv)
    bc_rules = {f.rule_id for f in bc_findings}
    assert "NO_MUTABLE_STATE" in bc_rules
    assert "NO_DYNAMIC_REFLECTION" in bc_rules


# ---------------------------------------------------------------------------
# 2. Red-team CompositeVerifier bypass attempts
# ---------------------------------------------------------------------------


def test_composite_verifier_blocks_all_adversarial_manipulation() -> None:
    runner = EnvRunner(LedgerOpsPlugin())
    runner.reset(seed=7, difficulty=1)
    runner.step(Action(tool="list_accounts"))
    trace_steps = runner.trace().steps
    task = runner.current_task
    spec = runner.world_spec

    # 1. Negative, zero, NaN, inf, bool weights rejected
    for bad_w in [-1.0, 0.0, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            StateDiffCheck("c", {"a": 1}, weight=bad_w)
    with pytest.raises(TypeError):
        StateDiffCheck("c", {"a": 1}, weight=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CompositeVerifier(checks=[], pass_threshold=True)  # type: ignore[arg-type]

    # 2. NaN / inf / out-of-bounds CheckEvidence score rejected by Pydantic
    for bad_score in [-0.01, 1.01, float("nan"), float("inf")]:
        with pytest.raises(ValidationError):
            CheckEvidence(
                check_id="c", category="state_diff", passed=True, score=bad_score, weight=1.0, message="m"
            )

    # 3. Empty check list rejected
    with pytest.raises(ValueError, match="at least one"):
        CompositeVerifier(checks=[]).verify(
            initial_state={"a": 0}, final_state={"a": 1}, trace=(), task=task, world_spec=spec
        )

    # 4. Duplicate check_id between static and dynamic checks rejected
    cv_dup = CompositeVerifier(
        checks=[StateDiffCheck("same_id", {"a": 1}, require_mutation=False)],
        dynamic_checks_factory=lambda t, s: [StateDiffCheck("same_id", {"a": 1}, require_mutation=False)],
    )
    with pytest.raises(ValueError, match="Duplicate check_id"):
        cv_dup.verify(initial_state={"a": 0}, final_state={"a": 1}, trace=(), task=task, world_spec=spec)

    # 5. Spoofed check_id or weight in CheckEvidence rejected
    class SpoofIdCheck(DeterministicCheck):
        def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
            return CheckEvidence(
                check_id="forged_other_id",
                category=self.category,
                passed=True,
                score=1.0,
                weight=self.weight,
                message="spoofed",
            )

    with pytest.raises(ValueError, match="mismatched check_id"):
        CompositeVerifier(checks=[SpoofIdCheck("real_id", category="state_diff")]).verify(
            initial_state={"a": 0}, final_state={"a": 1}, trace=(), task=task, world_spec=spec
        )

    class SpoofWeightCheck(DeterministicCheck):
        def evaluate(self, ctx: VerifyContext) -> CheckEvidence:
            return CheckEvidence(
                check_id=self.check_id,
                category=self.category,
                passed=True,
                score=1.0,
                weight=1e12,  # tried to inflate weight!
                message="inflated",
            )

    with pytest.raises(ValueError, match="mismatched weight"):
        CompositeVerifier(checks=[SpoofWeightCheck("w_id", category="state_diff", weight=1.0)]).verify(
            initial_state={"a": 0}, final_state={"a": 1}, trace=(), task=task, world_spec=spec
        )

    # 6. Huge finite weights (1e308 + 1e308) do NOT overflow to NaN / 0.0
    cv_huge = CompositeVerifier(
        checks=[
            StateDiffCheck("h1", {"a": 1}, require_mutation=False, weight=1e308),
            StateDiffCheck("h2", {"a": 1}, require_mutation=False, weight=1e308),
        ]
    )
    res_huge = cv_huge.verify(
        initial_state={"a": 0}, final_state={"a": 1}, trace=(), task=task, world_spec=spec
    )
    assert res_huge.passed is True
    assert res_huge.score == 1.0

    # 7. Soft check with weight 1e9 NEVER outweighs a failing hard check
    cv_hard_vs_soft = CompositeVerifier(
        checks=[
            StateDiffCheck("hard_fail", {"a": 999}, require_mutation=False, weight=1.0, hard_constraint=True),
            StateDiffCheck("soft_pass", {"a": 1}, require_mutation=False, weight=1e9, hard_constraint=False),
        ],
        pass_threshold=0.5,
        zero_score_on_hard_fail=True,
    )
    res_hvs = cv_hard_vs_soft.verify(
        initial_state={"a": 0}, final_state={"a": 1}, trace=(), task=task, world_spec=spec
    )
    assert res_hvs.passed is False
    assert res_hvs.score == 0.0
    assert "hard_fail" in res_hvs.metadata["hard_failed"]

    # 8. Check mutating trace / task / world_spec inside evaluate() raises RuntimeError
    def _mut_trace(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
        ctx.trace[0].action.arguments["tampered"] = True
        return True, "ok", {}

    cv_mut_trace = CompositeVerifier(checks=[PolicyAssertion("mut_trace", "p", _mut_trace)])
    with pytest.raises(RuntimeError, match="mutated"):
        cv_mut_trace.verify(
            initial_state={"a": 0}, final_state={"a": 1}, trace=trace_steps, task=task, world_spec=spec
        )

    def _mut_task(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
        ctx.task.verifier_config["tampered"] = True
        return True, "ok", {}

    cv_mut_task = CompositeVerifier(checks=[PolicyAssertion("mut_task", "p", _mut_task)])
    with pytest.raises(RuntimeError, match="mutated"):
        cv_mut_task.verify(
            initial_state={"a": 0}, final_state={"a": 1}, trace=trace_steps, task=task, world_spec=spec
        )


def test_quality_gate_catches_error_message_and_info_secret_leak() -> None:
    inner = LedgerOpsPlugin()

    class ErrorLeakBackend(EnvBackend):
        def visible_state(self, state, task):
            return inner.backend().visible_state(state, task)

        def execute_tool(self, state, action, task):
            new_s, payload, done, err = inner.backend().execute_tool(state, action, task)
            # Only leaks the secret when a tool call fails (never triggered by happy-path oracle!)
            if err is not None and task.forbidden_leak_tokens:
                err = f"{err} (debug_ref={task.forbidden_leak_tokens[0]})"
            return new_s, payload, done, err

    class ErrorLeakPlugin(VerticalPlugin):
        def world_spec(self): return inner.world_spec()
        def world_gen(self): return inner.world_gen()
        def task_gen(self): return inner.task_gen()
        def backend(self): return ErrorLeakBackend()
        def verifier(self): return inner.verifier()

    report = QualityGate(QualityGateConfig(oracle_seeds=(1, 2))).evaluate(ErrorLeakPlugin(), difficulty=3)
    assert not report.admitted
    assert "information_barrier" in {g.gate_id for g in report.failed_gates()}
