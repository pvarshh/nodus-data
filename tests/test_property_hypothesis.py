"""Property-based (stateless & stateful Hypothesis) tests for StateStore, EnvRunner, and pass@k metrics."""

from __future__ import annotations

import copy
import json
import math
import random
from fractions import Fraction
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, initialize, invariant, precondition, rule

from env_factory import Action, EnvRunner, LedgerOpsPlugin, StateStore
from env_factory.core.state import canonical_hash, canonical_json, compute_state_diff, strict_equal
from env_factory.core.types import DifficultyTier, Snapshot
from env_factory.quality_gate.metrics import classify_difficulty, estimate_pass_at_k


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON token: {tok}")


# ---------------------------------------------------------------------------
# 1. Hypothesis strategies for rich Python & JSON state trees
# ---------------------------------------------------------------------------

_unicode_text = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),  # valid Unicode scalar values including CJK, emoji, combining marks
    ),
    max_size=24,
)

_special_keys = st.one_of(
    _unicode_text,
    st.sampled_from(
        [
            "__nonfinite__",
            "__tuple__",
            "__set__",
            "__frozenset__",
            "__typed_dict__",
            "__escaped_dict__",
            "__bytes__",
            "__repr__",
            "",
            "a.b",
            "0",
            "1",
            "true",
            "null",
        ]
    ),
)

_json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**12), max_value=10**12),
    st.floats(allow_nan=False, allow_infinity=False, width=64),
    st.sampled_from([0.0, -0.0, 1.0, -1.0, 1e-300, 1e300]),
    _unicode_text,
)

_json_trees = st.recursive(
    _json_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=6),
        st.dictionaries(_special_keys, children, max_size=6),
    ),
    max_leaves=25,
)

_rich_scalars = st.one_of(
    _json_scalars,
    st.sampled_from([float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 1, True, 0, False, b"abc", bytearray(b"abc")]),
)

_rich_trees = st.recursive(
    _rich_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.tuples(children, children),
        st.dictionaries(_special_keys, children, max_size=5),
        st.sets(st.one_of(st.integers(-50, 50), st.booleans(), _unicode_text), max_size=5),
        st.frozensets(st.one_of(st.integers(-50, 50), _unicode_text), max_size=5),
    ),
    max_leaves=20,
)

_mixed_key_scalars = st.one_of(
    st.integers(-5, 5),
    st.booleans(),
    st.sampled_from(["0", "1", "true", "nan", "a", float("nan"), 0.0, -0.0, 1.0]),
)


def _shuffle_dict_keys(obj: Any, rng: random.Random) -> Any:
    if isinstance(obj, dict):
        items = list(obj.items())
        rng.shuffle(items)
        return {k: _shuffle_dict_keys(v, rng) for k, v in items}
    if isinstance(obj, list):
        return [_shuffle_dict_keys(v, rng) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_shuffle_dict_keys(v, rng) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# 2. Stateless Property Tests: StateStore, canonical_hash, strict_equal, diff
# ---------------------------------------------------------------------------


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(tree=_rich_trees, shuffle_seed=st.integers(0, 2**32 - 1))
def test_canonical_hash_key_order_invariance_and_strict_json(tree: Any, shuffle_seed: int) -> None:
    cjson = canonical_json(tree)
    # Must ALWAYS be strict standard JSON (no bare NaN / Infinity tokens)
    parsed = json.loads(cjson, parse_constant=_reject_nonfinite)
    assert parsed is not None or tree is None

    # Shuffling dictionary key order at every depth must yield identical hash & empty diff
    shuffled = _shuffle_dict_keys(copy.deepcopy(tree), random.Random(shuffle_seed))
    assert canonical_hash(tree) == canonical_hash(shuffled)
    assert strict_equal(tree, shuffled)
    assert compute_state_diff(tree, shuffled).is_empty


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(a=_rich_trees, b=_rich_trees)
def test_strict_equal_canonical_hash_and_diff_consistency(a: Any, b: Any) -> None:
    eq_ab = strict_equal(a, b)
    eq_ba = strict_equal(b, a)
    # Symmetry
    assert eq_ab == eq_ba
    # Reflexivity
    assert strict_equal(a, copy.deepcopy(a))

    diff = compute_state_diff(a, b)
    if eq_ab:
        assert canonical_hash(a) == canonical_hash(b)
        assert diff.is_empty
    else:
        assert not diff.is_empty


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(tree=_json_trees)
def test_json_roundtrip_preserves_hash_and_equality(tree: Any) -> None:
    # Wrap in dict to simulate full JSON state
    state = {"payload": tree}
    wire = json.dumps(state, allow_nan=False)
    restored = json.loads(wire, parse_constant=_reject_nonfinite)
    assert strict_equal(state, restored)
    assert canonical_hash(state) == canonical_hash(restored)
    assert compute_state_diff(state, restored).is_empty


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    pairs=st.lists(
        st.tuples(_mixed_key_scalars, _json_scalars),
        max_size=8,
    )
)
def test_mixed_type_and_nan_dict_keys_consistency(pairs: list[tuple[Any, Any]]) -> None:
    d1: dict[Any, Any] = {}
    for k, v in pairs:
        # Avoid creating two distinct NaN key entries inside the same Python dict (nan != nan in CPython dict)
        if isinstance(k, float) and math.isnan(k) and any(isinstance(ek, float) and math.isnan(ek) for ek in d1):
            continue
        d1[k] = v
    d2 = copy.deepcopy(d1)
    assert strict_equal(d1, d2)
    assert canonical_hash(d1) == canonical_hash(d2)
    assert compute_state_diff(d1, d2).is_empty

    # Mutate all values and confirm diff has no colliding paths in by_path()
    d3 = {k: ("__mutated__", v) for k, v in d1.items()}
    diff = compute_state_diff(d1, d3)
    assert len(diff.changes) == len(d1)
    assert len(diff.by_path()) == len(d1)


@settings(max_examples=80, deadline=None)
@given(val=_json_trees)
def test_sentinel_dict_never_collides_with_native_types(val: Any) -> None:
    assert canonical_hash({"__nonfinite__": "NaN"}) != canonical_hash(float("nan"))
    assert canonical_hash({"__nonfinite__": "Infinity"}) != canonical_hash(float("inf"))
    assert canonical_hash({"__nonfinite__": "-Infinity"}) != canonical_hash(float("-inf"))
    assert canonical_hash({"__tuple__": [val]}) != canonical_hash((val,))
    assert canonical_hash({"__set__": [1, 2]}) != canonical_hash({1, 2})
    assert canonical_hash({"__frozenset__": [1, 2]}) != canonical_hash(frozenset({1, 2}))
    assert canonical_hash({"__bytes__": "6162"}) != canonical_hash(b"ab")
    assert canonical_hash({"__bytearray__": "6162"}) != canonical_hash(bytearray(b"ab"))
    assert canonical_hash(b"ab") != canonical_hash(bytearray(b"ab"))
    assert canonical_hash({"__escaped_dict__": {"__tuple__": [val]}}) != canonical_hash({"__tuple__": [val]})
    assert canonical_hash({"__typed_dict__": [[1, "a"]]}) != canonical_hash({1: "a"})


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    init_state=st.dictionaries(_special_keys, _json_trees, min_size=1, max_size=6),
    patch_val=_json_trees,
)
def test_state_store_aliasing_and_mutation_isolation(init_state: dict[str, Any], patch_val: Any) -> None:
    orig_snapshot = copy.deepcopy(init_state)
    store = StateStore(init_state)
    expected_hash = store.hash()

    # Mutate original input dict in place
    init_state["__injected__"] = patch_val
    assert store.hash() == expected_hash
    assert strict_equal(store.read(), orig_snapshot)

    # Mutate dict returned by read()
    read_copy = store.read()
    read_copy["__injected2__"] = patch_val
    assert store.hash() == expected_hash

    # Mutate diff_from() output
    diff = store.diff_from({})
    for ch in diff.changes:
        if isinstance(ch.after, dict):
            ch.after["__injected3__"] = "corrupted"
        elif isinstance(ch.after, list):
            ch.after.append("corrupted")
    assert store.hash() == expected_hash


def test_deeply_nested_state_hashing_and_diffing() -> None:
    depth = 150
    a: Any = {"leaf": 1}
    b: Any = {"leaf": 2}
    for i in range(depth):
        a = {f"k{i}": a}
        b = {f"k{i}": b}
    assert canonical_hash(a) != canonical_hash(b)
    diff = compute_state_diff(a, b)
    assert len(diff.changes) == 1
    assert diff.changes[0].kind == "modified"
    assert diff.changes[0].before == 1 and diff.changes[0].after == 2


# ---------------------------------------------------------------------------
# 3. Stateful Hypothesis RuleBasedStateMachine for EnvRunner
# ---------------------------------------------------------------------------


class EnvRunnerStateMachine(RuleBasedStateMachine):
    """Stateful model-checking of EnvRunner across arbitrary reset/step/snapshot/restore/verify/replay trees."""

    snapshots = Bundle("snapshots")

    def __init__(self) -> None:
        super().__init__()
        self.plugin = LedgerOpsPlugin()
        self.runner = EnvRunner(self.plugin)
        self.active_seed: int = 0
        self.active_diff: int = 1
        self.active_task_id: str = ""
        self.oracle_cursor: int = 0

    @initialize(seed=st.integers(0, 500), difficulty=st.integers(1, 5))
    def init_episode(self, seed: int, difficulty: int) -> None:
        obs = self.runner.reset(seed=seed, difficulty=difficulty)
        self.active_seed = seed
        self.active_diff = difficulty
        self.active_task_id = self.runner.current_task.task_id
        self.oracle_cursor = 0
        assert obs.step_index == 0
        assert not obs.done

    @rule(seed=st.integers(0, 500), difficulty=st.integers(1, 5))
    def reset_new_episode(self, seed: int, difficulty: int) -> None:
        obs = self.runner.reset(seed=seed, difficulty=difficulty)
        self.active_seed = seed
        self.active_diff = difficulty
        self.active_task_id = self.runner.current_task.task_id
        self.oracle_cursor = 0
        assert obs.step_index == 0
        assert not self.runner.is_done

    @precondition(lambda self: not self.runner.is_done)
    @rule()
    def step_next_oracle_action(self) -> None:
        oracle = self.runner.current_task.oracle_actions
        act = oracle[self.oracle_cursor % len(oracle)]
        self.oracle_cursor += 1
        res = self.runner.step(act)
        assert math.isfinite(res.reward)
        assert not (res.terminated and res.truncated)
        if res.terminated or res.truncated:
            assert res.verification is not None
            assert res.observation.done is True

    @precondition(lambda self: not self.runner.is_done)
    @rule(
        kind=st.sampled_from(["unknown_tool", "missing_args", "wrong_type", "nan_arg", "nan_submit", "list_accounts"])
    )
    def step_edge_or_invalid_action(self, kind: str) -> None:
        if kind == "unknown_tool":
            act = Action(tool="nonexistent_tool", arguments={})
        elif kind == "missing_args":
            act = Action(tool="execute_transfer", arguments={"transfer_id": "tx_x"})
        elif kind == "wrong_type":
            act = Action(tool="request_compliance_approval", arguments={"transfer_id": "t", "amount": "not_int", "memo": "m"})
        elif kind == "nan_arg":
            act = Action(tool="execute_transfer", arguments={"transfer_id": "t", "from_account": "a", "to_account": "b", "amount": float("nan")})
        elif kind == "nan_submit":
            act = Action(tool="submit", is_terminal=True, arguments={"poison": float("nan")})
        else:
            act = Action(tool="list_accounts", arguments={})

        hash_before = canonical_hash(self.runner.state)
        res = self.runner.step(act)
        if kind != "list_accounts":
            assert res.observation.error is not None
            assert canonical_hash(self.runner.state) == hash_before
            assert res.terminated is False

    @precondition(lambda self: self.runner.is_done)
    @rule()
    def step_after_done_must_raise(self) -> None:
        with pytest.raises(RuntimeError, match="already done"):
            self.runner.step(Action(tool="list_accounts"))

    @rule(target=snapshots)
    def take_snapshot(self) -> Snapshot:
        snap = self.runner.snapshot()
        assert snap.state_hash == canonical_hash(snap.state)
        return snap

    @rule(snap=snapshots)
    def restore_snapshot(self, snap: Snapshot) -> None:
        if snap.task_id == self.active_task_id and snap.seed == self.active_seed:
            obs = self.runner.restore(snap)
            assert obs.step_index == snap.step_index
            assert canonical_hash(self.runner.state) == snap.state_hash
            assert self.runner.is_done == (snap.terminated or snap.truncated)
        else:
            with pytest.raises(ValueError):
                self.runner.restore(snap)

    @rule()
    def verify_idempotent_and_pure(self) -> None:
        state_before = canonical_hash(self.runner.state)
        v1 = self.runner.verify()
        v2 = self.runner.verify()
        assert v1 == v2
        assert canonical_hash(self.runner.state) == state_before

    @precondition(lambda self: not self.runner.is_done)
    @rule(n_steps=st.integers(0, 4))
    def replay_short_sequence(self, n_steps: int) -> None:
        actions = [Action(tool="list_accounts") for _ in range(n_steps)]
        results, ver = self.runner.replay(actions)
        assert len(results) <= n_steps
        assert ver.deterministic is True

    @invariant()
    def check_runner_invariants(self) -> None:
        snap = self.runner.snapshot()
        assert snap.trace is not None
        assert snap.step_index == snap.trace_length == len(snap.trace)
        assert not (snap.terminated and snap.truncated)
        max_steps = min(self.runner.current_task.max_steps, self.runner.world_spec.max_steps)
        assert snap.step_index <= max_steps
        if snap.step_index == max_steps:
            assert self.runner.is_done

        # Full hash-chain integrity across every recorded step
        prev_hash = snap.initial_state_hash
        for idx, rec in enumerate(snap.trace):
            assert rec.step_index == idx + 1
            assert rec.state_hash_before == prev_hash
            prev_hash = rec.state_hash_after
        assert prev_hash == snap.state_hash


TestEnvRunnerStateful = EnvRunnerStateMachine.TestCase
TestEnvRunnerStateful.settings = settings(
    max_examples=40,
    stateful_step_count=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


# ---------------------------------------------------------------------------
# 4. Hypothesis Property Tests: pass@k & Difficulty Calibration Math
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    n=st.integers(1, 200),
    c_ratio=st.floats(0.0, 1.0),
    k1_ratio=st.floats(0.0, 1.0),
    k2_ratio=st.floats(0.0, 1.0),
)
def test_pass_at_k_exact_math_and_monotonicity(
    n: int, c_ratio: float, k1_ratio: float, k2_ratio: float
) -> None:
    c = int(round(c_ratio * n))
    k1 = max(1, min(n, int(round(k1_ratio * n))))
    k2 = max(1, min(n, int(round(k2_ratio * n))))
    if k1 > k2:
        k1, k2 = k2, k1

    p1 = estimate_pass_at_k(n, c, k1)
    p2 = estimate_pass_at_k(n, c, k2)

    assert math.isfinite(p1) and 0.0 <= p1 <= 1.0
    assert math.isfinite(p2) and 0.0 <= p2 <= 1.0
    # Monotonicity in k
    assert p1 <= p2 + 1e-12

    # Exact rational comparison against 1 - C(n-c, k) / C(n, k)
    exact_p1 = 1.0 - float(Fraction(math.comb(n - c, k1), math.comb(n, k1)))
    assert abs(p1 - exact_p1) < 1e-11

    # Boundary identities
    assert estimate_pass_at_k(n, 0, k1) == 0.0
    assert estimate_pass_at_k(n, n, k1) == 1.0
    assert abs(estimate_pass_at_k(n, c, 1) - (c / n)) < 1e-12
    if n - c < k2:
        assert p2 == 1.0

    # Monotonicity in c
    if c < n:
        p_higher_c = estimate_pass_at_k(n, c + 1, k1)
        assert p1 <= p_higher_c + 1e-12


@settings(max_examples=100, deadline=None)
@given(
    n=st.integers(1_000, 100_000),
    c=st.integers(0, 100_000),
    k=st.integers(1, 100_000),
)
def test_pass_at_k_large_n_stability(n: int, c: int, k: int) -> None:
    c = min(c, n)
    k = min(k, n)
    val = estimate_pass_at_k(n, c, k)
    assert math.isfinite(val)
    assert 0.0 <= val <= 1.0
    if c == 0:
        assert val == 0.0
    if c == n or (n - c) < k:
        assert val == 1.0
    # Symmetry identity: pass@k(n, c, k) == pass@c(n, k, c) when c >= 1
    if c >= 1:
        sym = estimate_pass_at_k(n, k, c)
        assert abs(val - sym) < 1e-12


def test_pass_at_k_invalid_inputs_rejected() -> None:
    for bad in [(0, 0, 1), (-5, 0, 1), (5, -1, 1), (5, 6, 1), (5, 2, 0), (5, 2, -1), (5, 2, 6)]:
        with pytest.raises(ValueError):
            estimate_pass_at_k(*bad)
    for bad_type in [(10.0, 2, 1), (10, 2.5, 1), (10, 2, 1.0), (True, 1, 1), (10, False, 1), (10, 1, True)]:
        with pytest.raises(TypeError):
            estimate_pass_at_k(*bad_type)  # type: ignore[arg-type]


@settings(max_examples=150, deadline=None)
@given(
    lo=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    hi=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    r1=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    r2=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_classify_difficulty_monotonic_partition(lo: float, hi: float, r1: float, r2: float) -> None:
    if lo > hi:
        lo, hi = hi, lo
    if r1 > r2:
        r1, r2 = r2, r1
    rank = {DifficultyTier.TOO_HARD: 0, DifficultyTier.SWEET_SPOT: 1, DifficultyTier.TRIVIAL: 2}
    t1 = classify_difficulty(r1, sweet_spot_min=lo, sweet_spot_max=hi)
    t2 = classify_difficulty(r2, sweet_spot_min=lo, sweet_spot_max=hi)
    assert rank[t1] <= rank[t2]
