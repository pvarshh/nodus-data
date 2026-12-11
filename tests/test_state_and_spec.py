from env_factory.core.state import StateStore, canonical_hash, compute_state_diff, get_by_dotted_path
from env_factory.plugins.ledger_ops import LedgerOpsPlugin


def test_canonical_hash_is_order_independent() -> None:
    a = {"x": 1, "y": {"b": 2, "a": 3}}
    b = {"y": {"a": 3, "b": 2}, "x": 1}
    assert canonical_hash(a) == canonical_hash(b)


def test_compute_state_diff_detects_nested_changes() -> None:
    before = {"accounts": {"acct_01": {"balance": 1000, "status": "frozen"}}, "transfers": {}}
    after = {
        "accounts": {"acct_01": {"balance": 700, "status": "active"}},
        "transfers": {"tx_1": {"amount": 300}},
    }
    diff = compute_state_diff(before, after)
    assert diff.changed_paths == {
        "accounts.acct_01.balance",
        "accounts.acct_01.status",
        "transfers.tx_1",
    }
    found, val = get_by_dotted_path(after, "accounts.acct_01.balance")
    assert found and val == 700


def test_state_store_copy_isolation() -> None:
    store = StateStore({"a": {"k": 1}})
    leaked = store.read()
    leaked["a"]["k"] = 999
    assert store.read()["a"]["k"] == 1


def test_world_spec_declares_tools_and_policies() -> None:
    spec = LedgerOpsPlugin().world_spec()
    assert spec.domain == "ledger_ops"
    assert len(spec.tools) == 5
    assert "execute_transfer" in spec.tool_map()
    assert len(spec.policies) == 3
