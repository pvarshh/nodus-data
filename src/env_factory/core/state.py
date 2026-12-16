"""Canonical deterministic state container, SHA-256 hashing, snapshots, and deep diffing."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

_FAST_ATOMIC_TYPES: tuple[type, ...] = (type(None), bool, int, float, str, bytes)


def _fast_deepcopy_inner(value: Any) -> Any:
    t = type(value)
    if t in _FAST_ATOMIC_TYPES:
        return value
    if t is dict:
        return {_fast_deepcopy_inner(k): _fast_deepcopy_inner(v) for k, v in value.items()}
    if t is list:
        return [_fast_deepcopy_inner(v) for v in value]
    if t is tuple:
        return tuple(_fast_deepcopy_inner(v) for v in value)
    return copy.deepcopy(value)


def fast_deepcopy(value: Any) -> Any:
    """Fast deep copy for JSON-like trees (dict/list/tuple/primitives), falling back to copy.deepcopy."""
    try:
        return _fast_deepcopy_inner(value)
    except RecursionError:
        return copy.deepcopy(value)


_SENTINEL_KEYS: frozenset[str] = frozenset(
    {
        "__nonfinite__",
        "__tuple__",
        "__set__",
        "__frozenset__",
        "__typed_dict__",
        "__bytes__",
        "__bytearray__",
        "__repr__",
        "__escaped_dict__",
    }
)


def _canonicalize(value: Any) -> Any:
    """Transform arbitrary Python values into an unambiguous, JSON-safe canonical tree.

    Guarantees:
    - bool and int never collide (JSON true/false vs integer).
    - -0.0 normalizes to 0.0.
    - NaN, +Inf, -Inf serialize deterministically without emitting non-standard JSON.
    - tuples, lists, sets, frozensets, bytes, and plain dicts never collide (sentinel keys escaped).
    - sets and frozensets serialize deterministically independent of PYTHONHASHSEED.
    - dicts with mixed or non-string keys sort deterministically without TypeError or key collisions.
    """
    t = type(value)
    if value is None or t is str or t is int or t is bool:
        return value
    if t is float:
        if math.isnan(value):
            return {"__nonfinite__": "NaN"}
        if math.isinf(value):
            return {"__nonfinite__": "Infinity" if value > 0 else "-Infinity"}
        return 0.0 if value == 0.0 else value
    if t is dict:
        all_str = True
        for k in value:
            if type(k) is not str:
                all_str = False
                break
        if all_str:
            canon_dict = {k: _canonicalize(v) for k, v in value.items()}
            if len(canon_dict) == 1 and next(iter(canon_dict)) in _SENTINEL_KEYS:
                return {"__escaped_dict__": canon_dict}
            return canon_dict
    elif t is list:
        return [_canonicalize(v) for v in value]
    elif t is tuple:
        return {"__tuple__": [_canonicalize(v) for v in value]}

    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__nonfinite__": "NaN"}
        if math.isinf(value):
            return {"__nonfinite__": "Infinity" if value > 0 else "-Infinity"}
        return 0.0 if value == 0.0 else value
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    if isinstance(value, bytearray):
        return {"__bytearray__": value.hex()}
    if isinstance(value, list):
        return [_canonicalize(v) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_canonicalize(v) for v in value]}
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(v) for v in value]
        items.sort(
            key=lambda item: json.dumps(
                item, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            )
        )
        tag = "__frozenset__" if isinstance(value, frozenset) else "__set__"
        return {tag: items}
    if isinstance(value, dict):
        if all(type(k) is str for k in value):
            canon_dict = {k: _canonicalize(v) for k, v in value.items()}
            if len(canon_dict) == 1 and next(iter(canon_dict)) in _SENTINEL_KEYS:
                return {"__escaped_dict__": canon_dict}
            return canon_dict
        entries = []
        for k, v in value.items():
            ck = _canonicalize(k)
            cv = _canonicalize(v)
            k_sort = (
                type(k).__module__,
                type(k).__qualname__,
                json.dumps(
                    ck, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
                ),
                json.dumps(
                    cv, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
                ),
            )
            entries.append((k_sort, ck, cv))
        entries.sort(key=lambda entry: entry[0])
        return {"__typed_dict__": [[ck, cv] for _, ck, cv in entries]}
    return {"__repr__": f"{type(value).__qualname__}:{value!s}"}


def canonical_json(data: Any) -> str:
    """Serialize arbitrary state data deterministically into strict standard JSON."""
    return json.dumps(
        _canonicalize(data),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_hash(data: Any) -> str:
    """Compute a stable SHA-256 digest of a state."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def _typed_dict_key(k: Any) -> tuple[type, str]:
    """Hashable, NaN-safe, strict-type key identity for arbitrary dictionary keys."""
    return (type(k), canonical_json(k))


def strict_equal(a: Any, b: Any) -> bool:
    """Type-strict deep equality avoiding Python int/bool collisions and NaN inequality bugs."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        # Fast path when all keys are plain str (common JSON state case).
        if all(type(k) is str for k in a) and all(type(k) is str for k in b):
            for k, av in a.items():
                if k not in b or not strict_equal(av, b[k]):
                    return False
            return True
        # General path: NaN-safe and prevents {1: "x"} matching {True: "x"}.
        a_items = {_typed_dict_key(k): v for k, v in a.items()}
        b_items = {_typed_dict_key(k): v for k, v in b.items()}
        if len(a_items) != len(a) or len(b_items) != len(b):
            # Fallback if distinct keys (e.g. two distinct NaN objects) exist inside one dict.
            return canonical_json(a) == canonical_json(b)
        if a_items.keys() != b_items.keys():
            return False
        return all(strict_equal(a_items[tk], b_items[tk]) for tk in a_items)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)):
        return len(a) == len(b) and canonical_json(a) == canonical_json(b)
    return bool(a == b)


@dataclass(frozen=True)
class FieldChange:
    path: str
    kind: str  # "added" | "removed" | "modified"
    before: Any = None
    after: Any = None


@dataclass(frozen=True)
class StateDiff:
    """Structured deterministic diff between initial and final environment states."""

    changes: tuple[FieldChange, ...] = field(default_factory=tuple)

    @property
    def changed_paths(self) -> set[str]:
        return {c.path for c in self.changes}

    @property
    def is_empty(self) -> bool:
        return len(self.changes) == 0

    def by_path(self) -> dict[str, FieldChange]:
        return {c.path: c for c in self.changes}

    def to_dict(self) -> list[dict[str, Any]]:
        return [
            {
                "path": c.path,
                "kind": c.kind,
                "before": fast_deepcopy(c.before),
                "after": fast_deepcopy(c.after),
            }
            for c in self.changes
        ]


def compute_state_diff(before: Any, after: Any, prefix: str = "", *, deep_lists: bool = False) -> StateDiff:
    """Compute a deterministic leaf-level diff between two state structures with copy isolation.

    When deep_lists=False (default, backward-compatible), a changed list is reported as one
    whole-list FieldChange at its own path. When deep_lists=True, lists are walked element-by-index
    (path segments like "tickets.0.status"), so a single changed row/entry in a large list does not
    collapse into one opaque whole-list change, and index-addressed collateral-mutation checks
    (NoUnintendedMutationCheck) can distinguish row 0 from row 1 in relational/append-only state.
    """
    changes: list[FieldChange] = []

    def _walk(a: Any, b: Any, path: str) -> None:
        if type(a) is not type(b):
            changes.append(
                FieldChange(
                    path=path or "$",
                    kind="modified",
                    before=fast_deepcopy(a),
                    after=fast_deepcopy(b),
                )
            )
            return
        if isinstance(a, dict):
            if all(type(k) is str for k in a) and all(type(k) is str for k in b):
                all_keys = sorted(set(a.keys()) | set(b.keys()))
                for k in all_keys:
                    child = f"{path}.{k}" if path else k
                    if k not in a:
                        changes.append(
                            FieldChange(
                                path=child,
                                kind="added",
                                before=None,
                                after=fast_deepcopy(b[k]),
                            )
                        )
                    elif k not in b:
                        changes.append(
                            FieldChange(
                                path=child,
                                kind="removed",
                                before=fast_deepcopy(a[k]),
                                after=None,
                            )
                        )
                    else:
                        _walk(a[k], b[k], child)
                return

            a_typed: dict[tuple[type, str], tuple[Any, Any]] = {
                _typed_dict_key(k): (k, v) for k, v in a.items()
            }
            b_typed: dict[tuple[type, str], tuple[Any, Any]] = {
                _typed_dict_key(k): (k, v) for k, v in b.items()
            }
            if len(a_typed) != len(a) or len(b_typed) != len(b):
                if canonical_json(a) != canonical_json(b):
                    changes.append(
                        FieldChange(
                            path=path or "$",
                            kind="modified",
                            before=fast_deepcopy(a),
                            after=fast_deepcopy(b),
                        )
                    )
                return
            all_tkeys = sorted(
                set(a_typed.keys()) | set(b_typed.keys()),
                key=lambda tk: (tk[0].__qualname__, tk[1]),
            )
            for tk in all_tkeys:
                raw_k = a_typed[tk][0] if tk in a_typed else b_typed[tk][0]
                key_label = raw_k if type(raw_k) is str else f"<{tk[0].__qualname__}:{tk[1]}>"
                child = f"{path}.{key_label}" if path else key_label
                if tk not in a_typed:
                    changes.append(
                        FieldChange(
                            path=child,
                            kind="added",
                            before=None,
                            after=fast_deepcopy(b_typed[tk][1]),
                        )
                    )
                elif tk not in b_typed:
                    changes.append(
                        FieldChange(
                            path=child,
                            kind="removed",
                            before=fast_deepcopy(a_typed[tk][1]),
                            after=None,
                        )
                    )
                else:
                    _walk(a_typed[tk][1], b_typed[tk][1], child)
            return
        if deep_lists and isinstance(a, list):
            if strict_equal(a, b):
                return
            min_len = min(len(a), len(b))
            for i in range(min_len):
                child = f"{path}.{i}" if path else str(i)
                _walk(a[i], b[i], child)
            for i in range(min_len, len(a)):
                child = f"{path}.{i}" if path else str(i)
                changes.append(
                    FieldChange(path=child, kind="removed", before=fast_deepcopy(a[i]), after=None)
                )
            for i in range(min_len, len(b)):
                child = f"{path}.{i}" if path else str(i)
                changes.append(
                    FieldChange(path=child, kind="added", before=None, after=fast_deepcopy(b[i]))
                )
            return
        if not strict_equal(a, b):
            changes.append(
                FieldChange(
                    path=path or "$",
                    kind="modified",
                    before=fast_deepcopy(a),
                    after=fast_deepcopy(b),
                )
            )

    _walk(before, after, prefix)
    return StateDiff(changes=tuple(changes))


def get_by_dotted_path(data: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a dotted key path (e.g. 'accounts.acct_1.balance') inside nested dicts and lists.

    Supports dictionary keys that themselves contain '.' (such as filenames like
    '/reports/summary.txt' or hostnames) via deterministic backtracking from longest exact
    key match to shortest segment, and non-negative integer list indices (e.g. 'tickets.0.status')
    so relational/append-only list-valued state (CRM tickets, order line items, audit logs) can
    be addressed precisely instead of only as one opaque whole-list value.
    """
    if not path or not isinstance(data, dict):
        return False, None
    if path in data:
        return True, data[path]

    parts = path.split(".")
    n = len(parts)

    def _resolve(cur: Any, idx: int) -> tuple[bool, Any]:
        if idx == n:
            return True, cur
        if isinstance(cur, list):
            segment = parts[idx]
            if segment and segment.isascii() and segment.isdigit():
                list_idx = int(segment)
                if 0 <= list_idx < len(cur):
                    return _resolve(cur[list_idx], idx + 1)
            return False, None
        if not isinstance(cur, dict):
            return False, None
        # Try exact remaining suffix first, then progressively shorter joined segments.
        for end in range(n, idx, -1):
            key = ".".join(parts[idx:end])
            if key in cur:
                ok, val = _resolve(cur[key], end)
                if ok:
                    return True, val
        return False, None

    return _resolve(data, 0)


class StateStore:
    """Mutable state holder with copy-on-read isolation and fast deterministic hashing."""

    def __init__(self, initial_state: dict[str, Any]) -> None:
        if not isinstance(initial_state, dict):
            raise TypeError(f"StateStore requires a dict initial_state, got {type(initial_state).__name__}")
        self._state: dict[str, Any] = fast_deepcopy(initial_state)
        self._cached_hash: str | None = None
        self._hash_cache_enabled: bool = True

    def read(self) -> dict[str, Any]:
        return fast_deepcopy(self._state)

    def unsafe_ref(self) -> dict[str, Any]:
        """Direct mutable reference for backend execution inside a controlled step."""
        self._cached_hash = None
        self._hash_cache_enabled = False
        return self._state

    def replace(self, new_state: dict[str, Any]) -> None:
        if not isinstance(new_state, dict):
            raise TypeError(f"StateStore.replace requires a dict, got {type(new_state).__name__}")
        self._state = fast_deepcopy(new_state)
        self._cached_hash = None
        self._hash_cache_enabled = True

    def hash(self) -> str:
        if self._hash_cache_enabled and self._cached_hash is not None:
            return self._cached_hash
        digest = canonical_hash(self._state)
        if self._hash_cache_enabled:
            self._cached_hash = digest
        return digest

    def diff_from(self, baseline: dict[str, Any]) -> StateDiff:
        return compute_state_diff(baseline, self._state)
