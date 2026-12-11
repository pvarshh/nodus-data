"""Canonical deterministic state container, SHA-256 hashing, snapshots, and deep diffing."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any


def _canonicalize(value: Any) -> Any:
    """Transform arbitrary Python values into an unambiguous, JSON-safe canonical tree.

    Guarantees:
    - bool and int never collide (JSON true/false vs integer).
    - -0.0 normalizes to 0.0.
    - NaN, +Inf, -Inf serialize deterministically without emitting non-standard JSON.
    - tuples and lists never collide.
    - sets and frozensets serialize deterministically independent of PYTHONHASHSEED.
    - dicts with mixed or non-string keys sort deterministically without TypeError or key collisions.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__nonfinite__": "NaN"}
        if math.isinf(value):
            return {"__nonfinite__": "Infinity" if value > 0 else "-Infinity"}
        return 0.0 if value == 0.0 else value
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
            return {k: _canonicalize(value[k]) for k in sorted(value)}
        entries = []
        for k, v in value.items():
            ck = _canonicalize(k)
            k_sort = (
                type(k).__qualname__,
                json.dumps(
                    ck, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
                ),
            )
            entries.append((k_sort, ck, _canonicalize(v)))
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
        # General path: prevent {1: "x"} matching {True: "x"}.
        a_items = {(type(k), k): v for k, v in a.items()}
        b_items = {(type(k), k): v for k, v in b.items()}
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
                "before": copy.deepcopy(c.before),
                "after": copy.deepcopy(c.after),
            }
            for c in self.changes
        ]


def compute_state_diff(before: Any, after: Any, prefix: str = "") -> StateDiff:
    """Compute a deterministic leaf-level diff between two state structures with copy isolation."""
    changes: list[FieldChange] = []

    def _walk(a: Any, b: Any, path: str) -> None:
        if type(a) is not type(b):
            changes.append(
                FieldChange(
                    path=path or "$",
                    kind="modified",
                    before=copy.deepcopy(a),
                    after=copy.deepcopy(b),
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
                                after=copy.deepcopy(b[k]),
                            )
                        )
                    elif k not in b:
                        changes.append(
                            FieldChange(
                                path=child,
                                kind="removed",
                                before=copy.deepcopy(a[k]),
                                after=None,
                            )
                        )
                    else:
                        _walk(a[k], b[k], child)
                return

            a_typed = {(type(k), k): v for k, v in a.items()}
            b_typed = {(type(k), k): v for k, v in b.items()}
            all_tkeys = sorted(
                set(a_typed.keys()) | set(b_typed.keys()),
                key=lambda tk: (tk[0].__qualname__, canonical_json(tk[1])),
            )
            for tk in all_tkeys:
                k = tk[1]
                child = f"{path}.{k}" if path else str(k)
                if tk not in a_typed:
                    changes.append(
                        FieldChange(
                            path=child,
                            kind="added",
                            before=None,
                            after=copy.deepcopy(b_typed[tk]),
                        )
                    )
                elif tk not in b_typed:
                    changes.append(
                        FieldChange(
                            path=child,
                            kind="removed",
                            before=copy.deepcopy(a_typed[tk]),
                            after=None,
                        )
                    )
                else:
                    _walk(a_typed[tk], b_typed[tk], child)
            return
        if not strict_equal(a, b):
            changes.append(
                FieldChange(
                    path=path or "$",
                    kind="modified",
                    before=copy.deepcopy(a),
                    after=copy.deepcopy(b),
                )
            )

    _walk(before, after, prefix)
    return StateDiff(changes=tuple(changes))


def get_by_dotted_path(data: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a dotted key path (e.g. 'accounts.acct_1.balance') inside nested dicts."""
    if not path:
        return False, None
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


class StateStore:
    """Mutable state holder with copy-on-read isolation and fast deterministic hashing."""

    def __init__(self, initial_state: dict[str, Any]) -> None:
        if not isinstance(initial_state, dict):
            raise TypeError(f"StateStore requires a dict initial_state, got {type(initial_state).__name__}")
        self._state: dict[str, Any] = copy.deepcopy(initial_state)

    def read(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def unsafe_ref(self) -> dict[str, Any]:
        """Direct mutable reference for backend execution inside a controlled step."""
        return self._state

    def replace(self, new_state: dict[str, Any]) -> None:
        if not isinstance(new_state, dict):
            raise TypeError(f"StateStore.replace requires a dict, got {type(new_state).__name__}")
        self._state = copy.deepcopy(new_state)

    def hash(self) -> str:
        return canonical_hash(self._state)

    def diff_from(self, baseline: dict[str, Any]) -> StateDiff:
        return compute_state_diff(baseline, self._state)
