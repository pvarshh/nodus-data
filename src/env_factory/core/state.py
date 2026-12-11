"""Canonical deterministic state container, SHA-256 hashing, snapshots, and deep diffing."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def canonical_json(data: Any) -> str:
    """Serialize arbitrary JSON-compatible data deterministically."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def canonical_hash(data: Any) -> str:
    """Compute a stable SHA-256 digest of a JSON-serializable state."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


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
            {"path": c.path, "kind": c.kind, "before": c.before, "after": c.after}
            for c in self.changes
        ]


def compute_state_diff(before: Any, after: Any, prefix: str = "") -> StateDiff:
    """Compute a deterministic leaf-level diff between two JSON-like structures."""
    changes: list[FieldChange] = []

    def _walk(a: Any, b: Any, path: str) -> None:
        if type(a) is not type(b):
            changes.append(FieldChange(path=path or "$", kind="modified", before=a, after=b))
            return
        if isinstance(a, dict):
            all_keys = sorted(set(a.keys()) | set(b.keys()))
            for k in all_keys:
                child = f"{path}.{k}" if path else str(k)
                if k not in a:
                    changes.append(FieldChange(path=child, kind="added", before=None, after=b[k]))
                elif k not in b:
                    changes.append(FieldChange(path=child, kind="removed", before=a[k], after=None))
                else:
                    _walk(a[k], b[k], child)
            return
        if isinstance(a, list):
            if a != b:
                changes.append(FieldChange(path=path or "$", kind="modified", before=a, after=b))
            return
        if a != b:
            changes.append(FieldChange(path=path or "$", kind="modified", before=a, after=b))

    _walk(before, after, prefix)
    return StateDiff(changes=tuple(changes))


def get_by_dotted_path(data: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a dotted key path (e.g. 'accounts.acct_1.balance') inside nested dicts."""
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
        self._state: dict[str, Any] = copy.deepcopy(initial_state)

    def read(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def unsafe_ref(self) -> dict[str, Any]:
        """Direct mutable reference for backend execution inside a controlled step."""
        return self._state

    def replace(self, new_state: dict[str, Any]) -> None:
        self._state = copy.deepcopy(new_state)

    def hash(self) -> str:
        return canonical_hash(self._state)

    def diff_from(self, baseline: dict[str, Any]) -> StateDiff:
        return compute_state_diff(baseline, self._state)
