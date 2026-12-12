"""Filesystem store for regression suites, content-addressed approvals, locking, and run history."""

from __future__ import annotations

import contextlib
import csv
import errno
import fcntl
import hashlib
import io
import json
import os
import math
import shutil
import socket
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from env_factory.regression.models import (
    ApprovalDecisionKind,
    ApprovalsFile,
    ApprovalStatus,
    CaseDiffEntry,
    CaseDiffStatus,
    CaseRunStatus,
    RegressionCase,
    ReviewDecision,
    RunComparison,
    RunRecord,
    SuiteConfig,
    TrainingSessionRecord,
    validate_safe_id,
)


class SuiteStoreError(RuntimeError):
    """Raised when suite configuration, locking, or storage operations fail (CI exit 4)."""


class SuiteLockError(SuiteStoreError):
    """Raised when another regression check currently holds the suite lock (CI exit 4)."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_iso(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_META_THREAD_LOCKS_GUARD = threading.Lock()
_META_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _get_thread_lock(key: str) -> threading.Lock:
    with _META_THREAD_LOCKS_GUARD:
        lock = _META_THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _META_THREAD_LOCKS[key] = lock
        return lock


# errno values where fcntl.flock cannot provide real cross-node mutual exclusion: unsupported
# locking on the mount (ENOLCK, EOPNOTSUPP/ENOTSUP) or certain FUSE/overlay/object-backed mounts
# that reject the fcntl entirely (EINVAL). Seen in practice on Lustre without "-o flock", NFSv3
# without rpc.statd/lockd, and some FUSE/S3 mounts (H7).
_FLOCK_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    {errno.ENOLCK, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.EINVAL}
)
_LOCKDIR_STALE_SECONDS = 300.0
_LOCKDIR_POLL_INTERVAL_S = 0.05


@contextlib.contextmanager
def _acquire_lockdir_fallback(resolved: Path, *, wait_timeout_s: float = 0.0) -> Iterator[None]:
    """Atomic mkdir-based cross-node lock for filesystems where fcntl.flock is unavailable or a
    no-op (Lustre without -o flock, NFSv3 without lockd/statd, FUSE/S3 mounts). os.mkdir() is
    atomic on POSIX-compliant filesystems including these, unlike fcntl.flock.

    Writes a lease file (hostname + pid + heartbeat) inside the lock directory; a lease whose
    heartbeat is older than _LOCKDIR_STALE_SECONDS is treated as an abandoned/crashed holder and
    may be stolen, preventing a permanently wedged suite after a hard node failure.
    """
    lockdir = resolved.with_name(resolved.name + ".lockdir")
    lease_path = lockdir / "lease.json"
    deadline = time.monotonic() + max(0.0, wait_timeout_s)
    holder_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    while True:
        try:
            lockdir.mkdir(parents=False, exist_ok=False)
            lease_path.write_text(
                json.dumps({"holder": holder_id, "acquired_at": time.time()}), encoding="utf-8"
            )
            break
        except FileExistsError:
            stolen = False
            try:
                existing = json.loads(lease_path.read_text(encoding="utf-8"))
                age = time.time() - float(existing.get("acquired_at", time.time()))
                if age > _LOCKDIR_STALE_SECONDS:
                    shutil.rmtree(lockdir, ignore_errors=True)
                    stolen = True
            except (OSError, ValueError, TypeError):
                with contextlib.suppress(OSError):
                    shutil.rmtree(lockdir, ignore_errors=True)
                stolen = True
            if stolen:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SuiteLockError(
                    f"Suite lock {resolved} is held by another node (lockdir fallback; "
                    f"flock unsupported on this filesystem)."
                )
            time.sleep(min(_LOCKDIR_POLL_INTERVAL_S, remaining))
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(lockdir, ignore_errors=True)


@contextlib.contextmanager
def acquire_file_lock(lock_path: Path, *, wait_timeout_s: float = 0.0) -> Iterator[None]:
    """Acquire a process-local thread lock + cross-process fcntl.flock on lock_path.

    Falls back to an atomic mkdir-based lockdir (see _acquire_lockdir_fallback) when the mount
    does not support real fcntl.flock mutual exclusion (H7).
    """
    resolved = lock_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock(str(resolved))
    with tlock:
        fd = os.open(str(resolved), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.close(fd)
            if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                with _acquire_lockdir_fallback(resolved, wait_timeout_s=wait_timeout_s):
                    yield
                return
            raise
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)


class RegressionStore:
    """Manages a regression suite directory and its evidence/history storage.

    Suite directory layout (committable to Git):
      - suite.json
      - adapter.py
      - approvals.json
      - .regression-suite.lock

    Evidence directory layout (default: <suite>/.regression/, or external --evidence-dir):
      - runs/<run_id>.json
      - reviews.jsonl
      - training.jsonl
    """

    SUITE_FILE = "suite.json"
    ADAPTER_FILE = "adapter.py"
    APPROVALS_FILE = "approvals.json"
    LOCK_FILE = ".regression-suite.lock"

    def __init__(self, suite_dir: str | Path, *, evidence_dir: str | Path | None = None) -> None:
        self.suite_dir = Path(suite_dir).resolve()
        if evidence_dir is not None:
            self.evidence_dir = Path(evidence_dir).resolve()
        else:
            self.evidence_dir = self.suite_dir / ".regression"

    @property
    def suite_path(self) -> Path:
        return self.suite_dir / self.SUITE_FILE

    @property
    def adapter_path(self) -> Path:
        return self.suite_dir / self.ADAPTER_FILE

    @property
    def approvals_path(self) -> Path:
        return self.suite_dir / self.APPROVALS_FILE

    @property
    def lock_path(self) -> Path:
        return self.suite_dir / self.LOCK_FILE

    @property
    def runs_dir(self) -> Path:
        return self.evidence_dir / "runs"

    @property
    def reviews_log_path(self) -> Path:
        return self.evidence_dir / "reviews.jsonl"

    @property
    def training_log_path(self) -> Path:
        return self.evidence_dir / "training.jsonl"

    @property
    def training_dir(self) -> Path:
        """Per-session training record directory (H7): each node/session writes its own
        atomically-renamed <session_id>.json file instead of appending to one shared JSONL file,
        which silently corrupts on shared filesystems that only provide node-local (or no)
        fcntl.flock semantics (Lustre without -o flock, NFSv3 without lockd, FUSE/S3 mounts)."""
        return self.evidence_dir / "training"

    def exists(self) -> bool:
        return self.suite_path.is_file() and self.adapter_path.is_file()

    def ensure_lock_file(self) -> Path:
        """Create the suite lock file if the suite directory is writable."""
        if not self.lock_path.exists():
            try:
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                self.lock_path.touch(exist_ok=True)
            except OSError:
                # Read-only mounted suite without pre-created lock: fall back to evidence dir lock.
                pass
        return self.lock_path

    @contextlib.contextmanager
    def acquire_lock(self, *, wait_timeout_s: float = 0.0) -> Iterator[None]:
        """Acquire exclusive flock; waits up to wait_timeout_s (default 0.0 = fail-fast SuiteLockError)."""
        if isinstance(wait_timeout_s, bool) or not isinstance(wait_timeout_s, (int, float)):
            raise SuiteStoreError(f"wait_timeout_s must be a non-negative float, got {wait_timeout_s!r}")
        if not math.isfinite(wait_timeout_s) or wait_timeout_s < 0.0:
            raise SuiteStoreError(f"wait_timeout_s must be finite and >= 0, got {wait_timeout_s!r}")
        candidate_lock = self.lock_path
        fd: int | None = None
        try:
            if candidate_lock.exists():
                try:
                    fd = os.open(str(candidate_lock), os.O_RDWR)
                except OSError:
                    fd = os.open(str(candidate_lock), os.O_RDONLY)
            else:
                try:
                    candidate_lock.parent.mkdir(parents=True, exist_ok=True)
                    fd = os.open(str(candidate_lock), os.O_CREAT | os.O_RDWR, 0o644)
                except OSError:
                    # Suite directory may be mounted read-only; place lock in writable evidence_dir.
                    self.evidence_dir.mkdir(parents=True, exist_ok=True)
                    fallback = self.evidence_dir / self.LOCK_FILE
                    fd = os.open(str(fallback), os.O_CREAT | os.O_RDWR, 0o644)
            deadline = time.monotonic() + float(wait_timeout_s)
            use_lockdir_fallback = False
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise SuiteLockError(
                            f"Suite {self.suite_dir} is locked by another running check."
                        ) from exc
                    time.sleep(min(0.02, remaining))
                except OSError as exc:
                    if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                        # Mount does not support real fcntl.flock mutual exclusion (H7: Lustre
                        # without -o flock, NFSv3 without lockd, FUSE/S3 mounts); fall back to an
                        # atomic mkdir-based lockdir for genuine cross-node exclusion.
                        use_lockdir_fallback = True
                        break
                    raise
            if use_lockdir_fallback:
                with contextlib.suppress(OSError):
                    os.close(fd)
                fd = None
                remaining = max(0.0, deadline - time.monotonic())
                with _acquire_lockdir_fallback(candidate_lock, wait_timeout_s=remaining):
                    yield
            else:
                yield
        except SuiteLockError:
            raise
        except OSError as exc:
            raise SuiteStoreError(f"Failed to acquire suite lock: {exc}") from exc
        finally:
            if fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(fd)

    @contextlib.contextmanager
    def _acquire_meta_lock(
        self,
        *,
        include_suite: bool = True,
        include_evidence: bool = True,
    ) -> Iterator[None]:
        """Serialize read-modify-write updates to suite.json, approvals.json, reviews.jsonl, and training.jsonl.

        Acquires suite-level and evidence-level locks in deterministic sorted path order so
        workers sharing a suite_dir with distinct --evidence-dir paths never race on approvals.json
        or suite.json and cannot deadlock.
        """
        lock_paths: set[Path] = set()
        if include_suite:
            suite_lock = (self.suite_dir / ".regression-meta.lock").resolve()
            if self.suite_dir.exists() and os.access(self.suite_dir, os.W_OK):
                lock_paths.add(suite_lock)
            else:
                include_evidence = True
        if include_evidence:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            lock_paths.add((self.evidence_dir / ".regression-meta.lock").resolve())

        with contextlib.ExitStack() as stack:
            for lp in sorted(lock_paths, key=str):
                try:
                    stack.enter_context(acquire_file_lock(lp))
                except OSError:
                    # Read-only suite directory fallback: lock in writable evidence_dir instead.
                    if lp.parent == self.suite_dir:
                        ev_lock = (self.evidence_dir / ".regression-meta.lock").resolve()
                        if ev_lock not in lock_paths:
                            stack.enter_context(acquire_file_lock(ev_lock))
                    else:
                        raise
            yield

    def load_suite(self) -> SuiteConfig:
        if not self.suite_path.is_file():
            raise SuiteStoreError(f"Missing suite manifest: {self.suite_path}")
        try:
            raw = json.loads(self.suite_path.read_text(encoding="utf-8"))
            return SuiteConfig.model_validate(raw)
        except Exception as exc:
            raise SuiteStoreError(f"Invalid suite.json at {self.suite_path}: {exc}") from exc

    def save_suite(self, suite: SuiteConfig) -> None:
        try:
            text = json.dumps(suite.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
            _atomic_write_text(self.suite_path, text)
        except OSError as exc:
            raise SuiteStoreError(f"Failed writing suite.json: {exc}") from exc

    def adapter_sha256(self) -> str:
        if not self.adapter_path.is_file():
            raise SuiteStoreError(f"Missing adapter.py: {self.adapter_path}")
        return file_sha256(self.adapter_path)

    def read_adapter_source(self) -> str:
        if not self.adapter_path.is_file():
            raise SuiteStoreError(f"Missing adapter.py: {self.adapter_path}")
        return self.adapter_path.read_text(encoding="utf-8")

    def _load_approvals_file(self) -> ApprovalsFile:
        if not self.approvals_path.is_file():
            return ApprovalsFile()
        try:
            raw = json.loads(self.approvals_path.read_text(encoding="utf-8"))
            return ApprovalsFile.model_validate(raw)
        except Exception as exc:
            raise SuiteStoreError(f"Invalid approvals.json at {self.approvals_path}: {exc}") from exc

    def _save_approvals_file(self, approvals: ApprovalsFile) -> None:
        text = json.dumps(approvals.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        _atomic_write_text(self.approvals_path, text)

    def _load_local_reviews(self) -> dict[str, ReviewDecision]:
        latest: dict[str, ReviewDecision] = {}
        if not self.reviews_log_path.is_file():
            return latest
        for line in self.reviews_log_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                dec = ReviewDecision.model_validate(json.loads(stripped))
            except Exception:
                continue
            prev = latest.get(dec.case_id)
            if prev is None or _parse_iso(dec.timestamp) >= _parse_iso(prev.timestamp):
                latest[dec.case_id] = dec
        return latest

    def effective_decisions(self) -> dict[str, ReviewDecision]:
        """Merge git-committed approvals.json and local reviews.jsonl; newer timestamp wins."""
        merged: dict[str, ReviewDecision] = dict(self._load_approvals_file().decisions)
        for case_id, local_dec in self._load_local_reviews().items():
            existing = merged.get(case_id)
            if existing is None or _parse_iso(local_dec.timestamp) >= _parse_iso(existing.timestamp):
                merged[case_id] = local_dec
        return merged

    def resolve_approval_status(
        self, case: RegressionCase, decisions: dict[str, ReviewDecision] | None = None
    ) -> tuple[ApprovalStatus, ReviewDecision | None]:
        """Return (status, latest_decision) for a case against its exact content SHA-256."""
        all_decisions = decisions if decisions is not None else self.effective_decisions()
        dec = all_decisions.get(case.id)
        if dec is None:
            return "unapproved", None
        if dec.case_id != case.id or dec.case_sha256 != case.content_hash():
            return "stale", dec
        if dec.decision == "approve":
            return "approved", dec
        return "rejected", dec

    def record_review(
        self,
        case_id: str,
        *,
        decision: ApprovalDecisionKind,
        reviewer: str,
        expected_sha256: str | None = None,
        note: str = "",
    ) -> ReviewDecision:
        """Record an approve/reject decision bound to the case's exact current SHA-256."""
        with self._acquire_meta_lock():
            suite = self.load_suite()
            case = suite.get_case(case_id)
            if case is None:
                raise KeyError(f"Unknown case_id {case_id!r} in suite {suite.suite_id!r}.")
            actual_hash = case.content_hash()
            if expected_sha256 is not None and expected_sha256.strip().lower() != actual_hash:
                raise ValueError(
                    f"Stale or mismatched sha256 for case {case_id!r}: expected {actual_hash}, "
                    f"got {expected_sha256!r}. Re-read the case before approving."
                )
            review = ReviewDecision(
                case_id=case.id,
                case_sha256=actual_hash,
                decision=decision,
                reviewer=reviewer.strip() or "reviewer",
                timestamp=utc_now_iso(),
                note=note.strip(),
            )

            # Persist to local evidence review log first.
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            with self.reviews_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(review.model_dump(mode="json"), sort_keys=True) + "\n")
                fh.flush()

            # Also update git-committable approvals.json if suite dir is writable.
            try:
                approvals = self._load_approvals_file()
                new_map = dict(approvals.decisions)
                new_map[case.id] = review
                self._save_approvals_file(ApprovalsFile(decisions=new_map))
            except OSError:
                pass

            return review

    def upsert_cases(
        self,
        cases: list[RegressionCase],
        *,
        allow_overwrite: bool = True,
    ) -> dict[str, Any]:
        """Add or update cases in suite.json.

        - When allow_overwrite=True (e.g. --from-json): reusing an existing ID replaces that case,
          changing its content_hash() and invalidating any prior approval automatically.
        - When allow_overwrite=False (e.g. model/command proposals): colliding IDs are remapped
          to fresh unique IDs and never overwrite existing cases.
        """
        with self._acquire_meta_lock():
            suite = self.load_suite()
            existing_by_id = {c.id: c for c in suite.cases}
            ordered_ids = [c.id for c in suite.cases]
            added: list[str] = []
            updated: list[str] = []

            for case in cases:
                cid = case.id
                if cid in existing_by_id:
                    if allow_overwrite:
                        existing_by_id[cid] = case
                        updated.append(cid)
                    else:
                        suffix = 2
                        while True:
                            tag = f"-{suffix}"
                            new_id = f"{cid[: 128 - len(tag)]}{tag}"
                            if new_id not in existing_by_id:
                                break
                            suffix += 1
                        validate_safe_id(new_id, "case_id")
                        remapped = case.model_copy(update={"id": new_id})
                        existing_by_id[new_id] = remapped
                        ordered_ids.append(new_id)
                        added.append(new_id)
                else:
                    existing_by_id[cid] = case
                    ordered_ids.append(cid)
                    added.append(cid)

            new_suite = suite.model_copy(update={"cases": tuple(existing_by_id[cid] for cid in ordered_ids)})
            self.save_suite(new_suite)
            return {
                "added": added,
                "updated": updated,
                "total_cases": len(new_suite.cases),
            }

    def save_run(self, run: RunRecord) -> Path:
        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            path = self.runs_dir / f"{run.run_id}.json"
            text = json.dumps(run.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
            _atomic_write_text(path, text)
            return path
        except OSError as exc:
            raise SuiteStoreError(f"Failed saving run {run.run_id}: {exc}") from exc

    def load_run(self, run_id: str) -> RunRecord:
        safe_run_id = validate_safe_id(run_id, "run_id")
        runs_root = self.runs_dir.resolve()
        path = (runs_root / f"{safe_run_id}.json").resolve()
        if path.parent != runs_root:
            raise ValueError(f"Invalid run_id {run_id!r}: escapes runs directory.")
        if not path.is_file():
            raise KeyError(f"Run {run_id!r} not found under {self.runs_dir}.")
        return RunRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def list_runs(self, *, mode: str | None = None, limit: int | None = None) -> list[RunRecord]:
        if not self.runs_dir.is_dir():
            return []
        runs: list[RunRecord] = []
        for path in sorted(self.runs_dir.glob("*.json")):
            try:
                rec = RunRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
            if mode is not None and rec.mode != mode:
                continue
            runs.append(rec)
        runs.sort(key=lambda r: (r.started_at, r.run_id), reverse=True)
        if limit is not None:
            return runs[:limit]
        return runs

    def append_training_session(self, record: TrainingSessionRecord) -> None:
        """Record one training session as its own atomically-written file (H7), named by its
        content-addressed, filesystem-safe session_id so concurrent multi-node writers can never
        interleave or corrupt each other's records even without working cross-node fcntl.flock."""
        safe_session_id = validate_safe_id(record.session_id, "session_id")
        with self._acquire_meta_lock():
            self.training_dir.mkdir(parents=True, exist_ok=True)
            text = json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
            _atomic_write_text(self.training_dir / f"{safe_session_id}.json", text)

    def list_training_sessions(self) -> list[TrainingSessionRecord]:
        by_session_id: dict[str, TrainingSessionRecord] = {}
        if self.training_dir.is_dir():
            for path in sorted(self.training_dir.glob("*.json")):
                try:
                    rec = TrainingSessionRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
                except Exception:
                    continue
                by_session_id[rec.session_id] = rec
        # Legacy shared training.jsonl: read-only backward compatibility for suites whose training
        # history was recorded before the per-session-file fix; never written to again.
        if self.training_log_path.is_file():
            for line in self.training_log_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = TrainingSessionRecord.model_validate(json.loads(stripped))
                except Exception:
                    continue
                by_session_id.setdefault(rec.session_id, rec)
        out = list(by_session_id.values())
        out.sort(key=lambda r: r.started_at, reverse=True)
        return out

    def compare_runs(self, base_run_id: str, head_run_id: str) -> RunComparison:
        base = self.load_run(base_run_id)
        head = self.load_run(head_run_id)
        base_map = {r.case_id: r for r in base.results}
        head_map = {r.case_id: r for r in head.results}
        all_ids = sorted(set(base_map) | set(head_map))

        changes: list[CaseDiffEntry] = []
        fixed = regressed = still_fail = still_pass = 0

        for cid in all_ids:
            b = base_map.get(cid)
            h = head_map.get(cid)
            b_status: CaseRunStatus | None = b.status if b else None
            h_status: CaseRunStatus | None = h.status if h else None
            title = (h.title if h else b.title) if (h or b) else cid

            transition: CaseDiffStatus
            if h_status is None:
                transition = "removed"
            elif h_status == "inconclusive":
                transition = "inconclusive"
            elif b_status is None:
                transition = "new_pass" if h_status == "passed" else "new_fail"
            elif b_status == "failed" and h_status == "passed":
                transition = "fixed"
                fixed += 1
            elif b_status == "passed" and h_status == "failed":
                transition = "regressed"
                regressed += 1
            elif b_status == "failed" and h_status == "failed":
                transition = "still_failing"
                still_fail += 1
            elif b_status == "passed" and h_status == "passed":
                transition = "still_passing"
                still_pass += 1
            else:
                transition = "new_pass" if h_status == "passed" else "new_fail"

            changes.append(
                CaseDiffEntry(
                    case_id=cid,
                    title=title,
                    base_status=b_status,
                    head_status=h_status,
                    transition=transition,
                )
            )

        return RunComparison(
            base_run_id=base.run_id,
            head_run_id=head.run_id,
            base_adapter_sha256=base.adapter_sha256,
            head_adapter_sha256=head.adapter_sha256,
            changes=tuple(changes),
            fixed_count=fixed,
            regressed_count=regressed,
            still_failing_count=still_fail,
            still_passing_count=still_pass,
        )

    def build_suite_report(self) -> dict[str, Any]:
        """Full suite overview including canonical SHA-256 hashes and approval status."""
        suite = self.load_suite()
        decisions = self.effective_decisions()
        cases_out: list[dict[str, Any]] = []
        counts = {"approved": 0, "unapproved": 0, "stale": 0, "rejected": 0}
        for case in suite.cases:
            status, dec = self.resolve_approval_status(case, decisions)
            counts[status] += 1
            cases_out.append(
                {
                    "id": case.id,
                    "title": case.title,
                    "description": case.description,
                    "requirement_id": case.requirement_id,
                    "sha256": case.content_hash(),
                    "approval_status": status,
                    "decision": dec.model_dump(mode="json") if dec else None,
                    "input": case.input,
                    "assertions": [a.model_dump(mode="json") for a in case.assertions],
                    "provenance": case.provenance.model_dump(mode="json"),
                }
            )
        runs = self.list_runs(limit=10)
        return {
            "suite_id": suite.suite_id,
            "title": suite.title,
            "description": suite.description,
            "suite_dir": str(self.suite_dir),
            "evidence_dir": str(self.evidence_dir),
            "target_kind": suite.target_kind,
            "target_config": suite.target_config,
            "python": suite.python,
            "adapter_sha256": self.adapter_sha256(),
            "requirements": [r.model_dump(mode="json") for r in suite.requirements],
            "approval_counts": counts,
            "cases": cases_out,
            "recent_runs": [
                {
                    "run_id": r.run_id,
                    "started_at": r.started_at,
                    "mode": r.mode,
                    "outcome": r.outcome,
                    "exit_code": r.exit_code,
                    "adapter_sha256": r.adapter_sha256,
                    "summary": r.summary,
                }
                for r in runs
            ],
        }

    def build_status_summary(self) -> dict[str, Any]:
        """Status dashboard data: latest approved run, diff vs prior run, open failure durations, history by version."""
        suite = self.load_suite()
        current_adapter_sha = self.adapter_sha256()
        approved_runs = self.list_runs(mode="approved")
        all_runs = self.list_runs()
        latest_approved = approved_runs[0] if approved_runs else None
        previous_approved = approved_runs[1] if len(approved_runs) > 1 else None
        comparison = (
            self.compare_runs(previous_approved.run_id, latest_approved.run_id).model_dump(mode="json")
            if latest_approved and previous_approved
            else None
        )

        # Compute open duration (elapsed time between first failing run and fix or latest run) per case.
        chronological = list(reversed(approved_runs))
        open_since: dict[str, str] = {}
        failure_windows: list[dict[str, Any]] = []
        for run in chronological:
            for res in run.results:
                if res.status == "failed":
                    open_since.setdefault(res.case_id, run.started_at)
                elif res.status == "passed" and res.case_id in open_since:
                    opened_at = open_since.pop(res.case_id)
                    elapsed_s = max(
                        0.0, (_parse_iso(run.started_at) - _parse_iso(opened_at)).total_seconds()
                    )
                    failure_windows.append(
                        {
                            "case_id": res.case_id,
                            "status": "fixed",
                            "opened_at": opened_at,
                            "fixed_at": run.started_at,
                            "elapsed_seconds": round(elapsed_s, 3),
                        }
                    )
        now_dt = _parse_iso(latest_approved.finished_at) if latest_approved else datetime.now(timezone.utc)
        for cid, opened_at in sorted(open_since.items()):
            elapsed_s = max(0.0, (now_dt - _parse_iso(opened_at)).total_seconds())
            failure_windows.append(
                {
                    "case_id": cid,
                    "status": "open",
                    "opened_at": opened_at,
                    "fixed_at": None,
                    "elapsed_seconds": round(elapsed_s, 3),
                }
            )

        # Group run history by adapter_sha256 (environment/grader version).
        versions_order: list[str] = []
        by_version: dict[str, dict[str, Any]] = {}
        for run in approved_runs:
            sha = run.adapter_sha256
            if sha not in by_version:
                versions_order.append(sha)
                by_version[sha] = {
                    "adapter_sha256": sha,
                    "short_sha": sha[:12],
                    "run_count": 0,
                    "latest_run_id": run.run_id,
                    "latest_outcome": run.outcome,
                    "latest_exit_code": run.exit_code,
                    "latest_at": run.started_at,
                    "summary": run.summary,
                }
            by_version[sha]["run_count"] += 1

        # Repro commands for failing cases in latest approved run.
        repro_failures: list[dict[str, Any]] = []
        if latest_approved:
            for res in latest_approved.results:
                if res.status != "passed":
                    repro_failures.append(
                        {
                            "case_id": res.case_id,
                            "title": res.title,
                            "status": res.status,
                            "error": res.error,
                            "failed_assertions": [
                                a.model_dump(mode="json") for a in res.assertions if not a.passed
                            ],
                            "repro_command": (
                                f"env-factory regression check {self.suite_dir} "
                                f"--case {res.case_id} --evidence-dir {self.evidence_dir}"
                            ),
                        }
                    )

        training_sessions = self.list_training_sessions()
        failing_gpu_hours = round(
            sum(s.gpu_hours for s in training_sessions if s.trained_on_failing_version), 4
        )
        failing_wall_seconds = round(
            sum(s.duration_seconds for s in training_sessions if s.trained_on_failing_version), 3
        )

        return {
            "suite_id": suite.suite_id,
            "title": suite.title,
            "current_adapter_sha256": current_adapter_sha,
            "latest_approved_run": latest_approved.model_dump(mode="json") if latest_approved else None,
            "adapter_changed_since_latest_run": (
                latest_approved is not None and latest_approved.adapter_sha256 != current_adapter_sha
            ),
            "comparison_with_previous": comparison,
            "failing_cases": repro_failures,
            "failure_windows": failure_windows,
            "history_by_version": [by_version[sha] for sha in versions_order],
            "total_runs": len(all_runs),
            "training_summary": {
                "session_count": len(training_sessions),
                "failing_version_gpu_hours": failing_gpu_hours,
                "failing_version_wall_seconds": failing_wall_seconds,
                "recent_sessions": [s.model_dump(mode="json") for s in training_sessions[:10]],
            },
        }

    def export_csv(self, *, run_id: str | None = None) -> str:
        """Render suite report or single-run evidence as CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        if run_id is None:
            report = self.build_suite_report()
            writer.writerow(
                ["case_id", "title", "requirement_id", "approval_status", "sha256", "reviewer", "reviewed_at"]
            )
            for c in report["cases"]:
                dec = c.get("decision") or {}
                writer.writerow(
                    [
                        c["id"],
                        c["title"],
                        c["requirement_id"],
                        c["approval_status"],
                        c["sha256"],
                        dec.get("reviewer", ""),
                        dec.get("timestamp", ""),
                    ]
                )
        else:
            run = self.load_run(run_id)
            writer.writerow(
                [
                    "run_id",
                    "case_id",
                    "title",
                    "requirement_id",
                    "approval_status",
                    "status",
                    "duration_ms",
                    "case_sha256",
                    "adapter_sha256",
                    "error",
                ]
            )
            for res in run.results:
                writer.writerow(
                    [
                        run.run_id,
                        res.case_id,
                        res.title,
                        res.requirement_id,
                        res.approval_status,
                        res.status,
                        round(res.duration_ms, 2),
                        res.case_sha256,
                        run.adapter_sha256,
                        res.error or "",
                    ]
                )
        return buf.getvalue()
