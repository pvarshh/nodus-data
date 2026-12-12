"""Bounded, process-group-isolated subprocess runner for regression workers, graders, and workloads.

Guarantees:
  - Always runs with shell=False and start_new_session=True (isolated process group).
  - Kills the entire process group (SIGKILL) and reaps the child on timeout (no orphan/zombie leaks).
  - Drains stdout/stderr concurrently with hard byte caps so massive floods cannot OOM or deadlock.
  - Decodes output with UTF-8 errors="replace" so binary/corrupt bytes never crash the controller.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class BoundedProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    stdout_truncated: bool
    stderr_truncated: bool


def kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate the entire process group of proc, falling back to proc.kill()."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        with contextlib.suppress(Exception):
            proc.kill()


def _drain_stream(
    stream: Any,
    max_bytes: int,
    out_chunks: list[bytes],
    truncated_flag: list[bool],
) -> None:
    kept = 0
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if kept < max_bytes:
                remaining = max_bytes - kept
                if len(chunk) <= remaining:
                    out_chunks.append(chunk)
                    kept += len(chunk)
                else:
                    out_chunks.append(chunk[:remaining])
                    kept += remaining
                    truncated_flag[0] = True
            else:
                truncated_flag[0] = True
    except Exception:
        pass
    finally:
        with contextlib.suppress(Exception):
            stream.close()


def _feed_stdin(stream: Any, data: bytes) -> None:
    try:
        if data:
            stream.write(data)
            stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        with contextlib.suppress(Exception):
            stream.close()


def run_bounded_subprocess(
    argv: list[str],
    *,
    stdin_bytes: bytes = b"",
    timeout_s: float = 30.0,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    max_stdout_bytes: int = 4 * 1024 * 1024,
    max_stderr_bytes: int = 64 * 1024,
) -> BoundedProcessResult:
    """Execute argv in a new session with bounded stdout/stderr capture and process-group kill on timeout."""
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        start_new_session=True,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_trunc = [False]
    err_trunc = [False]

    t_in = threading.Thread(target=_feed_stdin, args=(proc.stdin, stdin_bytes), daemon=True)
    t_out = threading.Thread(
        target=_drain_stream, args=(proc.stdout, max_stdout_bytes, out_chunks, out_trunc), daemon=True
    )
    t_err = threading.Thread(
        target=_drain_stream, args=(proc.stderr, max_stderr_bytes, err_chunks, err_trunc), daemon=True
    )
    t_in.start()
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_process_group(proc)
        with contextlib.suppress(Exception):
            proc.wait(timeout=3.0)
    except KeyboardInterrupt:
        kill_process_group(proc)
        with contextlib.suppress(Exception):
            proc.wait(timeout=2.0)
        raise
    finally:
        t_in.join(timeout=1.0)
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)

    stdout_text = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr_text = b"".join(err_chunks).decode("utf-8", errors="replace")
    return BoundedProcessResult(
        returncode=None if timed_out else proc.returncode,
        stdout=stdout_text,
        stderr=stderr_text,
        timed_out=timed_out,
        stdout_truncated=out_trunc[0],
        stderr_truncated=err_trunc[0],
    )
