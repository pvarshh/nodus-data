"""OS-level isolated subprocess/container sandbox for untrusted plugin & verifier execution.

Defense layers enforced at the operating system level (beyond AST static_audit):
  1. Isolated subprocess in a new process group/session (hard SIGKILL of entire tree on timeout).
  2. Strict POSIX rlimits: per-call RLIMIT_CPU budget, RLIMIT_AS (memory), RLIMIT_NOFILE (FDs),
     RLIMIT_NPROC (process/fork cap), RLIMIT_FSIZE (file size), RLIMIT_CORE (0).
  3. Cleaned environment (zero inherited host secrets/tokens; isolated HOME/TMPDIR).
  4. Isolated per-worker temporary working directory (0o700, removed on teardown).
  5. Linux Landlock LSM filesystem confinement (read-write sandbox_dir + read-only Python
     stdlib/site-packages/shared-libs; kernel-enforced EACCES everywhere else) and Landlock
     ABI v4+ TCP network confinement (blocking bind/connect).
  6. Unprivileged network namespace isolation (`unshare --user --net`) when supported by kernel.
  7. Belt-and-suspenders Python sys.addaudithook guard (blocks ctypes/dlopen, raw sockets,
     subprocess/fork, and out-of-sandbox file/FD/sqlite access on non-Landlock platforms too).
  8. Optional Docker container wrapper (`container_image`) for full container isolation.
"""

from __future__ import annotations

import copy
import functools
import inspect
import json
import math
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cloudpickle
from pydantic import BaseModel, ConfigDict, Field, field_validator

import env_factory
from env_factory.core.plugin import Verifier, VerticalPlugin
from env_factory.core.types import (
    Action,
    EpisodeTrace,
    Observation,
    Snapshot,
    StepRecord,
    StepResult,
    TaskSpec,
    VerificationResult,
    WorldInstance,
    WorldSpec,
)

_PICKLE_LOCK = threading.Lock()
_UNSHARE_NET_CACHE: bool | None = None
_UNSHARE_PROBE_LOCK = threading.Lock()

_RUNTIME_PREFIXES = (
    "env_factory.core",
    "env_factory.verifier",
    "env_factory.plugins",
)
_STDLIB_AND_DEPS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {
        "builtins",
        "pydantic",
        "pydantic_core",
        "jsonschema",
        "cloudpickle",
        "typing_extensions",
        "referencing",
        "attrs",
        "annotated_types",
    }
)


class SandboxViolationError(RuntimeError):
    """Base error raised when sandboxed execution violates an OS isolation or resource policy."""


class SandboxTimeoutError(SandboxViolationError, TimeoutError):
    """Raised when sandboxed execution exceeds the configured wall-clock timeout."""


class SandboxResourceError(SandboxViolationError):
    """Raised when sandboxed code triggers a kernel/OS resource or confinement limit."""


class SandboxCrashError(SandboxViolationError):
    """Raised when the sandboxed worker exits unexpectedly or is killed by a signal."""


class SandboxConfig(BaseModel):
    """Configuration for OS-level isolated plugin and verifier execution."""

    model_config = ConfigDict(frozen=True)

    timeout_s: float = Field(default=5.0, gt=0.0)
    cpu_time_limit_s: int = Field(default=3, ge=1)
    memory_limit_mb: int = Field(default=512, ge=128)
    max_open_files: int = Field(default=64, ge=16)
    max_processes: int = Field(default=0, ge=0)
    max_file_size_mb: int = Field(default=8, ge=1)
    enable_landlock: bool = True
    enable_network_namespace: bool = True
    enable_audit_hook: bool = True
    fail_if_unisolated: bool = False
    container_image: str | None = None
    extra_env: dict[str, str] = Field(default_factory=dict)
    max_ipc_bytes: int = Field(default=32 * 1024 * 1024, ge=4096)

    @field_validator("container_image", mode="before")
    @classmethod
    def _validate_container_image(cls, v: Any) -> Any:
        if v is None:
            return None
        if not isinstance(v, str) or not v.strip():
            raise ValueError("container_image must be a non-empty string or None")
        s = v.strip()
        if s.startswith("-") or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in s):
            raise ValueError(f"Invalid container_image reference: {v!r}")
        return s

    @field_validator("timeout_s", mode="before")
    @classmethod
    def _validate_timeout(cls, v: Any) -> Any:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError("timeout_s must be a finite positive number")
        return float(v)

    @field_validator(
        "cpu_time_limit_s",
        "memory_limit_mb",
        "max_open_files",
        "max_processes",
        "max_file_size_mb",
        "max_ipc_bytes",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Integer resource limits cannot be bool")
        return v


@dataclass(frozen=True)
class SandboxIsolationInfo:
    """Observed OS isolation mechanisms active inside a live SandboxWorker."""

    pid: int
    sandbox_dir: str
    landlock_active: bool
    landlock_abi: int
    network_namespace_active: bool
    container_active: bool
    audit_hook_active: bool
    rlimits: dict[str, list[int]]
    landlock_net_active: bool = False


def _probe_unshare_network_namespace() -> bool:
    global _UNSHARE_NET_CACHE
    with _UNSHARE_PROBE_LOCK:
        if _UNSHARE_NET_CACHE is not None:
            return _UNSHARE_NET_CACHE
        if sys.platform != "linux" or shutil.which("unshare") is None:
            _UNSHARE_NET_CACHE = False
            return False
        try:
            proc = subprocess.run(
                ["unshare", "--user", "--net", "true"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
            _UNSHARE_NET_CACHE = proc.returncode == 0
        except Exception:
            _UNSHARE_NET_CACHE = False
        return _UNSHARE_NET_CACHE


def _is_runtime_module(mod_name: str) -> bool:
    if not mod_name or mod_name == "__main__":
        return False
    if mod_name == "env_factory":
        return True
    if any(mod_name == p or mod_name.startswith(f"{p}.") for p in _RUNTIME_PREFIXES):
        return True
    root = mod_name.split(".")[0]
    return root.startswith("_") or root in _STDLIB_AND_DEPS


def _discover_user_modules(obj: Any) -> list[types.ModuleType]:
    visited: set[int] = set()
    found: set[str] = set()

    def _rec(mod_name: str | None) -> None:
        if mod_name and not _is_runtime_module(mod_name) and mod_name in sys.modules:
            found.add(mod_name)

    def _walk(item: Any, depth: int = 0) -> None:
        if depth > 32 or item is None or isinstance(item, (bool, int, float, str, bytes, bytearray)):
            return
        oid = id(item)
        if oid in visited:
            return
        visited.add(oid)

        if inspect.ismodule(item):
            _rec(getattr(item, "__name__", None))
            return
        if isinstance(item, functools.partial):
            _walk(item.func, depth + 1)
            for a in item.args:
                _walk(a, depth + 1)
            for v in (item.keywords or {}).values():
                _walk(v, depth + 1)
            return
        if isinstance(item, (list, tuple, set, frozenset)):
            for e in item:
                _walk(e, depth + 1)
            return
        if isinstance(item, dict):
            for v in item.values():
                _walk(v, depth + 1)
            return
        if inspect.isclass(item):
            mod = getattr(item, "__module__", None)
            _rec(mod)
            if mod and _is_runtime_module(mod):
                return
            for b in item.__mro__[1:]:
                if b is not object:
                    _walk(b, depth + 1)
            for m in item.__dict__.values():
                if isinstance(m, (staticmethod, classmethod)):
                    _walk(m.__func__, depth + 1)
                elif isinstance(m, property):
                    _walk(m.fget, depth + 1)
                elif inspect.isfunction(m) or inspect.isclass(m) or inspect.ismodule(m):
                    _walk(m, depth + 1)
            return
        if inspect.isfunction(item) or inspect.ismethod(item):
            target = item.__func__ if inspect.ismethod(item) else item
            mod = getattr(target, "__module__", None)
            _rec(mod)
            if mod and _is_runtime_module(mod):
                return
            if target.__closure__:
                for cell in target.__closure__:
                    try:
                        _walk(cell.cell_contents, depth + 1)
                    except ValueError:
                        continue
            if target.__defaults__:
                for d in target.__defaults__:
                    _walk(d, depth + 1)
            if target.__kwdefaults__:
                for d in target.__kwdefaults__.values():
                    _walk(d, depth + 1)
            fn_globals = getattr(target, "__globals__", {})
            code_obj = getattr(target, "__code__", None)
            if code_obj is not None and fn_globals:
                for gname in code_obj.co_names:
                    if gname in fn_globals:
                        _walk(fn_globals[gname], depth + 1)
            return
        if inspect.isbuiltin(item) or inspect.isroutine(item):
            return
        cls = item.__class__
        _walk(cls, depth + 1)
        try:
            inst_dict = vars(item)
        except TypeError:
            inst_dict = {}
        for v in inst_dict.values():
            _walk(v, depth + 1)

    _walk(obj)
    return [
        sys.modules[n]
        for n in sorted(found)
        if isinstance(sys.modules.get(n), types.ModuleType)
    ]


def _dumps_by_value(obj: Any) -> bytes:
    user_mods = _discover_user_modules(obj)
    with _PICKLE_LOCK:
        added: list[types.ModuleType] = []
        try:
            list_fn = getattr(cloudpickle, "list_registry_pickle_by_value", None)
            already = set(list_fn()) if callable(list_fn) else set()
            for mod in user_mods:
                if mod.__name__ not in already:
                    cloudpickle.register_pickle_by_value(mod)
                    added.append(mod)
            return cloudpickle.dumps(obj)
        finally:
            for mod in reversed(added):
                try:
                    cloudpickle.unregister_pickle_by_value(mod)
                except Exception:
                    pass


def _build_clean_pythonpath() -> str:
    """Compute minimal PYTHONPATH containing only env_factory and its site-packages."""
    pkg_parent = str(Path(env_factory.__file__).resolve().parent.parent)
    candidates: list[str] = [pkg_parent]
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry)
        if "site-packages" in p.parts or "dist-packages" in p.parts:
            candidates.append(str(p.resolve()))
    return os.pathsep.join(dict.fromkeys(candidates))


_SANDBOX_WORKER_SCRIPT = r"""
import collections
import copy
import ctypes
import dataclasses
import errno
import functools
import hashlib
import itertools
import json
import linecache
import math
import os
import re
import resource
import struct
import sys
import sysconfig
import traceback

# Isolate binary IPC stdout from any print() calls inside untrusted plugins.
_ipc_out_fd = os.dup(1)
os.dup2(2, 1)
_ipc_in_fd = 0

import cloudpickle
import jsonschema
import pydantic
import env_factory.core.runner
import env_factory.core.state
import env_factory.core.types
import env_factory.verifier.base
import env_factory.verifier.checks


def _read_exact(fd: int, count: int) -> bytes | None:
    chunks = []
    got = 0
    while got < count:
        chunk = os.read(fd, count - got)
        if not chunk:
            return None
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise BrokenPipeError("IPC pipe closed")
        written += n


def _collect_readonly_runtime_paths(sandbox_dir: str) -> tuple[list[str], list[str]]:
    sandbox_real = os.path.realpath(sandbox_dir)
    ro_dirs: set[str] = set()
    ro_files: set[str] = set()

    sc_paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        val = sc_paths.get(key)
        if val:
            ro_dirs.add(val)

    for pfx in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if pfx:
            lib_sub = os.path.join(pfx, "lib")
            if os.path.isdir(lib_sub):
                ro_dirs.add(lib_sub)
            lib64_sub = os.path.join(pfx, "lib64")
            if os.path.isdir(lib64_sub):
                ro_dirs.add(lib64_sub)

    ef_pkg_dir = os.path.dirname(os.path.realpath(env_factory.__file__))
    ro_dirs.add(ef_pkg_dir)

    for entry in sys.path:
        if not entry:
            continue
        real_e = os.path.realpath(entry)
        if real_e == sandbox_real or real_e in ("/", "/etc", "/tmp", "/var", "/home", "/root"):
            continue
        parts = real_e.split(os.sep)
        if (
            "site-packages" in parts
            or "dist-packages" in parts
            or any(part.startswith("python3") or part == "Python" for part in parts)
        ):
            if os.path.isdir(real_e):
                ro_dirs.add(real_e)
            elif os.path.isfile(real_e):
                ro_files.add(real_e)

    for sys_lib in ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/local/lib"):
        if os.path.isdir(sys_lib):
            ro_dirs.add(sys_lib)

    if os.path.isfile("/etc/ld.so.cache"):
        ro_files.add("/etc/ld.so.cache")

    resolved_dirs: list[str] = []
    for d in sorted(ro_dirs):
        try:
            rd = os.path.realpath(d)
            if os.path.isdir(rd) and rd not in ("/", "/etc", "/tmp", "/var", "/home", "/root") and rd != sandbox_real:
                resolved_dirs.append(rd)
        except OSError:
            continue

    resolved_files: list[str] = []
    for f in sorted(ro_files):
        try:
            rf = os.path.realpath(f)
            if os.path.isfile(rf):
                resolved_files.append(rf)
        except OSError:
            continue

    return sorted(set(resolved_dirs)), sorted(set(resolved_files))


def _apply_landlock(
    sandbox_dir: str,
    ro_dirs: list[str],
    ro_files: list[str],
    *,
    restrict_network: bool = True,
) -> tuple[bool, int, bool]:
    if sys.platform != "linux":
        return False, 0, False
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return False, 0, False

    SYS_landlock_create_ruleset = 444
    SYS_landlock_add_rule = 445
    SYS_landlock_restrict_self = 446
    LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
    LANDLOCK_RULE_PATH_BENEATH = 1
    PR_SET_NO_NEW_PRIVS = 38

    abi = libc.syscall(SYS_landlock_create_ruleset, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    if abi <= 0:
        return False, 0, False

    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        return False, 0, False

    class LandlockRulesetAttrV1(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class LandlockRulesetAttrV4(ctypes.Structure):
        _fields_ = [
            ("handled_access_fs", ctypes.c_uint64),
            ("handled_access_net", ctypes.c_uint64),
        ]

    class LandlockPathBeneathAttr(ctypes.Structure):
        _pack_ = 1
        _fields_ = [
            ("allowed_access", ctypes.c_uint64),
            ("parent_fd", ctypes.c_int32),
        ]

    handled_fs = (1 << 13) - 1
    if abi >= 2:
        handled_fs |= (1 << 13)
    if abi >= 3:
        handled_fs |= (1 << 14)

    ro_dir_access = ((1 << 0) | (1 << 2) | (1 << 3)) & handled_fs
    ro_file_access = (1 << 2) & handled_fs

    net_active = False
    ruleset_fd = -1
    if abi >= 4 and restrict_network:
        handled_net = (1 << 0) | (1 << 1)
        attr_v4 = LandlockRulesetAttrV4(
            handled_access_fs=handled_fs,
            handled_access_net=handled_net,
        )
        ruleset_fd = libc.syscall(
            SYS_landlock_create_ruleset, ctypes.byref(attr_v4), ctypes.sizeof(attr_v4), 0
        )
        if ruleset_fd >= 0:
            net_active = True

    if ruleset_fd < 0:
        attr_v1 = LandlockRulesetAttrV1(handled_access_fs=handled_fs)
        ruleset_fd = libc.syscall(
            SYS_landlock_create_ruleset, ctypes.byref(attr_v1), ctypes.sizeof(attr_v1), 0
        )
        if ruleset_fd < 0:
            return False, 0, False

    def _add_path_rule(path_str: str, access_mask: int) -> bool:
        try:
            pfd = os.open(path_str, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return False
        try:
            rule = LandlockPathBeneathAttr(allowed_access=access_mask, parent_fd=pfd)
            rc_inner = libc.syscall(
                SYS_landlock_add_rule,
                ruleset_fd,
                LANDLOCK_RULE_PATH_BENEATH,
                ctypes.byref(rule),
                0,
            )
            return rc_inner == 0
        finally:
            os.close(pfd)

    try:
        if not _add_path_rule(sandbox_dir, handled_fs):
            return False, 0, False
        for rdir in ro_dirs:
            _add_path_rule(rdir, ro_dir_access)
        for rfile in ro_files:
            _add_path_rule(rfile, ro_file_access)

        rc = libc.syscall(SYS_landlock_restrict_self, ruleset_fd, 0)
        if rc != 0:
            return False, 0, False
    finally:
        os.close(ruleset_fd)

    del libc
    return True, int(abi), net_active


def _set_clamped_rlimit(res_id: int, soft: int, hard: int) -> list[int] | None:
    try:
        cur_soft, cur_hard = resource.getrlimit(res_id)
        if cur_hard != resource.RLIM_INFINITY:
            hard = min(hard, cur_hard)
            soft = min(soft, hard)
        resource.setrlimit(res_id, (soft, hard))
        new_soft, new_hard = resource.getrlimit(res_id)
        return [int(new_soft), int(new_hard)]
    except (ValueError, OSError, AttributeError):
        return None


def _install_audit_hook(
    sandbox_dir: str,
    ro_dirs: list[str],
    ro_files: list[str],
    protected_fds: frozenset[int],
) -> bool:
    sandbox_real = os.path.realpath(sandbox_dir)
    sandbox_prefix = sandbox_real if sandbox_real.endswith(os.sep) else sandbox_real + os.sep

    ro_dir_prefixes = tuple(
        (d, d if d.endswith(os.sep) else d + os.sep) for d in ro_dirs
    )
    ro_file_set = frozenset(ro_files)
    ef_src_parent = os.path.dirname(os.path.dirname(os.path.realpath(env_factory.__file__)))

    _BLOCKED_EXEC_EVENTS = frozenset({
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.spawn",
        "ctypes.dlopen",
        "ctypes.dlsym",
        "ctypes.dlsym/handle",
        "ctypes.CFunctionType",
        "ctypes.addressof",
        "ctypes.ObjPtr",
        "ctypes.string_at",
        "ctypes.wstring_at",
        "ctypes.memmove",
        "ctypes.memset",
        "socket.__new__",
        "socket.connect",
        "socket.bind",
        "socket.sendto",
        "socket.sendmsg",
        "urllib.Request",
        "http.client.connect",
        "ftplib.connect",
        "smtplib.connect",
        "telnetlib.Telnet.open",
        "webbrowser.open",
    })
    _WRITE_PATH_EVENTS = frozenset({
        "os.mkdir",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.rename",
        "os.replace",
        "os.chmod",
        "os.chown",
        "os.truncate",
        "os.symlink",
        "os.link",
    })
    _READ_DIR_EVENTS = frozenset({
        "os.listdir",
        "os.scandir",
        "pathlib.Path.glob",
        "pathlib.Path.rglob",
    })

    _WRITE_FLAGS = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 64)
        | getattr(os, "O_TRUNC", 512)
        | getattr(os, "O_APPEND", 1024)
    )

    def _decode_path(p: object) -> str | None:
        if isinstance(p, bytes):
            try:
                p = os.fsdecode(p)
            except Exception:
                return None
        if not isinstance(p, str):
            try:
                p = os.fspath(p)
            except Exception:
                return None
        return p if p else None

    def _matches_sandbox(abs_p: str) -> bool:
        norm_p = os.path.normpath(abs_p)
        if norm_p == sandbox_real or norm_p.startswith(sandbox_prefix):
            return True
        try:
            real_p = os.path.realpath(abs_p)
            return real_p == sandbox_real or real_p.startswith(sandbox_prefix)
        except Exception:
            return False

    def _matches_readonly(abs_p: str) -> bool:
        norm_p = os.path.normpath(abs_p)
        if norm_p == ef_src_parent:
            return True
        if norm_p in ro_file_set:
            return True
        for d, dpfx in ro_dir_prefixes:
            if norm_p == d or norm_p.startswith(dpfx):
                return True
        try:
            real_p = os.path.realpath(abs_p)
        except Exception:
            return False
        if real_p in ro_file_set:
            return True
        for d, dpfx in ro_dir_prefixes:
            if real_p == d or real_p.startswith(dpfx):
                return True
        return False

    def _is_within_sandbox(p: object, *, allow_readonly: bool = False) -> bool:
        if isinstance(p, int):
            if p < 0 or p in protected_fds or p in (0, 1, 2):
                return False
            if sys.platform == "linux":
                try:
                    fd_target = os.readlink(f"/proc/self/fd/{p}")
                except OSError:
                    return False
                if _matches_sandbox(fd_target):
                    return True
                if allow_readonly and _matches_readonly(fd_target):
                    return True
                return False
            return False

        s = _decode_path(p)
        if s is None:
            return False
        abs_p = os.path.abspath(s) if not os.path.isabs(s) else s
        if _matches_sandbox(abs_p):
            return True
        if allow_readonly and _matches_readonly(abs_p):
            return True
        return False

    def _is_readonly_open(args: tuple) -> bool:
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if flags & _WRITE_FLAGS:
            return False
        if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "+", "x")):
            return False
        return True

    def _hook(event: str, args: tuple) -> None:
        if event in _BLOCKED_EXEC_EVENTS:
            raise PermissionError(f"Sandbox audit policy blocked '{event}'")
        if event == "sqlite3.connect" and args:
            db_arg = _decode_path(args[0])
            if db_arg is None:
                raise PermissionError("Sandbox audit policy blocked sqlite3.connect with non-path argument")
            if db_arg == ":memory:":
                return
            if db_arg.startswith("file:"):
                raise PermissionError(f"Sandbox audit policy blocked sqlite3 URI '{db_arg}'")
            abs_db = os.path.abspath(db_arg) if not os.path.isabs(db_arg) else db_arg
            if not _matches_sandbox(abs_db):
                raise PermissionError(f"Sandbox audit policy blocked sqlite3.connect outside sandbox_dir: {db_arg!r}")
            return
        if event == "open" and args:
            target = args[0]
            ro_ok = _is_readonly_open(args)
            if not _is_within_sandbox(target, allow_readonly=ro_ok):
                raise PermissionError(f"Sandbox audit policy blocked 'open' outside sandbox_dir: {target!r}")
            return
        if event in _READ_DIR_EVENTS and args:
            target = args[0]
            if not _is_within_sandbox(target, allow_readonly=True):
                raise PermissionError(f"Sandbox audit policy blocked '{event}' outside sandbox_dir: {target!r}")
            return
        if event in _WRITE_PATH_EVENTS and args:
            target = args[0]
            if not _is_within_sandbox(target, allow_readonly=False):
                raise PermissionError(f"Sandbox audit policy blocked '{event}' outside sandbox_dir: {target!r}")
            if event in ("os.rename", "os.replace", "os.symlink", "os.link") and len(args) >= 2:
                if not _is_within_sandbox(args[1], allow_readonly=False):
                    raise PermissionError(
                        f"Sandbox audit policy blocked '{event}' destination outside sandbox_dir: {args[1]!r}"
                    )

    sys.addaudithook(_hook)
    return True


# Step 1: Read configuration JSON frame from parent.
cfg_hdr = _read_exact(_ipc_in_fd, 4)
if cfg_hdr is None:
    raise SystemExit(1)
(cfg_len,) = struct.unpack(">I", cfg_hdr)
cfg_raw = _read_exact(_ipc_in_fd, cfg_len)
if cfg_raw is None:
    raise SystemExit(1)
cfg = json.loads(cfg_raw.decode("utf-8"))

sandbox_dir = cfg["sandbox_dir"]
os.chdir(sandbox_dir)
max_ipc_bytes = int(cfg["max_ipc_bytes"])
ro_dirs, ro_files = _collect_readonly_runtime_paths(sandbox_dir)

# Step 2: Activate Linux Landlock LSM filesystem (+ ABI v4 TCP) confinement BEFORE untrusted code runs.
landlock_active = False
landlock_abi = 0
landlock_net_active = False
if cfg.get("enable_landlock", True):
    landlock_active, landlock_abi, landlock_net_active = _apply_landlock(
        sandbox_dir,
        ro_dirs,
        ro_files,
        restrict_network=bool(cfg.get("enable_network_namespace", True)),
    )

# Step 3: Apply strict POSIX rlimits.
active_rlimits = {}
r = _set_clamped_rlimit(resource.RLIMIT_CORE, 0, 0)
if r is not None:
    active_rlimits["RLIMIT_CORE"] = r

fsize_bytes = int(cfg["max_file_size_mb"]) * 1024 * 1024
r = _set_clamped_rlimit(resource.RLIMIT_FSIZE, fsize_bytes, fsize_bytes)
if r is not None:
    active_rlimits["RLIMIT_FSIZE"] = r

nofile = int(cfg["max_open_files"])
r = _set_clamped_rlimit(resource.RLIMIT_NOFILE, nofile, nofile)
if r is not None:
    active_rlimits["RLIMIT_NOFILE"] = r

# Enforce per-call RLIMIT_CPU budget (advancing soft limit before each RPC while preserving hard ceiling
# so persistent SandboxedEnvRunner workers do not die from cumulative CPU across normal rollouts).
cpu_s = int(cfg["cpu_time_limit_s"])
_cpu_hard_ceiling: int | None = None
try:
    _cur_cpu_soft, _cur_cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
    _cpu_hard_ceiling = int(_cur_cpu_hard)
    _ru0 = resource.getrusage(resource.RUSAGE_SELF)
    _init_soft = max(cpu_s, int(math.ceil(_ru0.ru_utime + _ru0.ru_stime + cpu_s)))
    if _cur_cpu_hard != resource.RLIM_INFINITY:
        _init_soft = min(_init_soft, int(_cur_cpu_hard))
    resource.setrlimit(resource.RLIMIT_CPU, (_init_soft, _cur_cpu_hard))
    active_rlimits["RLIMIT_CPU"] = [int(cpu_s), int(_cur_cpu_hard)]
except (ValueError, OSError, AttributeError):
    _cpu_hard_ceiling = None


def _arm_per_call_cpu_limit() -> None:
    if _cpu_hard_ceiling is None:
        return
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        used = ru.ru_utime + ru.ru_stime
        soft = max(1, int(math.ceil(used + cpu_s)))
        if _cpu_hard_ceiling != resource.RLIM_INFINITY:
            soft = min(soft, _cpu_hard_ceiling)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, _cpu_hard_ceiling))
    except (ValueError, OSError):
        pass


if hasattr(resource, "RLIMIT_AS"):
    mem_bytes = int(cfg["memory_limit_mb"]) * 1024 * 1024
    r = _set_clamped_rlimit(resource.RLIMIT_AS, mem_bytes, mem_bytes)
    if r is not None:
        active_rlimits["RLIMIT_AS"] = r

if hasattr(resource, "RLIMIT_NPROC"):
    nproc = int(cfg["max_processes"])
    r = _set_clamped_rlimit(resource.RLIMIT_NPROC, nproc, nproc)
    if r is not None:
        active_rlimits["RLIMIT_NPROC"] = r

# Step 4: Install belt-and-suspenders Python audit hook.
audit_hook_active = False
if cfg.get("enable_audit_hook", True):
    audit_hook_active = _install_audit_hook(
        sandbox_dir,
        ro_dirs,
        ro_files,
        frozenset({_ipc_in_fd, _ipc_out_fd}),
    )

# Step 5: Signal readiness and active isolation telemetry.
ready_payload = json.dumps({
    "landlock_active": landlock_active,
    "landlock_abi": landlock_abi,
    "landlock_net_active": landlock_net_active,
    "audit_hook_active": audit_hook_active,
    "rlimits": active_rlimits,
}).encode("utf-8")
_write_all(_ipc_out_fd, b"RDY!" + struct.pack(">I", len(ready_payload)) + ready_payload)

# Step 6: Persistent isolated RPC loop.
_runner = None
while True:
    hdr = _read_exact(_ipc_in_fd, 4)
    if hdr is None:
        break
    (length,) = struct.unpack(">I", hdr)
    if length > max_ipc_bytes:
        err_out = cloudpickle.dumps(("err", "SandboxResourceError", 0, f"IPC request exceeds limit ({length} > {max_ipc_bytes})"))
        _write_all(_ipc_out_fd, struct.pack(">I", len(err_out)) + err_out)
        break
    payload = _read_exact(_ipc_in_fd, length)
    if payload is None:
        break
    _arm_per_call_cpu_limit()
    try:
        cmd, body = cloudpickle.loads(payload)
        if cmd == "call":
            fn, args, kwargs = body
            res = fn(*args, **kwargs)
        elif cmd == "runner_init":
            (plugin,) = body
            _runner = env_factory.core.runner.EnvRunner(plugin)
            res = _runner.world_spec
        elif cmd == "runner_export_state":
            if _runner is None:
                raise RuntimeError("SandboxedEnvRunner worker not initialized")
            res = (
                copy.deepcopy(_runner._world),
                copy.deepcopy(_runner._task),
                copy.deepcopy(_runner._initial_state),
                _runner._initial_state_hash,
                copy.deepcopy(_runner._initial_visible_state),
                _runner._store.read() if _runner._store is not None else None,
                copy.deepcopy(_runner._trace),
                _runner._step_index,
                _runner._terminated,
                _runner._truncated,
                copy.deepcopy(_runner._last_verification),
            )
        elif cmd == "runner_import_state":
            if _runner is None:
                raise RuntimeError("SandboxedEnvRunner worker not initialized")
            (
                w_val,
                t_val,
                init_s,
                init_h,
                init_vis,
                cur_s,
                tr_val,
                s_idx,
                term_val,
                trunc_val,
                last_ver,
            ) = body
            _runner._world = copy.deepcopy(w_val)
            _runner._task = copy.deepcopy(t_val)
            _runner._initial_state = copy.deepcopy(init_s)
            _runner._initial_state_hash = init_h
            _runner._initial_visible_state = copy.deepcopy(init_vis)
            _runner._store = (
                env_factory.core.state.StateStore(cur_s) if cur_s is not None else None
            )
            _runner._trace = list(copy.deepcopy(tr_val))
            _runner._step_index = int(s_idx)
            _runner._terminated = bool(term_val)
            _runner._truncated = bool(trunc_val)
            _runner._last_verification = copy.deepcopy(last_ver)
            res = True
        elif cmd == "runner_op":
            method_name, args, kwargs = body
            if _runner is None:
                raise RuntimeError("SandboxedEnvRunner worker not initialized")
            if method_name == "__get_state__":
                res = _runner.state
            elif method_name == "__get_task__":
                res = _runner.current_task
            elif method_name == "__get_world__":
                res = _runner.current_world
            elif method_name == "__is_done__":
                res = _runner.is_done
            else:
                res = getattr(_runner, method_name)(*args, **kwargs)
        else:
            raise ValueError(f"Unknown sandbox command: {cmd!r}")
        out = cloudpickle.dumps(("ok", res))
        if len(out) > max_ipc_bytes:
            out = cloudpickle.dumps(("err", "SandboxResourceError", 0, f"IPC response exceeds limit ({len(out)} > {max_ipc_bytes})"))
    except MemoryError as exc:
        out = cloudpickle.dumps(("err", "MemoryError", errno.ENOMEM, str(exc) or "Memory limit exceeded"))
    except OSError as exc:
        out = cloudpickle.dumps(("err", type(exc).__name__, int(exc.errno or 0), str(exc)))
    except BaseException as exc:
        out = cloudpickle.dumps(("err", type(exc).__name__, 0, str(exc)))
    _write_all(_ipc_out_fd, struct.pack(">I", len(out)) + out)
"""


def _read_exact_fd_with_deadline(
    fd: int,
    count: int,
    deadline: float,
    timeout_s: float,
) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxTimeoutError(f"Sandboxed execution timed out after {timeout_s}s.")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            raise SandboxTimeoutError(f"Sandboxed execution timed out after {timeout_s}s.")
        try:
            chunk = os.read(fd, count - got)
        except BlockingIOError:
            continue
        if not chunk:
            raise EOFError("Sandbox worker closed IPC stream unexpectedly.")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _write_all_fd_with_deadline(
    fd: int,
    data: bytes,
    deadline: float,
    timeout_s: float,
) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SandboxTimeoutError(f"Sandboxed IPC write timed out after {timeout_s}s.")
        _, ready, _ = select.select([], [fd], [], remaining)
        if not ready:
            raise SandboxTimeoutError(f"Sandboxed IPC write timed out after {timeout_s}s.")
        try:
            n = os.write(fd, view[written:])
        except BlockingIOError:
            continue
        if n <= 0:
            raise BrokenPipeError("Sandbox worker stdin closed.")
        written += n


_RESOURCE_ERRNOS = frozenset({1, 11, 12, 13, 24, 27, 101, 113})  # EPERM, EAGAIN, ENOMEM, EACCES, EMFILE, EFBIG, ENETUNREACH, EHOSTUNREACH
_RESOURCE_EXC_NAMES = frozenset({
    "MemoryError",
    "PermissionError",
    "BlockingIOError",
    "SandboxResourceError",
})


_MAX_STDERR_BYTES = 4096


def _drain_stderr(stream: Any, buf: bytearray, lock: threading.Lock) -> None:
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            with lock:
                buf.extend(chunk)
                if len(buf) > _MAX_STDERR_BYTES:
                    del buf[:-_MAX_STDERR_BYTES]
    except (OSError, ValueError):
        pass


def _reap_and_cleanup(
    proc: subprocess.Popen[bytes] | None,
    sandbox_dir: str | None,
    container_name: str | None = None,
    stderr_thread: threading.Thread | None = None,
) -> None:
    if container_name:
        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
            )
        except Exception:
            pass
    if proc is not None:
        try:
            if proc.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except OSError:
                        proc.kill()
                else:
                    proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        except Exception:
            pass
        finally:
            if stderr_thread is not None and stderr_thread.is_alive():
                stderr_thread.join(timeout=1.0)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
    if sandbox_dir:
        shutil.rmtree(sandbox_dir, ignore_errors=True)


class SandboxWorker:
    """OS-isolated subprocess (or container) worker enforcing rlimits, Landlock, netns, and timeouts."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self._config = config or SandboxConfig()
        self._lock = threading.RLock()
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._container_name: str | None = None
        self._stderr_buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._sandbox_dir: str = tempfile.mkdtemp(prefix="env_factory_sbx_")
        os.chmod(self._sandbox_dir, 0o700)
        self._finalizer: weakref.finalize | None = None
        self._isolation_info: SandboxIsolationInfo | None = None
        self._start()

    def _stderr_tail(self) -> str:
        thread = self._stderr_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        with self._stderr_lock:
            return bytes(self._stderr_buf).decode("utf-8", errors="replace").strip()

    @property
    def config(self) -> SandboxConfig:
        return self._config

    @property
    def isolation_info(self) -> SandboxIsolationInfo:
        if self._isolation_info is None:
            raise RuntimeError("SandboxWorker is not running.")
        return self._isolation_info

    @property
    def is_alive(self) -> bool:
        return (not self._closed) and (self._proc is not None) and (self._proc.poll() is None)

    def _start(self) -> None:
        cfg = self._config
        container_active = False
        netns_active = False
        worker_sandbox_dir = self._sandbox_dir

        if cfg.container_image:
            container_active = True
            worker_sandbox_dir = "/tmp/sbx"
            container_name = f"env-factory-sbx-{uuid.uuid4().hex[:12]}"
            self._container_name = container_name
            pkg_parent = str(Path(env_factory.__file__).resolve().parent.parent)
            extra_env_flags: list[str] = []
            for k, v in cfg.extra_env.items():
                if not isinstance(k, str) or not k or "=" in k or "\x00" in k:
                    raise ValueError(f"Invalid extra_env key: {k!r}")
                extra_env_flags.extend(["-e", f"{k}={v}"])
            cmd = [
                "docker",
                "run",
                "-i",
                "--rm",
                "--init",
                f"--name={container_name}",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--memory={cfg.memory_limit_mb}m",
                f"--pids-limit={max(16, cfg.max_processes + 16)}",
                f"--tmpfs=/tmp:rw,noexec,nosuid,size={max(16, cfg.max_file_size_mb * 2)}m",
                "-v",
                f"{pkg_parent}:/opt/env_factory_src:ro",
                "-e",
                "PYTHONPATH=/opt/env_factory_src",
                "-e",
                "HOME=/tmp/sbx",
                "-e",
                "TMPDIR=/tmp/sbx",
                "-e",
                "PYTHONNOUSERSITE=1",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONHASHSEED=0",
                *extra_env_flags,
                cfg.container_image,
                "python3",
                "-c",
                f"import os; os.makedirs('/tmp/sbx', exist_ok=True); exec({repr(_SANDBOX_WORKER_SCRIPT)})",
            ]
            env: dict[str, str] | None = None
        else:
            py_cmd = [sys.executable, "-c", _SANDBOX_WORKER_SCRIPT]
            if cfg.enable_network_namespace and _probe_unshare_network_namespace():
                cmd = ["unshare", "--user", "--net", *py_cmd]
                netns_active = True
            else:
                cmd = py_cmd
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": self._sandbox_dir,
                "TMPDIR": self._sandbox_dir,
                "TEMP": self._sandbox_dir,
                "TMP": self._sandbox_dir,
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
                "PYTHONPATH": _build_clean_pythonpath(),
                **cfg.extra_env,
            }

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self._sandbox_dir,
                bufsize=0,
                close_fds=True,
                start_new_session=(os.name == "posix"),
                env=env,
            )
            assert (
                self._proc.stdin is not None
                and self._proc.stdout is not None
                and self._proc.stderr is not None
            )
            self._stderr_thread = threading.Thread(
                target=_drain_stderr,
                args=(self._proc.stderr, self._stderr_buf, self._stderr_lock),
                name="env-factory-sbx-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
            self._finalizer = weakref.finalize(
                self,
                _reap_and_cleanup,
                self._proc,
                self._sandbox_dir,
                self._container_name,
                self._stderr_thread,
            )
            if hasattr(os, "set_blocking"):
                os.set_blocking(self._proc.stdin.fileno(), False)
                os.set_blocking(self._proc.stdout.fileno(), False)

            boot_timeout = max(15.0, cfg.timeout_s)
            boot_deadline = time.monotonic() + boot_timeout
            init_cfg = json.dumps(
                {
                    "sandbox_dir": worker_sandbox_dir,
                    "cpu_time_limit_s": cfg.cpu_time_limit_s,
                    "memory_limit_mb": cfg.memory_limit_mb,
                    "max_open_files": cfg.max_open_files,
                    "max_processes": cfg.max_processes,
                    "max_file_size_mb": cfg.max_file_size_mb,
                    "enable_landlock": cfg.enable_landlock and (not container_active),
                    "enable_network_namespace": cfg.enable_network_namespace and (not container_active),
                    "enable_audit_hook": cfg.enable_audit_hook,
                    "max_ipc_bytes": cfg.max_ipc_bytes,
                }
            ).encode("utf-8")
            try:
                _write_all_fd_with_deadline(
                    self._proc.stdin.fileno(),
                    struct.pack(">I", len(init_cfg)) + init_cfg,
                    boot_deadline,
                    boot_timeout,
                )
                rdy = _read_exact_fd_with_deadline(
                    self._proc.stdout.fileno(), 4, boot_deadline, boot_timeout
                )
                if rdy != b"RDY!":
                    raise SandboxCrashError("Sandbox worker failed readiness handshake.")
                hdr = _read_exact_fd_with_deadline(
                    self._proc.stdout.fileno(), 4, boot_deadline, boot_timeout
                )
                (meta_len,) = struct.unpack(">I", hdr)
                meta_raw = _read_exact_fd_with_deadline(
                    self._proc.stdout.fileno(), meta_len, boot_deadline, boot_timeout
                )
            except (EOFError, BrokenPipeError, OSError) as exc:
                rc = self._proc.poll()
                if rc is None:
                    try:
                        rc = self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        rc = None
                stderr_tail = self._stderr_tail()
                detail = f": {stderr_tail}" if stderr_tail else ""
                raise SandboxCrashError(
                    f"Sandbox worker exited during startup (returncode={rc}){detail}"
                ) from exc
            meta = json.loads(meta_raw.decode("utf-8"))
            landlock_active = bool(meta.get("landlock_active", False))
            landlock_net_active = bool(meta.get("landlock_net_active", False))
            self._isolation_info = SandboxIsolationInfo(
                pid=self._proc.pid,
                sandbox_dir=self._sandbox_dir,
                landlock_active=landlock_active,
                landlock_abi=int(meta.get("landlock_abi", 0)),
                network_namespace_active=netns_active,
                container_active=container_active,
                audit_hook_active=bool(meta.get("audit_hook_active", False)),
                rlimits=dict(meta.get("rlimits", {})),
                landlock_net_active=landlock_net_active,
            )
            if cfg.fail_if_unisolated and not container_active:
                missing_layers: list[str] = []
                if cfg.enable_landlock and not landlock_active:
                    missing_layers.append("filesystem (Landlock LSM)")
                if cfg.enable_network_namespace and not (netns_active or landlock_net_active):
                    missing_layers.append("network (unshare --net or Landlock ABI v4)")
                if missing_layers:
                    raise SandboxResourceError(
                        f"Kernel isolation unavailable while fail_if_unisolated=True: {', '.join(missing_layers)}"
                    )
        except BaseException:
            self.close()
            raise

    def _rpc(self, cmd: str, body: Any, *, timeout_s: float | None = None) -> Any:
        eff_timeout = self._config.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            raise ValueError("timeout_s must be a finite positive float")

        with self._lock:
            if self._closed or self._proc is None:
                raise SandboxCrashError("SandboxWorker is closed.")
            assert self._proc.stdin is not None and self._proc.stdout is not None
            payload = _dumps_by_value((cmd, body))
            if len(payload) > self._config.max_ipc_bytes:
                raise SandboxResourceError(
                    f"Serialized IPC payload exceeds limit ({len(payload)} > {self._config.max_ipc_bytes})"
                )

            deadline = time.monotonic() + eff_timeout
            in_fd = self._proc.stdin.fileno()
            out_fd = self._proc.stdout.fileno()
            try:
                _write_all_fd_with_deadline(
                    in_fd, struct.pack(">I", len(payload)) + payload, deadline, eff_timeout
                )
                hdr = _read_exact_fd_with_deadline(out_fd, 4, deadline, eff_timeout)
                (resp_len,) = struct.unpack(">I", hdr)
                if resp_len > self._config.max_ipc_bytes:
                    self.close()
                    raise SandboxResourceError(
                        f"Sandbox worker response exceeded IPC limit ({resp_len} > {self._config.max_ipc_bytes})"
                    )
                raw_resp = _read_exact_fd_with_deadline(out_fd, resp_len, deadline, eff_timeout)
            except SandboxTimeoutError:
                self.close()
                raise
            except (EOFError, BrokenPipeError, OSError) as exc:
                rc = self._proc.poll()
                if rc is None:
                    try:
                        rc = self._proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        rc = None
                stderr_tail = self._stderr_tail()
                self.close()
                detail = f": {stderr_tail}" if stderr_tail else ""
                if rc is not None and rc < 0:
                    sig_num = -rc
                    if sig_num in (signal.SIGXCPU, signal.SIGKILL, signal.SIGXFSZ):
                        raise SandboxResourceError(
                            f"Sandbox worker terminated by OS resource limit signal {sig_num}."
                        ) from exc
                    raise SandboxCrashError(
                        f"Sandbox worker killed by signal {sig_num}{detail}"
                    ) from exc
                raise SandboxCrashError(
                    f"Sandbox worker exited unexpectedly (returncode={rc}){detail}"
                ) from exc

            decoded = cloudpickle.loads(raw_resp)
            if decoded[0] == "ok":
                return decoded[1]

            _, exc_name, exc_errno, exc_msg = decoded
            if exc_name in _RESOURCE_EXC_NAMES or exc_errno in _RESOURCE_ERRNOS:
                raise SandboxResourceError(f"{exc_name}: {exc_msg}")
            if exc_name == "ValueError":
                raise ValueError(exc_msg)
            if exc_name == "TypeError":
                raise TypeError(exc_msg)
            if exc_name == "KeyError":
                raise KeyError(exc_msg)
            raise RuntimeError(f"Sandboxed {exc_name}: {exc_msg}")

    def run_callable(
        self,
        fn: Callable[..., Any],
        *args: Any,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Execute an arbitrary callable inside this OS-isolated sandbox worker."""
        return self._rpc("call", (fn, args, kwargs), timeout_s=timeout_s)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            container_name = self._container_name
            stderr_thread = self._stderr_thread
            self._proc = None
            self._container_name = None
            self._stderr_thread = None
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            _reap_and_cleanup(proc, self._sandbox_dir, container_name, stderr_thread)

    def __enter__(self) -> SandboxWorker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class SandboxedEnvRunner:
    """Drop-in OS-sandboxed wrapper around EnvRunner executing untrusted plugins out-of-process."""

    def __init__(
        self,
        plugin: VerticalPlugin,
        *,
        config: SandboxConfig | None = None,
    ) -> None:
        self._plugin = plugin
        self._config = config or SandboxConfig()
        self._worker = SandboxWorker(self._config)
        try:
            self._world_spec: WorldSpec = self._worker._rpc("runner_init", (plugin,))
        except BaseException:
            self._worker.close()
            raise

    @property
    def plugin(self) -> VerticalPlugin:
        return self._plugin

    @property
    def world_spec(self) -> WorldSpec:
        return self._world_spec

    @property
    def isolation_info(self) -> SandboxIsolationInfo:
        return self._worker.isolation_info

    @property
    def current_world(self) -> WorldInstance:
        return self._worker._rpc("runner_op", ("__get_world__", (), {}))

    @property
    def current_task(self) -> TaskSpec:
        return self._worker._rpc("runner_op", ("__get_task__", (), {}))

    @property
    def state(self) -> dict[str, Any]:
        return self._worker._rpc("runner_op", ("__get_state__", (), {}))

    @property
    def is_done(self) -> bool:
        return bool(self._worker._rpc("runner_op", ("__is_done__", (), {})))

    def reset(
        self,
        seed: int = 0,
        *,
        difficulty: int = 1,
        world: WorldInstance | None = None,
        task: TaskSpec | None = None,
    ) -> Observation:
        return self._worker._rpc(
            "runner_op",
            ("reset", (seed,), {"difficulty": difficulty, "world": world, "task": task}),
        )

    def step(self, action: Action | dict[str, Any], *, timeout_s: float | None = None) -> StepResult:
        return self._worker._rpc("runner_op", ("step", (action,), {}), timeout_s=timeout_s)

    def verify(self, *, timeout_s: float | None = None) -> VerificationResult:
        return self._worker._rpc("runner_op", ("verify", (), {}), timeout_s=timeout_s)

    def clone(self) -> SandboxedEnvRunner:
        exported = self._worker._rpc("runner_export_state", ())
        cloned = SandboxedEnvRunner(self._plugin, config=self._config)
        try:
            cloned._worker._rpc("runner_import_state", exported)
        except BaseException:
            cloned.close()
            raise
        return cloned

    def snapshot(self) -> Snapshot:
        return self._worker._rpc("runner_op", ("snapshot", (), {}))

    def restore(self, snapshot: Snapshot) -> Observation:
        return self._worker._rpc("runner_op", ("restore", (snapshot,), {}))

    def replay(
        self,
        actions: Iterable[Action | dict[str, Any]],
        *,
        timeout_s: float | None = None,
    ) -> tuple[list[StepResult], VerificationResult]:
        return self._worker._rpc("runner_op", ("replay", (list(actions),), {}), timeout_s=timeout_s)

    def trace(self) -> EpisodeTrace:
        return self._worker._rpc("runner_op", ("trace", (), {}))

    def close(self) -> None:
        self._worker.close()

    def __enter__(self) -> SandboxedEnvRunner:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class SandboxedVerifier(Verifier):
    """Execute any Verifier inside a fresh OS-sandboxed subprocess worker."""

    def __init__(
        self,
        verifier: Verifier,
        *,
        config: SandboxConfig | None = None,
    ) -> None:
        self._verifier = verifier
        self._config = config or SandboxConfig()

    @property
    def is_deterministic(self) -> bool:
        return self._verifier.is_deterministic

    def verify(
        self,
        *,
        initial_state: dict[str, Any],
        final_state: dict[str, Any],
        trace: tuple[StepRecord, ...],
        task: TaskSpec,
        world_spec: WorldSpec,
    ) -> VerificationResult:
        verifier = self._verifier
        init_copy = copy.deepcopy(initial_state)
        final_copy = copy.deepcopy(final_state)

        def _invoke(v: Verifier, init_s: dict[str, Any], fin_s: dict[str, Any], tr: tuple[StepRecord, ...], t: TaskSpec, ws: WorldSpec) -> VerificationResult:
            return v.verify(
                initial_state=init_s,
                final_state=fin_s,
                trace=tr,
                task=t,
                world_spec=ws,
            )

        with SandboxWorker(self._config) as worker:
            result = worker.run_callable(_invoke, verifier, init_copy, final_copy, trace, task, world_spec)
        if not isinstance(result, VerificationResult):
            raise RuntimeError(
                f"SandboxedVerifier expected VerificationResult, got {type(result).__name__}"
            )
        return result
