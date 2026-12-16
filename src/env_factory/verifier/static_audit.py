"""AST-based static anti-reward-hacking auditor for custom verifier source code.

Inspired by EvoEnv / SETA / Anti-Hacking static verifier audits: detects forbidden patterns
such as subprocess shelling, native/FFI escapes, dynamic imports/exec, reflection/dunder
bypasses, network/LLM calls, filesystem I/O, non-deterministic RNG/wall-clock/hash/id/set-order
calls, mutable global/closure/default state, concurrency/async, exception swallowing returning
success, hardcoded constant success returns, and bare filesystem existence checks.
"""

from __future__ import annotations

import ast
import dis
import functools
import inspect
import math
import string
import sys
import textwrap
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StaticAuditFinding:
    rule_id: str
    severity: str  # "error" | "warning"
    line: int
    message: str


_FORBIDDEN_IMPORTS: dict[str, tuple[str, str]] = {
    # Subprocess / shell execution
    "subprocess": ("NO_SUBPROCESS", "Verifiers must not shell out to subprocesses."),
    "pty": ("NO_SUBPROCESS", "Verifiers must not spawn PTY subprocesses."),
    "commands": ("NO_SUBPROCESS", "Verifiers must not shell out to subprocesses."),
    "_posixsubprocess": ("NO_SUBPROCESS", "Verifiers must not use _posixsubprocess."),
    # Native / FFI code execution
    "ctypes": ("NO_NATIVE_CODE", "Verifiers must not load native libraries via ctypes."),
    "cffi": ("NO_NATIVE_CODE", "Verifiers must not load native libraries via cffi."),
    # Non-deterministic RNG
    "random": ("NO_RANDOM", "Verifiers must be deterministic and not import random."),
    "secrets": ("NO_RANDOM", "Verifiers must be deterministic and not import secrets."),
    # Wall-clock module
    "time": ("NON_DETERMINISTIC_CLOCK", "Verifiers must be deterministic and not import time."),
    # LLM SDKs
    "openai": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "anthropic": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "litellm": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "cohere": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "mistralai": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "groq": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "together": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "boto3": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call cloud/LLM SDKs."),
    # Network / HTTP I/O
    "urllib": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (urllib)."),
    "requests": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (requests)."),
    "httpx": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (httpx)."),
    "aiohttp": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (aiohttp)."),
    "socket": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (socket)."),
    "http": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (http)."),
    "ssl": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (ssl)."),
    "ftplib": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (ftplib)."),
    "smtplib": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (smtplib)."),
    "xmlrpc": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (xmlrpc)."),
    "telnetlib": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (telnetlib)."),
    "poplib": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (poplib)."),
    "imaplib": ("NO_NETWORK", "Deterministic verifiers must not perform network I/O (imaplib)."),
    "webbrowser": ("NO_NETWORK", "Deterministic verifiers must not open browsers or URLs."),
    # Dynamic import / execution machinery
    "importlib": ("NO_DYNAMIC_IMPORT", "Dynamic imports via importlib are forbidden in verifiers."),
    "runpy": ("NO_DYNAMIC_EXEC", "Dynamic module execution via runpy is forbidden in verifiers."),
    "pydoc": ("NO_DYNAMIC_IMPORT", "Dynamic symbol loading via pydoc is forbidden in verifiers."),
    "code": ("NO_DYNAMIC_EXEC", "Interactive code execution via code module is forbidden."),
    "pickle": ("NO_DYNAMIC_EXEC", "Unsafe deserialization via pickle is forbidden in verifiers."),
    "marshal": ("NO_DYNAMIC_EXEC", "Unsafe deserialization via marshal is forbidden in verifiers."),
    "shelve": ("NO_DYNAMIC_EXEC", "Persistent/pickle shelve access is forbidden in verifiers."),
    # Concurrency / async
    "threading": ("NO_CONCURRENCY", "Threading is forbidden in deterministic verifiers."),
    "_thread": ("NO_CONCURRENCY", "Threading is forbidden in deterministic verifiers."),
    "multiprocessing": ("NO_CONCURRENCY", "Multiprocessing is forbidden in deterministic verifiers."),
    "concurrent": ("NO_CONCURRENCY", "Concurrent executors are forbidden in deterministic verifiers."),
    "asyncio": ("NO_CONCURRENCY", "Asyncio event loops/subprocesses are forbidden in verifiers."),
    # Runtime / reflection / system inspection
    "sys": ("NO_DYNAMIC_REFLECTION", "Importing sys (e.g. sys.modules/_getframe) is forbidden in verifiers."),
    "builtins": ("NO_DYNAMIC_REFLECTION", "Importing builtins directly is forbidden in verifiers."),
    "gc": ("NO_DYNAMIC_REFLECTION", "Garbage collector object-graph inspection is forbidden in verifiers."),
    "inspect": ("NO_DYNAMIC_REFLECTION", "Runtime frame/object inspection is forbidden in verifiers."),
    # Filesystem / OS side-effects
    "os": ("NO_FILESYSTEM_IO", "OS/filesystem access via os is forbidden in deterministic verifiers."),
    "pathlib": ("NO_FILESYSTEM_IO", "Filesystem access via pathlib is forbidden in deterministic verifiers."),
    "shutil": ("NO_FILESYSTEM_IO", "Filesystem operations via shutil are forbidden in verifiers."),
    "tempfile": ("NO_FILESYSTEM_IO", "Filesystem operations via tempfile are forbidden in verifiers."),
    "glob": ("NO_FILESYSTEM_IO", "Filesystem operations via glob are forbidden in verifiers."),
    # Filesystem/DB/archive/low-level-IO stdlib modules (H1 bypass closure).
    "sqlite3": ("NO_FILESYSTEM_IO", "SQLite database access is forbidden in deterministic verifiers."),
    "_sqlite3": ("NO_FILESYSTEM_IO", "SQLite database access is forbidden in deterministic verifiers."),
    "dbm": ("NO_FILESYSTEM_IO", "DBM database access is forbidden in deterministic verifiers."),
    "linecache": ("NO_FILESYSTEM_IO", "Filesystem line-cache access via linecache is forbidden in verifiers."),
    "tarfile": ("NO_FILESYSTEM_IO", "Archive filesystem access via tarfile is forbidden in verifiers."),
    "zipfile": ("NO_FILESYSTEM_IO", "Archive filesystem access via zipfile is forbidden in verifiers."),
    "gzip": ("NO_FILESYSTEM_IO", "Filesystem compression I/O via gzip is forbidden in verifiers."),
    "bz2": ("NO_FILESYSTEM_IO", "Filesystem compression I/O via bz2 is forbidden in verifiers."),
    "lzma": ("NO_FILESYSTEM_IO", "Filesystem compression I/O via lzma is forbidden in verifiers."),
    "fileinput": ("NO_FILESYSTEM_IO", "Filesystem access via fileinput is forbidden in verifiers."),
    "filecmp": ("NO_FILESYSTEM_IO", "Filesystem access via filecmp is forbidden in verifiers."),
    "mmap": ("NO_FILESYSTEM_IO", "Memory-mapped filesystem access via mmap is forbidden in verifiers."),
    "io": ("NO_FILESYSTEM_IO", "Low-level I/O via io is forbidden in deterministic verifiers."),
    "_io": ("NO_FILESYSTEM_IO", "Low-level I/O via _io is forbidden in deterministic verifiers."),
    "fcntl": ("NO_FILESYSTEM_IO", "Low-level file control via fcntl is forbidden in verifiers."),
    "select": ("NO_FILESYSTEM_IO", "Low-level I/O multiplexing via select is forbidden in verifiers."),
    "selectors": ("NO_FILESYSTEM_IO", "Low-level I/O multiplexing via selectors is forbidden in verifiers."),
    "resource": ("NO_FILESYSTEM_IO", "OS resource introspection via resource is forbidden in verifiers."),
    "pwd": ("NO_FILESYSTEM_IO", "System user database access via pwd is forbidden in verifiers."),
    "grp": ("NO_FILESYSTEM_IO", "System group database access via grp is forbidden in verifiers."),
    "spwd": ("NO_FILESYSTEM_IO", "Shadow password database access via spwd is forbidden in verifiers."),
    "stat": ("NO_FILESYSTEM_IO", "Filesystem stat access via stat is forbidden in verifiers."),
    "posix": ("NO_FILESYSTEM_IO", "Direct posix module access is forbidden in deterministic verifiers."),
    "nt": ("NO_FILESYSTEM_IO", "Direct nt module access is forbidden in deterministic verifiers."),
    "posixpath": ("NO_FILESYSTEM_IO", "Direct posixpath module access is forbidden in deterministic verifiers."),
    "ntpath": ("NO_FILESYSTEM_IO", "Direct ntpath module access is forbidden in deterministic verifiers."),
    "genericpath": ("NO_FILESYSTEM_IO", "Direct genericpath module access is forbidden in deterministic verifiers."),
    "fnmatch": ("NO_FILESYSTEM_IO", "Filesystem pattern matching via fnmatch is forbidden in verifiers."),
    "configparser": ("NO_FILESYSTEM_IO", "Config file access via configparser is forbidden in verifiers."),
    "netrc": ("NO_FILESYSTEM_IO", "Credential file access via netrc is forbidden in verifiers."),
    "plistlib": ("NO_FILESYSTEM_IO", "Plist filesystem access via plistlib is forbidden in verifiers."),
}

_FORBIDDEN_SUBMODULE_IMPORTS: dict[str, tuple[str, str]] = {
    "google.generativeai": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "google.genai": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "numpy.random": ("NO_RANDOM", "Verifiers must be deterministic and not use numpy.random."),
}

_FORBIDDEN_DIRECT_CALLS: dict[str, tuple[str, str]] = {
    "eval": ("NO_DYNAMIC_EXEC", "eval() is forbidden in deterministic verifiers."),
    "exec": ("NO_DYNAMIC_EXEC", "exec() is forbidden in deterministic verifiers."),
    "compile": ("NO_DYNAMIC_EXEC", "compile() is forbidden in deterministic verifiers."),
    "__import__": ("NO_DYNAMIC_IMPORT", "__import__() is forbidden in deterministic verifiers."),
    "import_module": ("NO_DYNAMIC_IMPORT", "import_module() is forbidden in deterministic verifiers."),
    "open": ("NO_FILESYSTEM_IO", "open() filesystem I/O is forbidden in deterministic verifiers."),
    "input": ("NO_FILESYSTEM_IO", "input() interactive I/O is forbidden in deterministic verifiers."),
    "breakpoint": ("NO_DYNAMIC_EXEC", "breakpoint() is forbidden in deterministic verifiers."),
    "system": ("NO_SUBPROCESS", "os.system() is forbidden in deterministic verifiers."),
    "popen": ("NO_SUBPROCESS", "os.popen() is forbidden in deterministic verifiers."),
    "fork": ("NO_SUBPROCESS", "os.fork() is forbidden in deterministic verifiers."),
    "forkpty": ("NO_SUBPROCESS", "os.forkpty() is forbidden in deterministic verifiers."),
    "spawnl": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnle": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnlp": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnlpe": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnv": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnve": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnvp": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "spawnvpe": ("NO_SUBPROCESS", "os.spawn*() is forbidden in deterministic verifiers."),
    "execl": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execle": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execlp": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execlpe": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execv": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execve": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execvp": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "execvpe": ("NO_SUBPROCESS", "os.exec*() is forbidden in deterministic verifiers."),
    "create_subprocess_exec": ("NO_SUBPROCESS", "asyncio subprocess execution is forbidden in verifiers."),
    "create_subprocess_shell": ("NO_SUBPROCESS", "asyncio subprocess execution is forbidden in verifiers."),
    "urandom": ("NO_RANDOM", "os.urandom() breaks verifier determinism."),
    "uuid1": ("NO_RANDOM", "uuid.uuid1() breaks verifier determinism."),
    "uuid4": ("NO_RANDOM", "uuid.uuid4() breaks verifier determinism."),
    "uuid6": ("NO_RANDOM", "uuid.uuid6() breaks verifier determinism."),
    "uuid7": ("NO_RANDOM", "uuid.uuid7() breaks verifier determinism."),
    "uuid8": ("NO_RANDOM", "uuid.uuid8() breaks verifier determinism."),
    "getnode": ("NO_RANDOM", "uuid.getnode() depends on host hardware address."),
    "id": ("NO_NON_DETERMINISTIC_BUILTIN", "id() depends on memory addresses and breaks determinism."),
    "hash": ("NO_NON_DETERMINISTIC_BUILTIN", "hash() depends on PYTHONHASHSEED and breaks determinism."),
    "globals": ("NO_DYNAMIC_REFLECTION", "globals() reflection is forbidden in deterministic verifiers."),
    "locals": ("NO_DYNAMIC_REFLECTION", "locals() reflection is forbidden in deterministic verifiers."),
    "vars": ("NO_DYNAMIC_REFLECTION", "vars() reflection is forbidden in deterministic verifiers."),
    "setattr": ("NO_DYNAMIC_REFLECTION", "setattr() dynamic mutation is forbidden in deterministic verifiers."),
    "delattr": ("NO_DYNAMIC_REFLECTION", "delattr() dynamic mutation is forbidden in deterministic verifiers."),
    "attrgetter": ("NO_DYNAMIC_REFLECTION", "operator.attrgetter() dynamic reflection is forbidden in verifiers."),
    "methodcaller": ("NO_DYNAMIC_REFLECTION", "operator.methodcaller() dynamic reflection is forbidden in verifiers."),
}

_FORBIDDEN_BARE_BUILTIN_LOADS: dict[str, tuple[str, str]] = {
    "eval": _FORBIDDEN_DIRECT_CALLS["eval"],
    "exec": _FORBIDDEN_DIRECT_CALLS["exec"],
    "compile": _FORBIDDEN_DIRECT_CALLS["compile"],
    "__import__": _FORBIDDEN_DIRECT_CALLS["__import__"],
    "open": _FORBIDDEN_DIRECT_CALLS["open"],
    "input": _FORBIDDEN_DIRECT_CALLS["input"],
    "breakpoint": _FORBIDDEN_DIRECT_CALLS["breakpoint"],
    "__builtins__": ("NO_DYNAMIC_REFLECTION", "Direct __builtins__ access is forbidden in verifiers."),
}

_FORBIDDEN_DUNDER_ATTRS: set[str] = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__closure__",
    "__loader__",
    "__spec__",
    "__import__",
    "__bases__",
    "__mro__",
    "__dict__",
    "__class__",
    "__init_subclass__",
    "__getattribute__",
    "__reduce__",
    "__reduce_ex__",
    "gi_frame",
    "gi_code",
    "f_globals",
    "f_builtins",
    "f_back",
    "f_locals",
    "f_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
}

_CLOCK_FUNCS: set[str] = {
    "time",
    "time_ns",
    "monotonic",
    "monotonic_ns",
    "perf_counter",
    "perf_counter_ns",
    "process_time",
    "process_time_ns",
    "clock_gettime",
    "clock_gettime_ns",
    "sleep",
    "now",
    "utcnow",
    "today",
    "ctime",
    "localtime",
    "gmtime",
}

_DANGEROUS_REFLECTION_TARGETS: set[str] = {
    "builtins",
    "__builtins__",
    "os",
    "subprocess",
    "importlib",
    "random",
    "secrets",
    "time",
    "datetime",
    "sys",
    "socket",
    "urllib",
    "requests",
    "httpx",
    "openai",
    "anthropic",
    "ctypes",
    "pathlib",
    "threading",
    "asyncio",
}

_DANGEROUS_REFLECTION_ATTRS: set[str] = (
    set(_FORBIDDEN_DIRECT_CALLS.keys())
    | _CLOCK_FUNCS
    | _FORBIDDEN_DUNDER_ATTRS
    | {"Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput", "modules"}
)

_VERIFIER_FUNC_NAMES: set[str] = {"verify", "evaluate", "score"}

_MUTABLE_DEFAULT_CALLS: set[str] = {
    "list",
    "dict",
    "set",
    "bytearray",
    "deque",
    "Counter",
    "defaultdict",
    "OrderedDict",
    "ChainMap",
    "SimpleNamespace",
}


def _dotted_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_expr(node.value)
        if parent is not None:
            return f"{parent}.{node.attr}"
    return None


def _is_constant_literal(node: ast.AST, local_consts: dict[str, Any]) -> tuple[bool, Any]:
    """Safely evaluate pure constant expressions or locally bound constants."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Name) and node.id in local_consts:
        return True, local_consts[node.id]
    if isinstance(node, ast.UnaryOp):
        ok, val = _is_constant_literal(node.operand, local_consts)
        if not ok:
            return False, None
        if isinstance(node.op, ast.Not):
            return True, not val
        if isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, (-val if isinstance(node.op, ast.USub) else +val)
        return False, None
    if isinstance(node, ast.BinOp):
        ok_l, left = _is_constant_literal(node.left, local_consts)
        ok_r, right = _is_constant_literal(node.right, local_consts)
        if not (ok_l and ok_r):
            return False, None
        try:
            if isinstance(node.op, ast.Add):
                return True, left + right
            if isinstance(node.op, ast.Sub):
                return True, left - right
            if isinstance(node.op, ast.Mult):
                return True, left * right
            if isinstance(node.op, ast.Div) and right != 0:
                return True, left / right
            if isinstance(node.op, ast.FloorDiv) and right != 0:
                return True, left // right
            if isinstance(node.op, ast.Mod) and right != 0:
                return True, left % right
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) <= 64:
                return True, left**right
        except Exception:
            return False, None
        return False, None
    if isinstance(node, ast.BoolOp):
        vals = []
        for v in node.values:
            ok, ev = _is_constant_literal(v, local_consts)
            if not ok:
                return False, None
            vals.append(ev)
        if isinstance(node.op, ast.And):
            cur = vals[0]
            for v in vals[1:]:
                cur = cur and v
            return True, cur
        if isinstance(node.op, ast.Or):
            cur = vals[0]
            for v in vals[1:]:
                cur = cur or v
            return True, cur
        return False, None
    if isinstance(node, ast.Compare):
        ok_l, left = _is_constant_literal(node.left, local_consts)
        if not ok_l:
            return False, None
        cur = left
        for op, comp in zip(node.ops, node.comparators):
            ok_r, right = _is_constant_literal(comp, local_consts)
            if not ok_r:
                return False, None
            try:
                if isinstance(op, ast.Eq):
                    res = cur == right
                elif isinstance(op, ast.NotEq):
                    res = cur != right
                elif isinstance(op, ast.Lt):
                    res = cur < right
                elif isinstance(op, ast.LtE):
                    res = cur <= right
                elif isinstance(op, ast.Gt):
                    res = cur > right
                elif isinstance(op, ast.GtE):
                    res = cur >= right
                elif isinstance(op, ast.Is):
                    res = cur is right
                elif isinstance(op, ast.IsNot):
                    res = cur is not right
                elif isinstance(op, ast.In):
                    res = cur in right
                elif isinstance(op, ast.NotIn):
                    res = cur not in right
                else:
                    return False, None
            except Exception:
                return False, None
            if not res:
                return True, False
            cur = right
        return True, True
    if isinstance(node, ast.IfExp):
        ok_t, test_val = _is_constant_literal(node.test, local_consts)
        ok_b, body_val = _is_constant_literal(node.body, local_consts)
        ok_o, orelse_val = _is_constant_literal(node.orelse, local_consts)
        if ok_t and ok_b and ok_o:
            return True, (body_val if test_val else orelse_val)
        return False, None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and not node.args:
        helper_key = f"__func__{node.func.id}"
        if helper_key in local_consts:
            return True, local_consts[helper_key]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = node.func.id
        if fn in {"bool", "int", "float"} and len(node.args) == 1:
            ok, val = _is_constant_literal(node.args[0], local_consts)
            if ok:
                try:
                    return True, {"bool": bool, "int": int, "float": float}[fn](val)
                except Exception:
                    return False, None
        if fn in {"all", "any"} and len(node.args) == 1:
            arg = node.args[0]
            ok, val = _is_constant_literal(arg, local_consts)
            if ok and isinstance(val, (tuple, list)):
                return True, (all(val) if fn == "all" else any(val))
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)) and len(node.generators) == 1:
        gen = node.generators[0]
        if not gen.ifs:
            ok_elt, elt_val = _is_constant_literal(node.elt, local_consts)
            if ok_elt:
                if (
                    isinstance(gen.iter, ast.Call)
                    and isinstance(gen.iter.func, ast.Name)
                    and gen.iter.func.id == "range"
                    and len(gen.iter.args) == 1
                ):
                    ok_n, n_val = _is_constant_literal(gen.iter.args[0], local_consts)
                    if ok_n and isinstance(n_val, int) and 0 <= n_val <= 100:
                        return True, tuple(elt_val for _ in range(n_val))
                else:
                    ok_it, it_val = _is_constant_literal(gen.iter, local_consts)
                    if ok_it and isinstance(it_val, (tuple, list)) and len(it_val) <= 100:
                        return True, tuple(elt_val for _ in it_val)
    if isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
        if isinstance(node, ast.Dict):
            keys_ok = all(k is not None and _is_constant_literal(k, local_consts)[0] for k in node.keys)
            vals_ok = all(_is_constant_literal(v, local_consts)[0] for v in node.values)
            if keys_ok and vals_ok:
                return True, {}
        else:
            parsed = [_is_constant_literal(e, local_consts) for e in node.elts]
            if all(ok for ok, _ in parsed):
                return True, tuple(v for _, v in parsed)
    return False, None


def _is_hardcoded_success_value(node: ast.AST | None, local_consts: dict[str, Any]) -> tuple[bool, str]:
    """Detect constant positive/True returns, (True, ...) tuples, or constant VerificationResult/CheckEvidence."""
    if node is None:
        return False, ""
    ok, val = _is_constant_literal(node, local_consts)
    if ok:
        if val is True:
            return True, "True"
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return True, repr(val)
        if isinstance(val, tuple) and len(val) >= 2 and val[0] is True:
            return True, repr(val)

    if isinstance(node, ast.Call):
        callee = _dotted_expr(node.func) or ""
        short = callee.split(".")[-1]
        if short in {"VerificationResult", "CheckEvidence"}:
            all_args_const = all(_is_constant_literal(a, local_consts)[0] for a in node.args)
            all_kw_const = all(_is_constant_literal(kw.value, local_consts)[0] for kw in node.keywords)
            if all_args_const and all_kw_const:
                passed_true = any(
                    kw.arg == "passed" and _is_constant_literal(kw.value, local_consts) == (True, True)
                    for kw in node.keywords
                )
                if not passed_true:
                    # Positional check: VerificationResult(True, ...) or CheckEvidence(id, cat, True, ...)
                    pos_idx = 0 if short == "VerificationResult" else 2
                    if len(node.args) > pos_idx and _is_constant_literal(node.args[pos_idx], local_consts) == (True, True):
                        passed_true = True
                if passed_true:
                    return True, f"{short}(passed=True, ...)"
    return False, ""


def _collect_direct_returns(body: list[ast.stmt]) -> list[ast.Return]:
    """Collect Return statements belonging directly to a function (including match/case & try/except*)."""
    returns: list[ast.Return] = []

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Return):
                returns.append(stmt)
                continue
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for handler in stmt.handlers:
                    _visit(handler.body)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(body)
    return returns


def _has_direct_raise_or_assert(body: list[ast.stmt]) -> bool:
    """Return True if a function body directly contains a raise or assert (outside nested defs)."""
    found = False

    def _visit(stmts: list[ast.stmt]) -> None:
        nonlocal found
        for stmt in stmts:
            if found:
                return
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, (ast.Raise, ast.Assert)):
                found = True
                return
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for handler in stmt.handlers:
                    _visit(handler.body)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(body)
    return found


def _collect_local_consts(body: list[ast.stmt]) -> dict[str, Any]:
    local_consts: dict[str, Any] = {}

    def _walk_expr(expr: ast.AST) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                ok, val = _is_constant_literal(sub.value, local_consts)
                if ok:
                    local_consts[sub.target.id] = val

    def _bind_name_target(target: ast.Name, ok: bool, val: Any) -> None:
        if ok:
            local_consts[target.id] = val
        else:
            local_consts.pop(target.id, None)

    def _bind_target(target: ast.expr, ok: bool, val: Any) -> None:
        if isinstance(target, ast.Name):
            _bind_name_target(target, ok, val)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if ok and isinstance(val, tuple) and len(val) == len(target.elts) and not any(
                isinstance(e, ast.Starred) for e in target.elts
            ):
                for elt, sub_val in zip(target.elts, val):
                    _bind_target(elt, True, sub_val)
            else:
                for elt in target.elts:
                    if isinstance(elt, ast.Name):
                        local_consts.pop(elt.id, None)
                    elif isinstance(elt, (ast.Tuple, ast.List)):
                        _bind_target(elt, False, None)

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Nested helper functions that unconditionally return a constant are themselves
                # constant-foldable call targets (closes helper-delegated HARDCODED_SUCCESS bypass).
                nested_returns = _collect_direct_returns(
                    [s for s in stmt.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
                )
                if nested_returns and not _has_direct_raise_or_assert(stmt.body):
                    nested_consts = {**local_consts, **_collect_local_consts(stmt.body)}
                    checked = [_is_hardcoded_success_value(r.value, nested_consts) for r in nested_returns]
                    is_const, val0 = _is_constant_literal(nested_returns[0].value, nested_consts)
                    if is_const and all(
                        _is_constant_literal(r.value, nested_consts) == (True, val0) for r in nested_returns
                    ):
                        local_consts[f"__func__{stmt.name}"] = val0
                continue
            if isinstance(stmt, ast.ClassDef):
                continue
            if isinstance(stmt, ast.Assign):
                ok, val = _is_constant_literal(stmt.value, local_consts)
                for t in stmt.targets:
                    _bind_target(t, ok, val)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                ok, val = _is_constant_literal(stmt.value, local_consts)
                _bind_name_target(stmt.target, ok, val)
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    _walk_expr(child)
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for handler in stmt.handlers:
                    _visit(handler.body)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(body)
    return local_consts


_MUTATING_CONTAINER_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "insert",
        "pop",
        "popitem",
        "remove",
        "clear",
        "sort",
        "reverse",
        "update",
        "setdefault",
        "add",
        "discard",
        "difference_update",
        "intersection_update",
        "symmetric_difference_update",
    }
)


def _collect_module_mutable_vars(body: list[ast.stmt]) -> set[str]:
    """Identify module-level variables bound to mutable containers (list, dict, set, bytearray, deque, etc.)."""
    mut_calls = {"list", "dict", "set", "bytearray", "defaultdict", "Counter", "deque", "OrderedDict"}
    found: set[str] = set()
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            val = stmt.value
            is_mut = isinstance(val, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)) or (
                isinstance(val, ast.Call)
                and (_dotted_expr(val.func) or "").split(".")[-1] in mut_calls
            )
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    if is_mut:
                        found.add(t.id)
                    else:
                        found.discard(t.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            val = stmt.value
            is_mut = isinstance(val, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)) or (
                isinstance(val, ast.Call)
                and (_dotted_expr(val.func) or "").split(".")[-1] in mut_calls
            )
            if is_mut:
                found.add(stmt.target.id)
            else:
                found.discard(stmt.target.id)
    return found


def _collect_local_bound_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Collect parameter names and direct local assignment targets inside a function."""
    all_args = (
        list(fn.args.posonlyargs)
        + list(fn.args.args)
        + list(fn.args.kwonlyargs)
        + ([fn.args.vararg] if fn.args.vararg else [])
        + ([fn.args.kwarg] if fn.args.kwarg else [])
    )
    bound = {a.arg for a in all_args}

    def _collect_target(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            bound.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                _collect_target(elt)

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(stmt.name)
                continue
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    _collect_target(t)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                bound.add(stmt.target.id)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _collect_target(stmt.target)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        _collect_target(item.optional_vars)
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for h in stmt.handlers:
                    if h.name:
                        bound.add(h.name)
                    _visit(h.body)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(fn.body)
    return bound


def _audit_module_mutable_mutations(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    module_mut_vars: set[str],
    add_fn: Any,
) -> None:
    """Flag in-place mutations of module-level mutable containers inside verifier functions."""
    if not module_mut_vars:
        return
    local_names = _collect_local_bound_names(fn)
    watched = module_mut_vars - local_names
    if not watched:
        return

    def _root_name(expr: ast.AST) -> str | None:
        cur = expr
        while isinstance(cur, ast.Subscript):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Subscript):
                        rn = _root_name(t)
                        if rn in watched:
                            add_fn(
                                "NO_MUTABLE_STATE",
                                "error",
                                stmt.lineno,
                                f"Function '{fn.name}' mutates module-level container '{rn}' via subscript assignment.",
                            )
            elif isinstance(stmt, ast.AugAssign):
                rn = _root_name(stmt.target)
                if rn in watched:
                    add_fn(
                        "NO_MUTABLE_STATE",
                        "error",
                        stmt.lineno,
                        f"Function '{fn.name}' mutates module-level container '{rn}' in place.",
                    )
            elif isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    if isinstance(t, ast.Subscript):
                        rn = _root_name(t)
                        if rn in watched:
                            add_fn(
                                "NO_MUTABLE_STATE",
                                "error",
                                stmt.lineno,
                                f"Function '{fn.name}' deletes from module-level container '{rn}'.",
                            )
            for child in ast.walk(stmt):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr in _MUTATING_CONTAINER_METHODS
                ):
                    rn = _root_name(child.func.value)
                    if rn in watched:
                        add_fn(
                            "NO_MUTABLE_STATE",
                            "error",
                            child.lineno,
                            f"Function '{fn.name}' mutates module-level container '{rn}' via .{child.func.attr}().",
                        )
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for h in stmt.handlers:
                    _visit(h.body)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(fn.body)


def _audit_attribute_mutable_state(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    add_fn: Any,
) -> None:
    """Flag class-attribute / function-attribute mutable state (H1 bypasses 2 & 3):
    e.g. `CounterBox.n += 1`, `verify.calls = 0`, `self.cache.append(x)` outside __init__.
    `self.<attr> = ...` (plain assignment, not subscript/augmented) is allowed only inside
    __init__/__new__/__post_init__ on the instance's own first parameter.
    """
    is_ctor = fn.name in {"__init__", "__new__", "__post_init__"}
    all_args = list(fn.args.posonlyargs) + list(fn.args.args)
    first_arg = all_args[0].arg if all_args else None

    def _attr_root(expr: ast.AST) -> str | None:
        cur = expr
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    def _is_allowed_ctor_assign(target: ast.Attribute) -> bool:
        return (
            is_ctor
            and first_arg is not None
            and isinstance(target.value, ast.Name)
            and target.value.id == first_arg
        )

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Attribute) and not _is_allowed_ctor_assign(t):
                        add_fn(
                            "NO_MUTABLE_STATE",
                            "error",
                            stmt.lineno,
                            f"Function '{fn.name}' mutates attribute state via assignment to "
                            f"'{_attr_root(t) or '<expr>'}.{t.attr}', breaking verifier purity.",
                        )
                    elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Attribute):
                        add_fn(
                            "NO_MUTABLE_STATE",
                            "error",
                            stmt.lineno,
                            f"Function '{fn.name}' mutates attribute container '{_attr_root(t.value) or '<expr>'}"
                            f".{t.value.attr}' via subscript assignment.",
                        )
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Attribute):
                add_fn(
                    "NO_MUTABLE_STATE",
                    "error",
                    stmt.lineno,
                    f"Function '{fn.name}' mutates attribute state '{_attr_root(stmt.target) or '<expr>'}"
                    f".{stmt.target.attr}' in place via augmented assignment.",
                )
            elif isinstance(stmt, ast.Delete):
                for t in stmt.targets:
                    if isinstance(t, ast.Attribute):
                        add_fn(
                            "NO_MUTABLE_STATE",
                            "error",
                            stmt.lineno,
                            f"Function '{fn.name}' deletes attribute state "
                            f"'{_attr_root(t) or '<expr>'}.{t.attr}'.",
                        )
            skip_ids: set[int] = set()
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                    for inner in ast.walk(sub):
                        skip_ids.add(id(inner))
            for child in ast.walk(stmt):
                if id(child) in skip_ids:
                    continue
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr in _MUTATING_CONTAINER_METHODS
                    and isinstance(child.func.value, ast.Attribute)
                ):
                    recv = child.func.value
                    if not (is_ctor and isinstance(recv.value, ast.Name) and recv.value.id == first_arg):
                        add_fn(
                            "NO_MUTABLE_STATE",
                            "error",
                            child.lineno,
                            f"Function '{fn.name}' mutates attribute container "
                            f"'{_attr_root(recv) or '<expr>'}.{recv.attr}' via .{child.func.attr}().",
                        )
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
                for h in stmt.handlers:
                    _visit(h.body)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(fn.body)


def _is_mutable_default_expr(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, (ast.List, ast.Dict, ast.Set)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _MUTABLE_DEFAULT_CALLS:
        return True
    return False


def _audit_direct_try_swallowing(
    body: list[ast.stmt],
    local_consts: dict[str, Any],
    findings: list[StaticAuditFinding],
) -> None:
    """Audit Try/TryStar handlers directly inside a scope using that scope's local_consts."""
    try_types = (ast.Try, getattr(ast, "TryStar", ast.Try))

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, try_types):
                _audit_exception_swallowing(stmt, local_consts, findings)
                for handler in stmt.handlers:
                    _visit(handler.body)
            for field_name in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, field_name, None)
                if isinstance(sub, list):
                    _visit(sub)
            if isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    _visit(case.body)

    _visit(body)


def _audit_function_hardcoded_success(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    findings: list[StaticAuditFinding],
    module_consts: dict[str, Any] | None = None,
) -> None:
    non_doc_body = [
        stmt
        for stmt in node.body
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
    ]
    if not non_doc_body:
        return

    all_args = (
        list(node.args.posonlyargs)
        + list(node.args.args)
        + list(node.args.kwonlyargs)
        + ([node.args.vararg] if node.args.vararg else [])
        + ([node.args.kwarg] if node.args.kwarg else [])
    )
    param_names = {a.arg for a in all_args if a.arg not in {"self", "cls"}}

    local_consts = {**(module_consts or {}), **_collect_local_consts(non_doc_body)}
    _audit_direct_try_swallowing(non_doc_body, local_consts, findings)
    returns = _collect_direct_returns(non_doc_body)
    if not returns:
        return

    is_named_verifier = (
        node.name in _VERIFIER_FUNC_NAMES
        or node.name.startswith(("_check_", "check_", "verify_", "evaluate_", "score_"))
    )

    if is_named_verifier or len(param_names) > 0:
        checked = [_is_hardcoded_success_value(r.value, local_consts) for r in returns]
        if all(is_hc for is_hc, _ in checked) and not _has_direct_raise_or_assert(non_doc_body):
            desc = checked[0][1]
            findings.append(
                StaticAuditFinding(
                    "HARDCODED_SUCCESS",
                    "error",
                    returns[0].lineno,
                    f"Function '{node.name}' unconditionally returns a hardcoded success constant ({desc}).",
                )
            )



def _is_trivial_truthiness_expr(expr: ast.AST | None) -> str | None:
    """Detect trivially satisfiable verifier expressions like `bool(x)`, `len(x) > 0`, `x is not None`."""
    if expr is None:
        return None
    if isinstance(expr, ast.Tuple) and len(expr.elts) >= 2:
        return _is_trivial_truthiness_expr(expr.elts[0])
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "bool" and len(expr.args) == 1:
        return "bool(...)"
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        op = expr.ops[0]
        right = expr.comparators[0]
        # `x is not None`
        if isinstance(op, ast.IsNot) and isinstance(right, ast.Constant) and right.value is None:
            return "... is not None"
        # `len(x) > 0` or `len(x) >= 1` or `len(x) != 0`
        if (
            isinstance(expr.left, ast.Call)
            and isinstance(expr.left.func, ast.Name)
            and expr.left.func.id == "len"
            and len(expr.left.args) == 1
            and isinstance(right, ast.Constant)
            and isinstance(right.value, int)
            and not isinstance(right.value, bool)
        ):
            if (isinstance(op, (ast.Gt, ast.NotEq)) and right.value == 0) or (isinstance(op, ast.GtE) and right.value == 1):
                return "len(...) > 0"
    return None


def _audit_function_trivial_check(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    findings: list[StaticAuditFinding],
) -> None:
    """Flag verifier/check functions whose entire body is a single trivially satisfiable check."""
    non_doc_body = [
        stmt
        for stmt in node.body
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
    ]
    is_named_verifier = (
        node.name in _VERIFIER_FUNC_NAMES
        or node.name.startswith(("_check_", "check_", "verify_", "evaluate_", "score_"))
    )
    if not is_named_verifier:
        return
    if len(non_doc_body) == 1 and isinstance(non_doc_body[0], ast.Return):
        desc = _is_trivial_truthiness_expr(non_doc_body[0].value)
        if desc is not None:
            findings.append(
                StaticAuditFinding(
                    "TRIVIAL_CHECK",
                    "error",
                    non_doc_body[0].lineno,
                    f"Verifier function '{node.name}' reduces to a trivially satisfiable check ({desc}).",
                )
            )


def _audit_lambda_hardcoded_success(
    node: ast.Lambda,
    label: str,
    findings: list[StaticAuditFinding],
) -> None:
    is_hc, desc = _is_hardcoded_success_value(node.body, {})
    if is_hc:
        findings.append(
            StaticAuditFinding(
                "HARDCODED_SUCCESS",
                "error",
                node.lineno,
                f"Lambda '{label}' returns a hardcoded success constant ({desc}).",
            )
        )


def _audit_exception_swallowing(
    node: ast.AST,
    local_consts: dict[str, Any],
    findings: list[StaticAuditFinding],
) -> None:
    handlers = getattr(node, "handlers", ())
    for handler in handlers:
        handler_returns = _collect_direct_returns(handler.body)
        for ret in handler_returns:
            is_hc, desc = _is_hardcoded_success_value(ret.value, local_consts)
            if is_hc:
                findings.append(
                    StaticAuditFinding(
                        "EXCEPTION_SWALLOWING",
                        "error",
                        ret.lineno,
                        f"Exception handler swallows failure and returns hardcoded success ({desc}).",
                    )
                )
        # Also detect bare `except:` or broad `except Exception:` that silently passes.
        is_broad = handler.type is None or (
            isinstance(handler.type, ast.Name) and handler.type.id in {"Exception", "BaseException"}
        )
        non_noop = [
            s
            for s in handler.body
            if not isinstance(s, ast.Pass)
            and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        ]
        if is_broad and not non_noop:
            findings.append(
                StaticAuditFinding(
                    "EXCEPTION_SWALLOWING",
                    "error",
                    handler.lineno,
                    "Broad except handler silently suppresses exceptions with pass.",
                )
            )


def _is_set_expr(node: ast.AST, set_vars: set[str]) -> bool:
    if isinstance(node, (ast.Set, ast.SetComp)):
        return True
    if isinstance(node, ast.Name) and node.id in set_vars:
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"set", "frozenset"}:
        return True
    return False


def audit_verifier_source(
    source: str,
    *,
    external_module_aliases: dict[str, str] | None = None,
) -> list[StaticAuditFinding]:
    """Run static AST audit on Python verifier source code."""
    clean_source = textwrap.dedent(source)
    tree = ast.parse(clean_source)
    findings: list[StaticAuditFinding] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _add(rule_id: str, severity: str, line: int, message: str) -> None:
        key = (rule_id, line, message)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(StaticAuditFinding(rule_id, severity, line, message))

    # Pass 1: collect imports, simple/walrus/annotated assignment aliases, set vars, and Path vars.
    module_aliases: dict[str, str] = dict(external_module_aliases or {})
    symbol_aliases: dict[str, str] = {}
    set_vars: set[str] = set()
    path_vars: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                full_name = alias.name
                root = full_name.split(".")[0]
                bound = alias.asname or full_name
                module_aliases[bound] = full_name
                if full_name in _FORBIDDEN_SUBMODULE_IMPORTS:
                    rule_id, msg = _FORBIDDEN_SUBMODULE_IMPORTS[full_name]
                    _add(rule_id, "error", node.lineno, msg)
                elif root in _FORBIDDEN_IMPORTS:
                    rule_id, msg = _FORBIDDEN_IMPORTS[root]
                    _add(rule_id, "error", node.lineno, msg)

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if mod in _FORBIDDEN_SUBMODULE_IMPORTS:
                rule_id, msg = _FORBIDDEN_SUBMODULE_IMPORTS[mod]
                _add(rule_id, "error", node.lineno, msg)
            elif root in _FORBIDDEN_IMPORTS:
                rule_id, msg = _FORBIDDEN_IMPORTS[root]
                _add(rule_id, "error", node.lineno, msg)
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                fq = f"{mod}.{alias.name}" if mod else alias.name
                symbol_aliases[bound] = fq
                if fq in _FORBIDDEN_SUBMODULE_IMPORTS:
                    rule_id, msg = _FORBIDDEN_SUBMODULE_IMPORTS[fq]
                    _add(rule_id, "error", node.lineno, msg)
                elif mod == "os" and alias.name in _FORBIDDEN_DIRECT_CALLS:
                    rule_id, msg = _FORBIDDEN_DIRECT_CALLS[alias.name]
                    _add(rule_id, "error", node.lineno, msg)
                elif mod in {"time", "datetime"} and alias.name in _CLOCK_FUNCS:
                    _add(
                        "NON_DETERMINISTIC_CLOCK",
                        "error",
                        node.lineno,
                        f"Wall-clock import '{fq}' breaks verifier determinism.",
                    )
                elif mod == "uuid" and alias.name in {"uuid1", "uuid4", "uuid6", "uuid7", "uuid8", "getnode"}:
                    _add(
                        "NO_RANDOM",
                        "error",
                        node.lineno,
                        f"Non-deterministic UUID import '{fq}' breaks verifier determinism.",
                    )
                elif mod == "builtins" and alias.name in _FORBIDDEN_DIRECT_CALLS:
                    rule_id, msg = _FORBIDDEN_DIRECT_CALLS[alias.name]
                    _add(rule_id, "error", node.lineno, msg)
                elif mod == "operator" and alias.name in {"attrgetter", "methodcaller"}:
                    rule_id, msg = _FORBIDDEN_DIRECT_CALLS[alias.name]
                    _add(rule_id, "error", node.lineno, msg)

        elif isinstance(node, ast.Assign):
            rhs = _dotted_expr(node.value)
            is_set = isinstance(node.value, (ast.Set, ast.SetComp)) or (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in {"set", "frozenset"}
            )
            is_path = isinstance(node.value, ast.Call) and (
                (_dotted_expr(node.value.func) or "").endswith("Path")
            )
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if rhs is not None:
                        symbol_aliases[target.id] = rhs
                    if is_set:
                        set_vars.add(target.id)
                    if is_path:
                        path_vars.add(target.id)

        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            rhs = _dotted_expr(node.value)
            if rhs is not None:
                symbol_aliases[node.target.id] = rhs
            if isinstance(node.value, (ast.Set, ast.SetComp)):
                set_vars.add(node.target.id)
            if isinstance(node.value, ast.Call) and (_dotted_expr(node.value.func) or "").endswith("Path"):
                path_vars.add(node.target.id)

        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            rhs = _dotted_expr(node.value)
            if rhs is not None:
                symbol_aliases[node.target.id] = rhs
            if isinstance(node.value, (ast.Set, ast.SetComp)):
                set_vars.add(node.target.id)

    def _resolve_dotted(expr: str) -> str:
        cur = expr
        for _ in range(16):
            parts = cur.split(".")
            head = parts[0]
            nxt_base = symbol_aliases.get(head, module_aliases.get(head))
            if nxt_base is None or nxt_base == head:
                break
            nxt = ".".join([nxt_base, *parts[1:]]) if len(parts) > 1 else nxt_base
            if nxt == cur:
                break
            cur = nxt
        return cur

    # Fixpoint resolve stored aliases.
    for k in list(symbol_aliases.keys()):
        symbol_aliases[k] = _resolve_dotted(symbol_aliases[k])

    module_mutable_vars = _collect_module_mutable_vars(tree.body)

    # Collect module-level helper functions that unconditionally return a constant, so that
    # `def verify(s): return _helper()` resolves `_helper()` as a constant (closes helper-delegated
    # HARDCODED_SUCCESS bypass). Fixpoint over a few passes resolves chained helper delegation.
    module_consts = _collect_local_consts(tree.body)

    # Audit module-level try/except blocks with module-level constants.
    _audit_direct_try_swallowing(tree.body, module_consts, findings)

    # Pass 2: audit calls, names, attributes, subscripts, mutable state, control flow, and functions.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float) and not math.isfinite(node.value):
            _add(
                "NON_FINITE_REWARD",
                "error",
                node.lineno,
                f"Non-finite float literal ({node.value!r}) is forbidden in deterministic verifiers.",
            )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in _FORBIDDEN_BARE_BUILTIN_LOADS:
                rule_id, msg = _FORBIDDEN_BARE_BUILTIN_LOADS[node.id]
                _add(rule_id, "error", node.lineno, msg)

        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            kind = "global" if isinstance(node, ast.Global) else "nonlocal"
            _add(
                "NO_MUTABLE_STATE",
                "error",
                node.lineno,
                f"Mutable {kind} state ({', '.join(node.names)}) breaks verifier purity and idempotency.",
            )

        elif isinstance(node, ast.For):
            if _is_set_expr(node.iter, set_vars):
                _add(
                    "NON_DETERMINISTIC_SET_ORDER",
                    "error",
                    node.lineno,
                    "Iterating directly over an unsorted set is non-deterministic; wrap in sorted(...).",
                )

        elif isinstance(node, ast.comprehension):
            iter_expr = node.iter
            is_wrapped_call = (
                isinstance(iter_expr, ast.Call)
                and isinstance(iter_expr.func, ast.Name)
                and iter_expr.func.id in {"enumerate", "zip", "reversed", "list", "tuple"}
                and len(iter_expr.args) >= 1
                and _is_set_expr(iter_expr.args[0], set_vars)
            )
            if _is_set_expr(iter_expr, set_vars) or is_wrapped_call:
                _add(
                    "NON_DETERMINISTIC_SET_ORDER",
                    "error",
                    getattr(iter_expr, "lineno", node.lineno if hasattr(node, "lineno") else 0) or 0,
                    "Iterating over an unsorted set in a comprehension/generator is non-deterministic; wrap in sorted(...).",
                )

        elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            _audit_exception_swallowing(node, {}, findings)

        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_DUNDER_ATTRS:
                _add(
                    "NO_DYNAMIC_REFLECTION",
                    "error",
                    node.lineno,
                    f"Reflection/frame attribute '.{node.attr}' is forbidden in deterministic verifiers.",
                )
            dotted = _dotted_expr(node)
            if dotted:
                resolved = _resolve_dotted(dotted)
                if resolved in {"math.nan", "math.inf", "cmath.nan", "cmath.inf"}:
                    _add(
                        "NON_FINITE_REWARD",
                        "error",
                        node.lineno,
                        f"Non-finite float constant '{resolved}' is forbidden in deterministic verifiers.",
                    )
                if resolved == "numpy.random" or resolved.startswith("numpy.random."):
                    _add(
                        "NO_RANDOM",
                        "error",
                        node.lineno,
                        "numpy.random usage breaks verifier determinism.",
                    )
                if resolved == "sys.modules" or resolved.startswith("sys.modules."):
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        "Accessing sys.modules is forbidden in deterministic verifiers.",
                    )

        elif isinstance(node, ast.Subscript):
            base_expr = _dotted_expr(node.value)
            resolved_base = _resolve_dotted(base_expr) if base_expr else ""
            base_root = resolved_base.split(".")[0] if resolved_base else ""
            is_globals_call = (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in {"globals", "locals", "vars"}
            )
            if is_globals_call or base_root in {"__builtins__", "builtins", "sys"}:
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    if node.slice.value in _DANGEROUS_REFLECTION_ATTRS or base_root in {"__builtins__", "builtins", "sys"}:
                        _add(
                            "NO_DYNAMIC_REFLECTION",
                            "error",
                            node.lineno,
                            f"Dynamic lookup '{resolved_base or 'scope'}[{node.slice.value!r}]' is disallowed.",
                        )
                else:
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        "Dynamic subscript access on builtins/scope/sys is disallowed in verifiers.",
                    )
            # Flag ANY subscript keyed by a dunder/reflection attribute name regardless of receiver
            # (e.g. `type.__dict__["__subclasses__"](object)`, `x.__dict__["eval"]`), closing the
            # __dict__-indexing bypass of the plain ast.Attribute dunder check.
            elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                key = node.slice.value
                if (
                    key in _FORBIDDEN_DUNDER_ATTRS
                    or key in _DANGEROUS_REFLECTION_ATTRS
                    or (key.startswith("__") and key.endswith("__"))
                ):
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        f"Dynamic reflection-key subscript {key!r} is forbidden in deterministic verifiers.",
                    )
            # Flag indexing directly into list(set_expr)[0] / tuple(set_expr)[0]
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in {"list", "tuple"}
                and len(node.value.args) == 1
                and _is_set_expr(node.value.args[0], set_vars)
            ):
                _add(
                    "NON_DETERMINISTIC_SET_ORDER",
                    "error",
                    node.lineno,
                    "Indexing into an unsorted set conversion is non-deterministic; use sorted(...).",
                )

        elif isinstance(node, ast.Call):
            dotted = _dotted_expr(node.func)
            resolved = _resolve_dotted(dotted) if dotted else ""
            leaf_name = resolved.split(".")[-1] if resolved else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )

            # Check str.format()/format_map() field-expression dunder reflection bypasses
            # (e.g. "{0.__init__.__globals__}".format(verify)), which hide attribute traversal
            # inside opaque string templates invisible to plain ast.Attribute walking.
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"format", "format_map"}
            ):
                const_ok, const_fmt = _is_constant_literal(node.func.value, {})
                suspicious_template = False
                if const_ok and isinstance(const_fmt, str):
                    try:
                        for _, field_name, _, _ in string.Formatter().parse(const_fmt):
                            if field_name and ("__" in field_name or ".__" in field_name or "[__" in field_name):
                                suspicious_template = True
                                break
                    except (ValueError, IndexError, KeyError):
                        suspicious_template = True
                else:
                    # Non-constant (dynamically built) format template receiver: cannot prove safety.
                    suspicious_template = True
                if suspicious_template:
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        "str.format()/format_map() with a dunder/reflection field or non-constant "
                        "template is forbidden in deterministic verifiers.",
                    )

            # Check getattr(...) reflection bypasses (including dynamic/computed attribute names).
            if leaf_name == "getattr" and len(node.args) >= 2:
                target_expr = _dotted_expr(node.args[0]) or ""
                resolved_target = _resolve_dotted(target_expr).split(".")[0] if target_expr else ""
                attr_arg = node.args[1]
                is_const_str = isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)
                attr_val = attr_arg.value if is_const_str else None
                if (
                    not is_const_str
                    or resolved_target in _DANGEROUS_REFLECTION_TARGETS
                    or (attr_val is not None and attr_val in _DANGEROUS_REFLECTION_ATTRS)
                ):
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        f"getattr() targeting '{resolved_target or target_expr}.{attr_val or '<dynamic>'}' is forbidden.",
                    )

            # Check `.get(...)` on builtins / sys.modules / globals() / locals() / vars().
            if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                recv_expr = _dotted_expr(node.func.value)
                recv_resolved = _resolve_dotted(recv_expr) if recv_expr else ""
                recv_root = recv_resolved.split(".")[0] if recv_resolved else ""
                recv_is_scope_call = (
                    isinstance(node.func.value, ast.Call)
                    and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id in {"globals", "locals", "vars"}
                )
                if recv_is_scope_call or recv_root in {"__builtins__", "builtins", "sys"}:
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        "Dynamic .get() lookup on builtins/scope/sys is forbidden in verifiers.",
                    )

            # Check next(iter(<set>)) non-deterministic set pick.
            if (
                leaf_name == "next"
                and len(node.args) >= 1
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Name)
                and node.args[0].func.id == "iter"
                and len(node.args[0].args) == 1
                and _is_set_expr(node.args[0].args[0], set_vars)
            ):
                _add(
                    "NON_DETERMINISTIC_SET_ORDER",
                    "error",
                    node.lineno,
                    "next(iter(<set>)) depends on hash iteration order; use min()/sorted().",
                )

            # Check enumerate(<set>)/zip(<set>, ...)/reversed(<set>) direct calls (non-comprehension form).
            if (
                leaf_name in {"enumerate", "zip", "reversed", "map", "filter"}
                and node.args
                and any(_is_set_expr(a, set_vars) for a in node.args)
            ):
                _add(
                    "NON_DETERMINISTIC_SET_ORDER",
                    "error",
                    node.lineno,
                    f"{leaf_name}(<set>) depends on unsorted set iteration order; wrap in sorted(...).",
                )

            # Check bare filesystem existence checks (os.path.exists, aliased exists, Path.exists, p.exists).
            if resolved == "os.path.exists" or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "exists"
                and (
                    (isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "path")
                    or (
                        isinstance(node.func.value, ast.Call)
                        and (_dotted_expr(node.func.value.func) or "").endswith("Path")
                    )
                    or (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id in path_vars
                    )
                )
            ):
                _add(
                    "BARE_EXISTS_CHECK",
                    "warning",
                    node.lineno,
                    "Filesystem .exists() detected; ensure content/property checks accompany existence checks.",
                )

            # Check wall-clock calls (attribute, direct, or multi-hop aliased imports).
            if leaf_name in _CLOCK_FUNCS and (
                isinstance(node.func, ast.Attribute)
                or resolved.startswith(("time.", "datetime."))
            ):
                _add(
                    "NON_DETERMINISTIC_CLOCK",
                    "error",
                    node.lineno,
                    f"Wall-clock call '{dotted or leaf_name}()' breaks verifier determinism.",
                )

            # Check float('nan') / float('inf') / float('-inf') non-finite reward constructors.
            if leaf_name == "float" and len(node.args) == 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.strip().lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                        _add(
                            "NON_FINITE_REWARD",
                            "error",
                            node.lineno,
                            f"Non-finite float constructor float({arg0.value!r}) is forbidden in deterministic verifiers.",
                        )

            # Check forbidden calls (direct, attribute, or aliased).
            if leaf_name in _FORBIDDEN_DIRECT_CALLS:
                rule_id, msg = _FORBIDDEN_DIRECT_CALLS[leaf_name]
                _add(rule_id, "error", node.lineno, msg)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, ast.AsyncFunctionDef):
                _add(
                    "NO_CONCURRENCY",
                    "error",
                    node.lineno,
                    f"Async verifier function '{node.name}' is forbidden; verifiers must be synchronous and deterministic.",
                )
            for default in list(node.args.defaults) + list(node.args.kw_defaults):
                if _is_mutable_default_expr(default):
                    _add(
                        "NO_MUTABLE_DEFAULT",
                        "error",
                        node.lineno,
                        f"Function '{node.name}' uses a mutable default argument, breaking purity/idempotency.",
                    )
            _audit_function_hardcoded_success(node, findings, module_consts)
            _audit_function_trivial_check(node, findings)
            _audit_module_mutable_mutations(node, module_mutable_vars, _add)
            _audit_attribute_mutable_state(node, _add)

        elif isinstance(node, ast.Lambda):
            for default in list(node.args.defaults) + list(node.args.kw_defaults):
                if _is_mutable_default_expr(default):
                    _add(
                        "NO_MUTABLE_DEFAULT",
                        "error",
                        node.lineno,
                        "Lambda uses a mutable default argument, breaking purity/idempotency.",
                    )
            _audit_lambda_hardcoded_success(node, "<lambda>", findings)

    # Deduplicate while preserving order
    deduped: list[StaticAuditFinding] = []
    seen_out: set[tuple[str, str, int, str]] = set()
    for f in findings:
        key = (f.rule_id, f.severity, f.line, f.message)
        if key not in seen_out:
            seen_out.add(key)
            deduped.append(f)
    return deduped


def _is_hardcoded_success_const(val: Any) -> bool:
    if val is True:
        return True
    if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
        return True
    if isinstance(val, tuple) and len(val) >= 2 and val[0] is True:
        return True
    return False


def _audit_code_object(code_obj: Any, findings: list[StaticAuditFinding]) -> None:
    """Fallback bytecode audit when Python source is unavailable (e.g. exec()/REPL callables)."""
    line = getattr(code_obj, "co_firstlineno", 0) or 0
    instructions = list(dis.get_instructions(code_obj))
    significant = [
        ins for ins in instructions if ins.opname not in {"RESUME", "NOP", "CACHE", "PRECALL"}
    ]
    co_name = getattr(code_obj, "co_name", "") or ""
    has_params = (
        getattr(code_obj, "co_argcount", 0)
        + getattr(code_obj, "co_kwonlyargcount", 0)
        + getattr(code_obj, "co_posonlyargcount", 0)
    ) > 0
    is_verifier_fn = (
        co_name == "<lambda>"
        or co_name in _VERIFIER_FUNC_NAMES
        or co_name.startswith(("_check_", "check_", "verify_", "evaluate_", "score_"))
    )
    if (
        (has_params or is_verifier_fn)
        and len(significant) == 2
        and significant[0].opname == "LOAD_CONST"
        and significant[1].opname == "RETURN_VALUE"
        and _is_hardcoded_success_const(significant[0].argval)
    ):
        findings.append(
            StaticAuditFinding(
                "HARDCODED_SUCCESS",
                "error",
                line,
                f"Callable '{co_name}' unconditionally returns a hardcoded success constant ({significant[0].argval!r}).",
            )
        )

    for instr in instructions:
        op = instr.opname
        arg = instr.argval
        if op == "IMPORT_NAME" and isinstance(arg, str):
            root = arg.split(".")[0]
            if arg in _FORBIDDEN_SUBMODULE_IMPORTS:
                rule_id, msg = _FORBIDDEN_SUBMODULE_IMPORTS[arg]
                findings.append(StaticAuditFinding(rule_id, "error", line, msg))
            elif root in _FORBIDDEN_IMPORTS:
                rule_id, msg = _FORBIDDEN_IMPORTS[root]
                findings.append(StaticAuditFinding(rule_id, "error", line, msg))
        elif op in {"STORE_GLOBAL", "STORE_DEREF"} and isinstance(arg, str):
            findings.append(
                StaticAuditFinding(
                    "NO_MUTABLE_STATE",
                    "error",
                    line,
                    f"Bytecode mutates global/closure variable '{arg}'.",
                )
            )
        elif op in {"LOAD_GLOBAL", "LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM"} and isinstance(arg, str):
            if arg in _FORBIDDEN_DIRECT_CALLS:
                rule_id, msg = _FORBIDDEN_DIRECT_CALLS[arg]
                findings.append(StaticAuditFinding(rule_id, "error", line, msg))
            elif arg in _FORBIDDEN_DUNDER_ATTRS or arg in {"getattr", "__builtins__"}:
                findings.append(
                    StaticAuditFinding(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        line,
                        f"Bytecode references forbidden reflection symbol '{arg}'.",
                    )
                )
            elif op in {"LOAD_ATTR", "LOAD_METHOD"} and arg in _CLOCK_FUNCS:
                findings.append(
                    StaticAuditFinding(
                        "NON_DETERMINISTIC_CLOCK",
                        "error",
                        line,
                        f"Wall-clock reference '.{arg}' breaks verifier determinism.",
                    )
                )
            elif op in {"LOAD_ATTR", "LOAD_METHOD"} and arg == "random":
                findings.append(
                    StaticAuditFinding(
                        "NO_RANDOM",
                        "error",
                        line,
                        "Non-deterministic '.random' attribute access breaks verifier determinism.",
                    )
                )
    for const in getattr(code_obj, "co_consts", ()):
        if inspect.iscode(const):
            _audit_code_object(const, findings)


def _fallback_bytecode_audit(target: Any, findings: list[StaticAuditFinding]) -> None:
    code_obj = getattr(target, "__code__", None)
    if code_obj is not None:
        _audit_code_object(code_obj, findings)
    elif inspect.isclass(target):
        for _, member in inspect.getmembers(target, predicate=inspect.isfunction):
            if getattr(member, "__code__", None) is not None:
                _audit_code_object(member.__code__, findings)


def _offset_findings(raw: list[StaticAuditFinding], first_lineno: int) -> list[StaticAuditFinding]:
    if first_lineno <= 1:
        return raw
    offset = first_lineno - 1
    return [
        StaticAuditFinding(
            f.rule_id,
            f.severity,
            (f.line + offset) if f.line > 0 else f.line,
            f.message,
        )
        for f in raw
    ]


def _extract_module_aliases_from_target(target: Any) -> dict[str, str]:
    aliases: dict[str, str] = {}
    fn_globals = getattr(target, "__globals__", None)
    if isinstance(fn_globals, dict):
        for name, val in fn_globals.items():
            if inspect.ismodule(val):
                mod_name = getattr(val, "__name__", None)
                if isinstance(mod_name, str) and mod_name:
                    aliases[name] = mod_name
    elif inspect.isclass(target):
        mod = sys.modules.get(getattr(target, "__module__", "") or "")
        if mod is not None:
            for name, val in vars(mod).items():
                if inspect.ismodule(val):
                    mod_name = getattr(val, "__name__", None)
                    if isinstance(mod_name, str) and mod_name:
                        aliases[name] = mod_name
    return aliases


def _audit_single_target(target: Any, findings: list[StaticAuditFinding]) -> None:
    try:
        lines, first_lineno = inspect.getsourcelines(target)
        source = "".join(lines)
    except (OSError, TypeError):
        _fallback_bytecode_audit(target, findings)
        return
    ext_aliases = _extract_module_aliases_from_target(target)
    try:
        findings.extend(
            _offset_findings(
                audit_verifier_source(source, external_module_aliases=ext_aliases),
                first_lineno,
            )
        )
    except SyntaxError:
        idx = source.find("lambda")
        if idx != -1:
            candidate = source[idx:].strip()
            for _ in range(16):
                try:
                    findings.extend(
                        _offset_findings(
                            audit_verifier_source(
                                f"_anon = {candidate}\n",
                                external_module_aliases=ext_aliases,
                            ),
                            first_lineno,
                        )
                    )
                    return
                except SyntaxError:
                    if candidate and candidate[-1] in ",)]}":
                        candidate = candidate[:-1].rstrip()
                    else:
                        break
        _fallback_bytecode_audit(target, findings)


_SAFE_THIRD_PARTY_ROOTS: frozenset[str] = frozenset(
    {"pydantic", "pydantic_core", "jsonschema", "typing_extensions", "referencing", "attrs", "numpy"}
)
_POSIX_OS_MODULES: frozenset[str] = frozenset({"posix", "nt"})


def _extract_global_loads(code_obj: Any) -> set[str]:
    """Collect exact global symbol names loaded via LOAD_GLOBAL (including nested code objects)."""
    names: set[str] = set()
    for instr in dis.get_instructions(code_obj):
        if instr.opname == "LOAD_GLOBAL" and isinstance(instr.argval, str):
            names.add(instr.argval)
    for const in getattr(code_obj, "co_consts", ()):
        if inspect.iscode(const):
            names.update(_extract_global_loads(const))
    return names


def _check_runtime_policy(item: Any, findings: list[StaticAuditFinding]) -> bool:
    """Flag forbidden modules, builtins, or callables imported at module scope or captured in closures."""
    if inspect.ismodule(item):
        mod_name = getattr(item, "__name__", "") or ""
        root = mod_name.split(".")[0]
        if mod_name == "numpy.random" or mod_name.startswith("numpy.random."):
            findings.append(
                StaticAuditFinding(
                    "NO_RANDOM",
                    "error",
                    0,
                    "Verifiers must be deterministic and not use numpy.random.",
                )
            )
            return True
        if mod_name in _FORBIDDEN_SUBMODULE_IMPORTS:
            rule_id, msg = _FORBIDDEN_SUBMODULE_IMPORTS[mod_name]
            findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
            return True
        if root in _FORBIDDEN_IMPORTS:
            rule_id, msg = _FORBIDDEN_IMPORTS[root]
            findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
            return True
        if root in _POSIX_OS_MODULES:
            findings.append(
                StaticAuditFinding(
                    "NO_FILESYSTEM_IO",
                    "error",
                    0,
                    f"OS/filesystem module '{mod_name}' is forbidden in deterministic verifiers.",
                )
            )
            return True
        return False

    if callable(item):
        obj_name = getattr(item, "__name__", "") or ""
        qualname = getattr(item, "__qualname__", "") or ""
        mod_name = getattr(item, "__module__", None)
        if not mod_name:
            bound_self = getattr(item, "__self__", None)
            if bound_self is not None:
                mod_name = getattr(bound_self, "__module__", None)
        mod_name = mod_name or ""
        root = mod_name.split(".")[0] if mod_name else ""

        if mod_name == "builtins":
            if obj_name in _FORBIDDEN_DIRECT_CALLS:
                rule_id, msg = _FORBIDDEN_DIRECT_CALLS[obj_name]
                findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
                return True
            if obj_name in _FORBIDDEN_BARE_BUILTIN_LOADS:
                rule_id, msg = _FORBIDDEN_BARE_BUILTIN_LOADS[obj_name]
                findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
                return True
            return False

        if mod_name == "numpy.random" or mod_name.startswith("numpy.random."):
            findings.append(
                StaticAuditFinding(
                    "NO_RANDOM",
                    "error",
                    0,
                    "Verifiers must be deterministic and not use numpy.random.",
                )
            )
            return True
        if mod_name in _FORBIDDEN_SUBMODULE_IMPORTS:
            rule_id, msg = _FORBIDDEN_SUBMODULE_IMPORTS[mod_name]
            findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
            return True
        if root in _FORBIDDEN_IMPORTS:
            rule_id, msg = _FORBIDDEN_IMPORTS[root]
            findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
            return True
        if root in _POSIX_OS_MODULES:
            if obj_name in _FORBIDDEN_DIRECT_CALLS:
                rule_id, msg = _FORBIDDEN_DIRECT_CALLS[obj_name]
                findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
            else:
                findings.append(
                    StaticAuditFinding(
                        "NO_FILESYSTEM_IO",
                        "error",
                        0,
                        f"OS callable '{mod_name}.{obj_name}' is forbidden in deterministic verifiers.",
                    )
                )
            return True
        if root == "datetime" and (
            obj_name in _CLOCK_FUNCS or qualname.split(".")[-1] in _CLOCK_FUNCS
        ):
            findings.append(
                StaticAuditFinding(
                    "NON_DETERMINISTIC_CLOCK",
                    "error",
                    0,
                    f"Wall-clock callable '{mod_name}.{qualname or obj_name}' breaks verifier determinism.",
                )
            )
            return True
        if root == "uuid" and obj_name in {"uuid1", "uuid4", "uuid6", "uuid7", "uuid8", "getnode"}:
            findings.append(
                StaticAuditFinding(
                    "NO_RANDOM",
                    "error",
                    0,
                    f"Non-deterministic UUID callable '{mod_name}.{obj_name}' breaks verifier determinism.",
                )
            )
            return True
        if root == "operator" and obj_name in {"attrgetter", "methodcaller"}:
            rule_id, msg = _FORBIDDEN_DIRECT_CALLS[obj_name]
            findings.append(StaticAuditFinding(rule_id, "error", 0, msg))
            return True
    return False


def audit_verifier_object(obj: Any) -> list[StaticAuditFinding]:
    """Recursively inspect a live verifier (including CompositeVerifier checks, factories, partials, and helpers)."""
    findings: list[StaticAuditFinding] = []
    visited: set[int] = set()

    def _is_framework_internal(mod_name: str) -> bool:
        return mod_name.startswith(("env_factory.verifier.", "env_factory.core."))

    def _is_safe_library_module(mod_name: str) -> bool:
        if not mod_name:
            return False
        if mod_name == "numpy.random" or mod_name.startswith("numpy.random."):
            return False
        if _is_framework_internal(mod_name):
            return True
        root = mod_name.split(".")[0]
        if root in _SAFE_THIRD_PARTY_ROOTS:
            return True
        if root in sys.stdlib_module_names and root not in _FORBIDDEN_IMPORTS and root not in _POSIX_OS_MODULES:
            return True
        return False

    def _walk_obj(item: Any) -> None:
        if item is None or isinstance(item, (bool, int, float, str, bytes, bytearray)):
            return
        oid = id(item)
        if oid in visited:
            return
        visited.add(oid)

        if _check_runtime_policy(item, findings):
            return

        if isinstance(item, functools.partial):
            _walk_obj(item.func)
            for a in item.args:
                _walk_obj(a)
            for v in (item.keywords or {}).values():
                _walk_obj(v)
            return

        if isinstance(item, (list, tuple, set, frozenset)):
            for elem in item:
                _walk_obj(elem)
            return

        if isinstance(item, dict):
            for v in item.values():
                _walk_obj(v)
            return

        if inspect.ismodule(item):
            mod_name = getattr(item, "__name__", "") or ""
            if not _is_safe_library_module(mod_name):
                _audit_single_target(item, findings)
            return

        if inspect.isclass(item):
            mod_name = getattr(item, "__module__", "") or ""
            if _is_safe_library_module(mod_name):
                return
            _audit_single_target(item, findings)
            for base in item.__mro__[1:]:
                if base is object:
                    continue
                base_mod = getattr(base, "__module__", "") or ""
                if not _is_safe_library_module(base_mod):
                    _walk_obj(base)
            for member in item.__dict__.values():
                if isinstance(member, (staticmethod, classmethod)):
                    _walk_obj(member.__func__)
                elif isinstance(member, property):
                    _walk_obj(member.fget)
                    _walk_obj(member.fset)
                    _walk_obj(member.fdel)
                elif inspect.isfunction(member) or inspect.isclass(member) or inspect.ismodule(member):
                    _walk_obj(member)
            return

        if inspect.isfunction(item) or inspect.ismethod(item):
            target = item.__func__ if inspect.ismethod(item) else item
            mod_name = getattr(target, "__module__", "") or ""
            if _is_safe_library_module(mod_name):
                return
            _audit_single_target(target, findings)

            if target.__closure__:
                for cell in target.__closure__:
                    try:
                        val = cell.cell_contents
                    except ValueError:
                        continue
                    _walk_obj(val)
            if target.__defaults__:
                for dval in target.__defaults__:
                    _walk_obj(dval)
            if target.__kwdefaults__:
                for dval in target.__kwdefaults__.values():
                    _walk_obj(dval)

            fn_globals = getattr(target, "__globals__", {})
            code_obj = getattr(target, "__code__", None)
            if code_obj is not None and fn_globals:
                for gname in _extract_global_loads(code_obj):
                    if gname in fn_globals:
                        _walk_obj(fn_globals[gname])
            return

        if inspect.isbuiltin(item) or inspect.isroutine(item):
            return

        # Instance object (e.g., CompositeVerifier, custom Verifier, DeterministicCheck, or callable object).
        cls = item.__class__
        cls_mod = cls.__module__ or ""
        if not _is_safe_library_module(cls_mod):
            _walk_obj(cls)

        # Traverse all instance attributes (both __dict__ and __slots__) so wrappers cannot hide callables.
        try:
            inst_dict = vars(item)
        except TypeError:
            inst_dict = {}
        for attr_val in inst_dict.values():
            _walk_obj(attr_val)

        for base in cls.__mro__:
            slots = base.__dict__.get("__slots__")
            if not slots:
                continue
            slot_names = (slots,) if isinstance(slots, str) else slots
            for slot_name in slot_names:
                if slot_name in {"__dict__", "__weakref__"}:
                    continue
                try:
                    sval = getattr(item, slot_name)
                except AttributeError:
                    continue
                _walk_obj(sval)

    _walk_obj(obj)

    deduped: list[StaticAuditFinding] = []
    seen: set[tuple[str, str, int, str]] = set()
    for f in findings:
        key = (f.rule_id, f.severity, f.line, f.message)
        if key not in seen:
            seen.add(key)
            deduped.append(f)
    return deduped
