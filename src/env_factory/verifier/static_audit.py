"""AST-based static anti-reward-hacking auditor for custom verifier source code.

Inspired by EvoEnv / SETA / Anti-Hacking static verifier audits: detects forbidden patterns
such as subprocess shelling, dynamic imports/exec, reflection bypasses, network/LLM calls,
non-deterministic RNG/wall-clock calls, hardcoded constant success returns, and bare
filesystem existence checks.
"""

from __future__ import annotations

import ast
import dis
import inspect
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
    # Non-deterministic RNG
    "random": ("NO_RANDOM", "Verifiers must be deterministic and not import random."),
    "secrets": ("NO_RANDOM", "Verifiers must be deterministic and not import secrets."),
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
    # Dynamic import machinery
    "importlib": ("NO_DYNAMIC_IMPORT", "Dynamic imports via importlib are forbidden in verifiers."),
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
}

_DANGEROUS_REFLECTION_ATTRS: set[str] = (
    set(_FORBIDDEN_DIRECT_CALLS.keys())
    | _CLOCK_FUNCS
    | {"Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
)

_VERIFIER_FUNC_NAMES: set[str] = {"verify", "evaluate", "score"}


def _dotted_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_expr(node.value)
        if parent is not None:
            return f"{parent}.{node.attr}"
    return None


def _is_constant_literal(node: ast.AST, local_consts: dict[str, Any]) -> tuple[bool, Any]:
    """Return (is_const, value) for simple constant expressions or locally bound constants."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Name) and node.id in local_consts:
        return True, local_consts[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, val = _is_constant_literal(node.operand, local_consts)
        if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, (-val if isinstance(node.op, ast.USub) else val)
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
                if passed_true:
                    return True, f"{short}(passed=True, ...)"
    return False, ""


def _collect_direct_returns(body: list[ast.stmt]) -> list[ast.Return]:
    """Collect Return statements belonging directly to a function (not nested defs)."""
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
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _visit(handler.body)

    _visit(body)
    return returns


def _param_names_used(body: list[ast.stmt], param_names: set[str]) -> bool:
    """Return True if any parameter name is loaded anywhere in the function body."""
    if not param_names:
        return False

    class _RefFinder(ast.NodeVisitor):
        def __init__(self) -> None:
            self.used = False

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load) and node.id in param_names:
                self.used = True

    finder = _RefFinder()
    for stmt in body:
        finder.visit(stmt)
        if finder.used:
            return True
    return False


def _audit_function_hardcoded_success(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    findings: list[StaticAuditFinding],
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

    local_consts: dict[str, Any] = {}
    for stmt in non_doc_body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            ok, val = _is_constant_literal(stmt.value, local_consts)
            if ok:
                local_consts[stmt.targets[0].id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            ok, val = _is_constant_literal(stmt.value, local_consts)
            if ok:
                local_consts[stmt.target.id] = val

    returns = _collect_direct_returns(non_doc_body)
    if not returns:
        return

    # Single-statement hardcoded success return in verifier-like function (or any function that ignores all args).
    uses_params = _param_names_used(non_doc_body, param_names)
    is_named_verifier = (
        node.name in _VERIFIER_FUNC_NAMES
        or node.name.startswith(("_check_", "check_", "verify_", "evaluate_", "score_"))
    )

    if not uses_params and (is_named_verifier or len(param_names) > 0):
        checked = [_is_hardcoded_success_value(r.value, local_consts) for r in returns]
        if all(is_hc for is_hc, _ in checked):
            desc = checked[0][1]
            findings.append(
                StaticAuditFinding(
                    "HARDCODED_SUCCESS",
                    "error",
                    returns[0].lineno,
                    f"Function '{node.name}' returns a hardcoded success constant ({desc}) without inspecting inputs.",
                )
            )


def _audit_lambda_hardcoded_success(
    node: ast.Lambda,
    label: str,
    findings: list[StaticAuditFinding],
) -> None:
    all_args = (
        list(node.args.posonlyargs)
        + list(node.args.args)
        + list(node.args.kwonlyargs)
        + ([node.args.vararg] if node.args.vararg else [])
        + ([node.args.kwarg] if node.args.kwarg else [])
    )
    param_names = {a.arg for a in all_args}
    uses_params = any(
        isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in param_names
        for sub in ast.walk(node.body)
    )
    if not uses_params:
        is_hc, desc = _is_hardcoded_success_value(node.body, {})
        if is_hc:
            findings.append(
                StaticAuditFinding(
                    "HARDCODED_SUCCESS",
                    "error",
                    node.lineno,
                    f"Lambda '{label}' returns a hardcoded success constant ({desc}) without inspecting inputs.",
                )
            )


def audit_verifier_source(source: str) -> list[StaticAuditFinding]:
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

    # Pass 1: collect import and simple assignment aliases across the module.
    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, str] = {}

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
                elif mod == "uuid" and alias.name in {"uuid1", "uuid4"}:
                    _add(
                        "NO_RANDOM",
                        "error",
                        node.lineno,
                        f"Non-deterministic UUID import '{fq}' breaks verifier determinism.",
                    )
                elif mod == "builtins" and alias.name in _FORBIDDEN_DIRECT_CALLS:
                    rule_id, msg = _FORBIDDEN_DIRECT_CALLS[alias.name]
                    _add(rule_id, "error", node.lineno, msg)

        elif isinstance(node, ast.Assign):
            rhs = _dotted_expr(node.value)
            if rhs is not None:
                resolved_rhs = symbol_aliases.get(rhs, module_aliases.get(rhs, rhs))
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        symbol_aliases[target.id] = resolved_rhs
            elif isinstance(node.value, ast.Lambda):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        _audit_lambda_hardcoded_success(node.value, target.id, findings)

    def _resolve_dotted(expr: str) -> str:
        parts = expr.split(".")
        head = parts[0]
        if head in symbol_aliases:
            base = symbol_aliases[head]
            return ".".join([base, *parts[1:]]) if len(parts) > 1 else base
        if head in module_aliases:
            base = module_aliases[head]
            return ".".join([base, *parts[1:]]) if len(parts) > 1 else base
        return expr

    # Pass 2: audit calls, attribute accesses, subscripts, and function/lambda definitions.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted_expr(node)
            if dotted:
                resolved = _resolve_dotted(dotted)
                if resolved == "numpy.random" or resolved.startswith("numpy.random."):
                    _add(
                        "NO_RANDOM",
                        "error",
                        node.lineno,
                        "numpy.random usage breaks verifier determinism.",
                    )

        elif isinstance(node, ast.Subscript):
            # Catch __builtins__["eval"], globals()["eval"], vars(os)["system"], etc.
            base_expr = _dotted_expr(node.value)
            is_globals_call = (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in {"globals", "locals", "vars"}
            )
            if is_globals_call or (base_expr and base_expr.split(".")[0] in {"__builtins__", "builtins"}):
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    if node.slice.value in _DANGEROUS_REFLECTION_ATTRS:
                        _add(
                            "NO_DYNAMIC_REFLECTION",
                            "error",
                            node.lineno,
                            f"Dynamic lookup of forbidden symbol '{node.slice.value}' is disallowed.",
                        )
                elif base_expr and base_expr.split(".")[0] in {"__builtins__", "builtins"}:
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        "Dynamic subscript access on builtins is disallowed in verifiers.",
                    )

        elif isinstance(node, ast.Call):
            dotted = _dotted_expr(node.func)
            resolved = _resolve_dotted(dotted) if dotted else ""
            leaf_name = resolved.split(".")[-1] if resolved else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )

            # Check getattr(...) reflection bypasses.
            if leaf_name == "getattr" and len(node.args) >= 2:
                target_expr = _dotted_expr(node.args[0]) or ""
                resolved_target = _resolve_dotted(target_expr).split(".")[0] if target_expr else ""
                attr_arg = node.args[1]
                attr_val = attr_arg.value if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str) else None
                if (
                    resolved_target in _DANGEROUS_REFLECTION_TARGETS
                    or (attr_val is not None and attr_val in _DANGEROUS_REFLECTION_ATTRS)
                ):
                    _add(
                        "NO_DYNAMIC_REFLECTION",
                        "error",
                        node.lineno,
                        f"getattr() targeting '{resolved_target or target_expr}.{attr_val or '*'}' is forbidden.",
                    )

            # Check bare filesystem existence checks (os.path.exists, aliased exists, Path.exists).
            if resolved == "os.path.exists" or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "exists"
                and (
                    (isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "path")
                    or (
                        isinstance(node.func.value, ast.Call)
                        and (_dotted_expr(node.func.value.func) or "").endswith("Path")
                    )
                )
            ):
                _add(
                    "BARE_EXISTS_CHECK",
                    "warning",
                    node.lineno,
                    "Filesystem .exists() detected; ensure content/property checks accompany existence checks.",
                )

            # Check wall-clock calls (both attribute `.time()` / `.now()` and direct/aliased imports).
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

            # Check forbidden calls (direct, attribute, or aliased).
            if leaf_name in _FORBIDDEN_DIRECT_CALLS:
                rule_id, msg = _FORBIDDEN_DIRECT_CALLS[leaf_name]
                _add(rule_id, "error", node.lineno, msg)

            # Check lambdas passed directly to StatePredicateCheck / PolicyAssertion.
            if leaf_name in {"StatePredicateCheck", "PolicyAssertion"}:
                for arg in node.args:
                    if isinstance(arg, ast.Lambda):
                        _audit_lambda_hardcoded_success(arg, f"{leaf_name}<lambda>", findings)
                for kw in node.keywords:
                    if isinstance(kw.value, ast.Lambda):
                        _audit_lambda_hardcoded_success(kw.value, f"{leaf_name}.{kw.arg}<lambda>", findings)

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _audit_function_hardcoded_success(node, findings)

    return findings


def _audit_code_object(code_obj: Any, findings: list[StaticAuditFinding]) -> None:
    """Fallback bytecode audit when Python source is unavailable (e.g. exec()/REPL callables)."""
    line = getattr(code_obj, "co_firstlineno", 0) or 0
    for instr in dis.get_instructions(code_obj):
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
        elif op in {"LOAD_GLOBAL", "LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM"} and isinstance(arg, str):
            if arg in _FORBIDDEN_DIRECT_CALLS:
                rule_id, msg = _FORBIDDEN_DIRECT_CALLS[arg]
                findings.append(StaticAuditFinding(rule_id, "error", line, msg))
            elif op in {"LOAD_ATTR", "LOAD_METHOD"} and arg in _CLOCK_FUNCS:
                findings.append(
                    StaticAuditFinding(
                        "NON_DETERMINISTIC_CLOCK",
                        "error",
                        line,
                        f"Wall-clock reference '.{arg}' breaks verifier determinism.",
                    )
                )
    for const in getattr(code_obj, "co_consts", ()):
        if inspect.iscode(const):
            _audit_code_object(const, findings)


def _audit_single_target(target: Any, findings: list[StaticAuditFinding]) -> None:
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        code_obj = getattr(target, "__code__", None)
        if code_obj is not None:
            _audit_code_object(code_obj, findings)
        elif inspect.isclass(target):
            for _, member in inspect.getmembers(target, predicate=inspect.isfunction):
                if getattr(member, "__code__", None) is not None:
                    _audit_code_object(member.__code__, findings)
        return
    try:
        findings.extend(audit_verifier_source(source))
    except SyntaxError:
        # e.g. inline lambda extracted from a multi-token call line; try parsing the lambda slice.
        idx = source.find("lambda")
        if idx != -1:
            snippet = source[idx:].strip().rstrip(",)")
            try:
                findings.extend(audit_verifier_source(f"_anon = {snippet}\n"))
            except SyntaxError:
                code_obj = getattr(target, "__code__", None)
                if code_obj is not None:
                    _audit_code_object(code_obj, findings)


def audit_verifier_object(obj: Any) -> list[StaticAuditFinding]:
    """Recursively inspect a live verifier (including CompositeVerifier checks, factories, and evaluators)."""
    findings: list[StaticAuditFinding] = []
    visited: set[int] = set()

    def _walk_obj(item: Any) -> None:
        if item is None:
            return
        oid = id(item)
        if oid in visited:
            return
        visited.add(oid)

        if inspect.ismodule(item) or inspect.isclass(item) or inspect.isfunction(item) or inspect.ismethod(item):
            target = item.__func__ if inspect.ismethod(item) else item
            mod_name = getattr(target, "__module__", "") or ""
            # Avoid re-scanning our own framework internals when auditing a user verifier instance.
            if not mod_name.startswith("env_factory.verifier."):
                _audit_single_target(target, findings)

            # Inspect closure freevars and same-module helper functions referenced by user callables.
            if inspect.isfunction(target):
                if target.__closure__:
                    for cell in target.__closure__:
                        try:
                            val = cell.cell_contents
                        except ValueError:
                            continue
                        if callable(val) or hasattr(val, "evaluate"):
                            _walk_obj(val)
                fn_globals = getattr(target, "__globals__", {})
                fn_mod = getattr(target, "__module__", None)
                if fn_mod and not fn_mod.startswith("env_factory.verifier."):
                    for name in target.__code__.co_names:
                        ref = fn_globals.get(name)
                        if inspect.isfunction(ref) and getattr(ref, "__module__", None) == fn_mod:
                            _walk_obj(ref)
            return

        # Instance object (e.g., CompositeVerifier, custom Verifier, or DeterministicCheck).
        cls = item.__class__
        if not (cls.__module__ or "").startswith("env_factory.verifier."):
            _walk_obj(cls)

        # Traverse CompositeVerifier / DeterministicCheck internals.
        for attr in ("_static_checks", "_checks"):
            checks = getattr(item, attr, None)
            if isinstance(checks, (list, tuple)):
                for chk in checks:
                    _walk_obj(chk)

        for attr in ("_dynamic_factory", "_evaluator", "_predicate"):
            cb = getattr(item, attr, None)
            if cb is not None:
                _walk_obj(cb)

    _walk_obj(obj)

    # Deduplicate findings while preserving order.
    deduped: list[StaticAuditFinding] = []
    seen: set[tuple[str, str, int, str]] = set()
    for f in findings:
        key = (f.rule_id, f.severity, f.line, f.message)
        if key not in seen:
            seen.add(key)
            deduped.append(f)
    return deduped
