"""AST-based static anti-reward-hacking auditor for custom verifier source code.

Inspired by EvoEnv / SETA / Anti-Hacking static verifier audits: detects forbidden patterns
such as subprocess shelling, non-deterministic RNG/wall-clock calls, hardcoded constant
success returns, bare os.path.exists scoring, and LLM-judge-only shortcuts.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StaticAuditFinding:
    rule_id: str
    severity: str  # "error" | "warning"
    line: int
    message: str


_FORBIDDEN_IMPORTS = {
    "subprocess": ("NO_SUBPROCESS", "Verifiers must not shell out to subprocesses."),
    "random": ("NO_RANDOM", "Verifiers must be deterministic and not import random."),
    "openai": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "anthropic": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
    "litellm": ("NO_LLM_JUDGE_ONLY", "Primary deterministic verifiers must not call LLM SDKs."),
}

_FORBIDDEN_CALLS = {
    "eval": ("NO_DYNAMIC_EXEC", "eval() is forbidden in deterministic verifiers."),
    "exec": ("NO_DYNAMIC_EXEC", "exec() is forbidden in deterministic verifiers."),
    "system": ("NO_SUBPROCESS", "os.system() is forbidden in deterministic verifiers."),
    "popen": ("NO_SUBPROCESS", "os.popen() is forbidden in deterministic verifiers."),
}


def audit_verifier_source(source: str) -> list[StaticAuditFinding]:
    """Run static AST audit on Python verifier source code."""
    tree = ast.parse(source)
    findings: list[StaticAuditFinding] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    rule_id, msg = _FORBIDDEN_IMPORTS[root]
                    findings.append(StaticAuditFinding(rule_id, "error", node.lineno, msg))

        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                rule_id, msg = _FORBIDDEN_IMPORTS[root]
                findings.append(StaticAuditFinding(rule_id, "error", node.lineno, msg))

        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
                if (
                    isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "path"
                    and node.func.attr == "exists"
                ):
                    findings.append(
                        StaticAuditFinding(
                            "BARE_EXISTS_CHECK",
                            "warning",
                            node.lineno,
                            "os.path.exists() detected; ensure content/property checks accompany existence checks.",
                        )
                    )
                if func_name in {"time", "monotonic", "now", "utcnow"}:
                    findings.append(
                        StaticAuditFinding(
                            "NON_DETERMINISTIC_CLOCK",
                            "error",
                            node.lineno,
                            f"Wall-clock call '.{func_name}()' breaks verifier determinism.",
                        )
                    )

            if func_name in _FORBIDDEN_CALLS:
                rule_id, msg = _FORBIDDEN_CALLS[func_name]
                findings.append(StaticAuditFinding(rule_id, "error", node.lineno, msg))

        elif isinstance(node, ast.FunctionDef) and node.name in {"verify", "evaluate", "score"}:
            # Flag trivial hardcoded return True / return 1.0 in single-statement body.
            body = [
                stmt
                for stmt in node.body
                if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
            ]
            if len(body) == 1 and isinstance(body[0], ast.Return):
                ret_val = body[0].value
                if isinstance(ret_val, ast.Constant) and ret_val.value in {True, 1, 1.0, 0.5}:
                    findings.append(
                        StaticAuditFinding(
                            "HARDCODED_SUCCESS",
                            "error",
                            body[0].lineno,
                            f"Function '{node.name}' returns a hardcoded success constant ({ret_val.value!r}).",
                        )
                    )

    return findings


def audit_verifier_object(obj: Any) -> list[StaticAuditFinding]:
    """Inspect a live verifier class/function/module and audit its source."""
    target = obj if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismodule(obj) else obj.__class__
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        return []
    return audit_verifier_source(source)
