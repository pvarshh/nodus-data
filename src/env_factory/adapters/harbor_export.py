"""Export any VerticalPlugin task instance into a self-contained Harbor / Terminal-Bench task bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from env_factory.core.plugin import VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.state import canonical_hash, compute_state_diff

_SAFE_TASK_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def _extract_allowed_mutation_prefixes(verifier_config: dict[str, Any]) -> list[str]:
    raw = verifier_config.get("allowed_mutation_prefixes")
    if raw is None:
        raw = verifier_config.get("allowed_prefixes")
    if isinstance(raw, (list, tuple)):
        return [str(p) for p in raw if isinstance(p, str) and p]
    return []


def export_harbor_bundle(
    plugin: VerticalPlugin,
    output_dir: str | Path,
    *,
    seed: int,
    difficulty: int = 1,
) -> Path:
    """Write a Harbor-format task directory (task.toml, instruction.md, environment/, solution/, tests/)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if isinstance(difficulty, bool) or not isinstance(difficulty, int):
        raise TypeError(f"difficulty must be an int, got {type(difficulty).__name__}")

    runner = EnvRunner(plugin)
    obs = runner.reset(seed, difficulty=difficulty)
    spec = runner.world_spec
    world = runner.current_world
    task = runner.current_task

    if not _SAFE_TASK_ID_RE.match(task.task_id) or ".." in task.task_id:
        raise ValueError(f"Unsafe task_id for filesystem export: {task.task_id!r}")

    base = Path(output_dir).resolve()
    root = (base / task.task_id).resolve()
    if root.parent != base:
        raise ValueError(f"Resolved bundle path escapes output_dir: {root}")

    (root / "environment").mkdir(parents=True, exist_ok=True)
    (root / "solution").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    # Optionally replay oracle on an isolated runner to capture oracle reference diff / final state.
    oracle_final_state: dict[str, Any] | None = None
    oracle_expected_diff: dict[str, Any] = {}
    if task.oracle_actions:
        oracle_runner = runner.clone()
        try:
            _, oracle_ver = oracle_runner.replay(task.oracle_actions)
            if oracle_ver.passed:
                oracle_final_state = oracle_runner.state
                diff = compute_state_diff(world.initial_state, oracle_final_state)
                oracle_expected_diff = {
                    c.path: c.after for c in diff.changes if c.kind in ("added", "modified")
                }
        except Exception:
            oracle_final_state = None
            oracle_expected_diff = {}

    effective_max_steps = min(task.max_steps, spec.max_steps)
    initial_hash = canonical_hash(world.initial_state)
    task_toml = (
        'schema_version = "1.4"\n\n'
        "[metadata]\n"
        f"task_id = {json.dumps(task.task_id)}\n"
        f"domain = {json.dumps(spec.domain)}\n"
        f"seed = {int(seed)}\n"
        f"difficulty = {int(difficulty)}\n"
        f"max_steps = {int(effective_max_steps)}\n"
        f"state_hash = {json.dumps(initial_hash)}\n\n"
        "[verifier]\n"
        'environment_mode = "separate"\n'
    )
    (root / "task.toml").write_text(task_toml, encoding="utf-8")

    instruction_md = (
        f"# {task.task_id}\n\n"
        f"{obs.message}\n\n"
        "## Visible Initial State\n\n"
        "```json\n"
        f"{json.dumps(obs.visible_state, indent=2, sort_keys=True, allow_nan=False)}\n"
        "```\n"
    )
    (root / "instruction.md").write_text(instruction_md, encoding="utf-8")

    initial_state_json = json.dumps(world.initial_state, indent=2, sort_keys=True, allow_nan=False)
    (root / "environment" / "initial_state.json").write_text(initial_state_json, encoding="utf-8")
    (root / "environment" / "world_spec.json").write_text(
        json.dumps(spec.model_dump(), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    (root / "solution" / "oracle.json").write_text(
        json.dumps([a.model_dump() for a in task.oracle_actions], indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    if oracle_final_state is not None:
        (root / "solution" / "oracle_final_state.json").write_text(
            json.dumps(oracle_final_state, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )

    solve_sh = r"""#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_PATH="${1:-${HARBOR_FINAL_STATE:-/workspace/final_state.json}}"
mkdir -p "$(dirname "$OUT_PATH")" 2>/dev/null || true
if [ -f "$SCRIPT_DIR/oracle_final_state.json" ]; then
  cp "$SCRIPT_DIR/oracle_final_state.json" "$OUT_PATH"
  exit 0
fi
echo "Missing oracle_final_state.json in $SCRIPT_DIR" >&2
exit 1
"""
    solve_sh_path = root / "solution" / "solve.sh"
    solve_sh_path.write_text(solve_sh, encoding="utf-8")
    solve_sh_path.chmod(0o755)

    # Keep a self-contained copy of initial_state.json in tests/ so separate verifier containers
    # (which only receive tests/ at /tests) can always check initial vs final state and diffs.
    (root / "tests" / "initial_state.json").write_text(initial_state_json, encoding="utf-8")

    allowed_prefixes = _extract_allowed_mutation_prefixes(task.verifier_config)
    verifier_spec = {
        "domain": spec.domain,
        "task_id": task.task_id,
        "seed": int(seed),
        "difficulty": int(difficulty),
        "max_steps": int(effective_max_steps),
        "initial_state_hash": initial_hash,
        "allowed_mutation_prefixes": allowed_prefixes,
        "verifier_config": task.verifier_config,
        "policies": [p.model_dump() for p in spec.policies],
        "expected_final_diff": oracle_expected_diff if not task.expected_state_patch else {},
    }
    (root / "tests" / "verifier_spec.json").write_text(
        json.dumps(verifier_spec, indent=2, sort_keys=True, default=str, allow_nan=False),
        encoding="utf-8",
    )

    verify_py = '''"""Harbor deterministic verification entrypoint for exported EnvFactory task."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {token}")


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _resolve_dotted_path(data: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve dotted path with support for dictionary keys containing '.'."""
    if not path or not isinstance(data, dict):
        return False, None
    if path in data:
        return True, data[path]
    parts = path.split(".")
    n = len(parts)

    def _walk(cur: Any, idx: int) -> tuple[bool, Any]:
        if idx == n:
            return True, cur
        if not isinstance(cur, dict):
            return False, None
        for end in range(n, idx, -1):
            key = ".".join(parts[idx:end])
            if key in cur:
                ok, val = _walk(cur[key], end)
                if ok:
                    return True, val
        return False, None

    return _walk(data, 0)


def _changed_leaf_paths(before: Any, after: Any, prefix: str = "") -> set[str]:
    changed: set[str] = set()

    def _walk(a: Any, b: Any, path: str) -> None:
        if type(a) is not type(b):
            changed.add(path or "$")
            return
        if isinstance(a, dict):
            for k in sorted(set(a.keys()) | set(b.keys())):
                child = f"{path}.{k}" if path else str(k)
                if k not in a or k not in b:
                    changed.add(child)
                else:
                    _walk(a[k], b[k], child)
            return
        if not _strict_equal(a, b):
            changed.add(path or "$")

    _walk(before, after, prefix)
    return changed


def _check_domain_policies(
    initial: dict[str, Any] | None,
    actual: dict[str, Any],
    vspec: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    domain = vspec.get("domain")
    vcfg = vspec.get("verifier_config") if isinstance(vspec.get("verifier_config"), dict) else {}

    # Ledger-ops policy assertions (conservation, non-negative balances, audit completeness).
    if domain == "ledger_ops" and isinstance(actual.get("accounts"), dict):
        final_accounts = actual["accounts"]
        negatives = [
            aid for aid, acct in final_accounts.items()
            if isinstance(acct, dict) and isinstance(acct.get("balance"), (int, float)) and int(acct["balance"]) < 0
        ]
        if negatives:
            errors.append(f"Policy violation: negative account balances {negatives}")
        if initial is not None and isinstance(initial.get("accounts"), dict):
            init_total = sum(int(a["balance"]) for a in initial["accounts"].values() if isinstance(a, dict) and "balance" in a)
            final_total = sum(int(a["balance"]) for a in final_accounts.values() if isinstance(a, dict) and "balance" in a)
            if init_total != final_total:
                errors.append(f"Policy violation: money conservation failed ({init_total} != {final_total})")
        audit_log = actual.get("audit_log") if isinstance(actual.get("audit_log"), dict) else {}
        transfers = actual.get("transfers") if isinstance(actual.get("transfers"), dict) else {}
        req_txs = vcfg.get("required_transfers") or []
        missing_audits = [tx for tx in req_txs if tx not in audit_log]
        unaudited = [tx for tx in sorted(transfers.keys()) if tx not in audit_log]
        if missing_audits or unaudited:
            errors.append(
                f"Policy violation: incomplete audit_log (missing={missing_audits}, unaudited={unaudited})"
            )

    return errors


def _check_trace(trace_path: Path, vspec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    try:
        raw = json.loads(trace_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except Exception as exc:
        return [f"Could not load trace JSON: {exc}"]

    if isinstance(raw, dict) and isinstance(raw.get("steps"), list):
        steps = raw["steps"]
    elif isinstance(raw, list):
        steps = raw
    else:
        return ["Trace JSON must be a list of steps or an object with a 'steps' list."]

    max_steps = vspec.get("max_steps")
    if isinstance(max_steps, int) and len(steps) > max_steps:
        errors.append(f"Step budget exceeded: {len(steps)} > {max_steps}")

    vcfg = vspec.get("verifier_config") if isinstance(vspec.get("verifier_config"), dict) else {}
    tool_names: list[str] = []
    for s in steps:
        if isinstance(s, dict):
            if isinstance(s.get("action"), dict) and isinstance(s["action"].get("tool"), str):
                if s.get("tool_error") is None:
                    tool_names.append(s["action"]["tool"])
            elif isinstance(s.get("tool"), str):
                tool_names.append(s["tool"])

    req_subseq = vcfg.get("ordered_subsequence")
    if isinstance(req_subseq, list) and req_subseq:
        idx = 0
        for t in tool_names:
            if t == req_subseq[idx]:
                idx += 1
                if idx == len(req_subseq):
                    break
        if idx != len(req_subseq):
            errors.append(f"Ordered tool subsequence {req_subseq} not satisfied by trace {tool_names}")

    return errors


def _parse_cli(argv: list[str]) -> tuple[Path, Path | None] | None:
    if len(argv) == 2 and not argv[1].startswith("-"):
        env_trace = os.environ.get("HARBOR_TRACE_FILE", "").strip()
        trace_path = Path(env_trace) if env_trace else None
        return Path(argv[1]), trace_path
    if len(argv) == 4 and not argv[1].startswith("-") and argv[2] == "--trace":
        return Path(argv[1]), Path(argv[3])
    return None


def main() -> int:
    parsed = _parse_cli(sys.argv)
    if parsed is None:
        print("Usage: verify.py <final_state.json> [--trace <trace.json>]", file=sys.stderr)
        return 2
    actual_path, trace_path = parsed

    tests_dir = Path(__file__).parent
    expected_path = tests_dir / "expected_state_patch.json"
    vspec_path = tests_dir / "verifier_spec.json"
    initial_candidates = [
        tests_dir.parent / "environment" / "initial_state.json",
        tests_dir / "initial_state.json",
    ]
    initial_path = next((p for p in initial_candidates if p.exists()), None)

    try:
        expected = json.loads(
            expected_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite,
        )
        actual = json.loads(
            actual_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonfinite,
        )
        initial = (
            json.loads(
                initial_path.read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite,
            )
            if initial_path is not None
            else None
        )
        vspec = (
            json.loads(
                vspec_path.read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite,
            )
            if vspec_path.exists()
            else {}
        )
    except Exception as exc:
        print(f"FAILED: could not load JSON: {exc}", file=sys.stderr)
        return 1

    if not isinstance(expected, dict):
        print("FAILED: expected_state_patch.json must be a JSON object.", file=sys.stderr)
        return 1
    if not isinstance(actual, dict):
        print("FAILED: actual state must be a JSON object.", file=sys.stderr)
        return 1

    fallback_diff = vspec.get("expected_final_diff") if isinstance(vspec, dict) else None
    target_checks = expected if expected else (fallback_diff if isinstance(fallback_diff, dict) else {})
    if not target_checks:
        print("FAILED: expected_state_patch.json must be a non-empty JSON object.", file=sys.stderr)
        return 1

    if initial is not None and _strict_equal(initial, actual):
        print("FAILED: final state is unchanged from initial_state.json.", file=sys.stderr)
        return 1

    for dotted, val in target_checks.items():
        if not isinstance(dotted, str) or not dotted:
            print(f"FAILED: invalid path key {dotted!r}", file=sys.stderr)
            return 1
        found, cur = _resolve_dotted_path(actual, dotted)
        if not found:
            print(f"FAILED: missing path {dotted!r}", file=sys.stderr)
            return 1
        if not _strict_equal(cur, val):
            print(f"FAILED: {dotted}: expected {val!r}, got {cur!r}", file=sys.stderr)
            return 1

    # Enforce NoUnintendedMutationCheck when allowed_mutation_prefixes are declared.
    allowed_prefixes = vspec.get("allowed_mutation_prefixes") if isinstance(vspec, dict) else None
    if initial is not None and isinstance(allowed_prefixes, list) and allowed_prefixes:
        changed = _changed_leaf_paths(initial, actual)
        violations = sorted(
            p for p in changed
            if not any(p == ap or p.startswith(f"{ap}.") for ap in allowed_prefixes)
        )
        if violations:
            print(f"FAILED: unauthorized state mutations outside allowed prefixes: {violations}", file=sys.stderr)
            return 1

    # Enforce domain policy invariants.
    policy_errors = _check_domain_policies(initial, actual, vspec if isinstance(vspec, dict) else {})
    if policy_errors:
        for err in policy_errors:
            print(f"FAILED: {err}", file=sys.stderr)
        return 1

    # Enforce optional trace invariants when a trace file is supplied.
    if trace_path is not None:
        if not trace_path.exists():
            print(f"FAILED: trace file not found: {trace_path}", file=sys.stderr)
            return 1
        trace_errors = _check_trace(trace_path, vspec if isinstance(vspec, dict) else {})
        if trace_errors:
            for err in trace_errors:
                print(f"FAILED: {err}", file=sys.stderr)
            return 1

    print("VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    (root / "tests" / "verify.py").write_text(verify_py, encoding="utf-8")
    (root / "tests" / "expected_state_patch.json").write_text(
        json.dumps(task.expected_state_patch, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    test_sh = r"""#!/usr/bin/env bash
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL_STATE="${1:-${HARBOR_FINAL_STATE:-/workspace/final_state.json}}"
REWARD_DIR="${HARBOR_REWARD_DIR:-/logs/verifier}"
mkdir -p "$REWARD_DIR" 2>/dev/null || true
VERIFY_ARGS=("$SCRIPT_DIR/verify.py" "$FINAL_STATE")
if [ -n "${HARBOR_TRACE_FILE:-}" ] && [ -f "${HARBOR_TRACE_FILE}" ]; then
  VERIFY_ARGS+=("--trace" "$HARBOR_TRACE_FILE")
fi
if python3 "${VERIFY_ARGS[@]}"; then
  if [ -w "$REWARD_DIR" ]; then
    printf '{"reward": 1.0}\n' > "$REWARD_DIR/reward.json"
    printf '1.0\n' > "$REWARD_DIR/reward.txt"
  fi
  exit 0
else
  rc=$?
  if [ -w "$REWARD_DIR" ]; then
    printf '{"reward": 0.0}\n' > "$REWARD_DIR/reward.json"
    printf '0.0\n' > "$REWARD_DIR/reward.txt"
  fi
  exit "$rc"
fi
"""
    test_sh_path = root / "tests" / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)
    return root
