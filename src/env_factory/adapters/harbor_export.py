"""Export any VerticalPlugin task instance into a self-contained Harbor / Terminal-Bench task bundle."""

from __future__ import annotations

import copy
import functools
import inspect
import json
import os
import re
import shutil
import sys
import threading
import types
from pathlib import Path
from typing import Any

import cloudpickle

import env_factory
from env_factory.core.plugin import Verifier, VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.core.state import canonical_hash, compute_state_diff
from env_factory.core.types import TaskSpec, WorldSpec
from env_factory.adapters._harbor_daemon_templates import (
    render_harbor_tool_cli,
    render_solve_sh,
    render_tool_daemon,
)
from env_factory.verifier.base import CompositeVerifier

_SAFE_TASK_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
_CLOUDPICKLE_LOCK = threading.Lock()

# Modules that are part of the bundled/installed minimal verifier runtime or stdlib/third-party
# dependencies and therefore should NOT be pickled by value.
_RUNTIME_MODULE_PREFIXES = (
    "env_factory.core",
    "env_factory.verifier",
)
_STDLIB_AND_DEPS_ROOTS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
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
        "gymnasium",
        "numpy",
        "scipy",
        "pandas",
        "torch",
        "fastapi",
        "starlette",
        "httpx",
        "websockets",
        "mcp",
        "openenv",
        "uvicorn",
        "gradio",
        "yaml",
    }
)


def _extract_allowed_mutation_prefixes(verifier_config: dict[str, Any]) -> list[str]:
    raw = verifier_config.get("allowed_mutation_prefixes")
    if raw is None:
        raw = verifier_config.get("allowed_prefixes")
    if isinstance(raw, (list, tuple)):
        return [str(p) for p in raw if isinstance(p, str) and p]
    return []


def _is_installed_third_party_module(mod_name: str) -> bool:
    """Return True if mod_name resolves to an installed site-packages/dist-packages library
    (excluding env_factory.plugins.*, which must be pickled by value for isolated containers)."""
    if mod_name == "env_factory.plugins" or mod_name.startswith("env_factory.plugins."):
        return False
    mod = sys.modules.get(mod_name)
    if mod is None:
        return False
    mod_file = getattr(mod, "__file__", None)
    candidates: list[str] = []
    if isinstance(mod_file, str) and mod_file:
        candidates.append(mod_file)
    mod_path = getattr(mod, "__path__", None)
    if mod_path:
        try:
            candidates.extend(str(x) for x in mod_path if x)
        except TypeError:
            pass
    for loc in candidates:
        parts = Path(loc).parts
        if "site-packages" in parts or "dist-packages" in parts:
            return True
    return False


def _is_runtime_or_external_dep_module(mod_name: str) -> bool:
    if not mod_name or mod_name == "__main__":
        return True
    if mod_name == "env_factory":
        return True
    if any(mod_name == p or mod_name.startswith(f"{p}.") for p in _RUNTIME_MODULE_PREFIXES):
        return True
    root = mod_name.split(".")[0]
    if root.startswith("_"):
        return True
    if root in _STDLIB_AND_DEPS_ROOTS:
        return True
    if _is_installed_third_party_module(mod_name):
        return True
    return False


def _discover_user_modules(root_obj: Any) -> list[types.ModuleType]:
    """Walk a verifier object to find all plugin/user modules that must be pickled by value."""
    visited: set[int] = set()
    found_names: set[str] = set()

    def _record_module_name(mod_name: str | None) -> None:
        if not mod_name or _is_runtime_or_external_dep_module(mod_name):
            return
        if mod_name in sys.modules:
            found_names.add(mod_name)

    def _walk(item: Any, depth: int = 0) -> None:
        if depth > 40 or item is None or isinstance(item, (bool, int, float, str, bytes, bytearray)):
            return
        oid = id(item)
        if oid in visited:
            return
        visited.add(oid)

        if inspect.ismodule(item):
            _record_module_name(getattr(item, "__name__", None))
            return

        if isinstance(item, functools.partial):
            _walk(item.func, depth + 1)
            for a in item.args:
                _walk(a, depth + 1)
            for v in (item.keywords or {}).values():
                _walk(v, depth + 1)
            return

        if isinstance(item, (list, tuple, set, frozenset)):
            for elem in item:
                _walk(elem, depth + 1)
            return

        if isinstance(item, dict):
            for v in item.values():
                _walk(v, depth + 1)
            return

        if inspect.isclass(item):
            mod_name = getattr(item, "__module__", None)
            _record_module_name(mod_name)
            if mod_name and _is_runtime_or_external_dep_module(mod_name):
                return
            for base in item.__mro__[1:]:
                if base is object:
                    continue
                _walk(base, depth + 1)
            for member in item.__dict__.values():
                if isinstance(member, (staticmethod, classmethod)):
                    _walk(member.__func__, depth + 1)
                elif isinstance(member, property):
                    _walk(member.fget, depth + 1)
                elif inspect.isfunction(member) or inspect.isclass(member) or inspect.ismodule(member):
                    _walk(member, depth + 1)
            return

        if inspect.isfunction(item) or inspect.ismethod(item):
            target = item.__func__ if inspect.ismethod(item) else item
            mod_name = getattr(target, "__module__", None)
            _record_module_name(mod_name)
            if mod_name and _is_runtime_or_external_dep_module(mod_name):
                return
            if target.__closure__:
                for cell in target.__closure__:
                    try:
                        _walk(cell.cell_contents, depth + 1)
                    except ValueError:
                        continue
            if target.__defaults__:
                for dval in target.__defaults__:
                    _walk(dval, depth + 1)
            if target.__kwdefaults__:
                for dval in target.__kwdefaults__.values():
                    _walk(dval, depth + 1)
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
        for attr_val in inst_dict.values():
            _walk(attr_val, depth + 1)
        for base in cls.__mro__:
            slots = base.__dict__.get("__slots__")
            if not slots:
                continue
            slot_names = (slots,) if isinstance(slots, str) else slots
            for slot_name in slot_names:
                if slot_name in {"__dict__", "__weakref__"}:
                    continue
                try:
                    _walk(getattr(item, slot_name), depth + 1)
                except AttributeError:
                    continue

    _walk(root_obj)
    return [
        sys.modules[name]
        for name in sorted(found_names)
        if isinstance(sys.modules.get(name), types.ModuleType)
    ]


def _materialize_verifier_for_task(
    verifier: Verifier,
    task: TaskSpec,
    world_spec: WorldSpec,
) -> Verifier:
    """Resolve dynamic checks on CompositeVerifier so exported bundles hold exact task checks."""
    if isinstance(verifier, CompositeVerifier):
        dynamic = (
            tuple(verifier._dynamic_factory(task, world_spec))
            if verifier._dynamic_factory is not None
            else ()
        )
        all_checks = verifier._static_checks + dynamic
        if all_checks:
            return CompositeVerifier(
                checks=all_checks,
                dynamic_checks_factory=None,
                pass_threshold=verifier._pass_threshold,
                zero_score_on_hard_fail=verifier._zero_score_on_hard_fail,
                require_state_or_policy_check=verifier._require_state_or_policy_check,
            )
    return verifier


def _serialize_verifier_bundle(verifier: Verifier) -> bytes:
    """Serialize any arbitrary Verifier (including external plugin modules) cleanly by value."""
    user_modules = _discover_user_modules(verifier)
    with _CLOUDPICKLE_LOCK:
        newly_registered: list[types.ModuleType] = []
        try:
            before_fn = getattr(cloudpickle, "list_registry_pickle_by_value", None)
            already = set(before_fn()) if callable(before_fn) else set()
            for mod in user_modules:
                if mod.__name__ not in already:
                    cloudpickle.register_pickle_by_value(mod)
                    newly_registered.append(mod)
            return cloudpickle.dumps(verifier)
        finally:
            for mod in reversed(newly_registered):
                try:
                    cloudpickle.unregister_pickle_by_value(mod)
                except Exception:
                    pass


def _bundle_minimal_verifier_runtime(tests_dir: Path) -> None:
    """Copy minimal pure-Python env_factory core+verifier runtime into tests/_verifier_bundle/."""
    pkg_root = Path(env_factory.__file__).resolve().parent
    dest_pkg = tests_dir / "_verifier_bundle" / "env_factory"
    (dest_pkg / "core").mkdir(parents=True, exist_ok=True)
    (dest_pkg / "verifier").mkdir(parents=True, exist_ok=True)

    # Lightweight __init__.py stubs that avoid importing fastapi/mcp/gymnasium in slim containers.
    (dest_pkg / "__init__.py").write_text(
        '"""Minimal standalone verifier runtime bundled for Harbor verification."""\n',
        encoding="utf-8",
    )
    (dest_pkg / "core" / "__init__.py").write_text(
        "from env_factory.core.plugin import Verifier\n"
        "from env_factory.core.state import StateDiff, canonical_hash, compute_state_diff, get_by_dotted_path, strict_equal\n"
        "from env_factory.core.types import Action, CheckEvidence, Observation, StepRecord, TaskSpec, VerificationResult, WorldSpec\n",
        encoding="utf-8",
    )
    (dest_pkg / "verifier" / "__init__.py").write_text(
        "from env_factory.verifier.base import CompositeVerifier, DeterministicCheck, VerifyContext\n"
        "from env_factory.verifier.checks import (\n"
        "    ActionTraceCheck,\n"
        "    NoUnintendedMutationCheck,\n"
        "    PolicyAssertion,\n"
        "    StateDiffCheck,\n"
        "    StatePredicateCheck,\n"
        "    StepBudgetCheck,\n"
        ")\n",
        encoding="utf-8",
    )

    for rel in (
        Path("core") / "types.py",
        Path("core") / "state.py",
        Path("core") / "plugin.py",
        Path("core") / "runner.py",
        Path("verifier") / "base.py",
        Path("verifier") / "checks.py",
    ):
        src = pkg_root / rel
        dst = dest_pkg / rel
        shutil.copy2(src, dst)


def _bundle_minimal_core_runtime(daemon_dir: Path) -> None:
    """Copy minimal pure-Python env_factory.core runtime (NO verifier) into daemon/_runtime_bundle/."""
    pkg_root = Path(env_factory.__file__).resolve().parent
    dest_pkg = daemon_dir / "_runtime_bundle" / "env_factory"
    (dest_pkg / "core").mkdir(parents=True, exist_ok=True)

    (dest_pkg / "__init__.py").write_text(
        '"""Minimal standalone core runtime bundled for the isolated Harbor tool daemon."""\n',
        encoding="utf-8",
    )
    (dest_pkg / "core" / "__init__.py").write_text(
        "from env_factory.core.plugin import EnvBackend\n"
        "from env_factory.core.state import StateDiff, StateStore, canonical_hash, compute_state_diff, get_by_dotted_path, strict_equal\n"
        "from env_factory.core.types import Action, Observation, StepRecord, TaskSpec, WorldSpec\n",
        encoding="utf-8",
    )
    for rel in (
        Path("core") / "types.py",
        Path("core") / "state.py",
        Path("core") / "plugin.py",
    ):
        shutil.copy2(pkg_root / rel, dest_pkg / rel)


def export_harbor_bundle(
    plugin: VerticalPlugin,
    output_dir: str | Path,
    *,
    seed: int,
    difficulty: int = 1,
    base_image: str | None = None,
) -> Path:
    """Write a self-contained Harbor-format task directory with Dockerfile and bundled custom verifier.

    Bundle layout:
      - task.toml (Harbor schema v1.4 with artifacts and separate verifier config)
      - instruction.md
      - environment/Dockerfile, initial_state.json, world_spec.json, harbor_tool.py
      - daemon/Dockerfile, tool_daemon.py, daemon_spec.json, initial_state.json,
        world_spec.json, task_spec.json, backend_bundle.pkl, _runtime_bundle/env_factory/...
      - solution/solve.sh, oracle.json, oracle_final_state.json, oracle_trace.json
      - tests/test.sh, verify.py, initial_state.json, expected_state_patch.json,
        task_spec.json, world_spec.json, verifier_spec.json, verifier_bundle.pkl,
        _verifier_bundle/env_factory/...
    """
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
    (root / "daemon").mkdir(parents=True, exist_ok=True)
    (root / "solution").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    # Optionally replay oracle on an isolated runner to capture oracle reference diff / final state / trace.
    oracle_final_state: dict[str, Any] | None = None
    oracle_expected_diff: dict[str, Any] = {}
    oracle_trace_steps: list[dict[str, Any]] | None = None
    if task.oracle_actions:
        oracle_runner = runner.clone()
        try:
            _, oracle_ver = oracle_runner.replay(task.oracle_actions)
            if oracle_ver.passed:
                oracle_final_state = oracle_runner.state
                oracle_trace = oracle_runner.trace()
                oracle_trace_steps = [s.model_dump(mode="json") for s in oracle_trace.steps]
                diff = compute_state_diff(world.initial_state, oracle_final_state)
                oracle_expected_diff = {
                    c.path: c.after for c in diff.changes if c.kind in ("added", "modified")
                }
        except Exception:
            oracle_final_state = None
            oracle_expected_diff = {}
            oracle_trace_steps = None

    effective_max_steps = min(task.max_steps, spec.max_steps)
    initial_hash = canonical_hash(world.initial_state)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    resolved_base_image = (
        base_image
        or os.environ.get("ENV_FACTORY_HARBOR_BASE_IMAGE", "").strip()
        or f"python:{py_ver}-slim"
    )

    task_toml = (
        'schema_version = "1.4"\n'
        'artifacts = ["/workspace/final_state.json", "/workspace/.harbor_trace.json"]\n\n'
        "[metadata]\n"
        f"task_id = {json.dumps(task.task_id)}\n"
        f"domain = {json.dumps(spec.domain)}\n"
        f"seed = {int(seed)}\n"
        f"difficulty = {int(difficulty)}\n"
        f"max_steps = {int(effective_max_steps)}\n"
        f"state_hash = {json.dumps(initial_hash)}\n"
        'tool_daemon = "daemon/tool_daemon.py"\n\n'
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
        "```\n\n"
        "## Tool Execution\n\n"
        "Execute environment tools through the isolated `harbor-tool` CLI:\n\n"
        "- `harbor-tool list` — inspect available tools and JSON schemas\n"
        "- `harbor-tool state` — inspect current agent-visible state\n"
        "- `harbor-tool call <tool_name> '<json_arguments>'` — invoke a tool on the live EnvBackend\n"
        "- `harbor-tool submit` — finalize and submit the episode\n"
    )
    (root / "instruction.md").write_text(instruction_md, encoding="utf-8")

    # C2: only the information-barrier-filtered visible_state() is ever written into the agent's
    # own environment/ directory (baked into the Docker image the agent runs in). The unfiltered
    # ground-truth world.initial_state is written only under tests/ below, which a real Harbor
    # separate-verifier-container deployment keeps outside the agent container entirely, closing
    # the live-verified /workspace/initial_state.json hidden-state leak.
    visible_initial_state = copy.deepcopy(plugin.backend().visible_state(copy.deepcopy(world.initial_state), task))
    visible_initial_state_json = json.dumps(visible_initial_state, indent=2, sort_keys=True, allow_nan=False)
    initial_state_json = json.dumps(world.initial_state, indent=2, sort_keys=True, allow_nan=False)
    world_spec_json = json.dumps(spec.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False)
    task_spec_json = json.dumps(task.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False)

    (root / "environment" / "initial_state.json").write_text(visible_initial_state_json, encoding="utf-8")
    (root / "environment" / "world_spec.json").write_text(world_spec_json, encoding="utf-8")
    harbor_tool_path = root / "environment" / "harbor_tool.py"
    harbor_tool_path.write_text(render_harbor_tool_cli(), encoding="utf-8")
    harbor_tool_path.chmod(0o755)

    dockerfile = (
        f"FROM {resolved_base_image}\n\n"
        "WORKDIR /workspace\n\n"
        'RUN pip install --no-cache-dir "pydantic>=2.0" "jsonschema>=4.20" "cloudpickle>=3.0"\n\n'
        "COPY initial_state.json /workspace/initial_state.json\n"
        "COPY initial_state.json /workspace/final_state.json\n"
        "COPY world_spec.json /workspace/world_spec.json\n"
        "COPY harbor_tool.py /usr/local/bin/harbor-tool\n"
        "RUN chmod 0755 /usr/local/bin/harbor-tool\n\n"
        'CMD ["bash"]\n'
    )
    (root / "environment" / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    (root / "solution" / "oracle.json").write_text(
        json.dumps([a.model_dump(mode="json") for a in task.oracle_actions], indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    if oracle_final_state is not None:
        (root / "solution" / "oracle_final_state.json").write_text(
            json.dumps(oracle_final_state, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
    if oracle_trace_steps is not None:
        (root / "solution" / "oracle_trace.json").write_text(
            json.dumps({"steps": oracle_trace_steps}, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )

    solve_sh = render_solve_sh()
    solve_sh_path = root / "solution" / "solve.sh"
    solve_sh_path.write_text(solve_sh, encoding="utf-8")
    solve_sh_path.chmod(0o755)

    # Self-contained copies of initial_state, task_spec, world_spec, and bundled Python verifier
    # in tests/ so separate verifier containers (which only receive tests/ at /tests) execute
    # every arbitrary custom Python policy and verifier check cleanly.
    tests_dir = root / "tests"
    (tests_dir / "initial_state.json").write_text(initial_state_json, encoding="utf-8")
    (tests_dir / "world_spec.json").write_text(world_spec_json, encoding="utf-8")
    (tests_dir / "task_spec.json").write_text(task_spec_json, encoding="utf-8")

    materialized_verifier = _materialize_verifier_for_task(plugin.verifier(), task, spec)
    verifier_bundle_bytes = _serialize_verifier_bundle(materialized_verifier)
    (tests_dir / "verifier_bundle.pkl").write_bytes(verifier_bundle_bytes)
    backend_bundle_bytes = _serialize_verifier_bundle(plugin.backend())
    (tests_dir / "backend_bundle.pkl").write_bytes(backend_bundle_bytes)
    _bundle_minimal_verifier_runtime(tests_dir)

    # Isolated live tool-execution daemon bundle (outside environment/ and without verifier/oracle).
    daemon_dir = root / "daemon"
    daemon_task = task.model_copy(
        update={
            "oracle_actions": (),
            "expected_state_patch": {},
            "verifier_config": {},
            "shortcut_probes": {},
            "forbidden_leak_tokens": (),
        }
    )
    daemon_task_spec_json = json.dumps(
        daemon_task.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False
    )
    (daemon_dir / "initial_state.json").write_text(initial_state_json, encoding="utf-8")
    (daemon_dir / "world_spec.json").write_text(world_spec_json, encoding="utf-8")
    (daemon_dir / "task_spec.json").write_text(daemon_task_spec_json, encoding="utf-8")
    (daemon_dir / "backend_bundle.pkl").write_bytes(backend_bundle_bytes)
    _bundle_minimal_core_runtime(daemon_dir)

    tool_daemon_path = daemon_dir / "tool_daemon.py"
    tool_daemon_path.write_text(render_tool_daemon(), encoding="utf-8")
    tool_daemon_path.chmod(0o755)

    daemon_dockerfile = (
        f"FROM {resolved_base_image}\n\n"
        "WORKDIR /daemon\n\n"
        'RUN pip install --no-cache-dir "pydantic>=2.0" "jsonschema>=4.20" "cloudpickle>=3.0"\n\n'
        "COPY _runtime_bundle /daemon/_runtime_bundle\n"
        "COPY initial_state.json /daemon/initial_state.json\n"
        "COPY world_spec.json /daemon/world_spec.json\n"
        "COPY task_spec.json /daemon/task_spec.json\n"
        "COPY backend_bundle.pkl /daemon/backend_bundle.pkl\n"
        "COPY tool_daemon.py /daemon/tool_daemon.py\n"
        "RUN chmod 0755 /daemon/tool_daemon.py\n\n"
        "ENV HARBOR_DAEMON_HOST=0.0.0.0\n"
        "ENV HARBOR_DAEMON_PORT=8765\n"
        "ENV HARBOR_DAEMON_ARTIFACT_DIR=/artifacts\n\n"
        "EXPOSE 8765\n\n"
        'CMD ["python3", "/daemon/tool_daemon.py"]\n'
    )
    (daemon_dir / "Dockerfile").write_text(daemon_dockerfile, encoding="utf-8")

    daemon_spec = {
        "protocol_version": "1.0",
        "domain": spec.domain,
        "task_id": task.task_id,
        "max_steps": int(effective_max_steps),
        "transports": ["http", "unix"],
        "endpoints": ["GET /health", "GET /tools", "GET /state", "POST /call", "POST /submit"],
        "artifact_files": ["final_state.json", ".harbor_trace.json"],
        "python_version": py_ver,
    }
    (daemon_dir / "daemon_spec.json").write_text(
        json.dumps(daemon_spec, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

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
        "policies": [p.model_dump(mode="json") for p in spec.policies],
        "expected_final_diff": oracle_expected_diff if not task.expected_state_patch else {},
        "verifier_bundle": "verifier_bundle.pkl",
        "backend_bundle": "backend_bundle.pkl",
        "verifier_type": type(materialized_verifier).__name__,
        "python_version": py_ver,
    }
    (tests_dir / "verifier_spec.json").write_text(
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
        if isinstance(cur, list):
            seg = parts[idx]
            if seg and seg.isascii() and seg.isdigit():
                li = int(seg)
                if 0 <= li < len(cur):
                    return _walk(cur[li], idx + 1)
            return False, None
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
        if isinstance(a, list):
            if _strict_equal(a, b):
                return
            min_len = min(len(a), len(b))
            for i in range(min_len):
                child = f"{path}.{i}" if path else str(i)
                _walk(a[i], b[i], child)
            for i in range(min_len, max(len(a), len(b))):
                child = f"{path}.{i}" if path else str(i)
                changed.add(child)
            return
        if not _strict_equal(a, b):
            changed.add(path or "$")

    _walk(before, after, prefix)
    return changed


def _ensure_verifier_runtime_on_path(tests_dir: Path) -> None:
    try:
        import env_factory.verifier.base  # noqa: F401
        return
    except ImportError:
        pass
    bundled = tests_dir / "_verifier_bundle"
    if bundled.is_dir():
        bundled_str = str(bundled)
        if bundled_str not in sys.path:
            sys.path.insert(0, bundled_str)


def _load_trace_records(
    trace_path: Path,
    vspec: dict[str, Any],
    *,
    action_cls: Any,
    observation_cls: Any,
    step_record_cls: Any,
) -> tuple[tuple[Any, ...], list[str]]:
    errors: list[str] = []
    try:
        raw = json.loads(trace_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except Exception as exc:
        return (), [f"Could not load trace JSON: {exc}"]

    if isinstance(raw, dict) and isinstance(raw.get("steps"), list):
        steps = raw["steps"]
    elif isinstance(raw, list):
        steps = raw
    else:
        return (), ["Trace JSON must be a list of steps or an object with a 'steps' list."]

    max_steps = vspec.get("max_steps")
    if isinstance(max_steps, int) and len(steps) > max_steps:
        errors.append(f"Step budget exceeded: {len(steps)} > {max_steps}")

    records: list[Any] = []
    for idx, entry in enumerate(steps, start=1):
        if not isinstance(entry, dict):
            errors.append(f"Trace step {idx} must be a JSON object.")
            continue
        if "action" in entry and "observation" in entry:
            try:
                records.append(step_record_cls.model_validate(entry))
                continue
            except Exception as exc:
                errors.append(f"Invalid StepRecord at step {idx}: {exc}")
                continue
        if isinstance(entry.get("action"), dict):
            act_data = entry["action"]
            tool_err = entry.get("tool_error")
        elif isinstance(entry.get("tool"), str):
            act_data = {
                "tool": entry["tool"],
                "arguments": entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {},
                "thought": entry.get("thought"),
                "is_terminal": bool(entry.get("is_terminal", False)),
            }
            tool_err = entry.get("tool_error")
        else:
            errors.append(f"Trace step {idx} missing 'tool' or 'action'.")
            continue
        try:
            act = action_cls.model_validate(act_data)
            obs = observation_cls(
                step_index=idx,
                message=f"Tool '{act.tool}' executed.",
                tool_result=entry.get("tool_result") if isinstance(entry.get("tool_result"), dict) else None,
                visible_state={},
                available_tools=(),
                done=bool(entry.get("terminated") or entry.get("truncated")),
                error=tool_err,
            )
            records.append(
                step_record_cls(
                    step_index=idx,
                    action=act,
                    observation=obs,
                    reward=float(entry.get("reward", 0.0)),
                    terminated=bool(entry.get("terminated", False)),
                    truncated=bool(entry.get("truncated", False)),
                    state_hash_before=str(entry.get("state_hash_before", "")),
                    state_hash_after=str(entry.get("state_hash_after", "")),
                    tool_error=tool_err,
                )
            )
        except Exception as exc:
            errors.append(f"Invalid simplified trace entry at step {idx}: {exc}")

    return tuple(records), errors


def _run_bundled_verifier(
    tests_dir: Path,
    *,
    initial: dict[str, Any],
    actual: dict[str, Any],
    trace_path: Path | None,
    vspec: dict[str, Any],
) -> tuple[bool, list[str]]:
    bundle_name = vspec.get("verifier_bundle", "verifier_bundle.pkl")
    bundle_path = tests_dir / str(bundle_name)
    task_spec_path = tests_dir / "task_spec.json"
    world_spec_path = tests_dir / "world_spec.json"

    if not bundle_path.exists():
        return False, [f"Declared verifier bundle missing: {bundle_path}"]
    if not task_spec_path.exists() or not world_spec_path.exists():
        return False, ["Missing task_spec.json or world_spec.json required for bundled verifier."]

    _ensure_verifier_runtime_on_path(tests_dir)
    try:
        import cloudpickle
        from env_factory.core.types import Action, Observation, StepRecord, TaskSpec, WorldSpec
        from env_factory.verifier.base import CompositeVerifier
    except Exception as exc:
        return False, [f"Could not import verifier runtime dependencies: {exc}"]

    try:
        task_obj = TaskSpec.model_validate(
            json.loads(task_spec_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        )
        world_spec_obj = WorldSpec.model_validate(
            json.loads(world_spec_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        )
        verifier = cloudpickle.loads(bundle_path.read_bytes())
    except Exception as exc:
        return False, [f"Could not deserialize bundled Python verifier: {exc}"]

    trace_records: tuple[Any, ...] = ()
    if trace_path is not None:
        trace_records, trace_errors = _load_trace_records(
            trace_path,
            vspec,
            action_cls=Action,
            observation_cls=Observation,
            step_record_cls=StepRecord,
        )
        if trace_errors:
            return False, trace_errors

    # C2: the bundled verifier always runs unmodified, including action_trace and budget checks.
    active_verifier = verifier
    requires_trace = isinstance(verifier, CompositeVerifier) and any(
        c.category in ("action_trace", "budget") for c in verifier._static_checks
    )

    # C2 causal replay check: when a trace is supplied and backend_bundle.pkl is present in tests/,
    # replay the trace's actions from the trusted ground-truth initial_state through the real
    # EnvBackend (with JSON Schema validation) BEFORE running the bundled verifier, rejecting any
    # forged final_state.json, forged tool_error (in either direction), or forged tool_result,
    # and passing the trusted replayed trace to active_verifier.verify().
    verified_trace_records = trace_records
    causal_errs: list[str] = []
    backend_name = vspec.get("backend_bundle", "backend_bundle.pkl")
    backend_path = tests_dir / str(backend_name)
    if trace_path is not None and backend_path.exists():
        try:
            import copy as _copy
            import jsonschema as _jsonschema
            from env_factory.core.state import StateStore as _StateStore

            backend = cloudpickle.loads(backend_path.read_bytes())
            tool_map = {t.name: t for t in world_spec_obj.tools}
            store = _StateStore(_copy.deepcopy(initial))
            effective_max = min(task_obj.max_steps, world_spec_obj.max_steps)
            if len(trace_records) > effective_max:
                return False, [f"Step budget exceeded during causal replay: {len(trace_records)} > {effective_max}"]
            done_seen = False
            replayed_records: list[Any] = []
            for idx, rec in enumerate(trace_records, start=1):
                if done_seen:
                    return False, [f"Trace contains step {idx} after episode already terminated."]
                act = rec.action
                hash_before = store.hash()
                is_submit = act.tool == "submit" and "submit" not in tool_map and not act.arguments
                actual_payload: dict[str, Any] | None = None
                actual_err: str | None = None
                terminated = False
                if not is_submit:
                    tspec = tool_map.get(act.tool)
                    if tspec is None:
                        actual_err = f"Unknown tool '{act.tool}'"
                        actual_payload = {"ok": False, "error": actual_err}
                        if rec.tool_error is None:
                            return False, [f"Forged trace at step {idx}: {actual_err}"]
                    else:
                        v_cls = _jsonschema.validators.validator_for(tspec.input_schema)
                        schema_err = next(v_cls(tspec.input_schema).iter_errors(act.arguments), None)
                        if schema_err is not None:
                            actual_err = f"Schema error for '{act.tool}': {schema_err.message}"
                            actual_payload = {"ok": False, "error": actual_err}
                            if rec.tool_error is None:
                                return False, [
                                    f"Forged trace at step {idx}: schema error for '{act.tool}': {schema_err.message}"
                                ]
                        else:
                            new_state, actual_payload, backend_done, actual_err = backend.execute_tool(
                                store.read(), act, task_obj
                            )
                            if (actual_err is None) != (rec.tool_error is None):
                                return False, [
                                    f"Forged trace at step {idx}: tool_error mismatch for '{act.tool}' "
                                    f"(replayed={actual_err!r}, claimed={rec.tool_error!r})"
                                ]
                            if rec.observation.tool_result is not None and not _strict_equal(
                                rec.observation.tool_result, actual_payload
                            ):
                                return False, [
                                    f"Forged trace at step {idx}: observation.tool_result mismatch for '{act.tool}'."
                                ]
                            store.replace(new_state)
                            terminated = bool(backend_done or act.is_terminal)
                else:
                    if rec.tool_error is not None:
                        return False, [
                            f"Forged trace at step {idx}: synthetic submit cannot have tool_error={rec.tool_error!r}."
                        ]
                    actual_payload = {"ok": True, "submitted": True}
                    terminated = True

                hash_after = store.hash()
                truncated = (not terminated) and (idx >= effective_max)
                done_seen = terminated or truncated
                replayed_obs = Observation(
                    step_index=idx,
                    message=(
                        f"Tool '{act.tool}' failed: {actual_err}"
                        if actual_err
                        else f"Tool '{act.tool}' executed."
                    ),
                    tool_result=_copy.deepcopy(actual_payload),
                    visible_state={},
                    available_tools=tuple(t.name for t in world_spec_obj.tools),
                    done=done_seen,
                    error=actual_err,
                )
                replayed_records.append(
                    StepRecord(
                        step_index=idx,
                        action=act,
                        observation=replayed_obs,
                        reward=0.0,
                        terminated=terminated,
                        truncated=truncated,
                        state_hash_before=hash_before,
                        state_hash_after=hash_after,
                        tool_error=actual_err,
                    )
                )
            replayed_final = store.read()
            verified_trace_records = tuple(replayed_records)
            if not _strict_equal(replayed_final, actual):
                causal_errs.append(
                    "Causal backend replay mismatch: final_state.json does not match deterministic "
                    "EnvBackend replay of the action trace from ground-truth initial_state."
                )
        except Exception as exc:
            return False, [f"Causal backend replay raised {type(exc).__name__}: {exc}"]

    try:
        result = active_verifier.verify(
            initial_state=initial,
            final_state=actual,
            trace=verified_trace_records,
            task=task_obj,
            world_spec=world_spec_obj,
        )
    except Exception as exc:
        return False, [f"Bundled Python verifier raised {type(exc).__name__}: {exc}"]

    errs: list[str] = list(causal_errs)
    if not result.passed:
        for chk in result.checks:
            if not chk.passed:
                errs.append(
                    f"Check '{chk.check_id}' ({chk.category}, hard={chk.hard_constraint}) failed: {chk.message}"
                )
        if not errs:
            errs.append(result.summary or "Bundled verifier returned passed=False.")

    if trace_path is None and requires_trace:
        errs.append(
            "Missing action trace (--trace is required when action_trace or budget checks are configured)."
        )

    if errs:
        return False, errs

    return True, []


def _check_trace_fallback(trace_path: Path, vspec: dict[str, Any]) -> list[str]:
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
    # C2: tests/initial_state.json holds the full unfiltered ground truth state (only present
    # inside the trusted verifier container's tests/ directory) and MUST be preferred for scoring;
    # environment/initial_state.json is the agent-visible, information-barrier-filtered seed baked
    # into the agent's own Docker image and must never be used to compute the verification diff.
    initial_candidates = [
        tests_dir / "initial_state.json",
        tests_dir.parent / "environment" / "initial_state.json",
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
    if initial is not None and not isinstance(initial, dict):
        print("FAILED: initial_state.json must be a JSON object.", file=sys.stderr)
        return 1

    if initial is not None and _strict_equal(initial, actual):
        print("FAILED: final state is unchanged from initial_state.json.", file=sys.stderr)
        return 1

    if trace_path is not None and not trace_path.exists():
        print(f"FAILED: trace file not found: {trace_path}", file=sys.stderr)
        return 1

    has_bundled_verifier = (
        isinstance(vspec, dict)
        and bool(vspec.get("verifier_bundle"))
    ) or (tests_dir / "verifier_bundle.pkl").exists()

    # Always validate expected_state_patch when non-empty.
    for dotted, val in expected.items():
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

    if has_bundled_verifier:
        if initial is None:
            print("FAILED: initial_state.json is required for bundled verifier.", file=sys.stderr)
            return 1
        ok, errs = _run_bundled_verifier(
            tests_dir,
            initial=initial,
            actual=actual,
            trace_path=trace_path,
            vspec=vspec if isinstance(vspec, dict) else {},
        )
        if not ok:
            for err in errs:
                print(f"FAILED: {err}", file=sys.stderr)
            return 1
        print("VERIFIED")
        return 0

    # Legacy fallback (only when a bundle was exported without verifier_bundle.pkl).
    fallback_diff = vspec.get("expected_final_diff") if isinstance(vspec, dict) else None
    target_checks = expected if expected else (fallback_diff if isinstance(fallback_diff, dict) else {})
    if not target_checks:
        print("FAILED: expected_state_patch.json must be a non-empty JSON object.", file=sys.stderr)
        return 1
    for dotted, val in target_checks.items():
        found, cur = _resolve_dotted_path(actual, dotted)
        if not found or not _strict_equal(cur, val):
            print(f"FAILED: {dotted}: expected {val!r}, got {cur!r}", file=sys.stderr)
            return 1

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

    if trace_path is not None:
        trace_errors = _check_trace_fallback(trace_path, vspec if isinstance(vspec, dict) else {})
        if trace_errors:
            for err in trace_errors:
                print(f"FAILED: {err}", file=sys.stderr)
            return 1

    print("VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    (tests_dir / "verify.py").write_text(verify_py, encoding="utf-8")
    (tests_dir / "expected_state_patch.json").write_text(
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
# C2: default to the well-known default trace location (populated by solve.sh / a tool-execution
# CLI) when HARBOR_TRACE_FILE is not explicitly set, since standard `harbor run` never sets it;
# ActionTraceCheck fails closed (not vacuously passes) when no evidence is available either way.
TRACE_CANDIDATE="${HARBOR_TRACE_FILE:-$(dirname "$FINAL_STATE")/.harbor_trace.json}"
if [ -f "${TRACE_CANDIDATE}" ]; then
  VERIFY_ARGS+=("--trace" "$TRACE_CANDIDATE")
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
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)
    return root
