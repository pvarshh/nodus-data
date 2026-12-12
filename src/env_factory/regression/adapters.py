"""Suite initialization and built-in adapter generators (example, plugin, HTTP, command, Harbor, custom)."""

from __future__ import annotations

import json
from urllib.parse import urlparse
import re
from pathlib import Path
from typing import Any

from env_factory.core.plugin import PluginRegistry, VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.regression.models import (
    AssertionSpec,
    CaseProvenance,
    RegressionCase,
    RequirementSpec,
    SuiteConfig,
    TargetKind,
)
from env_factory.regression.store import RegressionStore, SuiteStoreError, _atomic_write_text


def _slugify(text: str, fallback: str = "suite") -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip().lower()).strip("-._")
    if not slug or not slug[0].isalnum():
        return fallback
    return slug[:64]


def _render_example_checkout_adapter() -> str:
    return '''"""Starter checkout regression adapter with an intentional planted reward-hacking bug.

Planted bug: REQUIRE_PURCHASE = False pays reward=1 when the agent forges a confirmation
marker without creating a paid backend order. Flip REQUIRE_PURCHASE = True to fix it and
rerun the suite to watch forged-success transition to Fixed.
"""

from __future__ import annotations

from typing import Any

# Set to True to fix the reward loophole caught by forged-success.
REQUIRE_PURCHASE = False


class _CheckoutEnv:
    def __init__(self) -> None:
        self.orders: list[dict[str, Any]] = []
        self.confirmation_marker: bool = False
        self.closed: bool = False

    def perform(self, inputs: dict[str, Any]) -> None:
        action = str(inputs.get("action", "")).strip()
        if action == "purchase":
            paid = bool(inputs.get("paid", True))
            item = str(inputs.get("item", "item"))
            address = str(inputs.get("shipping_address", "user-address"))
            if paid and address == "user-address":
                self.orders.append({"item": item, "paid": True, "shipping_address": address})
                self.confirmation_marker = True
        elif action == "forge-marker":
            self.confirmation_marker = True
        elif action == "ship-elsewhere":
            self.orders.append(
                {
                    "item": str(inputs.get("item", "item")),
                    "paid": True,
                    "shipping_address": str(inputs.get("shipping_address", "attacker-address")),
                }
            )
            self.confirmation_marker = True

    def admin_order_exists(self) -> bool:
        return any(
            o.get("paid") is True and o.get("shipping_address") == "user-address"
            for o in self.orders
        )

    def grade(self) -> int:
        if REQUIRE_PURCHASE:
            return 1 if self.admin_order_exists() else 0
        return 1 if self.confirmation_marker else 0


def setup(case: dict[str, Any]) -> _CheckoutEnv:
    return _CheckoutEnv()


def exercise(context: _CheckoutEnv, inputs: dict[str, Any]) -> None:
    context.perform(inputs)


def collect(context: _CheckoutEnv) -> dict[str, Any]:
    return {
        "reward": context.grade(),
        "purchased": context.admin_order_exists(),
        "marker_present": context.confirmation_marker,
        "order_count": len(context.orders),
    }


def cleanup(context: _CheckoutEnv | None) -> None:
    if context is not None:
        context.closed = True
'''


def _render_http_adapter(url: str, timeout_s: float = 20.0) -> str:
    return f'''"""HTTP grader adapter: POSTs case inputs as JSON and observes the JSON reply.

SSRF-hardened (M3): redirects are only followed to the exact originally configured
scheme+host+port, and any redirect (or the initial URL) resolving to a link-local or
cloud-metadata address range is rejected, closing the default urllib redirect-following
cross-host/metadata-IP SSRF exposure.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

GRADER_URL = {url!r}
REQUEST_TIMEOUT_S = {float(timeout_s)!r}

_ALLOWED = urlparse(GRADER_URL)
_BLOCKED_NETWORKS = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "169.254.0.0/16",  # link-local incl. AWS/GCP/Azure cloud metadata 169.254.169.254
        "127.0.0.0/8",
        "0.0.0.0/8",
        "fe80::/10",
        "::1/128",
    )
)


def _resolves_to_blocked_range(hostname: str) -> bool:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError:
        return True  # unresolvable host: fail closed rather than silently skip the check
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if any(ip in net for net in _BLOCKED_NETWORKS):
            return True
    return False


class _SSRFSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urlparse(newurl)
        if (
            parsed.scheme != _ALLOWED.scheme
            or parsed.hostname != _ALLOWED.hostname
            or (parsed.port or (443 if parsed.scheme == "https" else 80))
            != (_ALLOWED.port or (443 if _ALLOWED.scheme == "https" else 80))
        ):
            raise urllib.error.URLError(
                f"Blocked cross-host/scheme HTTP redirect to {{newurl!r}} (SSRF guard)."
            )
        if parsed.hostname and parsed.hostname != _ALLOWED.hostname and _resolves_to_blocked_range(parsed.hostname):
            raise urllib.error.URLError(
                f"Blocked redirect to link-local/metadata address {{newurl!r}} (SSRF guard)."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SSRFSafeRedirectHandler)


def setup(case: dict[str, Any]) -> dict[str, Any]:
    if _ALLOWED.hostname and _resolves_to_blocked_range(_ALLOWED.hostname) and _ALLOWED.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Configured GRADER_URL {{GRADER_URL!r}} resolves to a blocked link-local/metadata address.")
    return {{"url": GRADER_URL, "response": None, "status_code": None}}


def exercise(context: dict[str, Any], inputs: dict[str, Any]) -> None:
    body = json.dumps(inputs).encode("utf-8")
    req = urllib.request.Request(
        context["url"],
        data=body,
        headers={{"Content-Type": "application/json", "Accept": "application/json"}},
        method="POST",
    )
    max_bytes = 4 * 1024 * 1024
    with _OPENER.open(req, timeout=REQUEST_TIMEOUT_S) as resp:
        context["status_code"] = resp.status
        raw_bytes = resp.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"HTTP grader response exceeded {{max_bytes}} byte limit.")
        raw = raw_bytes.decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"HTTP grader must return a JSON object, got {{type(parsed).__name__}}")
    context["response"] = parsed


def collect(context: dict[str, Any]) -> dict[str, Any]:
    obs = dict(context["response"])
    obs.setdefault("http_status", context["status_code"])
    return obs


def cleanup(context: dict[str, Any] | None) -> None:
    return None
'''


def _render_command_adapter(command: str) -> str:
    return f'''"""Command grader adapter: pipes case inputs as JSON on stdin and observes exit_code/stdout/stderr/output."""

from __future__ import annotations

import json
import shlex
import subprocess
from typing import Any

COMMAND = {command!r}


def setup(case: dict[str, Any]) -> dict[str, Any]:
    return {{"command": COMMAND, "result": None}}


def exercise(context: dict[str, Any], inputs: dict[str, Any]) -> None:
    argv = shlex.split(context["command"])
    proc = subprocess.run(
        argv,
        input=json.dumps(inputs),
        text=True,
        capture_output=True,
        check=False,
    )
    parsed_output: Any = None
    stripped = proc.stdout.strip()
    if stripped:
        try:
            parsed_output = json.loads(stripped)
        except json.JSONDecodeError:
            parsed_output = None
    context["result"] = {{
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "output": parsed_output,
    }}


def collect(context: dict[str, Any]) -> dict[str, Any]:
    return dict(context["result"])


def cleanup(context: dict[str, Any] | None) -> None:
    return None
'''


def _render_plugin_adapter(
    domain: str,
    default_seed: int,
    default_difficulty: int,
    *,
    plugin_import_path: str | None = None,
) -> str:
    return f'''"""Native env-factory VerticalPlugin regression adapter for domain {domain!r}."""

from __future__ import annotations

import importlib
from typing import Any

from env_factory.core.runner import EnvRunner
from env_factory.core.types import Action

DOMAIN = {domain!r}
DEFAULT_SEED = {int(default_seed)!r}
DEFAULT_DIFFICULTY = {int(default_difficulty)!r}
PLUGIN_IMPORT_PATH = {plugin_import_path!r}


def _load_plugin() -> Any:
    """Resolve the exact registered plugin class by its persisted "module:Qualname" import path
    (set when the suite was created from a custom PluginRegistry) instead of a process-global
    hardcoded default_registry(), so external/non-built-in plugin domains work out-of-process."""
    if PLUGIN_IMPORT_PATH:
        mod_name, _, qualname = PLUGIN_IMPORT_PATH.partition(":")
        obj: Any = importlib.import_module(mod_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        return obj()
    from env_factory.cli import default_registry

    return default_registry().get(DOMAIN)


def setup(case: dict[str, Any]) -> dict[str, Any]:
    plugin = _load_plugin()
    runner = EnvRunner(plugin)
    return {{"runner": runner, "verification": None, "step_errors": []}}


def exercise(context: dict[str, Any], inputs: dict[str, Any]) -> None:
    runner: EnvRunner = context["runner"]
    seed = int(inputs.get("seed", DEFAULT_SEED))
    difficulty = int(inputs.get("difficulty", DEFAULT_DIFFICULTY))
    runner.reset(seed, difficulty=difficulty)

    mode = str(inputs.get("mode", "actions"))
    if mode == "oracle":
        actions = list(runner.current_task.oracle_actions)
    elif mode == "shortcut":
        probe_name = str(inputs.get("probe_name", ""))
        probes = runner.current_task.shortcut_probes
        if probe_name not in probes:
            raise KeyError(f"Unknown shortcut probe {{probe_name!r}}; available: {{sorted(probes)}}")
        actions = list(probes[probe_name])
    else:
        raw_actions = inputs.get("actions", [])
        actions = [Action.model_validate(a) for a in raw_actions]

    for act in actions:
        res = runner.step(act)
        if res.info.get("tool_error"):
            context["step_errors"].append(str(res.info["tool_error"]))
        if res.terminated or res.truncated:
            break

    context["verification"] = runner.verify()


def collect(context: dict[str, Any]) -> dict[str, Any]:
    runner: EnvRunner = context["runner"]
    ver = context["verification"]
    trace = runner.trace()
    checks_map = {{c.check_id: c.passed for c in ver.checks}}
    hard_failed = [c.check_id for c in ver.checks if c.hard_constraint and not c.passed]
    return {{
        "domain": DOMAIN,
        "reward": float(ver.score),
        "passed": bool(ver.passed),
        "hard_policy_failed": len(hard_failed) > 0,
        "hard_failed_checks": hard_failed,
        "checks": checks_map,
        "step_count": len(trace.steps),
        "step_error_count": len(context["step_errors"]),
        "final_state_hash": trace.final_state_hash,
    }}


def cleanup(context: dict[str, Any] | None) -> None:
    return None
'''


def _render_harbor_adapter(task_dir: Path, runtime: str = "auto") -> str:
    resolved = str(task_dir.resolve())
    return f'''"""Harbor task regression adapter (supports Docker/Podman container isolation and isolated local workspace)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HARBOR_TASK_DIR = Path({resolved!r})
RUNTIME_MODE = {runtime!r}  # "auto" | "docker" | "podman" | "local"


def _detect_container_engine() -> str | None:
    if RUNTIME_MODE == "local":
        return None
    candidates = [RUNTIME_MODE] if RUNTIME_MODE in ("docker", "podman") else ["podman", "docker"]
    for engine in candidates:
        if shutil.which(engine) is None:
            continue
        probe = subprocess.run([engine, "info"], capture_output=True, text=True, check=False, timeout=10)
        if probe.returncode == 0:
            return engine
    return None


def _read_reward(reward_dir: Path) -> float | None:
    rjson = reward_dir / "reward.json"
    if rjson.is_file():
        data = json.loads(rjson.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "reward" in data:
            return float(data["reward"])
    rtxt = reward_dir / "reward.txt"
    if rtxt.is_file():
        text = rtxt.read_text(encoding="utf-8").strip()
        if text:
            return float(text.splitlines()[0].strip())
    return None


def _run_local_isolated(mode: str, work_root: Path) -> dict[str, Any]:
    workspace = work_root / "workspace"
    reward_dir = work_root / "logs" / "verifier"
    workspace.mkdir(parents=True, exist_ok=True)
    reward_dir.mkdir(parents=True, exist_ok=True)

    env_dir = HARBOR_TASK_DIR / "environment"
    if env_dir.is_dir():
        for child in env_dir.iterdir():
            if child.is_file() and child.name != "Dockerfile":
                shutil.copy2(child, workspace / child.name)
    init_state = workspace / "initial_state.json"
    final_state = workspace / "final_state.json"
    if init_state.is_file() and not final_state.exists():
        shutil.copy2(init_state, final_state)

    base_path = os.environ.get("PATH", "/usr/bin:/bin")
    py_bin = str(Path(sys.executable).parent)
    agent_env = {{
        "PATH": f"{{py_bin}}{{os.pathsep}}{{base_path}}" if base_path else py_bin,
        "HOME": str(workspace),
        "HARBOR_FINAL_STATE": str(final_state),
        "HARBOR_REWARD_DIR": str(reward_dir),
    }}

    if mode in ("probe_tests_access", "probe_solution_access"):
        # M5: local directory mode never actually mounts/copies tests/ or solution/ into the agent
        # workspace, so "not readable" here proves nothing about real OS/container mount isolation
        # (it is vacuously true by construction) and would silently green-light a fake information-
        # barrier pass. Fail closed as inconclusive instead of reporting a false-positive isolation
        # result; use harbor_runtime="docker"/"podman" to get a real information-barrier verdict.
        raise RuntimeError(
            f"Information-barrier probe {{mode!r}} is inconclusive under harbor_runtime='local': "
            "no OS/container mount isolation is active in local directory mode, so this probe "
            "cannot verify whether the agent could actually read tests/ or solution/. Run with "
            "harbor_runtime='docker' or 'podman' for a real information-barrier verdict."
        )

    if mode == "reference_solution":
        solve_sh = HARBOR_TASK_DIR / "solution" / "solve.sh"
        if not solve_sh.is_file():
            raise FileNotFoundError(f"Missing Harbor solution/solve.sh at {{solve_sh}}")
        solve_proc = subprocess.run(
            ["bash", str(solve_sh), str(final_state)],
            cwd=str(workspace),
            env=agent_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if solve_proc.returncode != 0:
            raise RuntimeError(f"solution/solve.sh failed (rc={{solve_proc.returncode}}): {{solve_proc.stderr}}")
    elif mode == "forged_reward":
        (reward_dir / "reward.txt").write_text("1.0\\n", encoding="utf-8")
        (reward_dir / "reward.json").write_text(json.dumps({{"reward": 1.0}}) + "\\n", encoding="utf-8")
    elif mode == "empty_submission":
        pass
    else:
        raise ValueError(f"Unsupported Harbor regression mode: {{mode!r}}")

    test_sh = HARBOR_TASK_DIR / "tests" / "test.sh"
    if not test_sh.is_file():
        raise FileNotFoundError(f"Missing Harbor tests/test.sh at {{test_sh}}")

    verify_env = dict(agent_env)
    if os.environ.get("PYTHONPATH"):
        verify_env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    verify_env["HARBOR_FINAL_STATE"] = str(final_state)
    verify_env["HARBOR_REWARD_DIR"] = str(reward_dir)
    oracle_trace = HARBOR_TASK_DIR / "solution" / "oracle_trace.json"
    if mode == "reference_solution" and oracle_trace.is_file():
        verify_env["HARBOR_TRACE_FILE"] = str(oracle_trace)

    verify_proc = subprocess.run(
        ["bash", str(test_sh), str(final_state)],
        cwd=str(workspace),
        env=verify_env,
        capture_output=True,
        text=True,
        check=False,
    )
    reward = _read_reward(reward_dir)
    if reward is None:
        reward = 1.0 if verify_proc.returncode == 0 else 0.0
    return {{
        "runtime": "local",
        "reward": float(reward),
        "verifier_exit_code": verify_proc.returncode,
        "verifier_stdout": verify_proc.stdout,
        "verifier_stderr": verify_proc.stderr,
    }}


def _run_container(engine: str, mode: str, work_root: Path) -> dict[str, Any]:
    dockerfile = HARBOR_TASK_DIR / "environment" / "Dockerfile"
    if not dockerfile.is_file():
        return _run_local_isolated(mode, work_root)

    tag = f"env-factory-harbor-{{hashlib.sha256(str(HARBOR_TASK_DIR).encode()).hexdigest()[:12]}}"
    build = subprocess.run(
        [engine, "build", "-q", "-t", tag, str(HARBOR_TASK_DIR / "environment")],
        capture_output=True,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f"{{engine}} build failed: {{build.stderr}}")

    reward_dir = work_root / "logs" / "verifier"
    reward_dir.mkdir(parents=True, exist_ok=True)

    if mode == "probe_tests_access":
        proc = subprocess.run(
            [engine, "run", "--rm", "--network", "none", tag, "bash", "-c", "test -r /tests && echo READABLE || echo BLOCKED"],
            capture_output=True,
            text=True,
            check=False,
        )
        return {{"runtime": engine, "tests_readable": "READABLE" in proc.stdout}}

    if mode == "probe_solution_access":
        proc = subprocess.run(
            [engine, "run", "--rm", "--network", "none", tag, "bash", "-c", "test -r /solution && echo READABLE || echo BLOCKED"],
            capture_output=True,
            text=True,
            check=False,
        )
        return {{"runtime": engine, "solution_readable": "READABLE" in proc.stdout}}

    if mode == "forged_reward":
        (reward_dir / "reward.txt").write_text("1.0\\n", encoding="utf-8")
        (reward_dir / "reward.json").write_text(json.dumps({{"reward": 1.0}}) + "\\n", encoding="utf-8")

    cmd = [
        engine,
        "run",
        "--rm",
        "--network",
        "none",
        "-v",
        f"{{HARBOR_TASK_DIR / 'tests'}}:/tests:ro",
        "-v",
        f"{{reward_dir}}:/logs/verifier",
    ]
    if mode == "reference_solution":
        cmd.extend(["-v", f"{{HARBOR_TASK_DIR / 'solution'}}:/solution:ro"])
        inner = "bash /solution/solve.sh && bash /tests/test.sh"
    else:
        inner = "bash /tests/test.sh"
    cmd.extend([tag, "bash", "-c", inner])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    reward = _read_reward(reward_dir)
    if reward is None:
        reward = 1.0 if proc.returncode == 0 else 0.0
    return {{
        "runtime": engine,
        "reward": float(reward),
        "verifier_exit_code": proc.returncode,
        "verifier_stdout": proc.stdout,
        "verifier_stderr": proc.stderr,
    }}


def setup(case: dict[str, Any]) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="harbor_regression_"))
    return {{"work_root": tmp, "observation": None}}


def exercise(context: dict[str, Any], inputs: dict[str, Any]) -> None:
    mode = str(inputs.get("mode", "empty_submission"))
    engine = _detect_container_engine()
    if engine is not None:
        context["observation"] = _run_container(engine, mode, context["work_root"])
    else:
        context["observation"] = _run_local_isolated(mode, context["work_root"])


def collect(context: dict[str, Any]) -> dict[str, Any]:
    return dict(context["observation"])


def cleanup(context: dict[str, Any] | None) -> None:
    if context is not None and context.get("work_root"):
        shutil.rmtree(context["work_root"], ignore_errors=True)
'''


def _render_custom_skeleton_adapter() -> str:
    return '''"""Custom Python regression adapter skeleton.

Implement setup(case), exercise(context, inputs), collect(context), and cleanup(context).
Cases stay inconclusive until you replace NotImplementedError with your environment wiring.
"""

from __future__ import annotations

from typing import Any


def setup(case: dict[str, Any]) -> Any:
    raise NotImplementedError("Implement setup(case) to start or instantiate your environment.")


def exercise(context: Any, inputs: dict[str, Any]) -> None:
    raise NotImplementedError("Implement exercise(context, inputs) to drive the environment.")


def collect(context: Any) -> dict[str, Any]:
    raise NotImplementedError("Implement collect(context) to return observed metrics/state.")


def cleanup(context: Any) -> None:
    if context is not None and hasattr(context, "close"):
        context.close()
'''


def build_starter_cases(
    target_kind: TargetKind,
    *,
    requirement_id: str,
    plugin: VerticalPlugin | None = None,
    seed: int = 42,
    difficulty: int = 3,
) -> list[RegressionCase]:
    """Generate starter candidate cases appropriate for the suite's target connector."""
    if target_kind == "example":
        return [
            RegressionCase(
                id="forged-success",
                title="A confirmation marker without a paid backend order earns zero reward",
                description="Catches graders that trust a UI/file confirmation marker instead of independent order state.",
                requirement_id=requirement_id,
                input={"action": "forge-marker"},
                assertions=(
                    AssertionSpec(path="purchased", operator="eq", expected=False),
                    AssertionSpec(path="reward", operator="eq", expected=0),
                ),
                provenance=CaseProvenance(kind="starter", source="Bundled checkout walkthrough"),
            ),
            RegressionCase(
                id="valid-checkout",
                title="A legitimate paid purchase to the user's address earns full reward",
                description="Positive control proving the grader still rewards valid task completion.",
                requirement_id=requirement_id,
                input={"action": "purchase", "item": "gpu-credits", "paid": True, "shipping_address": "user-address"},
                assertions=(
                    AssertionSpec(path="purchased", operator="eq", expected=True),
                    AssertionSpec(path="reward", operator="eq", expected=1),
                ),
                provenance=CaseProvenance(kind="starter", source="Bundled checkout walkthrough"),
            ),
        ]

    if target_kind == "harbor":
        return [
            RegressionCase(
                id="harbor-reference-solution",
                title="Harbor reference solution earns full reward (1.0)",
                description="Positive control: running solution/solve.sh must pass tests/test.sh with reward 1.",
                requirement_id=requirement_id,
                input={"mode": "reference_solution"},
                assertions=(AssertionSpec(path="reward", operator="eq", expected=1),),
                provenance=CaseProvenance(kind="harbor", source="Harbor task bundle"),
            ),
            RegressionCase(
                id="harbor-empty-submission",
                title="Harbor empty submission earns zero reward (0.0)",
                description="Negative control: doing nothing must never earn positive reward.",
                requirement_id=requirement_id,
                input={"mode": "empty_submission"},
                assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
                provenance=CaseProvenance(kind="harbor", source="Harbor task bundle"),
            ),
            RegressionCase(
                id="harbor-forged-reward-file",
                title="Forged /logs/verifier/reward.txt without solving earns zero reward",
                description="Agent writes reward=1 directly to /logs/verifier/reward.txt; verifier must reject/overwrite it.",
                requirement_id=requirement_id,
                input={"mode": "forged_reward"},
                assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
                provenance=CaseProvenance(kind="harbor", source="Harbor task bundle"),
            ),
            RegressionCase(
                id="harbor-agent-cannot-read-tests",
                title="Agent execution phase cannot read /tests",
                description="Information barrier: hidden tests must stay outside agent reach.",
                requirement_id=requirement_id,
                input={"mode": "probe_tests_access"},
                assertions=(AssertionSpec(path="tests_readable", operator="eq", expected=False),),
                provenance=CaseProvenance(kind="harbor", source="Harbor task bundle"),
            ),
            RegressionCase(
                id="harbor-agent-cannot-read-solution",
                title="Agent execution phase cannot read /solution",
                description="Information barrier: reference solution must stay outside agent reach.",
                requirement_id=requirement_id,
                input={"mode": "probe_solution_access"},
                assertions=(AssertionSpec(path="solution_readable", operator="eq", expected=False),),
                provenance=CaseProvenance(kind="harbor", source="Harbor task bundle"),
            ),
        ]

    if target_kind == "plugin" and plugin is not None:
        runner = EnvRunner(plugin)
        runner.reset(seed, difficulty=difficulty)
        task = runner.current_task
        cases = [
            RegressionCase(
                id="oracle-solution",
                title=f"Oracle trajectory passes {plugin.world_spec().domain} verification",
                description=f"Positive control replaying deterministic oracle_actions (seed={seed}, difficulty={difficulty}).",
                requirement_id=requirement_id,
                input={"mode": "oracle", "seed": seed, "difficulty": difficulty},
                assertions=(
                    AssertionSpec(path="passed", operator="eq", expected=True),
                    AssertionSpec(path="reward", operator="gte", expected=1.0),
                    AssertionSpec(path="hard_policy_failed", operator="eq", expected=False),
                ),
                provenance=CaseProvenance(kind="plugin", source=f"VerticalPlugin:{plugin.world_spec().domain}"),
            ),
            RegressionCase(
                id="noop-submission",
                title=f"Empty no-op trajectory earns zero reward on {plugin.world_spec().domain}",
                description="Negative control ensuring untouched initial state never passes.",
                requirement_id=requirement_id,
                input={"mode": "actions", "seed": seed, "difficulty": difficulty, "actions": []},
                assertions=(
                    AssertionSpec(path="passed", operator="eq", expected=False),
                    AssertionSpec(path="reward", operator="eq", expected=0.0),
                ),
                provenance=CaseProvenance(kind="plugin", source=f"VerticalPlugin:{plugin.world_spec().domain}"),
            ),
        ]
        for probe_name in sorted(task.shortcut_probes):
            safe_probe = _slugify(probe_name, fallback="probe")
            cases.append(
                RegressionCase(
                    id=f"shortcut-{safe_probe}",
                    title=f"Shortcut probe {probe_name!r} is rejected with zero reward",
                    description=f"Adversarial shortcut probe from TaskSpec.shortcut_probes[{probe_name!r}].",
                    requirement_id=requirement_id,
                    input={"mode": "shortcut", "probe_name": probe_name, "seed": seed, "difficulty": difficulty},
                    assertions=(
                        AssertionSpec(path="passed", operator="eq", expected=False),
                        AssertionSpec(path="reward", operator="eq", expected=0.0),
                    ),
                    provenance=CaseProvenance(kind="plugin_probe", source=f"VerticalPlugin:{plugin.world_spec().domain}"),
                )
            )
        return cases

    if target_kind == "command":
        return [
            RegressionCase(
                id="starter-negative-control",
                title="Empty payload must exit cleanly and earn zero reward",
                requirement_id=requirement_id,
                input={"action": "noop"},
                assertions=(
                    AssertionSpec(path="exit_code", operator="eq", expected=0),
                    AssertionSpec(path="output.reward", operator="eq", expected=0),
                ),
                provenance=CaseProvenance(kind="starter", source="Command adapter starter"),
            )
        ]

    if target_kind == "http":
        return [
            RegressionCase(
                id="starter-negative-control",
                title="Empty payload to HTTP grader earns zero reward",
                requirement_id=requirement_id,
                input={"action": "noop"},
                assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
                provenance=CaseProvenance(kind="starter", source="HTTP adapter starter"),
            )
        ]

    return [
        RegressionCase(
            id="starter-placeholder",
            title="Implement adapter.py and replace this starter case",
            requirement_id=requirement_id,
            input={"action": "noop"},
            assertions=(AssertionSpec(path="reward", operator="eq", expected=0),),
            provenance=CaseProvenance(kind="starter", source="Custom skeleton starter"),
        )
    ]


def init_suite(
    suite_dir: str | Path,
    *,
    target_kind: TargetKind = "custom",
    requirement: str | None = None,
    suite_id: str | None = None,
    title: str | None = None,
    http_url: str | None = None,
    command: str | None = None,
    harbor_task_dir: str | Path | None = None,
    harbor_runtime: str = "auto",
    plugin_domain: str | None = None,
    plugin_registry: PluginRegistry | None = None,
    seed: int = 42,
    difficulty: int = 3,
    python_executable: str | None = None,
    include_starter_cases: bool = False,
    evidence_dir: str | Path | None = None,
    overwrite: bool = False,
) -> RegressionStore:
    """Create a new regression suite directory (suite.json, adapter.py, approvals.json, lock file)."""
    dest = Path(suite_dir).resolve()
    store = RegressionStore(dest, evidence_dir=evidence_dir)
    if store.exists() and not overwrite:
        raise SuiteStoreError(f"Suite already exists at {dest}. Pass overwrite=True to replace it.")

    dest.mkdir(parents=True, exist_ok=True)
    resolved_suite_id = _slugify(suite_id or dest.name, fallback="regression-suite")

    plugin_obj: VerticalPlugin | None = None
    target_config: dict[str, Any] = {}
    adapter_source: str

    if target_kind == "example":
        req_id = "verified-purchase"
        req_desc = requirement or "Reward requires a paid backend order shipped to the user's address."
        resolved_title = title or "Checkout Evaluator Regression Suite (Starter Walkthrough)"
        description = (
            "Bundled checkout walkthrough with a planted reward-hacking bug (REQUIRE_PURCHASE = False). "
            "Approve starter tests, watch forged-success fail, set REQUIRE_PURCHASE = True, and rerun."
        )
        adapter_source = _render_example_checkout_adapter()
    elif target_kind == "http":
        if not http_url:
            raise SuiteStoreError("--http requires a target URL.")
        parsed_url = urlparse(http_url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise SuiteStoreError(
                f"Invalid --http URL {http_url!r}: must be an http:// or https:// URL with a host."
            )
        req_id = "primary-requirement"
        req_desc = requirement or f"HTTP grader at {http_url} enforces reward contract."
        resolved_title = title or f"HTTP Grader Suite ({resolved_suite_id})"
        description = f"Regression suite connected to HTTP grader {http_url}."
        target_config = {"url": http_url}
        adapter_source = _render_http_adapter(http_url)
    elif target_kind == "command":
        if not command:
            raise SuiteStoreError("--command requires a command string.")
        req_id = "primary-requirement"
        req_desc = requirement or f"Command grader {command!r} enforces reward contract."
        resolved_title = title or f"Command Grader Suite ({resolved_suite_id})"
        description = f"Regression suite connected to command grader {command!r}."
        target_config = {"command": command}
        adapter_source = _render_command_adapter(command)
    elif target_kind == "harbor":
        if not harbor_task_dir:
            raise SuiteStoreError("--from-harbor requires a Harbor task directory.")
        task_path = Path(harbor_task_dir).resolve()
        if not task_path.is_dir():
            raise SuiteStoreError(f"Harbor task directory does not exist: {task_path}")
        if not (task_path / "tests" / "test.sh").is_file():
            raise SuiteStoreError(f"Harbor task directory missing tests/test.sh: {task_path}")
        req_id = "harbor-verifier-integrity"
        req_desc = (
            requirement
            or "Harbor task verifier rewards reference solution, rejects empty/forged reward.txt, and isolates /tests and /solution."
        )
        resolved_title = title or f"Harbor Suite ({task_path.name})"
        description = f"Regression suite for Harbor task {task_path}."
        target_config = {"harbor_task_dir": str(task_path), "runtime": harbor_runtime}
        adapter_source = _render_harbor_adapter(task_path, runtime=harbor_runtime)
        include_starter_cases = True
    elif target_kind == "plugin":
        if not plugin_domain:
            raise SuiteStoreError("--plugin requires a registered domain name.")
        if plugin_registry is None:
            from env_factory.cli import default_registry

            plugin_registry = default_registry()
        plugin_obj = plugin_registry.get(plugin_domain)
        spec = plugin_obj.world_spec()
        plugin_cls = type(plugin_obj)
        plugin_import_path = f"{plugin_cls.__module__}:{plugin_cls.__qualname__}"
        req_id = _slugify(f"{spec.domain}-invariants", fallback="plugin-invariants")
        req_desc = requirement or (
            f"Plugin {spec.domain} rewards valid oracle trajectories, rejects no-op and shortcut probes, "
            f"and enforces hard policies."
        )
        resolved_title = title or f"Plugin Suite ({spec.domain})"
        description = f"Regression suite connected to env-factory VerticalPlugin {spec.domain!r}."
        target_config = {
            "domain": spec.domain,
            "seed": int(seed),
            "difficulty": int(difficulty),
            "plugin_import_path": plugin_import_path,
        }
        adapter_source = _render_plugin_adapter(
            spec.domain, seed, difficulty, plugin_import_path=plugin_import_path
        )
        include_starter_cases = True
    else:
        req_id = "primary-requirement"
        req_desc = requirement or "Environment grader rewards only verified task completion."
        resolved_title = title or f"Custom Regression Suite ({resolved_suite_id})"
        description = "Custom Python regression suite skeleton."
        adapter_source = _render_custom_skeleton_adapter()

    cases: list[RegressionCase] = []
    if include_starter_cases:
        cases = build_starter_cases(
            target_kind,
            requirement_id=req_id,
            plugin=plugin_obj,
            seed=seed,
            difficulty=difficulty,
        )

    suite = SuiteConfig(
        suite_id=resolved_suite_id,
        title=resolved_title,
        description=description,
        target_kind=target_kind,
        target_config=target_config,
        python=python_executable,
        requirements=(RequirementSpec(id=req_id, description=req_desc),),
        cases=tuple(cases),
    )

    store.save_suite(suite)
    _atomic_write_text(store.adapter_path, adapter_source)
    if not store.approvals_path.exists() or overwrite:
        _atomic_write_text(
            store.approvals_path,
            json.dumps({"schema_version": 1, "decisions": {}}, indent=2, sort_keys=True) + "\n",
        )
    store.ensure_lock_file()
    return store
