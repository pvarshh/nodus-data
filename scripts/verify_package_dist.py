#!/usr/bin/env python3
"""End-to-end external package distribution verifier for env-factory.

Validates built wheel and sdist artifacts in a fresh, isolated virtualenv outside
the source checkout so that imports, CLI entrypoints, runtime assets, Harbor
export bundling, and regression commands are proven to work with zero reliance
on the git checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path

EXPECTED_SUBPACKAGES = (
    "env_factory/core/__init__.py",
    "env_factory/adapters/__init__.py",
    "env_factory/adapters/_harbor_daemon_templates.py",
    "env_factory/adapters/harbor_export.py",
    "env_factory/compiler/__init__.py",
    "env_factory/eval/__init__.py",
    "env_factory/pipeline/__init__.py",
    "env_factory/plugins/__init__.py",
    "env_factory/plugins/enterprise_tool_use/plugin.py",
    "env_factory/plugins/ledger_ops/plugin.py",
    "env_factory/plugins/prod_incident_response/plugin.py",
    "env_factory/plugins/treasury_clearing_ops/plugin.py",
    "env_factory/quality_gate/__init__.py",
    "env_factory/regression/__init__.py",
    "env_factory/verifier/__init__.py",
    "env_factory/py.typed",
)

EXPECTED_DOMAINS = {
    "enterprise_tool_use",
    "ledger_ops",
    "prod_incident_response",
    "treasury_clearing_ops",
}


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def _run(cmd: list[str], *, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout:
        print(proc.stdout.rstrip(), flush=True)
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return proc


def _venv_bin(venv_dir: Path, name: str) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / f"{name}.exe"
    return venv_dir / "bin" / name


def _inspect_wheel(wheel_path: Path, expected_version: str | None) -> str:
    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
    missing = [item for item in EXPECTED_SUBPACKAGES if item not in names]
    if missing:
        raise AssertionError(f"Wheel {wheel_path.name} missing required files: {missing}")

    has_license = any(
        n.endswith("/LICENSE") or n.endswith("/licenses/LICENSE")
        for n in names
        if ".dist-info/" in n
    )
    if not has_license:
        raise AssertionError(f"Wheel {wheel_path.name} missing LICENSE in .dist-info")

    has_entrypoints = any(n.endswith(".dist-info/entry_points.txt") for n in names)
    if not has_entrypoints:
        raise AssertionError(f"Wheel {wheel_path.name} missing entry_points.txt")

    # Wheel filename format: env_factory-<version>-py3-none-any.whl
    parts = wheel_path.name.split("-")
    if len(parts) < 2:
        raise AssertionError(f"Unexpected wheel filename: {wheel_path.name}")
    version = parts[1]
    if expected_version and version != expected_version:
        raise AssertionError(f"Wheel version {version!r} != expected {expected_version!r}")
    print(f"[PASS] Wheel structure verified: {wheel_path.name} ({len(names)} entries)")
    return version


def _inspect_sdist(sdist_path: Path, expected_version: str) -> None:
    with tarfile.open(sdist_path, "r:gz") as tf:
        names = set(tf.getnames())
    prefix = f"env_factory-{expected_version}/"
    required = (
        f"{prefix}pyproject.toml",
        f"{prefix}README.md",
        f"{prefix}LICENSE",
        f"{prefix}src/env_factory/__init__.py",
        f"{prefix}src/env_factory/py.typed",
    )
    missing = [item for item in required if item not in names]
    if missing:
        raise AssertionError(f"Sdist {sdist_path.name} missing required files: {missing}")
    print(f"[PASS] Sdist structure verified: {sdist_path.name} ({len(names)} entries)")


def _verify_isolated_wheel_install(
    wheel_path: Path,
    expected_version: str,
    repo_root: Path,
) -> None:
    with tempfile.TemporaryDirectory(prefix="env-factory-wheel-verify-") as td:
        tmp_root = Path(td).resolve()
        venv_dir = tmp_root / "venv"
        work_dir = tmp_root / "outside_checkout"
        work_dir.mkdir()

        venv.EnvBuilder(with_pip=True).create(str(venv_dir))
        py = str(_venv_bin(venv_dir, "python"))
        pip = str(_venv_bin(venv_dir, "pip"))
        cli = str(_venv_bin(venv_dir, "env-factory"))

        _run([pip, "install", "--quiet", str(wheel_path.resolve())], cwd=work_dir)

        # 1. Verify CLI entrypoint and python -m env_factory
        ver_proc = _run([cli, "--version"], cwd=work_dir)
        assert f"env-factory {expected_version}" in ver_proc.stdout, ver_proc.stdout

        list_proc = _run([cli, "list"], cwd=work_dir)
        listed_domains = set(json.loads(list_proc.stdout)["domains"])
        assert EXPECTED_DOMAINS.issubset(listed_domains), f"Missing domains: {EXPECTED_DOMAINS - listed_domains}"

        mod_list_proc = _run([py, "-m", "env_factory", "list"], cwd=work_dir)
        assert "enterprise_tool_use" in mod_list_proc.stdout

        # 2. Verify smoke CLI runs cleanly from installed wheel
        _run([cli, "smoke", "ledger_ops", "--seed", "42", "--difficulty", "1"], cwd=work_dir)
        _run([cli, "smoke", "enterprise_tool_use", "--seed", "42", "--difficulty", "3"], cwd=work_dir)

        # 3. Verify Python imports, site-packages location, Harbor export assets, and all 4 plugins
        verify_code = f"""
import pathlib
import tempfile
import env_factory
from env_factory import (
    EnterpriseToolUsePlugin,
    EnvCompiler,
    EnvRunner,
    LedgerOpsPlugin,
    ProdIncidentResponsePlugin,
    QualityGate,
    TreasuryClearingOpsPlugin,
    export_harbor_bundle,
)

pkg_file = pathlib.Path(env_factory.__file__).resolve()
repo_root = pathlib.Path({str(repo_root)!r}).resolve()
assert not str(pkg_file).startswith(str(repo_root)), f"Imported from repo checkout instead of venv: {{pkg_file}}"
assert "site-packages" in pkg_file.parts or "dist-packages" in pkg_file.parts, f"Unexpected install path: {{pkg_file}}"
assert env_factory.__version__ == {expected_version!r}, f"Version mismatch: {{env_factory.__version__}}"
assert (pkg_file.parent / "py.typed").is_file(), "Missing py.typed in installed package"

# Verify all 4 built-in plugins run oracle episodes cleanly
for plugin_cls in (
    LedgerOpsPlugin,
    EnterpriseToolUsePlugin,
    ProdIncidentResponsePlugin,
    TreasuryClearingOpsPlugin,
):
    runner = EnvRunner(plugin_cls())
    runner.reset(seed=42, difficulty=1)
    _, ver = runner.replay(runner.current_task.oracle_actions)
    assert ver.passed and ver.score == 1.0, f"Oracle failed for {{plugin_cls.__name__}}: {{ver}}"

# Verify Harbor export asset/template bundling works from wheel with no source tree
with tempfile.TemporaryDirectory() as htd:
    bundle = export_harbor_bundle(LedgerOpsPlugin(), htd, seed=42, difficulty=2)
    for rel in (
        "environment/Dockerfile",
        "daemon/Dockerfile",
        "daemon/tool_daemon.py",
        "tests/test.sh",
        "tests/verifier_bundle.pkl",
        "tests/_verifier_bundle/env_factory/core/types.py",
        "solution/solve.sh",
    ):
        assert (bundle / rel).is_file(), f"Missing Harbor export asset: {{rel}}"

print("ISOLATED_WHEEL_IMPORT_AND_ASSETS_OK")
"""
        imp_proc = _run([py, "-c", verify_code], cwd=work_dir)
        assert "ISOLATED_WHEEL_IMPORT_AND_ASSETS_OK" in imp_proc.stdout

        # 4. Verify regression CLI (subprocess worker + frozen adapter) works from installed wheel
        suite_dir = work_dir / "starter_suite"
        _run([cli, "regression", "init", str(suite_dir), "--example", "--with-starter"], cwd=work_dir)
        rep_proc = _run([cli, "regression", "report", str(suite_dir)], cwd=work_dir)
        rep_data = json.loads(rep_proc.stdout)
        assert len(rep_data["cases"]) >= 2, rep_data
        chk_proc = _run([cli, "regression", "check", str(suite_dir), "--experimental"], cwd=work_dir)
        chk_data = json.loads(chk_proc.stdout)
        assert chk_data["exit_code"] == 0, chk_data

    print("[PASS] Isolated wheel install, CLI, imports, Harbor export, and regression smoke verified!")


def _verify_isolated_sdist_install(sdist_path: Path, expected_version: str) -> None:
    with tempfile.TemporaryDirectory(prefix="env-factory-sdist-verify-") as td:
        tmp_root = Path(td).resolve()
        venv_dir = tmp_root / "venv"
        work_dir = tmp_root / "outside_checkout"
        work_dir.mkdir()

        venv.EnvBuilder(with_pip=True).create(str(venv_dir))
        pip = str(_venv_bin(venv_dir, "pip"))
        cli = str(_venv_bin(venv_dir, "env-factory"))

        _run([pip, "install", "--quiet", str(sdist_path.resolve())], cwd=work_dir)
        ver_proc = _run([cli, "--version"], cwd=work_dir)
        assert f"env-factory {expected_version}" in ver_proc.stdout, ver_proc.stdout
        list_proc = _run([cli, "list"], cwd=work_dir)
        assert "enterprise_tool_use" in list_proc.stdout

    print("[PASS] Isolated sdist install verified!")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify built env-factory wheel and sdist artifacts.")
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"), help="Directory containing built .whl and .tar.gz")
    parser.add_argument("--expected-version", default=None, help="Optional expected package version (e.g. 0.1.0)")
    args = parser.parse_args(argv)

    dist_dir = args.dist_dir.resolve()
    wheels = sorted(dist_dir.glob("env_factory-*.whl"))
    sdists = sorted(dist_dir.glob("env_factory-*.tar.gz"))
    if len(wheels) != 1:
        raise SystemExit(f"Expected exactly 1 wheel in {dist_dir}, found: {[w.name for w in wheels]}")
    if len(sdists) != 1:
        raise SystemExit(f"Expected exactly 1 sdist in {dist_dir}, found: {[s.name for s in sdists]}")

    repo_root = Path(__file__).resolve().parents[1]
    version = _inspect_wheel(wheels[0], args.expected_version)
    _inspect_sdist(sdists[0], version)
    _verify_isolated_wheel_install(wheels[0], version, repo_root)
    _verify_isolated_sdist_install(sdists[0], version)
    print(f"ALL PACKAGE DISTRIBUTION CHECKS PASSED for env-factory {version}!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
