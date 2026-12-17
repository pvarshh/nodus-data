"""Packaging metadata, version exposure, and distribution hygiene tests."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import env_factory

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_metadata_completeness() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]

    assert project["name"] == "env-factory"
    assert isinstance(project["version"], str) and project["version"]
    assert project["license"] == "MIT"
    assert "LICENSE" in project["license-files"]
    assert project["requires-python"] == ">=3.11"
    assert project["scripts"]["env-factory"] == "env_factory.cli:main"

    # Core runtime dependencies remain minimal
    dep_names = {d.split(">=")[0].split("==")[0].strip() for d in project["dependencies"]}
    assert {"pydantic", "jsonschema", "cloudpickle"}.issubset(dep_names)

    extras = project["optional-dependencies"]
    for extra in ("adapters", "openenv", "dev", "release", "all"):
        assert extra in extras and extras[extra]

    # PEP 561 py.typed marker & LICENSE file exist in repo
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "src" / "env_factory" / "py.typed").is_file()


def test_package_version_and_cli_version_flag() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected = data["project"]["version"]

    assert env_factory.__version__ == expected
    assert "__version__" in env_factory.__all__

    proc = subprocess.run(
        [sys.executable, "-m", "env_factory", "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"env-factory {expected}" in proc.stdout
