# Releasing & Distributing `env-factory`

`env-factory` builds standard Python source distributions (`.tar.gz`) and universal pure-Python wheels (`py3-none-any.whl`) using `setuptools` (`pyproject.toml` PEP 621 / PEP 639).

## Local Build & Verification

Build and validate distributions locally before tagging a release:

```bash
pip install -e ".[release]"
rm -rf dist/
python -m build --outdir dist
twine check --strict dist/*
python scripts/verify_package_dist.py --dist-dir dist
```

`scripts/verify_package_dist.py` verifies:

1. Wheel and sdist archive structure (all subpackages, `env_factory/py.typed`, `LICENSE`, `entry_points.txt`, `pyproject.toml`, `README.md`).
2. Installing the wheel into a fresh, isolated virtualenv outside the git checkout (`PYTHONPATH` cleared).
3. Verifying `env-factory --version`, `env-factory list`, `python -m env_factory list`, smoke episodes (`ledger_ops`, `enterprise_tool_use`), Python imports across all built-in plugins, Harbor bundle asset export, and `env-factory regression` CLI commands from the installed wheel.
4. Installing the sdist into a second fresh isolated virtualenv and verifying the CLI works end-to-end.

## Cutting a Release

1. Update `version` in `pyproject.toml` (and the fallback string in `src/env_factory/__init__.py` if appropriate) and merge to `main`.
2. Ensure all GitHub Actions CI checks—including **Package Build, Twine Check & Isolated Wheel Install**—are green on `main`.
3. Create and push a matching semver tag:

```bash
git tag -a v0.1.0 -m "Release v0.1.0"
git push origin v0.1.0
```

4. The **Release** workflow (`.github/workflows/release.yml`) automatically:
   - Verifies that the tag matches `pyproject.toml`.
   - Builds the wheel and sdist, runs `twine check --strict`, and runs `scripts/verify_package_dist.py`.
   - Generates `SHA256SUMS.txt` and publishes the `.whl`, `.tar.gz`, and `SHA256SUMS.txt` to a GitHub Release for that tag.
   - Publishes to PyPI via OIDC Trusted Publishing when enabled (see below).

You can also run `.github/workflows/release.yml` via **Actions → Release → Run workflow** to build artifacts, dry-run a TestPyPI upload, manually create a GitHub Release, or trigger a PyPI publish.

## One-Time PyPI Trusted Publishing Setup (OIDC)

The release workflow uses [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (`pypa/gh-action-pypi-publish@release/v1` with `id-token: write`) so no long-lived PyPI API tokens need to be stored in repository secrets.

To enable automatic PyPI uploads:

1. In your GitHub repository settings (**Settings → Environments**), create environments named `pypi` (and optionally `testpypi`), with deployment branch/tag protection rules as desired.
2. On [PyPI](https://pypi.org/manage/account/publishing/) (and optionally [TestPyPI](https://test.pypi.org/manage/account/publishing/)), add a **Pending Publisher** (or project publisher) with:
   - **PyPI Project Name**: `env-factory`
   - **Owner**: `<your-github-owner>`
   - **Repository name**: `<your-github-repo>`
   - **Workflow name**: `release.yml`
   - **Environment name**: `pypi` (or `testpypi` on TestPyPI)
3. To automatically upload to PyPI on every `v*.*.*` tag push, add the repository variable **Settings → Secrets and variables → Actions → Variables**:
   - `ENABLE_PYPI_PUBLISH` = `true`

Without `ENABLE_PYPI_PUBLISH=true`, pushing a `v*.*.*` tag still builds, verifies, and attaches the wheel, sdist, and `SHA256SUMS.txt` to GitHub Releases without failing on PyPI credentials.
