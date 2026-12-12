"""Direct pytest coverage for native openenv-core Environment subclasses
(create_openenv_environment / create_openenv_environment_factory) and the Gradio /web
interface (create_openenv_app(..., enable_web_interface=True)), previously only exercised
through inline bash heredocs in .github/workflows/ci.yml's protocol-smoke job (L2). Skips
cleanly when the optional openenv-core / gradio dependencies are not installed.
"""

from __future__ import annotations

import importlib.util

import pytest
from fastapi.testclient import TestClient

from env_factory import LedgerOpsPlugin
from env_factory.adapters.openenv_adapter import (
    create_openenv_app,
    create_openenv_environment,
    create_openenv_environment_factory,
)

_HAS_OPENENV_CORE = importlib.util.find_spec("openenv") is not None
_HAS_GRADIO = importlib.util.find_spec("gradio") is not None

requires_openenv_core = pytest.mark.skipif(
    not _HAS_OPENENV_CORE,
    reason="openenv-core is not installed (pip install 'env-factory[openenv]')",
)
requires_openenv_core_and_gradio = pytest.mark.skipif(
    not (_HAS_OPENENV_CORE and _HAS_GRADIO),
    reason="openenv-core and gradio are both required for the Gradio /web interface",
)


@requires_openenv_core
def test_create_openenv_environment_native_oracle_rollout() -> None:
    """L2/C3: drive a full oracle rollout directly through the native openenv-core
    Environment subclass (not just the HTTP/MCP wrapper), proving it actually implements
    openenv-core's Environment.reset()/step() contract end-to-end."""
    import env_factory.adapters.openenv_adapter as oe

    plugin = LedgerOpsPlugin()
    env = create_openenv_environment(plugin, default_seed=7, default_difficulty=2)
    try:
        env.reset()
        _, action_cls, _, _ = oe._load_openenv_core_classes()
        oracle_actions = env._runner.current_task.oracle_actions  # type: ignore[attr-defined]
        for act in oracle_actions:
            native_action = action_cls(tool=act.tool, arguments=act.arguments, is_terminal=act.is_terminal)
            obs = env.step(native_action)
            assert obs.error is None
        assert env._runner.is_done  # type: ignore[attr-defined]
        verification = env._runner.verify()  # type: ignore[attr-defined]
        assert verification.passed and verification.score == 1.0
    finally:
        env.close()


@requires_openenv_core
def test_create_openenv_environment_factory_eager_validation_and_reuse() -> None:
    plugin = LedgerOpsPlugin()

    with pytest.raises(Exception):
        create_openenv_environment_factory(plugin, default_difficulty=999_999)

    factory, action_cls, observation_cls = create_openenv_environment_factory(plugin, default_seed=1)
    env_a = factory()
    env_b = factory()
    try:
        assert env_a is not env_b
        assert action_cls.__name__
        assert observation_cls.__name__
        env_a.reset()
        env_b.reset()
    finally:
        env_a.close()
        env_b.close()


@requires_openenv_core_and_gradio
def test_gradio_web_interface_mounts_and_serves_metadata() -> None:
    plugin = LedgerOpsPlugin()
    app = create_openenv_app(plugin, mode="simulation", enable_web_interface=True)
    with TestClient(app) as client:
        root = client.get("/", follow_redirects=False)
        assert root.status_code in (302, 307)
        assert root.headers["location"].rstrip("/") == "/web"

        meta = client.get("/web/metadata")
        assert meta.status_code == 200
        body = meta.json()
        assert body.get("name")

        reset_resp = client.post("/web/reset", json={})
        assert reset_resp.status_code == 200

        state_resp = client.get("/web/state")
        assert state_resp.status_code == 200


def test_enable_web_interface_rejected_outside_simulation_mode() -> None:
    with pytest.raises(ValueError, match="simulation"):
        create_openenv_app(LedgerOpsPlugin(), mode="production", enable_web_interface=True)


def test_enable_web_interface_without_openenv_core_raises_actionable_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    if _HAS_OPENENV_CORE and _HAS_GRADIO:
        pytest.skip("openenv-core and gradio are installed; cannot exercise the missing-dependency path here")
    with pytest.raises(ImportError, match="openenv-core"):
        create_openenv_app(LedgerOpsPlugin(), mode="simulation", enable_web_interface=True)
