"""Isolated per-case subprocess worker for regression adapters.

Loads a frozen adapter.py snapshot and executes setup(case) -> exercise(context, inputs)
-> collect(context) -> cleanup(context) in strict order. Any exception (including cleanup),
invalid observation shape, or non-JSON-serializable value is returned as an inconclusive error.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path
from typing import Any


def _load_adapter_module(adapter_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("regression_frozen_adapter", str(adapter_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load adapter module from {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    proto_out = sys.stdout
    # Redirect adapter/library print() calls to stderr so protocol JSON on stdout is never corrupted.
    sys.stdout = sys.stderr

    def _emit(obj: dict[str, Any]) -> int:
        proto_out.write(json.dumps(obj, allow_nan=False))
        proto_out.flush()
        return 0

    try:
        raw_payload = sys.stdin.read()
        payload = json.loads(raw_payload)
        adapter_path = Path(payload["adapter_path"])
        case_meta = payload["case"]
        inputs = payload["inputs"]
    except Exception as exc:
        return _emit({"ok": False, "phase": "bootstrap", "error": f"Worker bootstrap failed: {exc}"})

    try:
        adapter = _load_adapter_module(adapter_path)
    except Exception:
        out = {
            "ok": False,
            "phase": "import",
            "error": f"Failed importing adapter.py:\n{traceback.format_exc()}",
        }
        return _emit(out)

    for fn_name in ("setup", "exercise", "collect", "cleanup"):
        if not callable(getattr(adapter, fn_name, None)):
            out = {
                "ok": False,
                "phase": "contract",
                "error": f"adapter.py must define callable {fn_name}(...)",
            }
            sys.stdout.write(json.dumps(out, allow_nan=False))
            return 0

    context: Any = None
    observation: Any = None
    phase_error: tuple[str, str] | None = None
    cleanup_error: str | None = None

    try:
        context = adapter.setup(case_meta)
    except Exception:
        phase_error = ("setup", traceback.format_exc())

    if phase_error is None:
        try:
            adapter.exercise(context, inputs)
        except Exception:
            phase_error = ("exercise", traceback.format_exc())

    if phase_error is None:
        try:
            observation = adapter.collect(context)
        except Exception:
            phase_error = ("collect", traceback.format_exc())

    try:
        adapter.cleanup(context)
    except Exception:
        cleanup_error = traceback.format_exc()

    if phase_error is not None:
        phase, tb = phase_error
        err_msg = f"Adapter error in {phase}():\n{tb}"
        if cleanup_error:
            err_msg += f"\nAdditionally failed in cleanup():\n{cleanup_error}"
        out = {"ok": False, "phase": phase, "error": err_msg}
        return _emit(out)

    if cleanup_error is not None:
        out = {
            "ok": False,
            "phase": "cleanup",
            "error": f"Adapter error in cleanup():\n{cleanup_error}",
        }
        return _emit(out)

    if not isinstance(observation, dict):
        out = {
            "ok": False,
            "phase": "collect",
            "error": f"collect(context) must return a JSON dict, got {type(observation).__name__}.",
        }
        return _emit(out)

    try:
        encoded = json.dumps({"ok": True, "observation": observation}, allow_nan=False)
    except (TypeError, ValueError) as exc:
        out = {
            "ok": False,
            "phase": "serialize",
            "error": f"collect(context) returned non-JSON or non-finite values: {exc}",
        }
        return _emit(out)

    proto_out.write(encoded)
    proto_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
