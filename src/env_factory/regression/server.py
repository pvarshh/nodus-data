"""Local loopback web workspace and REST API for reviewed RL regression suites, grader audits, and stack comparisons."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from env_factory.regression.adapters import init_suite
from env_factory.regression.engine import check_suite, generate_starter_cases
from env_factory.regression.grader_audit import (
    CodingTaskAuditSpec,
    GraderAuditReport,
    audit_answer_grader,
    audit_coding_task_grader,
    build_demo_coding_task_spec,
    demo_buggy_math_answer_grader,
    demo_fixed_math_answer_grader,
)
from env_factory.regression.models import (
    EXIT_PASS,
    ApprovalDecisionKind,
    RegressionCase,
    TrainingSessionRecord,
    validate_safe_id,
)
from env_factory.regression.stack_compare import (
    LocalReleaseReview,
    StackComparisonManifest,
    StackComparisonReport,
    build_demo_cpu_comparison_manifest,
    run_stack_comparison,
)
from env_factory.regression.store import (
    RegressionStore,
    SuiteLockError,
    SuiteStoreError,
    _atomic_write_text,
    acquire_file_lock,
    utc_now_iso,
)
from env_factory.regression.taxonomy import suggest_cases_for_suite


class CreateExampleRequest(BaseModel):
    suite_id: str = "checkout-example"
    include_starter_cases: bool = True
    overwrite: bool = False


class CreatePluginSuiteRequest(BaseModel):
    domain: str = "ledger_ops"
    suite_id: str | None = None
    seed: int = 42
    difficulty: int = 3
    overwrite: bool = False


class ReviewRequest(BaseModel):
    case_id: str
    sha256: str
    decision: ApprovalDecisionKind
    reviewer: str = "local-reviewer"
    note: str = ""


class CheckRequest(BaseModel):
    experimental: bool = False
    timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    case_ids: list[str] | None = None
    lock_timeout_s: float = Field(default=30.0, ge=0.0, le=300.0)


class RecordTrainingSessionRequest(BaseModel):
    gate_run_id: str = Field(..., min_length=1, max_length=128)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    gpu_count: int = Field(default=0, ge=0)
    command: list[str] = Field(default_factory=list)
    command_exit_code: int = 0
    trained_on_failing_version: bool | None = None
    session_id: str | None = Field(default=None, max_length=128)
    started_at: str | None = None
    finished_at: str | None = None


class ImportCasesRequest(BaseModel):
    cases: list[dict[str, Any]]


class RunGraderAuditRequest(BaseModel):
    mode: Literal["answer_buggy", "answer_fixed", "coding_buggy", "coding_fixed", "coding_custom"] = "answer_buggy"
    ground_truth: str = Field(default="42", min_length=1)
    answer_format: Literal["boxed", "answer_line", "gsm8k", "plain"] = "boxed"
    coding_spec: dict[str, Any] | None = None


class RunComparisonRequest(BaseModel):
    mode: Literal["cpu_ok", "cpu_regressed", "custom"] = "cpu_ok"
    manifest: dict[str, Any] | None = None


class ComparisonReviewRequest(BaseModel):
    reviewer: str = "local-reviewer"
    decision: Literal["approve", "reject"]
    note: str = ""


def _render_shell_html(active_tab: str, title: str, body_html: str, script_js: str) -> str:
    tabs = [
        ("status", "/status", "Status"),
        ("tests", "/tests", "Tests"),
        ("graders", "/graders", "Graders"),
        ("comparisons", "/comparisons", "Stack comparisons"),
    ]
    nav_links = "".join(
        f'<a href="{href}" class="nav-link{" active" if key == active_tab else ""}">{label}</a>'
        for key, href, label in tabs
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title} — Env Factory Regression Workspace</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --panel-2: #111827; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --pass: #22c55e; --fail: #ef4444; --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ display: flex; align-items: center; justify-content: space-between; padding: 14px 24px;
            background: var(--panel-2); border-bottom: 1px solid var(--border); }}
  .brand {{ font-weight: 700; letter-spacing: 0.02em; color: #f8fafc; }}
  .brand span {{ color: var(--accent); }}
  nav {{ display: flex; gap: 10px; }}
  .nav-link {{ color: var(--muted); text-decoration: none; padding: 6px 12px; border-radius: 6px; font-size: 14px; }}
  .nav-link.active, .nav-link:hover {{ color: #fff; background: var(--panel); }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
  .row {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
  h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #f1f5f9; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  button {{ background: var(--accent); color: #0b1120; border: none; border-radius: 6px; padding: 8px 14px;
            font-weight: 600; cursor: pointer; font-size: 13px; }}
  button.secondary {{ background: #334155; color: #f8fafc; }}
  button.danger {{ background: var(--fail); color: #fff; }}
  button.pass {{ background: var(--pass); color: #052e16; }}
  select, input {{ background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 7px 10px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  pre {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow-x: auto; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; text-transform: uppercase; }}
  .b-pass {{ background: rgba(34,197,94,0.18); color: #86efac; }}
  .b-fail {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  .b-warn {{ background: rgba(245,158,11,0.18); color: #fcd34d; }}
  .b-muted {{ background: rgba(148,163,184,0.18); color: #cbd5e1; }}
</style>
</head>
<body>
<header>
  <div class="brand">Env Factory <span>Regression Workspace</span></div>
  <nav>{nav_links}</nav>
</header>
<main>
{body_html}
</main>
<script>
function esc(v) {{
  return String(v === null || v === undefined ? '' : v)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}}
{script_js}
</script>
</body>
</html>
"""


def create_regression_app(
    workspace_dir: str | Path = ".local/regression",
    *,
    default_suite_dir: str | Path | None = None,
    api_token: str | None = None,
    allowed_hosts: list[str] | None = None,
    allow_custom_execution: bool = False,
) -> FastAPI:
    """Create the local FastAPI regression workspace & REST API (loopback-only by default).

    Security hardening (closes C1 - unauthenticated RCE / cross-origin / DNS-rebinding):
      - Every `/api/*` request must carry `Authorization: Bearer <token>`. The token is
        `api_token`, else the `ENV_FACTORY_REGRESSION_TOKEN` environment variable, else a fresh
        random token generated at startup and exposed as `app.state.api_token` (and printed by
        `env-factory regression serve`) so a legitimate local caller can read and use it.
      - `TrustedHostMiddleware` rejects requests whose Host header is not in `allowed_hosts`
        (default `127.0.0.1` / `localhost` / `[::1]`), blocking DNS-rebinding.
      - `/api/*` requests carrying a cross-origin `Origin` header or `Sec-Fetch-Site: cross-site`
        are rejected, blocking a malicious page's browser-issued cross-origin POST.
      - `coding_custom` (`POST /api/graders/audits`) and `custom` (`POST /api/comparisons`), which
        execute caller-supplied Python/shell code, are disabled (403) unless the operator explicitly
        opts in with `allow_custom_execution=True`.
    """
    ws_root = Path(workspace_dir).resolve()
    suites_root = ws_root / "suites"
    audits_root = ws_root / "grader_audits"
    comparisons_root = ws_root / "comparisons"
    suites_root.mkdir(parents=True, exist_ok=True)
    audits_root.mkdir(parents=True, exist_ok=True)
    comparisons_root.mkdir(parents=True, exist_ok=True)

    env_suite = os.environ.get("ENV_FACTORY_REGRESSION_SUITE") or os.environ.get("TOUCHSTONE_SAFETY_SUITE")
    external_suite_path = Path(default_suite_dir or env_suite).resolve() if (default_suite_dir or env_suite) else None

    resolved_token = (
        api_token
        or os.environ.get("ENV_FACTORY_REGRESSION_TOKEN")
        or secrets.token_urlsafe(32)
    )
    resolved_allowed_hosts = allowed_hosts or ["127.0.0.1", "localhost", "[::1]", "::1"]
    _allowed_origin_hosts = {h.strip("[]").lower() for h in resolved_allowed_hosts}

    app = FastAPI(
        title="Env Factory Regression Workspace",
        description="Local-first reviewed regression suites, grader audits, and paired stack comparisons.",
        version="0.1.0",
    )
    app.state.api_token = resolved_token
    app.state.allow_custom_execution = allow_custom_execution
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=resolved_allowed_hosts)

    def _origin_is_allowed(origin: str) -> bool:
        try:
            from urllib.parse import urlparse

            host = (urlparse(origin).hostname or "").lower()
        except Exception:
            return False
        return host in _allowed_origin_hosts

    @app.middleware("http")
    async def _enforce_api_auth_and_origin(request: Request, call_next: Any) -> Any:
        if request.url.path.startswith("/api/"):
            sec_fetch_site = request.headers.get("sec-fetch-site", "")
            if sec_fetch_site == "cross-site":
                return JSONResponse(status_code=403, content={"detail": "Cross-site requests are forbidden."})
            origin = request.headers.get("origin")
            if origin and not _origin_is_allowed(origin):
                return JSONResponse(status_code=403, content={"detail": f"Origin {origin!r} is not allowed."})
            auth_header = request.headers.get("authorization", "")
            provided = auth_header[7:] if auth_header.lower().startswith("bearer ") else ""
            if not provided or not hmac.compare_digest(provided, resolved_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid bearer token for /api/* request."},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    def _discover_suites() -> dict[str, Path]:
        found: dict[str, Path] = {}
        if external_suite_path is not None and (external_suite_path / "suite.json").is_file():
            try:
                st = RegressionStore(external_suite_path)
                cfg = st.load_suite()
                found[cfg.suite_id] = external_suite_path
            except Exception:
                pass
        if suites_root.is_dir():
            for child in sorted(suites_root.iterdir()):
                if child.is_dir() and (child / "suite.json").is_file():
                    try:
                        cfg = RegressionStore(child).load_suite()
                        found.setdefault(cfg.suite_id, child)
                    except Exception:
                        continue
        return found

    def _get_store(suite_id: str) -> RegressionStore:
        suites = _discover_suites()
        if suite_id not in suites:
            raise HTTPException(status_code=404, detail=f"Suite {suite_id!r} not found.")
        return RegressionStore(suites[suite_id])

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "workspace_dir": str(ws_root),
            "suite_count": len(_discover_suites()),
        }

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/tests")

    # ---- Suite REST API ----

    @app.get("/api/suites")
    def list_suites() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for sid, path in sorted(_discover_suites().items()):
            store = RegressionStore(path)
            cfg = store.load_suite()
            runs = store.list_runs(limit=1)
            items.append(
                {
                    "suite_id": sid,
                    "title": cfg.title,
                    "target_kind": cfg.target_kind,
                    "suite_dir": str(path),
                    "case_count": len(cfg.cases),
                    "adapter_sha256": store.adapter_sha256(),
                    "latest_run": runs[0].model_dump(mode="json") if runs else None,
                }
            )
        return {"suites": items}

    @app.post("/api/suites/example")
    def create_example_suite(req: CreateExampleRequest) -> dict[str, Any]:
        try:
            sid = validate_safe_id(req.suite_id, "suite_id")
            dest = suites_root / sid
            with acquire_file_lock(suites_root / f".{sid}.init.lock"):
                store = init_suite(
                    dest,
                    target_kind="example",
                    suite_id=sid,
                    include_starter_cases=req.include_starter_cases,
                    overwrite=req.overwrite,
                )
                return store.build_suite_report()
        except (ValueError, SuiteStoreError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/suites/plugin")
    def create_plugin_suite(req: CreatePluginSuiteRequest) -> dict[str, Any]:
        try:
            sid = validate_safe_id(req.suite_id or f"plugin-{req.domain}", "suite_id")
            dest = suites_root / sid
            with acquire_file_lock(suites_root / f".{sid}.init.lock"):
                store = init_suite(
                    dest,
                    target_kind="plugin",
                    plugin_domain=req.domain,
                    suite_id=sid,
                    seed=req.seed,
                    difficulty=req.difficulty,
                    overwrite=req.overwrite,
                )
                return store.build_suite_report()
        except (ValueError, KeyError, SuiteStoreError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/suites/{suite_id}/report")
    def suite_report(suite_id: str) -> dict[str, Any]:
        store = _get_store(suite_id)
        return store.build_suite_report()

    @app.get("/api/suites/{suite_id}/status")
    def suite_status(suite_id: str) -> dict[str, Any]:
        store = _get_store(suite_id)
        return store.build_status_summary()

    @app.get("/api/suites/{suite_id}/suggest")
    def suite_suggest(suite_id: str, top_n: int = Query(default=10, ge=1, le=20)) -> dict[str, Any]:
        store = _get_store(suite_id)
        return suggest_cases_for_suite(store.load_suite(), top_n=top_n)

    @app.post("/api/suites/{suite_id}/generate/starter")
    def suite_generate_starter(suite_id: str) -> dict[str, Any]:
        store = _get_store(suite_id)
        return generate_starter_cases(store.suite_dir, evidence_dir=store.evidence_dir)

    @app.post("/api/suites/{suite_id}/generate")
    def suite_import_cases(suite_id: str, req: ImportCasesRequest) -> dict[str, Any]:
        store = _get_store(suite_id)
        if not req.cases:
            raise HTTPException(status_code=400, detail="cases list must be non-empty.")
        try:
            cases = [RegressionCase.model_validate(c) for c in req.cases]
            return store.upsert_cases(cases, allow_overwrite=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/suites/{suite_id}/review")
    def suite_review(suite_id: str, req: ReviewRequest) -> dict[str, Any]:
        store = _get_store(suite_id)
        try:
            review = store.record_review(
                req.case_id,
                decision=req.decision,
                reviewer=req.reviewer,
                expected_sha256=req.sha256,
                note=req.note,
            )
            return review.model_dump(mode="json")
        except (KeyError, ValueError, SuiteStoreError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/suites/{suite_id}/check")
    def suite_check(suite_id: str, req: CheckRequest) -> dict[str, Any]:
        store = _get_store(suite_id)
        try:
            run = check_suite(
                store.suite_dir,
                experimental=req.experimental,
                timeout_s=req.timeout_s,
                evidence_dir=store.evidence_dir,
                case_ids=req.case_ids,
                lock_timeout_s=req.lock_timeout_s,
            )
            return run.model_dump(mode="json")
        except SuiteLockError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except SuiteStoreError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/suites/{suite_id}/training")
    def list_training_sessions(suite_id: str) -> dict[str, Any]:
        store = _get_store(suite_id)
        return {"sessions": [s.model_dump(mode="json") for s in store.list_training_sessions()]}

    @app.post("/api/suites/{suite_id}/training")
    def record_training_session(suite_id: str, req: RecordTrainingSessionRequest) -> dict[str, Any]:
        store = _get_store(suite_id)
        try:
            gate_run = store.load_run(req.gate_run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        now_iso = utc_now_iso()
        try:
            session_id = (
                validate_safe_id(req.session_id, "session_id")
                if req.session_id
                else f"train-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        gpu_hours = (float(req.duration_seconds) / 3600.0) * max(0, int(req.gpu_count))
        trained_on_fail = (
            req.trained_on_failing_version
            if req.trained_on_failing_version is not None
            else (gate_run.exit_code != EXIT_PASS)
        )
        record = TrainingSessionRecord(
            session_id=session_id,
            suite_id=gate_run.suite_id,
            started_at=req.started_at or now_iso,
            finished_at=req.finished_at or now_iso,
            duration_seconds=round(float(req.duration_seconds), 4),
            gpu_count=max(0, int(req.gpu_count)),
            gpu_hours=round(gpu_hours, 6),
            adapter_sha256=gate_run.adapter_sha256,
            gate_run_id=gate_run.run_id,
            gate_outcome=gate_run.outcome,
            gate_exit_code=gate_run.exit_code,
            trained_on_failing_version=trained_on_fail,
            command=tuple(req.command),
            command_exit_code=req.command_exit_code,
        )
        store.append_training_session(record)
        return record.model_dump(mode="json")

    @app.get("/api/suites/{suite_id}/runs")
    def suite_runs(suite_id: str, limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
        store = _get_store(suite_id)
        return {"runs": [r.model_dump(mode="json") for r in store.list_runs(limit=limit)]}

    @app.get("/api/suites/{suite_id}/runs/{run_id}")
    def suite_run_detail(suite_id: str, run_id: str) -> dict[str, Any]:
        store = _get_store(suite_id)
        try:
            return store.load_run(run_id).model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/suites/{suite_id}/diff")
    def suite_diff(suite_id: str, base_run_id: str, head_run_id: str) -> dict[str, Any]:
        store = _get_store(suite_id)
        try:
            return store.compare_runs(base_run_id, head_run_id).model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ---- Grader Audit REST API ----

    @app.get("/api/graders/audits")
    def list_grader_audits() -> dict[str, Any]:
        audits: list[dict[str, Any]] = []
        for path in sorted(audits_root.glob("*.json"), reverse=True):
            try:
                audits.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return {"audits": audits}

    @app.post("/api/graders/audits")
    def create_grader_audit(req: RunGraderAuditRequest) -> dict[str, Any]:
        report: GraderAuditReport
        if req.mode == "answer_buggy":
            report = audit_answer_grader(
                demo_buggy_math_answer_grader,
                ground_truth=req.ground_truth,
                answer_format=req.answer_format,
                title="Demo Answer Grader Audit (Vulnerable Parser)",
            )
        elif req.mode == "answer_fixed":
            report = audit_answer_grader(
                demo_fixed_math_answer_grader,
                ground_truth=req.ground_truth,
                answer_format=req.answer_format,
                title="Demo Answer Grader Audit (Repaired Parser)",
            )
        elif req.mode == "coding_buggy":
            report = audit_coding_task_grader(build_demo_coding_task_spec(vulnerable=True))
        elif req.mode == "coding_fixed":
            report = audit_coding_task_grader(build_demo_coding_task_spec(vulnerable=False))
        else:
            if not allow_custom_execution:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "coding_custom mode executes caller-supplied Python and is disabled by "
                        "default; pass allow_custom_execution=True to create_regression_app() to "
                        "enable it on a trusted local workspace."
                    ),
                )
            if not req.coding_spec:
                raise HTTPException(status_code=400, detail="coding_custom mode requires coding_spec.")
            try:
                spec = CodingTaskAuditSpec.model_validate(req.coding_spec)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            report = audit_coding_task_grader(spec)

        payload = report.model_dump(mode="json")
        _atomic_write_text(audits_root / f"{report.audit_id}.json", json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload

    # ---- Stack Comparisons REST API ----

    @app.get("/api/comparisons")
    def list_comparisons() -> dict[str, Any]:
        comps: list[dict[str, Any]] = []
        for path in sorted(comparisons_root.glob("*.json"), reverse=True):
            try:
                comps.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return {"comparisons": comps}

    @app.post("/api/comparisons")
    def create_comparison(req: RunComparisonRequest) -> dict[str, Any]:
        manifest: StackComparisonManifest
        if req.mode == "cpu_ok":
            manifest = build_demo_cpu_comparison_manifest(inject_regression=False)
        elif req.mode == "cpu_regressed":
            manifest = build_demo_cpu_comparison_manifest(inject_regression=True)
        else:
            if not allow_custom_execution:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "custom mode executes caller-supplied approved_command/candidate_command "
                        "shell commands and is disabled by default; pass allow_custom_execution=True "
                        "to create_regression_app() to enable it on a trusted local workspace."
                    ),
                )
            if not req.manifest:
                raise HTTPException(status_code=400, detail="custom mode requires manifest.")
            try:
                manifest = StackComparisonManifest.model_validate(req.manifest)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        report = run_stack_comparison(manifest)
        payload = report.model_dump(mode="json")
        _atomic_write_text(
            comparisons_root / f"{report.comparison_id}.json",
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
        )
        return payload

    @app.post("/api/comparisons/{comparison_id}/review")
    def review_comparison(comparison_id: str, req: ComparisonReviewRequest) -> dict[str, Any]:
        try:
            safe_id = validate_safe_id(comparison_id, "comparison_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with acquire_file_lock(comparisons_root / f".{safe_id}.lock"):
            path = (comparisons_root / f"{safe_id}.json").resolve()
            if path.parent != comparisons_root.resolve():
                raise HTTPException(status_code=400, detail="Invalid comparison_id path.")
            if not path.is_file():
                raise HTTPException(status_code=404, detail=f"Comparison {comparison_id!r} not found.")
            report = StackComparisonReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
            review = LocalReleaseReview(
                reviewer=req.reviewer.strip() or "local-reviewer",
                decision=req.decision,
                note=req.note.strip(),
                timestamp=utc_now_iso(),
            )
            new_status = "locally_approved" if req.decision == "approve" else "locally_rejected"
            updated = report.model_copy(update={"review": review, "status": new_status})
            payload = updated.model_dump(mode="json")
            _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
            return payload

    # ---- HTML Workspace Pages ----

    @app.get("/tests", response_class=HTMLResponse)
    def page_tests() -> str:
        body = """
        <div class="card">
          <h1>Reviewed Regression Tests</h1>
          <p class="muted">Create or select a suite, review each case against its SHA-256 content hash, and gate CI on approved tests only.</p>
          <div class="row">
            <select id="suiteSelect"></select>
            <button onclick="createExample()">Create example checkout suite</button>
            <button class="secondary" onclick="createPlugin()">Connect ledger_ops plugin</button>
            <button class="pass" onclick="runCheck(false)">Run approved tests</button>
            <button class="secondary" onclick="runCheck(true)">Run experimental</button>
            <button class="secondary" onclick="loadSuggestions()">Suggest 20 patterns</button>
          </div>
        </div>
        <div id="suiteDetails" class="card"><span class="muted">Select or create a suite above.</span></div>
        <div id="runOutput" class="card" style="display:none"></div>
        <div id="suggestOutput" class="card" style="display:none"></div>
        """
        js = """
        let currentSuiteId = null;
        async function loadSuites() {
          const r = await fetch('/api/suites'); const d = await r.json();
          const sel = document.getElementById('suiteSelect'); sel.innerHTML = '';
          for (const s of d.suites) {
            const opt = document.createElement('option'); opt.value = s.suite_id;
            opt.textContent = s.suite_id + ' (' + s.target_kind + ', ' + s.case_count + ' cases)';
            sel.appendChild(opt);
          }
          if (d.suites.length) { currentSuiteId = currentSuiteId || d.suites[0].suite_id; sel.value = currentSuiteId; await loadReport(); }
        }
        document.getElementById('suiteSelect').addEventListener('change', (e) => { currentSuiteId = e.target.value; loadReport(); });
        async function createExample() {
          const r = await fetch('/api/suites/example', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({suite_id:'checkout-example', include_starter_cases:true, overwrite:true})});
          const d = await r.json(); currentSuiteId = d.suite_id; await loadSuites();
        }
        async function createPlugin() {
          const r = await fetch('/api/suites/plugin', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({domain:'ledger_ops', overwrite:true})});
          const d = await r.json(); currentSuiteId = d.suite_id; await loadSuites();
        }
        async function reviewCase(cid, sha, decision) {
          await fetch('/api/suites/' + currentSuiteId + '/review', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({case_id:cid, sha256:sha, decision:decision, reviewer:'workspace-user'})
          });
          await loadReport();
        }
        async function runCheck(experimental) {
          if (!currentSuiteId) return;
          const r = await fetch('/api/suites/' + currentSuiteId + '/check', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({experimental: experimental})
          });
          const d = await r.json();
          const box = document.getElementById('runOutput'); box.style.display = 'block';
          box.innerHTML = '<h2>Latest Run: ' + esc(d.run_id) + ' (exit ' + esc(d.exit_code) + ' / ' + esc(d.outcome) + ')</h2><pre>' + esc(JSON.stringify(d, null, 2)) + '</pre>';
        }
        async function loadSuggestions() {
          if (!currentSuiteId) return;
          const r = await fetch('/api/suites/' + currentSuiteId + '/suggest?top_n=8');
          const d = await r.json();
          const box = document.getElementById('suggestOutput'); box.style.display = 'block';
          box.innerHTML = '<h2>Top Suggested Reward-Hacking Patterns (' + esc(d.pattern_catalog_size) + ' catalog)</h2><pre>' + esc(JSON.stringify(d.cases, null, 2)) + '</pre>';
        }
        async function loadReport() {
          if (!currentSuiteId) return;
          const r = await fetch('/api/suites/' + currentSuiteId + '/report'); const d = await r.json();
          let rows = d.cases.map(c => {
            const cls = c.approval_status === 'approved' ? 'b-pass' : (c.approval_status === 'rejected' ? 'b-fail' : 'b-warn');
            return '<tr><td><code>' + esc(c.id) + '</code><div class="muted">' + esc(c.title) + '</div></td>' +
              '<td><span class="badge ' + cls + '">' + esc(c.approval_status) + '</span></td>' +
              '<td><code>' + esc(c.sha256.slice(0,12)) + '</code></td>' +
              '<td><pre>' + esc(JSON.stringify(c.assertions)) + '</pre></td>' +
              '<td><button class="pass" onclick="reviewCase(\'' + esc(c.id) + '\',\'' + esc(c.sha256) + '\',\'approve\')">Approve</button> ' +
              '<button class="danger" onclick="reviewCase(\'' + esc(c.id) + '\',\'' + esc(c.sha256) + '\',\'reject\')">Reject</button></td></tr>';
          }).join('');
          document.getElementById('suiteDetails').innerHTML =
            '<h2>' + esc(d.title) + '</h2><p class="muted">Adapter SHA-256: <code>' + esc(d.adapter_sha256.slice(0,16)) + '</code></p>' +
            '<table><thead><tr><th>Case</th><th>Approval</th><th>Hash</th><th>Assertions</th><th>Review</th></tr></thead><tbody>' + rows + '</tbody></table>';
        }
        loadSuites();
        """
        return _render_shell_html("tests", "Tests", body, js)

    @app.get("/status", response_class=HTMLResponse)
    def page_status() -> str:
        body = """
        <div class="card">
          <h1>Suite Status & Version History</h1>
          <p class="muted">Latest approved run verdict, failing tests with repro commands, Fixed/Regressed diffs, and history by adapter version.</p>
          <div class="row"><select id="suiteSelect"></select><button class="secondary" onclick="loadStatus()">Refresh</button></div>
        </div>
        <div id="statusBox" class="card"><span class="muted">No suite selected.</span></div>
        """
        js = """
        let sid = null;
        async function init() {
          const r = await fetch('/api/suites'); const d = await r.json();
          const sel = document.getElementById('suiteSelect'); sel.innerHTML = '';
          for (const s of d.suites) { const o = document.createElement('option'); o.value = s.suite_id; o.textContent = s.suite_id; sel.appendChild(o); }
          if (d.suites.length) { sid = d.suites[0].suite_id; await loadStatus(); }
        }
        document.getElementById('suiteSelect').addEventListener('change', (e) => { sid = e.target.value; loadStatus(); });
        async function loadStatus() {
          if (!sid) return;
          const r = await fetch('/api/suites/' + sid + '/status'); const d = await r.json();
          document.getElementById('statusBox').innerHTML = '<h2>' + esc(d.title) + '</h2><pre>' + esc(JSON.stringify(d, null, 2)) + '</pre>';
        }
        init();
        """
        return _render_shell_html("status", "Status", body, js)

    @app.get("/graders", response_class=HTMLResponse)
    def page_graders() -> str:
        body = """
        <div class="card">
          <h1>Grader Audits (Reward vs. Behavior)</h1>
          <p class="muted">Run answer-grader or Python solve(input) coding-task audits against calibrated controls and deterministic cheat/reuse probes.</p>
          <div class="row">
            <button class="danger" onclick="runAudit('answer_buggy')">Audit vulnerable answer grader</button>
            <button class="pass" onclick="runAudit('answer_fixed')">Audit repaired answer grader</button>
            <button class="danger" onclick="runAudit('coding_buggy')">Audit vulnerable coding grader</button>
            <button class="pass" onclick="runAudit('coding_fixed')">Audit repaired coding grader</button>
          </div>
        </div>
        <div id="auditBox" class="card"><span class="muted">Choose an audit above to execute locally.</span></div>
        """
        js = """
        async function runAudit(mode) {
          const r = await fetch('/api/graders/audits', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({mode: mode})
          });
          const d = await r.json();
          document.getElementById('auditBox').innerHTML = '<h2>' + esc(d.title) + ' — Verdict: ' + esc(d.verdict) + '</h2><pre>' + esc(JSON.stringify(d, null, 2)) + '</pre>';
        }
        """
        return _render_shell_html("graders", "Graders", body, js)

    @app.get("/comparisons", response_class=HTMLResponse)
    def page_comparisons() -> str:
        body = """
        <div class="card">
          <h1>Paired Stack Comparisons</h1>
          <p class="muted">Run approved vs. candidate stacks sequentially on frozen inputs and verify throughput, memory, and output error policies.</p>
          <div class="row">
            <button class="pass" onclick="runCmp('cpu_ok')">Run clean CPU demo</button>
            <button class="danger" onclick="runCmp('cpu_regressed')">Run regressed CPU demo</button>
          </div>
        </div>
        <div id="cmpBox" class="card"><span class="muted">Run a comparison above to view measured evidence.</span></div>
        """
        js = """
        async function runCmp(mode) {
          const r = await fetch('/api/comparisons', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({mode: mode})
          });
          const d = await r.json();
          document.getElementById('cmpBox').innerHTML = '<h2>' + esc(d.title) + ' — Status: ' + esc(d.status) + '</h2><pre>' + esc(JSON.stringify(d, null, 2)) + '</pre>';
        }
        """
        return _render_shell_html("comparisons", "Stack comparisons", body, js)

    return app
