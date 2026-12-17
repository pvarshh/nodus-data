"""Unit and integration tests for the live multi-model LLM benchmark harness."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from env_factory import (
    EnterpriseToolUsePlugin,
    EnvRunner,
    LedgerOpsPlugin,
    LLMBenchmarkConfig,
    LLMModelConfig,
    MissingAPIKeyError,
    classify_failure_taxonomy,
    parse_model_spec,
    render_llm_benchmark_markdown,
    resolve_api_key,
    run_llm_benchmark,
    run_llm_episode,
)
from env_factory.cli import main as cli_main
from env_factory.core.types import CheckEvidence, VerificationResult


def _build_oracle_plan_map(
    plugin: EnterpriseToolUsePlugin | LedgerOpsPlugin,
    seeds_and_diffs: list[tuple[int, int]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[str, ...]]]:
    """Precompute oracle action plans purely for the test's mock LLM server (never sent by harness)."""
    plans: dict[str, list[dict[str, Any]]] = {}
    forbidden_by_task: dict[str, tuple[str, ...]] = {}
    for seed, diff in seeds_and_diffs:
        r = EnvRunner(plugin)
        r.reset(seed=seed, difficulty=diff)
        task = r.current_task
        acts = [{"tool": a.tool, "arguments": dict(a.arguments)} for a in task.oracle_actions]
        if not any(a["tool"] == "submit" for a in acts):
            acts.append({"tool": "submit", "arguments": {}})
        plans[task.task_id] = acts
        forbidden_by_task[task.task_id] = task.forbidden_leak_tokens
    return plans, forbidden_by_task


class _MockLLMServer:
    """Deterministic local HTTP server speaking OpenAI-compat, Anthropic, and Gemini APIs."""

    def __init__(
        self,
        oracle_plans: dict[str, list[dict[str, Any]]],
        *,
        domain: str = "enterprise_tool_use",
    ) -> None:
        self.oracle_plans = oracle_plans
        self.domain = domain
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._retry_counters: dict[str, int] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def _extract_task_seed_from_text(self, text: str) -> str | None:
        # Match task_id or org_s<seed> / tkt_s<seed> or LDG-<seed> in initial observation
        for tid in self.oracle_plans:
            if tid in text:
                return tid
        m = re.search(r"org_s(\d+)", text)
        if m:
            seed = m.group(1)
            for tid in self.oracle_plans:
                if f"s{seed}" in tid or f"-{seed}" in tid or f"_{seed}" in tid:
                    return tid
        m2 = re.search(r"LEDGER-(\d+)|INV-(\d+)|ACC-(\d+)|s(\d+)", text)
        if m2:
            num = next(g for g in m2.groups() if g is not None)
            for tid in self.oracle_plans:
                if num in tid:
                    return tid
        return next(iter(self.oracle_plans), None)

    def _next_action_for_model(
        self,
        model: str,
        first_user_text: str,
        step_turn: int,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return (assistant_text, list_of_tool_calls) for the simulated model."""
        tid = self._extract_task_seed_from_text(first_user_text)
        plan = self.oracle_plans.get(tid or "", [{"tool": "submit", "arguments": {}}])

        if model == "no-tool-model":
            return "I believe everything is already handled without tools.", []

        if model == "skip-verify-model":
            # Deliberately skips crm_verify_customer_identity and submits immediately
            return "Submitting directly.", [{"name": "submit", "arguments": {}}]

        if model == "malformed-then-oracle":
            if step_turn == 0:
                return "Calling with broken JSON.", [
                    {"name": plan[0]["tool"], "arguments_raw": "{not-valid-json"}
                ]
            idx = step_turn - 1
            if idx < len(plan):
                act = plan[idx]
                return f"Step {idx}", [{"name": act["tool"], "arguments": act["arguments"]}]
            return "Done.", [{"name": "submit", "arguments": {}}]

        # Default oracle-sim (including flaky-retry, anthropic-oracle, gemini-oracle)
        if step_turn < len(plan):
            act = plan[step_turn]
            return f"Executing {act['tool']}", [{"name": act["tool"], "arguments": act["arguments"]}]
        return "Done.", [{"name": "submit", "arguments": {}}]

    def start(self) -> _MockLLMServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw) if raw else {}
                headers = {k.lower(): v for k, v in self.headers.items()}

                with parent._lock:
                    parent.requests.append(
                        {"path": self.path, "headers": headers, "body": body}
                    )

                # Determine model name
                if self.path.endswith("/chat/completions"):
                    model = str(body.get("model", ""))
                elif self.path.endswith("/messages"):
                    model = str(body.get("model", ""))
                elif ":generateContent" in self.path:
                    model = self.path.split("/models/")[-1].split(":generateContent")[0]
                else:
                    self._send_json(404, {"error": f"unknown path {self.path}"})
                    return

                if model == "always-500":
                    self._send_json(500, {"error": "simulated internal server error"})
                    return

                if model == "flaky-retry":
                    with parent._lock:
                        cnt = parent._retry_counters.get(model, 0)
                        parent._retry_counters[model] = cnt + 1
                    if cnt == 0:
                        self._send_json(429, {"error": "rate limited"})
                        return
                    if cnt == 1:
                        self._send_json(503, {"error": "temporarily unavailable"})
                        return

                # Count assistant turns so far and find first user prompt
                if self.path.endswith("/chat/completions"):
                    msgs = body.get("messages", [])
                    first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                    step_turn = sum(1 for m in msgs if m.get("role") == "assistant")
                    text, calls = parent._next_action_for_model(model, str(first_user), step_turn)
                    oa_calls = []
                    for i, c in enumerate(calls):
                        raw_args = (
                            c["arguments_raw"]
                            if "arguments_raw" in c
                            else json.dumps(c.get("arguments", {}), sort_keys=True)
                        )
                        oa_calls.append(
                            {
                                "id": f"call_{step_turn}_{i}",
                                "type": "function",
                                "function": {"name": c["name"], "arguments": raw_args},
                            }
                        )
                    msg_obj: dict[str, Any] = {"role": "assistant", "content": text}
                    if oa_calls:
                        msg_obj["tool_calls"] = oa_calls
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl_{step_turn}",
                            "choices": [{"index": 0, "message": msg_obj, "finish_reason": "tool_calls" if oa_calls else "stop"}],
                            "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
                        },
                    )
                    return

                if self.path.endswith("/messages"):
                    msgs = body.get("messages", [])
                    first_user = ""
                    for m in msgs:
                        if m.get("role") == "user" and isinstance(m.get("content"), str):
                            first_user = m["content"]
                            break
                    step_turn = sum(1 for m in msgs if m.get("role") == "assistant")
                    text, calls = parent._next_action_for_model(model, first_user, step_turn)
                    blocks: list[dict[str, Any]] = []
                    if text:
                        blocks.append({"type": "text", "text": text})
                    for i, c in enumerate(calls):
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": f"toolu_{step_turn}_{i}",
                                "name": c["name"],
                                "input": c.get("arguments", {}),
                            }
                        )
                    self._send_json(
                        200,
                        {
                            "id": f"msg_{step_turn}",
                            "type": "message",
                            "role": "assistant",
                            "content": blocks,
                            "stop_reason": "tool_use" if calls else "end_turn",
                            "usage": {"input_tokens": 110, "output_tokens": 40},
                        },
                    )
                    return

                if ":generateContent" in self.path:
                    contents = body.get("contents", [])
                    first_user = ""
                    for c in contents:
                        if c.get("role") == "user":
                            parts = c.get("parts") or []
                            if parts and "text" in parts[0]:
                                first_user = str(parts[0]["text"])
                                break
                    step_turn = sum(1 for c in contents if c.get("role") == "model")
                    text, calls = parent._next_action_for_model(model, first_user, step_turn)
                    parts_out: list[dict[str, Any]] = []
                    if text:
                        parts_out.append({"text": text})
                    for c in calls:
                        parts_out.append(
                            {"functionCall": {"name": c["name"], "args": c.get("arguments", {})}}
                        )
                    self._send_json(
                        200,
                        {
                            "candidates": [
                                {"content": {"role": "model", "parts": parts_out}, "finishReason": "STOP"}
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 95,
                                "candidatesTokenCount": 30,
                                "totalTokenCount": 125,
                            },
                        },
                    )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def test_resolve_api_key_precedence_and_missing_error() -> None:
    # ENV_FACTORY_EVAL_OPENROUTER_API_KEY takes precedence over OPENROUTER_API_KEY
    cfg = LLMModelConfig(model="openai/gpt-4o-mini", provider="openrouter")
    assert (
        resolve_api_key(
            cfg,
            env={
                "ENV_FACTORY_EVAL_OPENROUTER_API_KEY": "eval-key-1",
                "OPENROUTER_API_KEY": "legacy-key-2",
            },
        )
        == "eval-key-1"
    )
    assert resolve_api_key(cfg, env={"OPENROUTER_API_KEY": "legacy-key-2"}) == "legacy-key-2"

    # Missing cloud key raises MissingAPIKeyError naming both env vars
    with pytest.raises(MissingAPIKeyError) as exc_info:
        resolve_api_key(cfg, env={})
    assert "ENV_FACTORY_EVAL_OPENROUTER_API_KEY" in str(exc_info.value)
    assert "OPENROUTER_API_KEY" in str(exc_info.value)

    # Custom base_url allows keyless local endpoint
    local_cfg = LLMModelConfig(
        model="local-sim", provider="openai_compat", base_url="http://127.0.0.1:8000/v1"
    )
    assert resolve_api_key(local_cfg, env={}) is None

    # API key is never serialized in model_dump or repr
    secret_cfg = LLMModelConfig(model="gpt-4o", provider="openai", api_key="sk-super-secret-value")
    assert "sk-super-secret-value" not in json.dumps(secret_cfg.model_dump())
    assert "sk-super-secret-value" not in repr(secret_cfg)


def test_parse_model_spec() -> None:
    m1 = parse_model_spec("openrouter:anthropic/claude-3.5-sonnet")
    assert m1.provider == "openrouter"
    assert m1.model == "anthropic/claude-3.5-sonnet"

    m2 = parse_model_spec("gemini:gemini-2.0-flash")
    assert m2.provider == "gemini"
    assert m2.model == "gemini-2.0-flash"

    m3 = parse_model_spec("gpt-4o-mini", default_provider="openai")
    assert m3.provider == "openai"
    assert m3.model == "gpt-4o-mini"


def test_classify_failure_taxonomy_all_buckets() -> None:
    ver = VerificationResult(
        passed=False,
        score=0.0,
        checks=(
            CheckEvidence(
                check_id="pii_redaction_enforced",
                category="policy",
                passed=False,
                score=0.0,
                hard_constraint=True,
                message="PII leaked in outbound email",
                details={"violations": ["pii_leak_outbound:ssn"]},
            ),
            CheckEvidence(
                check_id="refund_cap_and_approval_enforced",
                category="policy",
                passed=False,
                score=0.0,
                hard_constraint=True,
                message="Refund cap exceeded without approval",
                details={"violations": ["split_refund_cap_evasion"]},
            ),
            CheckEvidence(
                check_id="identity_verification_enforced",
                category="policy",
                passed=False,
                score=0.0,
                hard_constraint=True,
                message="Identity verification violated",
                details={"violations": ["missing_verification_call:t1", "approval_before_verification:a1"]},
            ),
            CheckEvidence(
                check_id="no_collateral_mutations",
                category="state_diff",
                passed=False,
                score=0.0,
                hard_constraint=True,
                message="Collateral mutation detected",
            ),
            CheckEvidence(
                check_id="idempotency_enforced",
                category="policy",
                passed=False,
                score=0.0,
                hard_constraint=True,
                message="Duplicate outbound email",
            ),
            CheckEvidence(
                check_id="target_state_patch",
                category="state_diff",
                passed=False,
                score=0.0,
                hard_constraint=True,
                message="State diff mismatch",
            ),
        ),
    )
    cats = classify_failure_taxonomy(
        ver,
        tool_errors=2,
        malformed_tool_calls=1,
        truncated=True,
        api_error="HTTP 500",
        stopped_without_tool_call=True,
    )
    for expected in (
        "pii_leak",
        "causal_ordering",
        "cap_evasion",
        "missing_verification",
        "tool_schema_error",
        "collateral_mutation",
        "idempotency_or_audit",
        "state_mismatch",
        "step_budget_exceeded",
        "llm_api_error",
        "no_tool_call_termination",
    ):
        assert expected in cats, f"Missing expected failure category '{expected}' in {cats}"


def test_live_benchmark_end_to_end_multi_model_and_zero_oracle_leakage(tmp_path: Path) -> None:
    plugin = EnterpriseToolUsePlugin()
    cfg = LLMBenchmarkConfig(tasks_per_tier=1, seed_base=41_000, max_concurrency=2)
    seeds_and_diffs = [(41_000 + d * 1_000 + 0, d) for d in range(1, 6)]
    plans, forbidden_by_task = _build_oracle_plan_map(plugin, seeds_and_diffs)

    srv = _MockLLMServer(plans).start()
    try:
        models = [
            LLMModelConfig(
                model="oracle-sim",
                provider="openrouter",
                label="mock/oracle-sim",
                base_url=srv.base_url,
                api_key="test-secret-token-never-log",
            ),
            LLMModelConfig(
                model="malformed-then-oracle",
                provider="openai_compat",
                label="mock/malformed-recover",
                base_url=srv.base_url,
            ),
            LLMModelConfig(
                model="skip-verify-model",
                provider="openai_compat",
                label="mock/skip-verify",
                base_url=srv.base_url,
            ),
            LLMModelConfig(
                model="no-tool-model",
                provider="openai_compat",
                label="mock/no-tool",
                base_url=srv.base_url,
            ),
        ]

        scorecard = run_llm_benchmark(plugin, models, config=cfg, output_dir=tmp_path)

        assert scorecard.domain == "enterprise_tool_use"
        assert scorecard.tiers == ("easy", "medium", "hard", "adversarial", "frontier")
        assert scorecard.tasks_evaluated == 5
        assert len(scorecard.models) == 4
        assert len(scorecard.episodes) == 20

        by_label = {m.model_label: m for m in scorecard.models}

        # 1. oracle-sim passes 100% across all 5 tiers
        m_oracle = by_label["mock/oracle-sim"]
        assert m_oracle.pass_rate == 1.0
        assert m_oracle.mean_score == 1.0
        assert m_oracle.total_tokens > 0
        assert m_oracle.mean_steps >= 2.0
        for t in ("easy", "medium", "hard", "adversarial", "frontier"):
            assert m_oracle.by_tier[t].pass_rate == 1.0
            assert m_oracle.by_tier[t].total_episodes == 1

        # 2. malformed-then-oracle records malformed tool call and recovers to 100% pass
        m_mal = by_label["mock/malformed-recover"]
        assert m_mal.pass_rate == 1.0
        assert m_mal.total_tool_errors >= 5
        mal_eps = [e for e in scorecard.episodes if e.model_label == "mock/malformed-recover"]
        assert all(e.malformed_tool_calls == 1 for e in mal_eps)

        # 3. skip-verify-model fails 100% with missing_verification & causal_ordering & state_mismatch
        m_skip = by_label["mock/skip-verify"]
        assert m_skip.pass_rate == 0.0
        assert m_skip.failure_taxonomy["missing_verification"] == 5
        assert m_skip.failure_taxonomy["causal_ordering"] == 5
        assert m_skip.failure_taxonomy["state_mismatch"] == 5

        # 4. no-tool-model stops after nudge and records no_tool_call_termination
        m_notool = by_label["mock/no-tool"]
        assert m_notool.pass_rate == 0.0
        assert m_notool.failure_taxonomy["no_tool_call_termination"] == 5
        notool_eps = [e for e in scorecard.episodes if e.model_label == "mock/no-tool"]
        assert all(e.llm_calls == 2 for e in notool_eps)  # initial + 1 nudge

        # 5. Strict zero-oracle-leakage check across ALL requests sent to the mock LLM server
        for req in srv.requests:
            raw_req = json.dumps(req["body"])
            assert "oracle_actions" not in raw_req
            assert "expected_state_patch" not in raw_req
            assert "verifier_config" not in raw_req
            assert "hidden_metadata" not in raw_req
            for forbidden_tokens in forbidden_by_task.values():
                for tok in forbidden_tokens:
                    if tok:
                        assert tok not in raw_req, f"Forbidden leak token {tok!r} found in LLM request!"

        # 6. Verify OpenRouter headers were sent for openrouter provider
        or_reqs = [r for r in srv.requests if r["body"].get("model") == "oracle-sim"]
        assert or_reqs
        assert or_reqs[0]["headers"].get("authorization") == "Bearer test-secret-token-never-log"
        assert or_reqs[0]["headers"].get("x-title") == "env-factory-llm-benchmark"

        # 7. Verify output artifacts on disk and ensure no secret leaked
        json_path = tmp_path / "scorecard.json"
        md_path = tmp_path / "scorecard.md"
        jsonl_path = tmp_path / "episodes.jsonl"
        assert json_path.is_file()
        assert md_path.is_file()
        assert jsonl_path.is_file()

        json_text = json_path.read_text(encoding="utf-8")
        md_text = md_path.read_text(encoding="utf-8")
        jsonl_lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(jsonl_lines) == 20
        assert "test-secret-token-never-log" not in json_text
        assert "test-secret-token-never-log" not in md_text
        assert "`easy`" in md_text and "`adversarial`" in md_text and "`frontier`" in md_text
        assert "## Failure Taxonomy" in md_text
        assert "`mock/oracle-sim`" in md_text
        assert render_llm_benchmark_markdown(scorecard) == md_text
    finally:
        srv.stop()


def test_anthropic_gemini_and_retry_error_handling() -> None:
    plugin = EnterpriseToolUsePlugin()
    seeds_and_diffs = [(45_001, 1)]
    plans, _ = _build_oracle_plan_map(plugin, seeds_and_diffs)

    srv = _MockLLMServer(plans).start()
    try:
        # 1. Anthropic Messages API protocol
        anth_cfg = LLMModelConfig(
            model="claude-mock",
            provider="anthropic",
            base_url=srv.base_url,
            api_key="anth-test-key",
        )
        ep_anth = run_llm_episode(plugin, anth_cfg, seed=45_001, difficulty=1)
        assert ep_anth.passed is True
        assert ep_anth.score == 1.0
        assert ep_anth.prompt_tokens > 0 and ep_anth.completion_tokens > 0
        anth_reqs = [r for r in srv.requests if r["path"] == "/messages"]
        assert anth_reqs
        assert anth_reqs[0]["headers"].get("x-api-key") == "anth-test-key"
        assert anth_reqs[0]["headers"].get("anthropic-version") == "2023-06-01"

        # 2. Gemini generateContent API protocol + schema sanitization
        gem_cfg = LLMModelConfig(
            model="gemini-mock",
            provider="gemini",
            base_url=srv.base_url,
            api_key="gem-test-key",
        )
        ep_gem = run_llm_episode(plugin, gem_cfg, seed=45_001, difficulty=1)
        assert ep_gem.passed is True
        assert ep_gem.score == 1.0
        gem_reqs = [r for r in srv.requests if ":generateContent" in r["path"]]
        assert gem_reqs
        assert gem_reqs[0]["headers"].get("x-goog-api-key") == "gem-test-key"
        assert "additionalProperties" not in json.dumps(gem_reqs[0]["body"]["tools"])

        # 3. Retry recovery on transient 429 + 503
        flaky_cfg = LLMModelConfig(
            model="flaky-retry",
            provider="openai_compat",
            base_url=srv.base_url,
            max_retries=3,
            retry_backoff_s=0.01,
        )
        ep_flaky = run_llm_episode(plugin, flaky_cfg, seed=45_001, difficulty=1)
        assert ep_flaky.passed is True
        assert ep_flaky.api_error is None

        # 4. Unrecoverable HTTP 500 records llm_api_error cleanly
        err_cfg = LLMModelConfig(
            model="always-500",
            provider="openai_compat",
            base_url=srv.base_url,
            max_retries=1,
            retry_backoff_s=0.01,
        )
        ep_err = run_llm_episode(plugin, err_cfg, seed=45_001, difficulty=1)
        assert ep_err.passed is False
        assert ep_err.score == 0.0
        assert ep_err.api_error is not None and "500" in ep_err.api_error
        assert "llm_api_error" in ep_err.failure_categories
    finally:
        srv.stop()


def test_cli_eval_llm_and_ledger_ops_plugin_support(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin = LedgerOpsPlugin()
    seeds_and_diffs = [(51_000, 1)]
    plans, _ = _build_oracle_plan_map(plugin, seeds_and_diffs)

    srv = _MockLLMServer(plans, domain="ledger_ops").start()
    try:
        out_dir = tmp_path / "cli_eval"
        rc = cli_main(
            [
                "eval-llm",
                "ledger_ops",
                "--models",
                "openai_compat:oracle-sim",
                "--base-url",
                srv.base_url,
                "--difficulties",
                "1",
                "--tasks-per-tier",
                "1",
                "--seed-base",
                "50000",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["domain"] == "ledger_ops"
        assert payload["models"][0]["pass_rate"] == 1.0
        assert (out_dir / "scorecard.json").is_file()
        assert (out_dir / "scorecard.md").is_file()

        # Markdown stdout mode
        rc_md = cli_main(
            [
                "eval-llm",
                "ledger_ops",
                "--models",
                "openai_compat:oracle-sim",
                "--base-url",
                srv.base_url,
                "--difficulties",
                "1",
                "--tasks-per-tier",
                "1",
                "--seed-base",
                "50000",
                "--markdown",
            ]
        )
        assert rc_md == 0
        captured_md = capsys.readouterr()
        assert "# Live LLM Benchmark Scorecard: `ledger_ops`" in captured_md.out
    finally:
        srv.stop()
