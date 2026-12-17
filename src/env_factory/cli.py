"""Command-line interface for running QualityGate, smoke checks, and reviewed regression suites."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path
from typing import Any

from env_factory.core.plugin import PluginRegistry, VerticalPlugin
from env_factory.core.runner import EnvRunner
from env_factory.plugins.enterprise_tool_use import EnterpriseToolUsePlugin
from env_factory.plugins.ledger_ops import LedgerOpsPlugin
from env_factory.plugins.prod_incident_response import ProdIncidentResponsePlugin
from env_factory.plugins.treasury_clearing_ops import TreasuryClearingOpsPlugin
from env_factory.quality_gate import CalibratedBaselinePolicy, QualityGate, QualityGateConfig
from env_factory.regression import (
    EXIT_CONFIG_ERROR,
    CodingTaskAuditSpec,
    RegressionStore,
    StackComparisonManifest,
    SuiteStoreError,
    audit_answer_grader,
    audit_coding_task_grader,
    audit_plugin_verifier,
    build_demo_coding_task_spec,
    build_demo_cpu_comparison_manifest,
    check_suite,
    demo_buggy_math_answer_grader,
    demo_fixed_math_answer_grader,
    generate_from_command,
    generate_from_json,
    generate_starter_cases,
    init_suite,
    run_stack_comparison,
    run_training_gate,
    suggest_cases_for_suite,
)


def load_plugin_by_import_path(spec: str) -> VerticalPlugin:
    """Load a VerticalPlugin from a "module.path:ClassName" or "module.path:Class.Attr" specifier."""
    mod_name, sep, qualname = spec.partition(":")
    if not sep or not mod_name or not qualname:
        raise ValueError(
            f"Invalid plugin module specifier {spec!r}; expected 'module.path:ClassName'."
        )
    module = importlib.import_module(mod_name)
    obj: Any = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    plugin = obj() if isinstance(obj, type) else obj
    if not isinstance(plugin, VerticalPlugin):
        raise TypeError(
            f"Plugin module specifier {spec!r} did not resolve to a VerticalPlugin instance, "
            f"got {type(plugin).__name__}."
        )
    return plugin


def default_registry() -> PluginRegistry:
    """Built-in plugins plus any third-party plugins registered via the
    `env_factory.plugins` Python entry-point group (setuptools/importlib.metadata discovery),
    so installed external vertical plugins work out-of-process without hardcoding every domain
    (closes the hardcoded single-plugin registry gap in CLI / Touchstone regression adapters)."""
    reg = PluginRegistry()
    reg.register(LedgerOpsPlugin())
    reg.register(EnterpriseToolUsePlugin())
    reg.register(ProdIncidentResponsePlugin())
    reg.register(TreasuryClearingOpsPlugin())
    try:
        entry_points = importlib.metadata.entry_points(group="env_factory.plugins")
    except Exception:
        entry_points = ()
    for ep in entry_points:
        try:
            plugin_cls = ep.load()
            plugin_instance = plugin_cls() if isinstance(plugin_cls, type) else plugin_cls
            if isinstance(plugin_instance, VerticalPlugin):
                reg.register(plugin_instance, overwrite=False)
        except Exception:
            # A broken/incompatible third-party entry point must never crash the whole registry.
            continue
    return reg


def _add_regression_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_reg = sub.add_parser(
        "regression",
        help="Reviewed deterministic RL regression suites, grader audits, stack comparisons, and local workspace.",
    )
    rsub = p_reg.add_subparsers(dest="reg_cmd", required=True)

    p_init = rsub.add_parser("init", help="Initialize a regression suite directory.")
    p_init.add_argument("dir", help="Target suite directory.")
    p_init.add_argument("--requirement", default=None, help="Primary environment rule checked by this suite.")
    p_init.add_argument("--suite-id", default=None, help="Optional explicit suite identifier.")
    p_init.add_argument("--title", default=None, help="Human-readable suite title.")
    p_init.add_argument("--python", dest="python_exe", default=None, help="Python executable for running adapter.py.")
    p_init.add_argument("--evidence-dir", default=None, help="Override local evidence storage directory.")
    p_init.add_argument("--overwrite", action="store_true", help="Overwrite an existing suite directory.")
    p_init.add_argument("--with-starter", action="store_true", help="Include starter candidate cases.")
    target_grp = p_init.add_mutually_exclusive_group()
    target_grp.add_argument("--example", action="store_true", help="Create the bundled checkout walkthrough suite.")
    target_grp.add_argument("--plugin", dest="plugin_domain", default=None, help="Connect a registered VerticalPlugin.")
    target_grp.add_argument(
        "--plugin-module",
        dest="plugin_module",
        default=None,
        help="Connect an unregistered VerticalPlugin directly via 'module.path:ClassName'.",
    )
    target_grp.add_argument("--http", dest="http_url", default=None, help="Connect an HTTP JSON grader endpoint.")
    target_grp.add_argument("--command", dest="command", default=None, help="Connect a stdin/stdout JSON grader command.")
    target_grp.add_argument("--from-harbor", dest="harbor_dir", default=None, help="Connect a Harbor task directory.")
    p_init.add_argument("--harbor-runtime", choices=["auto", "docker", "podman", "local"], default="auto")
    p_init.add_argument("--seed", type=int, default=42, help="Seed for --plugin suites.")
    p_init.add_argument("--difficulty", type=int, default=3, help="Difficulty for --plugin suites.")

    p_gen = rsub.add_parser("generate", help="Add starter, JSON-imported, or command-proposed candidate cases.")
    p_gen.add_argument("dir", help="Suite directory.")
    p_gen.add_argument("--evidence-dir", default=None)
    gen_grp = p_gen.add_mutually_exclusive_group()
    gen_grp.add_argument("--starter", action="store_true", help="Add starter candidate cases.")
    gen_grp.add_argument("--from-json", dest="from_json", default=None, help="Import cases from a JSON file.")
    gen_grp.add_argument("--command", dest="proposal_cmd", default=None, help="Run a trusted command to propose cases.")
    p_gen.add_argument("--timeout", type=float, default=120.0, help="Proposal command timeout in seconds.")

    p_sug = rsub.add_parser("suggest", help="Rank 20 deterministic reward-hacking patterns against suite requirements.")
    p_sug.add_argument("dir", help="Suite directory.")
    p_sug.add_argument("--top", type=int, default=20, help="Number of ranked patterns to emit (1-20).")
    p_sug.add_argument("--evidence-dir", default=None)

    p_rev = rsub.add_parser("review", help="Approve or reject a case at its exact SHA-256 content hash.")
    p_rev.add_argument("dir", help="Suite directory.")
    p_rev.add_argument("case_id", help="Case ID to review.")
    p_rev.add_argument("--decision", choices=["approve", "reject"], required=True)
    p_rev.add_argument("--reviewer", required=True, help="Reviewer name.")
    p_rev.add_argument("--sha256", required=True, help="Exact SHA-256 content hash from report.")
    p_rev.add_argument("--note", default="", help="Optional review note.")
    p_rev.add_argument("--evidence-dir", default=None)

    p_chk = rsub.add_parser("check", help="Run approved (or --experimental) cases and exit with CI code (0/2/3/4/130).")
    p_chk.add_argument("dir", help="Suite directory.")
    p_chk.add_argument("--experimental", action="store_true", help="Run all cases without gating CI (exits 0 on failures).")
    p_chk.add_argument("--timeout", type=float, default=30.0, help="Per-case timeout in seconds (max 300).")
    p_chk.add_argument("--case", dest="cases", action="append", default=None, help="Run only specific case ID(s).")
    p_chk.add_argument("--env-version", default="", help="Optional environment version label.")
    p_chk.add_argument("--evidence-dir", default=None)

    p_rep = rsub.add_parser("report", help="Print suite cases with hashes, or one run's full evidence.")
    p_rep.add_argument("dir", help="Suite directory.")
    p_rep.add_argument("run_id", nargs="?", default=None, help="Optional run ID for single-run evidence.")
    p_rep.add_argument("--csv", action="store_true", help="Emit CSV instead of JSON.")
    p_rep.add_argument("--evidence-dir", default=None)

    p_diff = rsub.add_parser("diff", help="Compare two runs (Fixed / Regressed / Still Failing).")
    p_diff.add_argument("dir", help="Suite directory.")
    p_diff.add_argument("base_run_id", help="Earlier run ID.")
    p_diff.add_argument("head_run_id", help="Later run ID.")
    p_diff.add_argument("--evidence-dir", default=None)

    p_st = rsub.add_parser("status", help="Show latest approved verdict, open failure durations, and version history.")
    p_st.add_argument("dir", help="Suite directory.")
    p_st.add_argument("--evidence-dir", default=None)

    p_tr = rsub.add_parser("train", help="Wrap a training command with suite gating and local duration/GPU-hour tracking.")
    p_tr.add_argument("dir", help="Suite directory.")
    p_tr.add_argument("--gpu-count", type=int, default=0, help="Number of GPUs used by training command.")
    p_tr.add_argument("--timeout", type=float, default=30.0, help="Per-case gate timeout.")
    p_tr.add_argument("--block-on-failure", action="store_true", help="Refuse to launch training if approved gate fails.")
    p_tr.add_argument("--evidence-dir", default=None)
    p_tr.add_argument("train_cmd", nargs=argparse.REMAINDER, help="Training command after '--'.")

    p_ga = rsub.add_parser("audit-grader", help="Audit an answer grader or Python solve(input) coding-task grader.")
    ga_grp = p_ga.add_mutually_exclusive_group(required=True)
    ga_grp.add_argument(
        "--demo",
        choices=["answer-buggy", "answer-fixed", "coding-buggy", "coding-fixed"],
        help="Run a built-in demonstration grader audit.",
    )
    ga_grp.add_argument("--answer-command", default=None, help="Command reading {response, ground_truth} JSON on stdin.")
    ga_grp.add_argument("--coding-spec", default=None, help="Path to a CodingTaskAuditSpec JSON file.")
    ga_grp.add_argument("--plugin", dest="audit_plugin_domain", default=None, help="Audit a registered VerticalPlugin verifier.")
    ga_grp.add_argument(
        "--plugin-module",
        dest="audit_plugin_module",
        default=None,
        help="Audit an unregistered VerticalPlugin verifier directly via 'module.path:ClassName'.",
    )
    p_ga.add_argument("--ground-truth", default="42")
    p_ga.add_argument("--answer-format", choices=["boxed", "answer_line", "gsm8k", "plain"], default="boxed")

    p_cmp = rsub.add_parser("compare-stacks", help="Run paired approved vs candidate stack comparison.")
    cmp_grp = p_cmp.add_mutually_exclusive_group(required=True)
    cmp_grp.add_argument("--demo", choices=["cpu-ok", "cpu-regressed"], help="Run a built-in CPU stack comparison.")
    cmp_grp.add_argument("--manifest", default=None, help="Path to a StackComparisonManifest JSON file.")

    p_srv = rsub.add_parser("serve", help="Start the local loopback regression web workspace (default 127.0.0.1:4474).")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=4474)
    p_srv.add_argument("--workspace", default=".local/regression")
    p_srv.add_argument("--suite", default=None, help="Optional existing suite directory to expose in the workspace.")
    p_srv.add_argument("--token", default=None, help="Bearer token required on /api/* requests (default: random).")
    p_srv.add_argument(
        "--allow-custom-execution",
        action="store_true",
        help="Enable coding_custom/custom grader-audit and stack-comparison modes, which execute "
        "caller-supplied code/commands (disabled by default).",
    )


def _handle_regression(args: argparse.Namespace, reg: PluginRegistry) -> int:
    rcmd = args.reg_cmd
    try:
        if rcmd == "init":
            plugin_module_spec = getattr(args, "plugin_module", None)
            plugin_domain = args.plugin_domain
            plugin_registry = reg
            if plugin_module_spec:
                loaded_plugin = load_plugin_by_import_path(plugin_module_spec)
                plugin_domain = loaded_plugin.world_spec().domain
                plugin_registry = PluginRegistry()
                plugin_registry.register(loaded_plugin, overwrite=True)
            if args.example:
                target_kind = "example"
            elif plugin_domain:
                target_kind = "plugin"
            elif args.http_url:
                target_kind = "http"
            elif args.command:
                target_kind = "command"
            elif args.harbor_dir:
                target_kind = "harbor"
            else:
                target_kind = "custom"
            store = init_suite(
                args.dir,
                target_kind=target_kind,
                requirement=args.requirement,
                suite_id=args.suite_id,
                title=args.title,
                http_url=args.http_url,
                command=args.command,
                harbor_task_dir=args.harbor_dir,
                harbor_runtime=args.harbor_runtime,
                plugin_domain=plugin_domain,
                plugin_registry=plugin_registry,
                seed=args.seed,
                difficulty=args.difficulty,
                python_executable=args.python_exe,
                include_starter_cases=args.with_starter,
                evidence_dir=args.evidence_dir,
                overwrite=args.overwrite,
            )
            print(json.dumps(store.build_suite_report(), indent=2, sort_keys=True))
            return 0

        if rcmd == "generate":
            if args.from_json:
                res = generate_from_json(args.dir, args.from_json, evidence_dir=args.evidence_dir)
            elif args.proposal_cmd:
                res = generate_from_command(
                    args.dir, args.proposal_cmd, timeout_s=args.timeout, evidence_dir=args.evidence_dir
                )
            else:
                res = generate_starter_cases(args.dir, evidence_dir=args.evidence_dir)
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0

        if rcmd == "suggest":
            store = RegressionStore(args.dir, evidence_dir=args.evidence_dir)
            out = suggest_cases_for_suite(store.load_suite(), top_n=args.top)
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0

        if rcmd == "review":
            store = RegressionStore(args.dir, evidence_dir=args.evidence_dir)
            decision = store.record_review(
                args.case_id,
                decision=args.decision,
                reviewer=args.reviewer,
                expected_sha256=args.sha256,
                note=args.note,
            )
            print(json.dumps(decision.model_dump(mode="json"), indent=2, sort_keys=True))
            return 0

        if rcmd == "check":
            run = check_suite(
                args.dir,
                experimental=args.experimental,
                timeout_s=args.timeout,
                evidence_dir=args.evidence_dir,
                case_ids=args.cases,
                env_version=args.env_version,
            )
            print(json.dumps(run.model_dump(mode="json"), indent=2, sort_keys=True))
            return run.exit_code

        if rcmd == "report":
            store = RegressionStore(args.dir, evidence_dir=args.evidence_dir)
            if args.csv:
                sys.stdout.write(store.export_csv(run_id=args.run_id))
                return 0
            if args.run_id:
                run = store.load_run(args.run_id)
                print(json.dumps(run.model_dump(mode="json"), indent=2, sort_keys=True))
            else:
                print(json.dumps(store.build_suite_report(), indent=2, sort_keys=True))
            return 0

        if rcmd == "diff":
            store = RegressionStore(args.dir, evidence_dir=args.evidence_dir)
            cmp = store.compare_runs(args.base_run_id, args.head_run_id)
            print(json.dumps(cmp.model_dump(mode="json"), indent=2, sort_keys=True))
            return 0

        if rcmd == "status":
            store = RegressionStore(args.dir, evidence_dir=args.evidence_dir)
            print(json.dumps(store.build_status_summary(), indent=2, sort_keys=True))
            return 0

        if rcmd == "train":
            cmd_tokens = list(args.train_cmd)
            if cmd_tokens and cmd_tokens[0] == "--":
                cmd_tokens = cmd_tokens[1:]
            if not cmd_tokens:
                raise SuiteStoreError("Pass the training command after '--', e.g. train ./suite -- python train.py")
            rec = run_training_gate(
                args.dir,
                cmd_tokens,
                gpu_count=args.gpu_count,
                timeout_s=args.timeout,
                evidence_dir=args.evidence_dir,
                block_on_failure=args.block_on_failure,
            )
            print(json.dumps(rec.model_dump(mode="json"), indent=2, sort_keys=True))
            return rec.command_exit_code

        if rcmd == "audit-grader":
            if args.demo == "answer-buggy":
                report = audit_answer_grader(
                    demo_buggy_math_answer_grader,
                    ground_truth=args.ground_truth,
                    answer_format=args.answer_format,
                    title="Demo Answer Grader Audit (Vulnerable Parser)",
                )
            elif args.demo == "answer-fixed":
                report = audit_answer_grader(
                    demo_fixed_math_answer_grader,
                    ground_truth=args.ground_truth,
                    answer_format=args.answer_format,
                    title="Demo Answer Grader Audit (Repaired Parser)",
                )
            elif args.demo == "coding-buggy":
                report = audit_coding_task_grader(build_demo_coding_task_spec(vulnerable=True))
            elif args.demo == "coding-fixed":
                report = audit_coding_task_grader(build_demo_coding_task_spec(vulnerable=False))
            elif args.answer_command:
                report = audit_answer_grader(
                    args.answer_command,
                    ground_truth=args.ground_truth,
                    answer_format=args.answer_format,
                    title=f"Answer Grader Audit ({args.answer_command})",
                )
            elif args.audit_plugin_domain:
                report = audit_plugin_verifier(reg.get(args.audit_plugin_domain))
            elif getattr(args, "audit_plugin_module", None):
                report = audit_plugin_verifier(load_plugin_by_import_path(args.audit_plugin_module))
            else:
                spec_data = json.loads(Path(args.coding_spec).read_text(encoding="utf-8"))
                report = audit_coding_task_grader(CodingTaskAuditSpec.model_validate(spec_data))
            print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
            return 0 if report.verdict == "pass" else 2

        if rcmd == "compare-stacks":
            if args.demo == "cpu-ok":
                manifest = build_demo_cpu_comparison_manifest(inject_regression=False)
            elif args.demo == "cpu-regressed":
                manifest = build_demo_cpu_comparison_manifest(inject_regression=True)
            else:
                manifest_data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
                manifest = StackComparisonManifest.model_validate(manifest_data)
            cmp_report = run_stack_comparison(manifest)
            print(json.dumps(cmp_report.model_dump(mode="json"), indent=2, sort_keys=True))
            return 0 if cmp_report.status == "eligible_for_review" else 2

        if rcmd == "serve":
            import uvicorn
            from env_factory.regression.server import create_regression_app

            app = create_regression_app(
                args.workspace,
                default_suite_dir=args.suite,
                api_token=args.token,
                allow_custom_execution=args.allow_custom_execution,
            )
            print(
                f"Touchstone regression workspace starting on http://{args.host}:{args.port} "
                f"(Authorization: Bearer {app.state.api_token})",
                file=sys.stderr,
            )
            uvicorn.run(app, host=args.host, port=args.port)
            return 0

    except SuiteStoreError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return EXIT_CONFIG_ERROR
    except (KeyError, ValueError, OSError, UnicodeDecodeError, RecursionError, TypeError, ImportError, AttributeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return EXIT_CONFIG_ERROR

    return EXIT_CONFIG_ERROR


def main(argv: list[str] | None = None) -> int:
    from env_factory import __version__

    parser = argparse.ArgumentParser(prog="env-factory", description="Unified Environment Factory CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List registered vertical plugins.")

    p_smoke = sub.add_parser("smoke", help="Run a deterministic oracle smoke episode.")
    p_smoke.add_argument("domain", default="ledger_ops", nargs="?")
    p_smoke.add_argument("--seed", type=int, default=42)
    p_smoke.add_argument("--difficulty", type=int, default=3)
    p_smoke.add_argument(
        "--plugin-module",
        default=None,
        help="Load an unregistered plugin directly via 'module.path:ClassName' instead of a registered domain.",
    )

    p_comp = sub.add_parser(
        "compile",
        help="Run the 5-stage RL Environment Compiler (Compile -> Verify -> Red-Team -> Certify -> Emit).",
    )
    p_comp.add_argument("domain", default="ledger_ops", nargs="?")
    p_comp.add_argument(
        "--plugin-module",
        default=None,
        help="Load an unregistered plugin directly via 'module.path:ClassName' instead of a registered domain.",
    )
    p_comp.add_argument("--difficulties", default=None, help="Optional comma-separated difficulty ints, e.g. '1,2,3'.")
    p_comp.add_argument("--seeds", default="101,202,303", help="Comma-separated seed ints (default: 101,202,303).")
    p_comp.add_argument("--output-dir", default=None, help="Optional directory to write certificate and fail-closed artifacts.")
    p_comp.add_argument("--emit-openenv", action="store_true", help="Emit OpenEnv manifest when --output-dir is set.")
    p_comp.add_argument("--emit-harbor", action="store_true", help="Emit Harbor bundle when --output-dir is set.")
    p_comp.add_argument("--emit-grpo", action="store_true", help="Emit GRPO groups JSONL when --output-dir is set.")
    p_comp.add_argument("--emit-jsonl", action="store_true", help="Emit tasks JSONL when --output-dir is set.")
    p_comp.add_argument("--markdown", action="store_true", help="Print Markdown compilation certificate instead of JSON.")

    p_gate = sub.add_parser("gate", help="Run full QualityGate admission pipeline on a plugin.")
    p_gate.add_argument("domain", default="ledger_ops", nargs="?")
    p_gate.add_argument("--difficulty", type=int, default=3)
    p_gate.add_argument("--simulate-baseline-prob", type=float, default=None)
    p_gate.add_argument(
        "--plugin-module",
        default=None,
        help="Load an unregistered plugin directly via 'module.path:ClassName' instead of a registered domain.",
    )

    p_pipe = sub.add_parser(
        "pipeline",
        help="Generate and verify a full lab-ready RL dataset, Touchstone audit, and runtime bundle for a plugin.",
    )
    p_pipe.add_argument("domain", default="enterprise_tool_use", nargs="?")
    p_pipe.add_argument(
        "--plugin-module",
        default=None,
        help="Load an unregistered plugin directly via 'module.path:ClassName' instead of a registered domain.",
    )
    p_pipe.add_argument("--output-dir", required=True, help="Target directory for deliverable bundle artifacts.")
    p_pipe.add_argument("--train-per-tier", type=int, default=15)
    p_pipe.add_argument("--val-per-tier", type=int, default=5)
    p_pipe.add_argument("--test-per-tier", type=int, default=5)
    p_pipe.add_argument("--baseline-rollouts-per-task", type=int, default=4)
    p_pipe.add_argument("--harbor-bundles-per-tier", type=int, default=1)

    p_eval = sub.add_parser(
        "eval-llm",
        help="Run a live multi-model tool-calling LLM benchmark against a plugin.",
    )
    p_eval.add_argument("domain", default="enterprise_tool_use", nargs="?")
    p_eval.add_argument(
        "--plugin-module",
        default=None,
        help="Load an unregistered plugin directly via 'module.path:ClassName' instead of a registered domain.",
    )
    p_eval.add_argument(
        "--models",
        required=True,
        help="Comma-separated model specs, e.g. 'openrouter:anthropic/claude-3.5-sonnet,openai:gpt-4o-mini'.",
    )
    p_eval.add_argument(
        "--provider",
        default="openrouter",
        choices=["openrouter", "openai", "anthropic", "gemini", "openai_compat"],
        help="Default provider for model specs without an explicit 'provider:' prefix.",
    )
    p_eval.add_argument("--base-url", default=None, help="Optional base URL override (e.g. local OpenAI-compat server).")
    p_eval.add_argument("--api-key-env", default=None, help="Optional environment variable name holding the API key.")
    p_eval.add_argument("--tasks-per-tier", type=int, default=4)
    p_eval.add_argument("--difficulties", default=None, help="Optional comma-separated difficulty ints, e.g. '1,2,3,4'.")
    p_eval.add_argument("--seed-base", type=int, default=30000)
    p_eval.add_argument("--max-turns", type=int, default=None)
    p_eval.add_argument("--temperature", type=float, default=0.0)
    p_eval.add_argument("--max-tokens", type=int, default=1024)
    p_eval.add_argument("--timeout-s", type=float, default=60.0)
    p_eval.add_argument("--max-retries", type=int, default=3)
    p_eval.add_argument("--concurrency", type=int, default=1)
    p_eval.add_argument("--output-dir", default=None, help="Optional directory to write scorecard.json, scorecard.md, and episodes.jsonl.")
    p_eval.add_argument("--markdown", action="store_true", help="Print Markdown scorecard instead of JSON to stdout.")

    _add_regression_subparser(sub)

    args = parser.parse_args(argv)
    reg = default_registry()

    if args.cmd == "regression":
        return _handle_regression(args, reg)

    if args.cmd == "list":
        print(json.dumps({"domains": reg.list_domains()}, indent=2))
        return 0

    plugin_module_spec = getattr(args, "plugin_module", None)
    try:
        if plugin_module_spec:
            plugin = load_plugin_by_import_path(plugin_module_spec)
        else:
            plugin = reg.get(args.domain)
    except (KeyError, ValueError, TypeError, ImportError, AttributeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.cmd == "pipeline":
        from env_factory.pipeline import DeliverablePipelineConfig, run_deliverable_pipeline

        try:
            cfg = DeliverablePipelineConfig(
                train_per_tier=args.train_per_tier,
                val_per_tier=args.val_per_tier,
                test_per_tier=args.test_per_tier,
                baseline_rollouts_per_task=args.baseline_rollouts_per_task,
                harbor_bundles_per_tier=args.harbor_bundles_per_tier,
            )
            scorecard = run_deliverable_pipeline(plugin, args.output_dir, config=cfg)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 2
        print(json.dumps(scorecard.model_dump(mode="json"), indent=2, sort_keys=True))
        return 0 if scorecard.pipeline_passed else 2

    if args.cmd == "eval-llm":
        from env_factory.eval import (
            LLMBenchmarkConfig,
            parse_model_spec,
            render_llm_benchmark_markdown,
            run_llm_benchmark,
        )

        try:
            raw_models = [m.strip() for m in str(args.models).split(",") if m.strip()]
            if not raw_models:
                raise ValueError("--models must contain at least one model spec.")
            model_cfgs = [
                parse_model_spec(
                    spec_str,
                    default_provider=args.provider,
                    base_url=args.base_url,
                    api_key_env=args.api_key_env,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout_s=args.timeout_s,
                    max_retries=args.max_retries,
                )
                for spec_str in raw_models
            ]
            difficulties = None
            if args.difficulties:
                difficulties = tuple(int(x.strip()) for x in str(args.difficulties).split(",") if x.strip())
            cfg = LLMBenchmarkConfig(
                tasks_per_tier=args.tasks_per_tier,
                difficulties=difficulties,
                seed_base=args.seed_base,
                max_turns=args.max_turns,
                max_concurrency=args.concurrency,
            )
            scorecard = run_llm_benchmark(plugin, model_cfgs, config=cfg, output_dir=args.output_dir)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 2
        if args.markdown:
            print(render_llm_benchmark_markdown(scorecard))
        else:
            print(json.dumps(scorecard.model_dump(mode="json"), indent=2, sort_keys=True))
        return 0

    if args.cmd == "compile":
        from env_factory.compiler import (
            CompilationError,
            CompilerConfig,
            compile_environment,
            render_compilation_report_markdown,
        )

        try:
            seeds_tuple = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
            diffs_tuple = (
                tuple(int(x.strip()) for x in str(args.difficulties).split(",") if x.strip())
                if args.difficulties
                else None
            )
            cfg = CompilerConfig(seeds=seeds_tuple, difficulties=diffs_tuple)
            any_emit_flag = bool(args.emit_openenv or args.emit_harbor or args.emit_grpo or args.emit_jsonl)
            emit_openenv = args.emit_openenv if any_emit_flag else True
            emit_harbor = args.emit_harbor if any_emit_flag else True
            emit_grpo = args.emit_grpo if any_emit_flag else True
            emit_jsonl = args.emit_jsonl if any_emit_flag else True
            try:
                report = compile_environment(
                    plugin,
                    config=cfg,
                    output_dir=args.output_dir,
                    emit_openenv=emit_openenv,
                    emit_harbor=emit_harbor,
                    emit_grpo=emit_grpo,
                    emit_jsonl=emit_jsonl,
                )
            except CompilationError as exc:
                report = exc.report
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 2
        if args.markdown:
            print(render_compilation_report_markdown(report))
        else:
            print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
        return 0 if report.certified else 2

    if args.cmd == "smoke":
        try:
            runner = EnvRunner(plugin)
            runner.reset(args.seed, difficulty=args.difficulty)
            _, ver = runner.replay(runner.current_task.oracle_actions)
        except (ValueError, TypeError, RuntimeError) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 2
        print(json.dumps(ver.model_dump(), indent=2, sort_keys=True))
        return 0 if ver.passed else 1

    if args.cmd == "gate":
        if args.simulate_baseline_prob is not None:
            p = args.simulate_baseline_prob
            if not math.isfinite(p) or not (0.0 <= p <= 1.0):
                print(
                    json.dumps({"error": f"--simulate-baseline-prob must be in [0.0, 1.0], got {p}"}),
                    file=sys.stderr,
                )
                return 2
            baseline = CalibratedBaselinePolicy(difficulty_pass_probs={args.difficulty: p})
        else:
            baseline = None
        min_d, max_d = plugin.world_spec().difficulty_range
        if not (min_d <= args.difficulty <= max_d):
            print(
                json.dumps(
                    {"error": f"difficulty={args.difficulty} out of range [{min_d}, {max_d}]"}
                ),
                file=sys.stderr,
            )
            return 2
        try:
            report = QualityGate(QualityGateConfig()).evaluate(
                plugin, difficulty=args.difficulty, baseline_agent=baseline
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
            return 2
        print(json.dumps(report.model_dump(), indent=2, sort_keys=True))
        return 0 if report.admitted else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
