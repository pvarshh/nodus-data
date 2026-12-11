"""Command-line interface for running QualityGate and smoke checks on registered plugins."""

from __future__ import annotations

import argparse
import json
import math
import sys

from env_factory.core.plugin import PluginRegistry
from env_factory.core.runner import EnvRunner
from env_factory.plugins.ledger_ops import LedgerOpsPlugin
from env_factory.quality_gate import CalibratedBaselinePolicy, QualityGate, QualityGateConfig


def default_registry() -> PluginRegistry:
    reg = PluginRegistry()
    reg.register(LedgerOpsPlugin())
    return reg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="env-factory", description="Unified Environment Factory CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List registered vertical plugins.")

    p_smoke = sub.add_parser("smoke", help="Run a deterministic oracle smoke episode.")
    p_smoke.add_argument("domain", default="ledger_ops", nargs="?")
    p_smoke.add_argument("--seed", type=int, default=42)
    p_smoke.add_argument("--difficulty", type=int, default=3)

    p_gate = sub.add_parser("gate", help="Run full QualityGate admission pipeline on a plugin.")
    p_gate.add_argument("domain", default="ledger_ops", nargs="?")
    p_gate.add_argument("--difficulty", type=int, default=3)
    p_gate.add_argument("--simulate-baseline-prob", type=float, default=None)

    args = parser.parse_args(argv)
    reg = default_registry()

    if args.cmd == "list":
        print(json.dumps({"domains": reg.list_domains()}, indent=2))
        return 0

    try:
        plugin = reg.get(args.domain)
    except KeyError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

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
