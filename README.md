# Unified Environment Factory (Base)

Domain-agnostic synthetic RL environment factory built for fast, modular vertical plugins with deterministic verification, automated quality gating, and native compatibility with open-source RL trainers and agent standards.

## Quickstart

```bash
.venv/bin/pytest -v
.venv/bin/python -m env_factory list
.venv/bin/python -m env_factory smoke ledger_ops --seed 42 --difficulty 3
.venv/bin/python -m env_factory gate ledger_ops --difficulty 3 --simulate-baseline-prob 0.25
```

## Architecture Overview

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full open-source framework selection, paper primitive mapping, and Day 3-4 (`enterprise_tool_use`) + Day 5 (`infra_sre`) plugin integration specs.

## Core Modules

- `src/env_factory/core/`: `WorldSpec`, `ToolSpec`, `PolicySpec`, `TaskSpec`, `StateStore` + canonical SHA-256 hashing & deep `StateDiff`, `VerticalPlugin` ABC + `PluginRegistry`, and `EnvRunner` (`reset(seed)`, `step(action)`, `verify()`, `snapshot()`, `restore()`, `replay()`).
- `src/env_factory/verifier/`: `CompositeVerifier`, built-in deterministic checks (`StateDiffCheck`, `NoUnintendedMutationCheck`, `StatePredicateCheck`, `ActionTraceCheck`, `PolicyAssertion`, `StepBudgetCheck`), and AST `static_audit` anti-reward-hacking scanner.
- `src/env_factory/quality_gate/`: `QualityGate` pipeline (AST static audit, EvoEnv L1-L5 determinism & variation checks, Harbor-style multi-run oracle solvability & verifier idempotency, information-barrier leak check, anti-reward-hacking probe suite, and SETA-Evol unbiased `pass@k` difficulty calibration targeting the 10-40% RL sweet spot).
- `src/env_factory/adapters/`: Native adapters for Farama Gymnasium, Model Context Protocol (`mcp.types.Tool` / `CallToolResult`), OpenEnv FastAPI HTTP/MCP server, SkyRL (`BaseTextEnv`), Prime Intellect Verifiers (Taskset + Rubric), veRL / TRL GRPO group batch export, and Harbor / Terminal-Bench task bundles.
- `src/env_factory/plugins/ledger_ops/`: Reference smoke vertical plugin proving the full loop end to end.
