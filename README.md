# Unified Environment Factory (Base)

Domain-agnostic synthetic RL environment factory built for fast, modular vertical plugins with deterministic verification, reviewed regression suites, grader auditing, automated quality gating, and native compatibility with open-source RL trainers and agent standards.

## Installation

Install the core package (minimal dependencies: `pydantic`, `jsonschema`, `cloudpickle`):

```bash
# From PyPI (once published)
pip install env-factory

# With optional adapters (Gymnasium, MCP, FastAPI/HTTP, WebSockets, local workspace)
pip install "env-factory[adapters]"

# With OpenEnv native runtime + Gradio web UI
pip install "env-factory[openenv]"

# Everything (adapters + openenv + dev tools)
pip install "env-factory[all]"
```

Install directly from a GitHub Release wheel (no git checkout required):

```bash
pip install "https://github.com/<owner>/<repo>/releases/download/v0.1.0/env_factory-0.1.0-py3-none-any.whl"
```

For local development from a git checkout:

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,openenv,adapters]"
```

See [docs/RELEASING.md](docs/RELEASING.md) for building wheels/sdists, cutting GitHub Releases, and configuring PyPI Trusted Publishing (OIDC).

## Quickstart

```bash
.venv/bin/pytest -v
.venv/bin/python -m env_factory list
.venv/bin/python -m env_factory smoke enterprise_tool_use --seed 42 --difficulty 3
.venv/bin/python -m env_factory gate enterprise_tool_use --difficulty 2
.venv/bin/python -m env_factory pipeline enterprise_tool_use --output-dir ./deliverables/enterprise_tool_use
```

### Reviewed Regression Suites, Grader Audits & Local Workspace

```bash
# 1. Starter checkout walkthrough (planted reward-hacking bug -> review -> fail -> fix -> Fixed)
.venv/bin/python -m env_factory regression init ./suite --example --with-starter
.venv/bin/python -m env_factory regression report ./suite
.venv/bin/python -m env_factory regression review ./suite forged-success --decision approve --reviewer "Your Name" --sha256 <sha>
.venv/bin/python -m env_factory regression check ./suite          # CI exit codes: 0 pass, 2 fail, 3 inconclusive, 4 config/lock

# 2. Connect a VerticalPlugin, HTTP grader, Command grader, or Harbor task bundle
.venv/bin/python -m env_factory regression init ./ledger-suite --plugin ledger_ops
.venv/bin/python -m env_factory regression init ./http-suite --requirement "Paid order required" --http http://127.0.0.1:8080/evaluate
.venv/bin/python -m env_factory regression init ./cmd-suite --requirement "Paid order required" --command "python grade.py"
.venv/bin/python -m env_factory regression init ./harbor-suite --from-harbor ./tasks/my-task

# 3. Deterministic 20-pattern reward-hacking suggester, grader audits, stack comparisons & local UI
.venv/bin/python -m env_factory regression suggest ./suite
.venv/bin/python -m env_factory regression audit-grader --plugin enterprise_tool_use
.venv/bin/python -m env_factory regression audit-grader --demo answer-buggy
.venv/bin/python -m env_factory regression audit-grader --demo coding-buggy
.venv/bin/python -m env_factory regression compare-stacks --demo cpu-ok
.venv/bin/python -m env_factory regression serve --port 4474      # opens local workspace at http://127.0.0.1:4474/tests
```

## Architecture Overview

See [ARCHITECTURE.md](ARCHITECTURE.md) for the open-source framework selection and paper primitive mapping, and [docs/VERTICAL_PLUGIN_ONBOARDING.md](docs/VERTICAL_PLUGIN_ONBOARDING.md) for the plug-and-play vertical plugin onboarding contract.

## Core Modules

- `src/env_factory/core/`: `WorldSpec`, `ToolSpec`, `PolicySpec`, `TaskSpec`, `StateStore` + canonical SHA-256 hashing & deep `StateDiff`, `VerticalPlugin` ABC + `PluginRegistry`, `SandboxedEnvRunner`, and `EnvRunner` (`reset(seed)`, `step(action)`, `verify()`, `snapshot()`, `restore()`, `replay()`).
- `src/env_factory/verifier/`: `CompositeVerifier`, built-in deterministic checks (`StateDiffCheck`, `NoUnintendedMutationCheck`, `StatePredicateCheck`, `ActionTraceCheck`, `PolicyAssertion`, `StepBudgetCheck`), and AST `static_audit` anti-reward-hacking scanner.
- `src/env_factory/quality_gate/`: `QualityGate` pipeline (AST static audit, EvoEnv L1-L5 determinism & variation checks, Harbor-style multi-run oracle solvability & verifier idempotency, information-barrier leak check, anti-reward-hacking probe suite, and SETA-Evol unbiased `pass@k` difficulty calibration targeting the 10-40% RL sweet spot).
- `src/env_factory/regression/`: Reviewed deterministic regression suites (SHA-256 hash-bound approvals, zero-`eval` declarative assertions, fresh per-case subprocess execution on frozen adapter copies, CI exit codes `0/2/3/4/130`, 20-pattern reward-hacking suggester, native `VerticalPlugin`/HTTP/Command/Harbor connectors, answer & `solve(input)` coding-task grader audits, paired stack comparisons, training-gate accounting, and local FastAPI loopback workspace at `/status`, `/tests`, `/graders`, `/comparisons`).
- `src/env_factory/adapters/`: Native adapters for Farama Gymnasium, Model Context Protocol (`mcp.types.Tool` / `CallToolResult`), OpenEnv FastAPI HTTP/MCP server, SkyRL (`BaseTextEnv`), Prime Intellect Verifiers (Taskset + Rubric), veRL / TRL GRPO group batch export, and Harbor / Terminal-Bench task bundles.
- `src/env_factory/pipeline/`: End-to-end `run_deliverable_pipeline()` turning any `VerticalPlugin` into split-isolated `train/val/test` JSONL datasets, SFT/DPO/GRPO trajectories, Touchstone SHA-256 regression locks + grader audits, and verified OpenEnv/MCP/Gymnasium/Verifiers/Harbor bundles.
- `src/env_factory/plugins/enterprise_tool_use/`: Production multi-app enterprise tool-use vertical covering CRM/Support Tickets, Billing/Orders/Refunds, IAM/RBAC Approvals & Escalations, and Slack/Email Comms across `easy`, `medium`, `hard`, and `adversarial` tiers.
- `src/env_factory/plugins/ledger_ops/`: Reference smoke vertical plugin proving the minimal 5-hook contract.
