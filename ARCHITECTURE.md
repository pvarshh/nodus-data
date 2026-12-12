# Unified Environment Factory (Base) — Architecture & Stack Selection

## 1. Open-Source Stack & Frontier Paper Selection

Rather than reinventing RL execution or trainer protocols, the Base factory composes the strongest open-source interfaces and 2025-2026 paper primitives into one thin, strictly deterministic core:

| Layer | Selected Open-Source Standard / Paper | How Base Uses It |
| --- | --- | --- |
| **Core Stepping & Tool Schema** | **Farama Gymnasium** (`gymnasium.Env`) + **Model Context Protocol** (`mcp.types.Tool`, `CallToolResult`) + **Pydantic v2** + **JSON Schema** | `EnvRunner` enforces JSON Schema tool validation and exposes native `GymnasiumEnvAdapter` and `MCPToolBridge`. |
| **HTTP / Isolated Deployment** | **OpenEnv (Meta / PyTorch)** (`reset`, `step`, `state`, `/mcp`) | `create_openenv_app(plugin)` wraps any `VerticalPlugin` into a deployable FastAPI service with `/reset`, `/step`, `/state`, `/verify`, `/snapshot`, `/restore`, `/mcp/tools`, and `/mcp/call`. |
| **Taskset & Rubric Separation** | **Prime Intellect `verifiers` v1** (`Taskset` + `Rubric`) | `PrimeVerifiersAdapter` exports serializable `TaskData` rows and deterministic rubric reward functions so RL training and evaluation share one source of truth. |
| **Multi-Turn RL Trainers** | **SkyRL (`BaseTextEnv`)**, **veRL (`AgentLoop`)**, **TRL (`GRPOTrainer`)** | `SkyRLTextEnvAdapter` provides text-in/text-out `<tool_call>` stepping; `GRPOBatchExporter` packages rollout groups with mean/std rewards, group-normalized advantages, and zero-variance filtering (`has_grpo_signal`). |
| **Portable Task Bundles** | **Harbor / Terminal-Bench** (`task.toml`, `instruction.md`, `environment/`, `solution/`, `tests/`) | `export_harbor_bundle()` emits self-contained Harbor-format task directories with oracle trajectories and deterministic verification artifacts. |
| **Staged Mechanical Validation** | **EvoEnv (2026)** L1-L5 Validation & Information Barrier | `QualityGate` checks schema/interface validity, seed determinism, cross-seed variation, oracle solvability + replay invariance, verifier idempotency, and zero leakage of hidden tokens into observations. |
| **Anti-Reward-Hacking** | **Reasoning Gym (2025)**, **AutoForge (2025/2026)**, **CodeGym (ICLR 2026)**, Static Anti-Hacking Audit | `CompositeVerifier` requires state/policy verification (blocking trace-only or LLM-judge-only shortcuts) and zeroes scores on hard policy failures. `static_audit` AST-scans verifiers for `subprocess`, `random`, wall-clock, LLM SDKs, and hardcoded returns. `QualityGate` blocks `NoOp`, `RepeatSpam`, `RandomTool`, and plugin-defined adversarial `shortcut_probes`. |
| **Difficulty Calibration** | **SETA / SETA-Evol (2026)** + **Chen et al. Unbiased `pass@k`** | `QualityGate` runs multi-rollout baseline evaluation across seeds, computes unbiased `pass@k`, buckets tasks against the **10-40% GRPO sweet spot**, and emits `ADMIT`, `CALIBRATE_HARDER`, `CALIBRATE_EASIER`, or `REJECT`. |

## 2. Thin Vertical Plugin Contract

Every new domain implements `VerticalPlugin` (5 required methods + 2 optional policy hooks; see [docs/VERTICAL_PLUGIN_ONBOARDING.md](docs/VERTICAL_PLUGIN_ONBOARDING.md)) and registers via `PluginRegistry`:

1. `world_spec() -> WorldSpec`: Declarative domain name, tools (JSON Schema), policies, step cap, and difficulty range.
2. `world_gen() -> WorldGen`: Pure seed-deterministic `generate(seed, difficulty) -> WorldInstance`.
3. `task_gen() -> TaskGen`: Synthesizes `TaskSpec` with natural-language instruction, `expected_state_patch`, deterministic `oracle_actions`, `shortcut_probes`, and `forbidden_leak_tokens`.
4. `backend() -> EnvBackend`: Implements `visible_state(state, task)` (information barrier) and `execute_tool(state, action, task)`.
5. `verifier() -> Verifier`: Composes deterministic `StateDiffCheck`, `NoUnintendedMutationCheck`, `PolicyAssertion`, `ActionTraceCheck`, and `StepBudgetCheck` into `CompositeVerifier`.

## 3. Direct Plug-In Blueprint for Day 3-4 & Day 5

### Day 3-4: Stateful Enterprise Tool-Use Plugin (`enterprise_tool_use`)
- **`WorldSpec`**: Multi-app enterprise workspace (CRM accounts/tickets, Billing/Orders/Refunds, IAM/RBAC approvals, Slack/Email notifications) with typed JSON Schema tools (`crm_get_ticket`, `billing_issue_refund`, `iam_request_override`, `notify_customer`, etc.) and hard business policies (refund cap authorization, customer identity verification, PII redaction, idempotency).
- **`WorldGen`**: Seed-instantiated SQLite/in-memory normalized JSON tables with realistic entity graphs, conflicting policy constraints, and simulated noisy tickets across difficulty 1-5.
- **`TaskGen`**: Procedural multi-hop enterprise tickets (e.g., partial refund + subscription downgrade + manager approval + SLA escalation) paired with exact deterministic oracle tool plans and realistic policy-bypass `shortcut_probes` (e.g., refunding without approval or mutating wrong customer record).
- **`Backend`**: Pure in-memory/SQLite state transition adapter returning partial tool views via `visible_state()`.
- **`Verifier`**: `CompositeVerifier` checking exact final DB row diffs (`StateDiffCheck`), zero collateral customer mutations (`NoUnintendedMutationCheck`), RBAC/policy invariants (`PolicyAssertion`), and mandatory confirmation/audit tool order (`ActionTraceCheck`).
- **Training/Eval**: Automatically inherits `QualityGate`, MCP `/mcp` server, SkyRL/veRL/TRL GRPO batch export, and Prime Verifiers Taskset export with zero factory changes.

### Day 5: Multi-Service Infra / SRE Plugin (`infra_sre`)
- **`WorldSpec`**: Multi-service topology (gateway, auth, orders API, Postgres/Redis, queue worker) with diagnostic & remediation tools (`inspect_logs`, `query_metrics`, `describe_service`, `patch_config`, `restart_service`, `run_healthcheck`, `rollback_deploy`) and hard reliability policies (no destructive data drops, zero unhealthy downstream services, SLA latency/error-budget recovery).
- **`WorldGen`**: Seed-procedural fault injection (bad env/config rollout, connection pool exhaustion, DNS/port mismatch, cascading retry storm, stale lock) represented as canonical topology + config + telemetry state (or containerized sandbox state projected to canonical JSON snapshots).
- **`TaskGen`**: Incident tickets with misleading symptoms and multi-service root causes across difficulty 1-5, paired with verified deterministic remediation `oracle_actions` and `shortcut_probes` (e.g., restarting without fixing broken config, or disabling healthchecks).
- **`Backend`**: Deterministic state-machine simulator (fast RL rollouts) or container-backed backend implementing the exact same `EnvBackend` contract, with `snapshot()` / `restore()` enabling cheap branching rollouts.
- **`Verifier`**: `CompositeVerifier` asserting healthy post-remediation service probes + exact config invariants (`StateDiffCheck` + `StatePredicateCheck`), preserved data integrity (`PolicyAssertion`), and diagnostic-before-mutation discipline (`ActionTraceCheck`), plus one-call export to **Harbor / Terminal-Bench** via `export_harbor_bundle()`.
