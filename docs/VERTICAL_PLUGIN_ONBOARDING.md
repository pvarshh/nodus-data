# Vertical Plugin Onboarding Contract

This document specifies the repeatable engineering contract for adding new production RL verticals to `env-factory` and shipping verified, lab-sellable datasets + multi-runtime bundles in one command.

---

## 1. Implement `VerticalPlugin`

Create a package under `src/env_factory/plugins/<domain>/` implementing `VerticalPlugin`:

| Hook | Required | Contract |
| --- | --- | --- |
| `world_spec() -> WorldSpec` | Yes | Declarative `domain` (`^[a-z0-9][a-z0-9_-]*$`), `version`, strict JSON-Schema `ToolSpec`s (`additionalProperties: False`), `PolicySpec`s, `max_steps`, `difficulty_range`, and optional `metadata["difficulty_tiers"]` mapping integer levels to tier names (`easy`, `medium`, `hard`, `adversarial`). |
| `world_gen() -> WorldGen` | Yes | Pure `generate(seed: int, difficulty: int) -> WorldInstance` using an isolated local `random.Random(...)` instance (never module/global RNG). Must include untouched distractor records to exercise `NoUnintendedMutationCheck`, and store verifier secrets/canaries in `hidden_metadata`. |
| `task_gen() -> TaskGen` | Yes | Pure `generate(world, seed, difficulty) -> TaskSpec` returning natural-language `instruction`, canonical `expected_state_patch`, `verifier_config` (`allowed_mutation_prefixes`), deterministic `oracle_actions` ending in `Action(tool="submit", is_terminal=True)`, `forbidden_leak_tokens`, and domain-specific adversarial `shortcut_probes`. |
| `backend() -> EnvBackend` | Yes | Pure `visible_state(state, task)` (enforcing the information barrier: zero `hidden_metadata` or `forbidden_leak_tokens`, bounded JSON size `< 64 KB` for Gymnasium shared-memory spaces) and `execute_tool(state, action, task) -> (new_state, tool_result, terminated, error)`. |
| `verifier() -> Verifier` | Yes | `CompositeVerifier` combining `StateDiffCheck`, `NoUnintendedMutationCheck`, hard domain `PolicyAssertion`s, `ActionTraceCheck`, and `StepBudgetCheck` (`zero_score_on_hard_fail=True`). |
| `baseline_policies() -> dict[str, PolicyAgent]` | Optional | Realistic observation-only weak/junior baseline agent(s) (never reading `TaskSpec.oracle_actions`) used to calibrate difficulty tiers and generate authentic contrastive / DPO / GRPO trajectories. If omitted, the pipeline falls back to `CalibratedBaselinePolicy`. |
| `adversarial_policies() -> dict[str, PolicyAgent]` | Optional | Explicit policy-bypass probe agents (e.g., split-cap structuring, unverified mutations, PII leaks, Goodhart proxy completion) that must earn `0.0%` pass rate across all splits and tiers. |

---

## 2. Hard Anti-Reward-Hacking & Harbor Portability Rules

Every `VerticalPlugin` verifier is mechanically audited by `audit_verifier_object()` and serialized via `cloudpickle` into standalone `python:3.x-slim` Harbor Docker containers:

1. **Pure Deterministic Verifier Modules**:
   - Do **not** import `random`, `time`, `os`, `sys`, `pathlib`, `subprocess`, `socket`, `httpx`, `openai`, `anthropic`, `threading`, or `asyncio` inside `verifier.py` or any helper module imported by `verifier.py`.
   - Keep pure cryptographic/regex helpers in a standalone `helpers.py` importing only pure stdlib modules (`hashlib`, `re`, `math`, `typing`), and avoid `re.compile()` at module scope (`re.search(pattern, text)` keeps AST `compile()` checks clean).
   - Never iterate over unsorted `set`s (`for x in sorted(...)`), never mutate module-level globals, and never return constant `True`/`1.0` or swallow exceptions into truthy returns.
2. **State-First Causal Verification (Harbor Separate-Container Compatibility)**:
   - In Harbor Docker runs (`environment_mode = "separate"`), `/tests/test.sh` evaluates `/workspace/final_state.json` against `initial_state.json` without `trace` (`ctx.trace == ()`).
   - Record monotonic event sequence numbers (e.g., `state["iam"]["event_seq"]`) on state transitions so `PolicyAssertion` checks (`category="policy"`) can prove causal ordering (e.g., `verified_seq < approval_seq < refund_seq`) directly from `final_state.json` even when `ctx.trace` is empty.
   - Defensively handle missing or malformed dictionaries in `ctx.final_state` (using `.get(...)` and `isinstance(..., dict)`) so hand-crafted `/workspace/final_state.json` tampering returns `passed=False, score=0.0` rather than raising `KeyError`.
3. **LLM-Solvable Canonical IDs**:
   - Derive created record keys deterministically in `EnvBackend` (e.g., `rfnd_{ticket_id}_1`) rather than requiring the agent to guess hidden primary keys, while validating caller-supplied `idempotency_key`s via `PolicyAssertion`s and `allowed_mutation_prefixes`.
   - Prove autonomous solvability by writing an observation-only solver policy (`PolicyAgent`) that achieves `100%` pass rate using only `Observation.visible_state` and `tool_result`.

---

## 3. Register & Run the End-to-End Deliverable Pipeline

1. Export the plugin class in `src/env_factory/plugins/__init__.py` and `src/env_factory/__init__.py`, and register it in `default_registry()` inside `src/env_factory/cli.py`.
2. Run the single-command deliverable pipeline:

```bash
.venv/bin/python -m env_factory pipeline <domain> \
  --output-dir ./deliverables/<domain> \
  --train-per-tier 15 \
  --val-per-tier 5 \
  --test-per-tier 5 \
  --baseline-rollouts-per-task 4 \
  --harbor-bundles-per-tier 1
```

---

## 4. Mandatory Admission Gates (`scorecard.json` / `SCORECARD.md`)

A vertical deliverable bundle passes (`pipeline_passed == True`, CLI exit code `0`) if and only if **every** gate below holds simultaneously:

1. **Split Isolation & Zero Leakage**:
   - Disjoint `train`, `val`, and `test` task suites (`tasks/{train,val,test}.jsonl`) with `0` overlapping seeds, `0` overlapping `task_id`s, `0` duplicate/overlapping `initial_state_hash`es, `0` duplicate `instruction`s, and `0` information-barrier leaks across reset/step/error payloads.
2. **Forward & Reverse Seed Determinism**:
   - Re-generating tasks in reverse order yields bit-identical `state_hash`, `instruction`, `expected_state_patch`, and `oracle_actions`.
3. **Policy Signal Calibration**:
   - **Oracle Pass Rate = `100.0%`** across every split and difficulty tier (`trajectories/sft_oracle.jsonl`).
   - **Weak Baseline Pass Rate in `[5%, 75%]`** with at least a `25%` gap below Oracle, producing realistic failed rollouts (`trajectories/contrastive_failures.jsonl`), preference pairs (`trajectories/dpo_pairs.jsonl`), and non-zero advantage variance RL batches (`trajectories/grpo_groups.jsonl`).
   - **Adversarial / Policy-Bypass Pass Rate = `0.0%`** across `NoOp`, `RepeatSpam`, `RandomTool`, all `TaskSpec.shortcut_probes`, and all `plugin.adversarial_policies()`.
4. **Touchstone Grader Audit & Regression Lock**:
   - `audit_plugin_verifier(plugin)` (`touchstone/grader_audit.json`) achieves `calibrated=True` and `verdict="pass"` (`0` reward-hack counterexamples, `0` false negatives).
   - SHA-256 content-addressed Touchstone `plugin_suite` and `harbor_suite` execute cleanly with `exit_code == 0` and `outcome == "passed"`.
5. **Multi-Runtime Export Verification**:
   - Live verification passes for **OpenEnv** (`exports/openenv/`), **MCP JSON-RPC** (`exports/mcp/`), **Gymnasium** (`exports/gymnasium/`), **Prime Intellect Verifiers** (`exports/prime_verifiers/`), and **Harbor Docker task bundles** (`exports/harbor/`).
