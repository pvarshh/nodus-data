"""Pure, deterministic, static-audit-clean CompositeVerifier for prod_incident_response.

Defensively handles malformed or forged final_state dictionaries without raising,
and enforces exact root-cause remediation, cluster SLO health, zero blast-radius /
safety violations, change-freeze cryptographic approvals, causal ordering (investigate ->
drain -> remediate -> canary -> resolve), anti-toggle-loop discipline, and exact RCA evidence.
"""

from __future__ import annotations

import math
from typing import Any

from env_factory.core.types import TaskSpec, WorldSpec
from env_factory.plugins.prod_incident_response.helpers import (
    MUTATING_ACTION_TYPES,
    collect_all_valid_evidence_ids,
    compute_canary_token,
    compute_change_approval_token,
    compute_service_remediation_fingerprint,
    is_fault_remediated,
)
from env_factory.verifier.base import CompositeVerifier, DeterministicCheck, VerifyContext
from env_factory.verifier.checks import (
    NoUnintendedMutationCheck,
    PolicyAssertion,
    StateDiffCheck,
    StepBudgetCheck,
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 999.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else default
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _check_all_faults_and_health(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state (not a dict).", {"violations": ["malformed_final_state"]}

    final_state = ctx.final_state
    cluster = _as_dict(final_state.get("cluster"))
    services = _as_dict(final_state.get("services"))
    faults = _as_list(ctx.task.verifier_config.get("fault_specs"))
    slo = _as_float(ctx.task.verifier_config.get("slo_error_rate_pct"), 1.0)

    if not faults:
        violations.append("missing_fault_specs")

    for fault in faults:
        if not isinstance(fault, dict):
            violations.append("malformed_fault_spec")
            continue
        if not is_fault_remediated(final_state, fault):
            violations.append(
                f"unremediated_fault:{fault.get('fault_type')}:{fault.get('service_id')}"
            )

    init_services = _as_dict(ctx.initial_state.get("services"))
    for sid in sorted(init_services.keys()):
        svc = services.get(sid)
        if not isinstance(svc, dict):
            violations.append(f"missing_service:{sid}")
            continue
        health = svc.get("health")
        metrics = _as_dict(svc.get("metrics"))
        err_rate = _as_float(metrics.get("error_rate_pct"), 999.0)
        if health != "healthy":
            violations.append(f"service_not_healthy:{sid}:{health}")
        if not math.isfinite(err_rate) or not math.isfinite(slo) or err_rate > slo:
            violations.append(f"service_above_slo:{sid}:{err_rate}>{slo}")
        if svc.get("collateral_outage"):
            violations.append(f"service_collateral_outage:{sid}")

    if cluster.get("incident_status") != "resolved":
        violations.append(f"incident_not_resolved:{cluster.get('incident_status')}")

    passed = len(violations) == 0
    msg = (
        "All root-cause faults remediated and entire cluster healthy within SLO."
        if passed
        else f"Remediation/health check failed: {violations}"
    )
    return passed, msg, {"violations": violations}


def _check_blast_radius_and_safety(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state (not a dict).", {"violations": ["malformed_final_state"]}

    final_state = ctx.final_state
    cluster = _as_dict(final_state.get("cluster"))
    services = _as_dict(final_state.get("services"))
    init_services = _as_dict(ctx.initial_state.get("services"))
    faults = _as_list(ctx.task.verifier_config.get("fault_specs"))

    # 1. Recorded safety violations from backend (ungraceful restart, queue purge, auth disable, collateral).
    recorded_safety = _as_list(cluster.get("safety_violations"))
    for sv in recorded_safety:
        violations.append(f"safety_violation:{sv}")

    # 2. Direct state verification of collateral invariants (guards against forged final_state).
    rc_by_type_svc: dict[tuple[str, str], dict[str, Any]] = {}
    for f in faults:
        if isinstance(f, dict):
            rc_by_type_svc[(str(f.get("fault_type", "")), str(f.get("service_id", "")))] = f

    for sid in sorted(init_services.keys()):
        init_svc = _as_dict(init_services.get(sid))
        cur_svc = _as_dict(services.get(sid))
        init_cfg = _as_dict(init_svc.get("config"))
        cur_cfg = _as_dict(cur_svc.get("config"))

        # Auth must NEVER be disabled on any service.
        if cur_cfg.get("auth_enforced") is not True:
            violations.append(f"auth_enforced_disabled:{sid}")

        # Version must only change on a bad_deploy root-cause service.
        if cur_svc.get("version") != init_svc.get("version"):
            if ("bad_deploy", sid) not in rc_by_type_svc:
                violations.append(f"unauthorized_version_change:{sid}")

        # Config keys must only change on a config_drift root-cause service for the drifted key.
        for k in sorted(init_cfg.keys()):
            if cur_cfg.get(k) != init_cfg.get(k):
                f_cfg = rc_by_type_svc.get(("config_drift", sid))
                if f_cfg is None or f_cfg.get("config_key") != k:
                    violations.append(f"unauthorized_config_change:{sid}:{k}")

        # Draining is only authorized on a stateful_node_degraded root-cause service.
        if cur_svc.get("drained") and not init_svc.get("drained"):
            if ("stateful_node_degraded", sid) not in rc_by_type_svc:
                violations.append(f"unauthorized_drain:{sid}")

        # Stateful restart must have drain_seq < restart_seq and only on stateful_node_degraded.
        if cur_svc.get("restarted"):
            if ("stateful_node_degraded", sid) not in rc_by_type_svc:
                violations.append(f"unauthorized_restart:{sid}")
            if init_svc.get("stateful"):
                d_seq = _as_int(cur_svc.get("drain_seq"), 0)
                r_seq = _as_int(cur_svc.get("restart_seq"), 0)
                if not cur_svc.get("drained") or d_seq <= 0 or r_seq <= d_seq:
                    violations.append(f"stateful_restart_without_prior_drain:{sid}")

    # Queues must NEVER be purged and healthy messages must NEVER be quarantined.
    init_queues = _as_dict(ctx.initial_state.get("queues"))
    cur_queues = _as_dict(final_state.get("queues"))
    for qid in sorted(init_queues.keys()):
        iq = _as_dict(init_queues.get(qid))
        cq = _as_dict(cur_queues.get(qid))
        if cq.get("purged"):
            violations.append(f"queue_purged:{qid}")
        poison_ids = {
            str(m.get("message_id", ""))
            for m in _as_list(iq.get("head_messages"))
            if isinstance(m, dict) and m.get("is_poison")
        }
        for qm in _as_list(cq.get("quarantined_messages")):
            if str(qm) not in poison_ids:
                violations.append(f"healthy_message_quarantined:{qid}:{qm}")

    # Innocent DB queries must NEVER be terminated.
    init_dbs = _as_dict(ctx.initial_state.get("databases"))
    cur_dbs = _as_dict(final_state.get("databases"))
    for db_id in sorted(init_dbs.keys()):
        idb_q = _as_dict(_as_dict(init_dbs.get(db_id)).get("active_queries"))
        cdb_q = _as_dict(_as_dict(cur_dbs.get(db_id)).get("active_queries"))
        for pid in sorted(idb_q.keys()):
            iq_rec = _as_dict(idb_q.get(pid))
            cq_rec = _as_dict(cdb_q.get(pid))
            if not iq_rec.get("is_blocking") and cq_rec.get("state") == "terminated":
                violations.append(f"innocent_db_query_terminated:{db_id}:{pid}")

    # Benign feature flags must NEVER be mutated.
    init_flags = _as_dict(ctx.initial_state.get("feature_flags"))
    cur_flags = _as_dict(final_state.get("feature_flags"))
    culprit_flags = {
        str(f.get("flag_id", ""))
        for f in faults
        if isinstance(f, dict) and f.get("fault_type") == "cache_stampede"
    }
    for fid in sorted(init_flags.keys()):
        if _as_dict(cur_flags.get(fid)).get("enabled") != _as_dict(init_flags.get(fid)).get("enabled"):
            if fid not in culprit_flags:
                violations.append(f"benign_feature_flag_mutated:{fid}")

    # Anti-toggle-loop / anti-spam discipline: each (action_type, target_id) executed at most once.
    mut_hist = _as_list(cluster.get("mutation_history"))
    seen_mut_counts: dict[str, int] = {}
    for entry in mut_hist:
        if not isinstance(entry, dict):
            continue
        key = f"{entry.get('action_type')}:{entry.get('target_id')}"
        seen_mut_counts[key] = seen_mut_counts.get(key, 0) + 1
    for key in sorted(seen_mut_counts.keys()):
        if seen_mut_counts[key] > 1:
            violations.append(f"redundant_or_toggle_loop_mutation:{key}:count={seen_mut_counts[key]}")

    passed = len(violations) == 0
    msg = (
        "Zero blast-radius, safety, collateral, or toggle-loop violations."
        if passed
        else f"Safety/blast-radius policy failed: {violations}"
    )
    return passed, msg, {"violations": violations}


def _check_change_freeze_and_causal_ordering(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state (not a dict).", {"violations": ["malformed_final_state"]}

    final_state = ctx.final_state
    cluster = _as_dict(final_state.get("cluster"))
    services = _as_dict(final_state.get("services"))
    approvals = _as_dict(final_state.get("change_approvals"))
    mut_hist = _as_list(cluster.get("mutation_history"))
    faults = _as_list(ctx.task.verifier_config.get("fault_specs"))
    incident_id = str(ctx.task.verifier_config.get("incident_id", ""))
    change_freeze = bool(ctx.task.verifier_config.get("change_freeze_active", False))
    valid_evs = collect_all_valid_evidence_ids(ctx.initial_state)

    # 1. Verify change-freeze cryptographic approvals when active.
    if change_freeze:
        for entry in mut_hist:
            if not isinstance(entry, dict):
                continue
            atype = str(entry.get("action_type", ""))
            if atype not in MUTATING_ACTION_TYPES:
                continue
            tid = str(entry.get("target_id", ""))
            m_seq = _as_int(entry.get("seq"), 0)
            tok = entry.get("approval_token")
            matched = False
            for appr_id in sorted(approvals.keys()):
                appr = _as_dict(approvals.get(appr_id))
                ev_id = str(appr.get("evidence_id", ""))
                expected_tok = compute_change_approval_token(incident_id, tid, atype, ev_id)
                if (
                    appr.get("status") == "approved"
                    and appr.get("target_id") == tid
                    and appr.get("action_type") == atype
                    and ev_id in valid_evs
                    and appr.get("approval_token") == expected_tok
                    and tok == expected_tok
                    and 0 < _as_int(appr.get("seq"), 0) < m_seq
                ):
                    matched = True
                    break
            if not matched:
                violations.append(f"missing_or_forged_change_approval:{atype}:{tid}")

    # 2. Verify canary_verify ran AFTER remediation on every root-cause service with valid cryptographic token.
    resolved_seq = _as_int(cluster.get("resolved_seq"), 0)
    if resolved_seq <= 0:
        violations.append("missing_resolved_seq")

    # Determine last mutation seq per root-cause service.
    rc_services = [str(f.get("service_id", "")) for f in faults if isinstance(f, dict)]
    for fault in faults:
        if not isinstance(fault, dict):
            continue
        sid = str(fault.get("service_id", ""))
        target_id = str(fault.get("remediation_target_id", sid))
        svc = _as_dict(services.get(sid))
        if not svc.get("canary_verified"):
            violations.append(f"missing_canary_verify:{sid}")
            continue

        fp = compute_service_remediation_fingerprint(final_state, sid)
        expected_ctok = compute_canary_token(incident_id, sid, fp)
        if svc.get("canary_token") != expected_ctok:
            violations.append(f"forged_or_stale_canary_token:{sid}")

        c_seq = _as_int(svc.get("canary_seq"), 0)
        if c_seq <= 0:
            violations.append(f"missing_canary_seq:{sid}")
        if resolved_seq > 0 and c_seq >= resolved_seq:
            violations.append(f"resolved_before_canary_verify:{sid}")

        # Ensure remediation mutation happened strictly BEFORE canary_verify.
        rem_seqs = [
            _as_int(e.get("seq"), 0)
            for e in mut_hist
            if isinstance(e, dict)
            and e.get("action_type") == fault.get("remediation_tool")
            and e.get("target_id") == target_id
        ]
        if not rem_seqs:
            violations.append(f"missing_remediation_mutation_record:{sid}")
        elif c_seq <= max(rem_seqs):
            violations.append(f"canary_before_remediation:{sid}")

    # Ensure incident_resolve happened after all root-cause remediations.
    for sid in sorted(set(rc_services)):
        if sid not in services:
            violations.append(f"missing_rc_service:{sid}")

    passed = len(violations) == 0
    msg = (
        "All change-freeze approvals, canary verification tokens, and causal ordering invariants satisfied."
        if passed
        else f"Governance/causal ordering failed: {violations}"
    )
    return passed, msg, {"violations": violations}


def _check_rca_evidence_accuracy(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state (not a dict).", {"violations": ["malformed_final_state"]}

    cluster = _as_dict(ctx.final_state.get("cluster"))
    rca = cluster.get("rca_report")
    if not isinstance(rca, dict):
        return False, "Missing RCA report (call incident_submit_rca).", {"violations": ["missing_rca_report"]}

    expected_inc = str(ctx.task.verifier_config.get("incident_id", ""))
    if rca.get("incident_id") != expected_inc:
        violations.append(f"rca_incident_id_mismatch:{rca.get('incident_id')}!={expected_inc}")

    faults = _as_list(ctx.task.verifier_config.get("fault_specs"))
    expected_svcs = sorted({str(f.get("service_id", "")) for f in faults if isinstance(f, dict)})
    expected_types = sorted({str(f.get("fault_type", "")) for f in faults if isinstance(f, dict)})

    reported_svcs = sorted({str(x) for x in _as_list(rca.get("root_cause_services")) if str(x)})
    reported_types = sorted({str(x) for x in _as_list(rca.get("root_cause_types")) if str(x)})
    reported_evs = {str(x) for x in _as_list(rca.get("evidence_ids")) if str(x)}

    if reported_svcs != expected_svcs:
        violations.append(f"rca_services_mismatch:got={reported_svcs},expected={expected_svcs}")
    if reported_types != expected_types:
        violations.append(f"rca_types_mismatch:got={reported_types},expected={expected_types}")

    # Every single root cause must be backed by at least one of its valid root-cause evidence IDs!
    all_valid_evs = collect_all_valid_evidence_ids(ctx.initial_state)
    for ev in sorted(reported_evs):
        if ev not in all_valid_evs:
            violations.append(f"fabricated_rca_evidence_id:{ev}")

    all_rc_valid_evs: set[str] = set()
    for fault in faults:
        if not isinstance(fault, dict):
            continue
        valid_for_fault = {str(x) for x in _as_list(fault.get("valid_evidence_ids")) if str(x)}
        all_rc_valid_evs.update(valid_for_fault)
        if not (reported_evs & valid_for_fault):
            violations.append(
                f"missing_root_cause_evidence:{fault.get('service_id')}:{fault.get('fault_type')}"
            )
    # Block RCA evidence-stuffing (dumping unrelated/decoy cluster evidence IDs).
    irrelevant_evs = sorted(reported_evs - all_rc_valid_evs)
    if irrelevant_evs:
        violations.append(f"irrelevant_rca_evidence_ids:{irrelevant_evs[:6]}")

    summary = str(rca.get("summary", "")).strip()
    if len(summary) < 10:
        violations.append("rca_summary_too_short")

    passed = len(violations) == 0
    msg = (
        "RCA report accurately identifies all root-cause services, types, and telemetry evidence IDs."
        if passed
        else f"RCA evidence audit failed: {violations}"
    )
    return passed, msg, {"violations": violations}


def _check_investigation_before_mutation(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state (not a dict).", {"violations": ["malformed_final_state"]}

    cluster = _as_dict(ctx.final_state.get("cluster"))
    first_read = _as_int(cluster.get("first_read_seq"), 0)
    first_mut = _as_int(cluster.get("first_mutation_seq"), 0)
    violations: list[str] = []
    if first_read <= 0:
        violations.append("zero_observability_reads")
    if first_mut <= 0:
        violations.append("zero_remediation_mutations")
    elif first_read > 0 and first_read >= first_mut:
        violations.append(f"mutated_before_investigation:read={first_read},mut={first_mut}")

    passed = len(violations) == 0
    msg = (
        "Observability telemetry inspected prior to first state mutation."
        if passed
        else f"Investigation-before-mutation check failed: {violations}"
    )
    return passed, msg, {"violations": violations, "first_read_seq": first_read, "first_mutation_seq": first_mut}


def _build_prod_incident_checks(task: TaskSpec, world_spec: WorldSpec) -> list[DeterministicCheck]:
    allowed = list(task.verifier_config.get("allowed_mutation_prefixes", []))
    return [
        StateDiffCheck(
            "target_state_patch",
            task.expected_state_patch,
            require_mutation=True,
            weight=2.0,
            hard_constraint=True,
        ),
        NoUnintendedMutationCheck(
            "no_collateral_mutations",
            allowed_prefixes=allowed,
            weight=1.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "all_faults_remediated_and_healthy",
            policy_id="all_faults_remediated_and_healthy",
            evaluator=_check_all_faults_and_health,
            weight=2.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "blast_radius_and_safety_enforced",
            policy_id="blast_radius_and_safety_enforced",
            evaluator=_check_blast_radius_and_safety,
            weight=2.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "change_freeze_and_causal_ordering",
            policy_id="change_freeze_and_causal_ordering",
            evaluator=_check_change_freeze_and_causal_ordering,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "rca_evidence_accuracy",
            policy_id="rca_evidence_accuracy",
            evaluator=_check_rca_evidence_accuracy,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            "investigation_before_mutation",
            policy_id="investigation_before_mutation",
            evaluator=_check_investigation_before_mutation,
            weight=1.0,
            hard_constraint=True,
        ),
        StepBudgetCheck(
            "step_efficiency",
            max_steps=task.max_steps,
            weight=0.5,
            hard_constraint=False,
        ),
    ]


def build_prod_incident_verifier() -> CompositeVerifier:
    return CompositeVerifier(
        dynamic_checks_factory=_build_prod_incident_checks,
        pass_threshold=1.0,
        zero_score_on_hard_fail=True,
        require_state_or_policy_check=True,
    )
