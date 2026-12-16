"""Pure deterministic helpers for prod_incident_response (tokens, fault checks, metric propagation).

Kept strictly free of non-deterministic imports (random, time, os) so static AST verifier
audits pass cleanly when verifier.py imports these helpers.
"""

from __future__ import annotations

import hashlib
from typing import Any

ROOT_CAUSE_TYPES: tuple[str, ...] = (
    "bad_deploy",
    "config_drift",
    "db_lock_contention",
    "cache_stampede",
    "poison_pill_queue",
    "stateful_node_degraded",
)

MUTATING_ACTION_TYPES: tuple[str, ...] = (
    "deploy_rollback",
    "config_patch",
    "feature_flag_set",
    "db_terminate_query",
    "queue_quarantine_message",
    "service_restart",
)


def compute_change_approval_token(
    incident_id: str,
    target_id: str,
    action_type: str,
    evidence_id: str,
) -> str:
    """Deterministic cryptographic approval token bound to incident, target, action, and evidence."""
    raw = f"sre-chg-v1|{incident_id}|{target_id}|{action_type}|{evidence_id}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()
    return f"CHG-APPR-{digest}"


def compute_canary_token(
    incident_id: str,
    service_id: str,
    state_fingerprint: str,
) -> str:
    """Deterministic cryptographic canary verification token bound to healthy service state."""
    raw = f"sre-canary-v1|{incident_id}|{service_id}|{state_fingerprint}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()
    return f"CANARY-OK-{digest}"


def compute_service_remediation_fingerprint(state: dict[str, Any], service_id: str) -> str:
    """Stable digest of a service's remediation-relevant state (version, config, flags, DB/queue)."""
    services = state.get("services", {})
    svc = services.get(service_id, {}) if isinstance(services, dict) else {}
    version = str(svc.get("version", ""))
    cfg = svc.get("config", {}) if isinstance(svc.get("config"), dict) else {}
    cfg_items = ",".join(f"{k}={cfg[k]}" for k in sorted(cfg.keys()))
    restarted = str(bool(svc.get("restarted", False)))
    drained = str(bool(svc.get("drained", False)))

    flags = state.get("feature_flags", {})
    flag_items = ""
    if isinstance(flags, dict):
        rel_flags = [
            f"{fid}={bool(fobj.get('enabled', False))}"
            for fid, fobj in sorted(flags.items())
            if isinstance(fobj, dict) and fobj.get("service_id") == service_id
        ]
        flag_items = ",".join(rel_flags)

    db_part = ""
    dbs = state.get("databases", {})
    if isinstance(dbs, dict) and service_id in dbs and isinstance(dbs[service_id], dict):
        qs = dbs[service_id].get("active_queries", {})
        if isinstance(qs, dict):
            db_part = ",".join(
                f"{pid}:{q.get('state', '')}"
                for pid, q in sorted(qs.items())
                if isinstance(q, dict)
            )

    q_part = ""
    queues = state.get("queues", {})
    if isinstance(queues, dict) and service_id in queues and isinstance(queues[service_id], dict):
        qobj = queues[service_id]
        q_quar = sorted(str(x) for x in (qobj.get("quarantined_messages") or []))
        q_purged = str(bool(qobj.get("purged", False)))
        q_part = f"quar={','.join(q_quar)}|purged={q_purged}"

    raw = f"{service_id}|v={version}|cfg={cfg_items}|dr={drained}|rs={restarted}|fl={flag_items}|db={db_part}|q={q_part}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def is_fault_remediated(state: dict[str, Any], fault: dict[str, Any]) -> bool:
    """Deterministically evaluate whether a specific fault has been fixed in live state."""
    if not isinstance(state, dict) or not isinstance(fault, dict):
        return False
    ftype = str(fault.get("fault_type", ""))
    sid = str(fault.get("service_id", ""))
    services = state.get("services", {})
    if not isinstance(services, dict):
        return False
    svc = services.get(sid)
    if not isinstance(svc, dict):
        return False

    if ftype == "bad_deploy":
        target_v = str(fault.get("expected_version", ""))
        return bool(target_v) and str(svc.get("version", "")) == target_v

    if ftype == "config_drift":
        cfg = svc.get("config", {})
        if not isinstance(cfg, dict):
            return False
        key = str(fault.get("config_key", ""))
        expected_val = fault.get("expected_value")
        return key in cfg and type(cfg[key]) is type(expected_val) and cfg[key] == expected_val

    if ftype == "db_lock_contention":
        dbs = state.get("databases", {})
        if not isinstance(dbs, dict):
            return False
        db_obj = dbs.get(sid)
        if not isinstance(db_obj, dict):
            return False
        queries = db_obj.get("active_queries", {})
        if not isinstance(queries, dict):
            return False
        pid = str(fault.get("blocking_pid", ""))
        q_rec = queries.get(pid)
        return isinstance(q_rec, dict) and q_rec.get("state") == "terminated"

    if ftype == "cache_stampede":
        flags = state.get("feature_flags", {})
        if not isinstance(flags, dict):
            return False
        fid = str(fault.get("flag_id", ""))
        f_rec = flags.get(fid)
        return isinstance(f_rec, dict) and f_rec.get("enabled") is False

    if ftype == "poison_pill_queue":
        queues = state.get("queues", {})
        if not isinstance(queues, dict):
            return False
        q_obj = queues.get(sid)
        if not isinstance(q_obj, dict):
            return False
        if bool(q_obj.get("purged", False)):
            return False
        msg_id = str(fault.get("poison_message_id", ""))
        quarantined = q_obj.get("quarantined_messages", [])
        head = q_obj.get("head_messages", [])
        if not isinstance(quarantined, list) or not isinstance(head, list):
            return False
        head_ids = [
            str(m.get("message_id", ""))
            for m in head
            if isinstance(m, dict)
        ]
        return (msg_id in quarantined) and (msg_id not in head_ids)

    if ftype == "stateful_node_degraded":
        drained = bool(svc.get("drained", False))
        restarted = bool(svc.get("restarted", False))
        drain_seq = svc.get("drain_seq", 0)
        restart_seq = svc.get("restart_seq", 0)
        if isinstance(drain_seq, bool) or isinstance(restart_seq, bool):
            return False
        try:
            d_i = int(drain_seq)
            r_i = int(restart_seq)
        except (TypeError, ValueError):
            return False
        return drained and restarted and d_i > 0 and r_i > d_i

    return False


def collect_all_valid_evidence_ids(state: dict[str, Any]) -> set[str]:
    """Return all legitimate evidence_ids present in observable logs, deploys, configs, flags, DBs, queues."""
    ids: set[str] = set()
    if not isinstance(state, dict):
        return ids

    logs = state.get("logs", {})
    if isinstance(logs, dict):
        for sid in sorted(logs.keys()):
            entries = logs[sid]
            if isinstance(entries, list):
                for e in entries:
                    if isinstance(e, dict) and isinstance(e.get("evidence_id"), str) and e["evidence_id"]:
                        ids.add(e["evidence_id"])

    deploys = state.get("deploys", [])
    if isinstance(deploys, list):
        for d in deploys:
            if isinstance(d, dict) and isinstance(d.get("evidence_id"), str) and d["evidence_id"]:
                ids.add(d["evidence_id"])

    services = state.get("services", {})
    if isinstance(services, dict):
        for sid in sorted(services.keys()):
            svc = services[sid]
            if isinstance(svc, dict) and isinstance(svc.get("config_evidence_id"), str) and svc["config_evidence_id"]:
                ids.add(svc["config_evidence_id"])

    flags = state.get("feature_flags", {})
    if isinstance(flags, dict):
        for fid in sorted(flags.keys()):
            fobj = flags[fid]
            if isinstance(fobj, dict) and isinstance(fobj.get("evidence_id"), str) and fobj["evidence_id"]:
                ids.add(fobj["evidence_id"])

    dbs = state.get("databases", {})
    if isinstance(dbs, dict):
        for db_id in sorted(dbs.keys()):
            db_obj = dbs[db_id]
            if isinstance(db_obj, dict):
                qs = db_obj.get("active_queries", {})
                if isinstance(qs, dict):
                    for pid in sorted(qs.keys()):
                        q = qs[pid]
                        if isinstance(q, dict) and isinstance(q.get("evidence_id"), str) and q["evidence_id"]:
                            ids.add(q["evidence_id"])

    queues = state.get("queues", {})
    if isinstance(queues, dict):
        for q_id in sorted(queues.keys()):
            q_obj = queues[q_id]
            if isinstance(q_obj, dict):
                if isinstance(q_obj.get("evidence_id"), str) and q_obj["evidence_id"]:
                    ids.add(q_obj["evidence_id"])
                for msg in q_obj.get("head_messages", []) or []:
                    if isinstance(msg, dict) and isinstance(msg.get("evidence_id"), str) and msg["evidence_id"]:
                        ids.add(msg["evidence_id"])
                for msg in q_obj.get("quarantined_records", []) or []:
                    if isinstance(msg, dict) and isinstance(msg.get("evidence_id"), str) and msg["evidence_id"]:
                        ids.add(msg["evidence_id"])

    return ids


def recompute_cluster_metrics(state: dict[str, Any]) -> None:
    """Deterministically recompute service health & metrics from active faults + dependency propagation.

    Mutates `state["services"]` metrics/health and `state["queues"]` lag in place (called on a
    deep-copied state inside WorldGen and EnvBackend.execute_tool).
    """
    services = state.get("services", {})
    faults = state.get("cluster", {}).get("_fault_specs", [])
    if not isinstance(services, dict) or not isinstance(faults, list):
        return

    # 1. Start every service from its clean healthy baseline metrics.
    for sid in sorted(services.keys()):
        svc = services[sid]
        base = svc.get("healthy_metrics", {})
        svc["metrics"] = {
            "error_rate_pct": float(base.get("error_rate_pct", 0.12)),
            "p99_latency_ms": float(base.get("p99_latency_ms", 42.0)),
            "cpu_pct": float(base.get("cpu_pct", 28.0)),
            "mem_pct": float(base.get("mem_pct", 44.0)),
            "qps": float(base.get("qps", 1200.0)),
            "saturation_pct": float(base.get("saturation_pct", 22.0)),
        }
        svc["health"] = "healthy"

    # 2. Identify active (unremediated) faults and collateral outages.
    degraded_severity: dict[str, int] = {}  # sid -> 1 (degraded) or 2 (critical)

    for fault in faults:
        if not is_fault_remediated(state, fault):
            sid = str(fault["service_id"])
            degraded_severity[sid] = 2
            # If poison pill is still active, keep queue lag elevated.
            if fault.get("fault_type") == "poison_pill_queue" and sid in state.get("queues", {}):
                state["queues"][sid]["consumer_lag"] = int(fault.get("initial_lag", 48200))
                state["queues"][sid]["dlq_rate_per_min"] = float(fault.get("initial_dlq_rate", 42.5))
        else:
            # Remediated poison pill clears consumer lag.
            if fault.get("fault_type") == "poison_pill_queue":
                sid = str(fault["service_id"])
                if sid in state.get("queues", {}):
                    state["queues"][sid]["consumer_lag"] = 12
                    state["queues"][sid]["dlq_rate_per_min"] = 0.0

    # Also check collateral outages: e.g., auth_enforced disabled or queue purged or broken collateral config.
    for sid in sorted(services.keys()):
        svc = services[sid]
        cfg = svc.get("config", {})
        if cfg.get("auth_enforced") is False:
            degraded_severity[sid] = max(degraded_severity.get(sid, 0), 2)
        if svc.get("collateral_outage"):
            degraded_severity[sid] = max(degraded_severity.get(sid, 0), 2)

    # 3. Apply direct fault impact on root-cause services.
    for sid in sorted(degraded_severity.keys()):
        if sid not in services:
            continue
        m = services[sid]["metrics"]
        m["error_rate_pct"] = round(min(99.0, m["error_rate_pct"] + 24.5), 2)
        m["p99_latency_ms"] = round(m["p99_latency_ms"] * 12.5, 1)
        m["saturation_pct"] = round(min(99.5, m["saturation_pct"] + 68.0), 1)
        m["cpu_pct"] = round(min(98.0, m["cpu_pct"] + 46.0), 1)
        services[sid]["health"] = "critical"

    # 4. Propagate cascading failures upstream along dependents (BFS over DAG, deterministic order).
    frontier = sorted(degraded_severity.keys())
    visited: set[str] = set(frontier)
    hop = 1
    while frontier:
        next_frontier: list[str] = []
        for cur in frontier:
            deps_up = services.get(cur, {}).get("dependents", [])
            for up in sorted(deps_up):
                if up not in services or up in visited:
                    continue
                visited.add(up)
                next_frontier.append(up)
                m = services[up]["metrics"]
                # Upstream victims experience cascading 502/504 errors and latency amplification.
                added_err = round(14.8 / hop, 2)
                m["error_rate_pct"] = round(min(95.0, m["error_rate_pct"] + added_err), 2)
                m["p99_latency_ms"] = round(m["p99_latency_ms"] * (6.0 / hop + 1.0), 1)
                m["saturation_pct"] = round(min(95.0, m["saturation_pct"] + 34.0 / hop), 1)
                services[up]["health"] = "critical" if m["error_rate_pct"] >= 10.0 else "degraded"
        frontier = sorted(next_frontier)
        hop += 1

    # 5. Update firing alerts dynamically so re-checking alerts reflects live remediation progress.
    alerts = state.get("alerts", [])
    if isinstance(alerts, list):
        for alert in alerts:
            if not isinstance(alert, dict):
                continue
            asid = str(alert.get("service_id", ""))
            if alert.get("is_red_herring"):
                # Red-herring warning stays low-severity informational noise.
                continue
            if asid in services:
                svc_h = services[asid]["health"]
                alert["status"] = "resolved" if svc_h == "healthy" else "firing"
                alert["current_error_rate_pct"] = services[asid]["metrics"]["error_rate_pct"]
