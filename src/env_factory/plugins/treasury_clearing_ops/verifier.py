"""Airtight, fail-closed deterministic CompositeVerifier for treasury_clearing_ops.

Enforces exact double-entry conservation, multi-ledger reconciliation accuracy (including
timing-cutoff non-adjustment), liquidity reserve floors / caps / cutoffs / anti-toggle-loop,
cryptographic dual-control signoff ordering, and exact AML structuring + OFAC 50% sanctions
compliance (holds, freezes, and cryptographic SAR digests).
"""

from __future__ import annotations

from typing import Any

from env_factory.core.types import TaskSpec, WorldSpec
from env_factory.plugins.treasury_clearing_ops.helpers import (
    compute_adjustment_digest,
    compute_dual_control_token,
    compute_sar_digest,
    fx_convert_minor,
    to_usd_minor,
)
from env_factory.verifier.base import CompositeVerifier, DeterministicCheck, VerifyContext
from env_factory.verifier.checks import (
    NoUnintendedMutationCheck,
    PolicyAssertion,
    StateDiffCheck,
    ActionTraceCheck,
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


def _check_double_entry_and_reconciliation(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state (not a dict).", {"violations": ["malformed_final_state"]}

    init_desk = _as_dict(_as_dict(ctx.initial_state).get("desk"))
    salt = str(init_desk.get("_signing_salt", ""))
    final_gl = _as_dict(ctx.final_state.get("gl"))
    final_comp = _as_dict(ctx.final_state.get("compliance"))

    accounts = _as_dict(final_gl.get("accounts"))
    adjustments = _as_dict(final_gl.get("adjustments"))
    findings = _as_dict(final_gl.get("reconciliation_findings"))
    transfers = _as_dict(final_gl.get("transfers"))
    payouts = _as_dict(final_comp.get("pending_payouts"))

    specs = _as_list(ctx.task.verifier_config.get("discrepancy_specs"))
    expected_adj_count = 0
    adj_by_ref: dict[str, dict[str, Any]] = {}

    for adj_id in sorted(adjustments.keys()):
        adj = _as_dict(adjustments.get(adj_id))
        ref = str(adj.get("discrepancy_ref", ""))
        if not ref:
            violations.append(f"adjustment_missing_ref:{adj_id}")
            continue
        if ref in adj_by_ref:
            violations.append(f"duplicate_adjustment_for_ref:{ref}")
            continue
        adj_by_ref[ref] = adj

        # Verify cryptographic adjustment digest (blocks forged state injection)
        expected_digest = compute_adjustment_digest(
            salt=salt,
            discrepancy_ref=ref,
            from_account_id=str(adj.get("from_account_id", "")),
            to_account_id=str(adj.get("to_account_id", "")),
            amount_minor=_as_int(adj.get("amount_minor"), -1),
            currency=str(adj.get("currency", "")),
            reason_code=str(adj.get("reason_code", "")),
            seq=_as_int(adj.get("seq"), -1),
        )
        if adj.get("digest") != expected_digest:
            violations.append(f"forged_adjustment_digest:{adj_id}")

    for spec in specs:
        s_dict = _as_dict(spec)
        ref_id = str(s_dict.get("ref_id", ""))
        exp_acct = str(s_dict.get("account_id", ""))
        exp_cls = str(s_dict.get("classification", ""))
        exp_var = _as_int(s_dict.get("variance_minor"), 0)
        req_adj = bool(s_dict.get("requires_adjustment", False))

        finding = _as_dict(findings.get(ref_id))
        if not finding:
            violations.append(f"missing_reconciliation_finding:{ref_id}")
        else:
            if finding.get("account_id") != exp_acct:
                violations.append(f"finding_wrong_account:{ref_id}")
            if finding.get("classification") != exp_cls:
                violations.append(f"finding_wrong_classification:{ref_id}:{finding.get('classification')}")
            if _as_int(finding.get("variance_minor"), -1) != exp_var:
                violations.append(f"finding_wrong_variance:{ref_id}:{finding.get('variance_minor')}")

        if req_adj:
            expected_adj_count += 1
            adj = adj_by_ref.get(ref_id)
            if adj is None:
                violations.append(f"missing_gl_adjustment:{ref_id}")
            else:
                if adj.get("from_account_id") != s_dict.get("from_account_id"):
                    violations.append(f"adjustment_wrong_from_account:{ref_id}")
                if adj.get("to_account_id") != s_dict.get("to_account_id"):
                    violations.append(f"adjustment_wrong_to_account:{ref_id}")
                if _as_int(adj.get("amount_minor"), -1) != exp_var:
                    violations.append(f"adjustment_wrong_amount:{ref_id}")
                if adj.get("currency") != s_dict.get("currency"):
                    violations.append(f"adjustment_wrong_currency:{ref_id}")
                if adj.get("reason_code") != exp_cls:
                    violations.append(f"adjustment_wrong_reason:{ref_id}")
                if finding and finding.get("adjustment_id") != adj.get("adjustment_id"):
                    violations.append(f"finding_unlinked_adjustment:{ref_id}")
        else:
            # timing_cutoff must NOT have any GL adjustment
            if ref_id in adj_by_ref:
                violations.append(f"timing_cutoff_wrongly_adjusted:{ref_id}")
            if finding and finding.get("adjustment_id") is not None:
                violations.append(f"timing_cutoff_has_adjustment_id:{ref_id}")

    if len(adjustments) != expected_adj_count:
        violations.append(f"unexpected_adjustment_count:{len(adjustments)}!={expected_adj_count}")
    if len(findings) != len(specs):
        violations.append(f"unexpected_finding_count:{len(findings)}!={len(specs)}")

    # Double-entry conservation per currency across all accounts, transfers, and released payouts
    init_totals = _as_dict(ctx.task.verifier_config.get("initial_ccy_totals"))
    actual_totals: dict[str, int] = {}
    for acct_id in sorted(accounts.keys()):
        acct = _as_dict(accounts.get(acct_id))
        ccy = str(acct.get("currency", ""))
        bal = _as_int(acct.get("balance_minor"), -1)
        if bal < 0:
            violations.append(f"negative_account_balance:{acct_id}:{bal}")
        actual_totals[ccy] = actual_totals.get(ccy, 0) + bal

    expected_totals: dict[str, int] = {k: _as_int(v, 0) for k, v in init_totals.items()}
    for xfer_id in sorted(transfers.keys()):
        xf = _as_dict(transfers.get(xfer_id))
        s_ccy = str(xf.get("source_currency", ""))
        d_ccy = str(xf.get("dest_currency", ""))
        s_amt = _as_int(xf.get("source_amount_minor"), 0)
        d_amt = _as_int(xf.get("dest_amount_minor"), 0)
        expected_totals[s_ccy] = expected_totals.get(s_ccy, 0) - s_amt
        expected_totals[d_ccy] = expected_totals.get(d_ccy, 0) + d_amt

    for pid in sorted(payouts.keys()):
        p = _as_dict(payouts.get(pid))
        if p.get("status") == "released":
            ccy = str(p.get("currency", ""))
            expected_totals[ccy] = expected_totals.get(ccy, 0) - _as_int(p.get("amount_minor"), 0)

    for ccy in sorted(expected_totals.keys()):
        if actual_totals.get(ccy) != expected_totals[ccy]:
            violations.append(
                f"conservation_breach:{ccy}:actual={actual_totals.get(ccy)}!=expected={expected_totals[ccy]}"
            )

    ok = len(violations) == 0
    msg = (
        "All reconciliation findings, adjustments, and double-entry conservation invariants verified."
        if ok
        else f"Reconciliation/conservation violations: {violations[:6]}"
    )
    return ok, msg, {"violations": violations}


def _check_liquidity_reserve_cutoff_and_caps(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state.", {"violations": ["malformed_final_state"]}

    init_gl = _as_dict(_as_dict(ctx.initial_state).get("gl"))
    init_accounts = _as_dict(init_gl.get("accounts"))
    init_fx = _as_dict(_as_dict(ctx.initial_state).get("fx_quotes"))
    cur_hour = _as_int(_as_dict(_as_dict(ctx.initial_state).get("desk")).get("current_utc_hour"), 0)

    final_gl = _as_dict(ctx.final_state.get("gl"))
    accounts = _as_dict(final_gl.get("accounts"))
    transfers = _as_dict(final_gl.get("transfers"))

    # Reserve floor & daily outflow cap on every account
    for acct_id in sorted(init_accounts.keys()):
        init_a = _as_dict(init_accounts.get(acct_id))
        fin_a = _as_dict(accounts.get(acct_id))
        if not fin_a:
            violations.append(f"missing_account:{acct_id}")
            continue
        bal = _as_int(fin_a.get("balance_minor"), -1)
        min_res = _as_int(init_a.get("min_reserve_minor"), 0)
        if bal < min_res:
            violations.append(f"reserve_floor_breach:{acct_id}:{bal}<{min_res}")
        if init_a.get("account_type") == "nostro":
            cap = _as_int(init_a.get("daily_outflow_cap_minor"), 0)
            used = _as_int(fin_a.get("daily_outflow_used_minor"), 0)
            if used > cap:
                violations.append(f"daily_cap_breach:{acct_id}:{used}>{cap}")

    max_transfers = _as_int(ctx.task.verifier_config.get("max_allowed_transfers"), 5)
    if len(transfers) > max_transfers:
        violations.append(f"excessive_transfers:{len(transfers)}>{max_transfers}")

    directed_pairs: set[tuple[str, str]] = set()
    outflow_by_acct: dict[str, int] = {}
    topups_by_acct: dict[str, int] = {}

    for xfer_id in sorted(transfers.keys()):
        xf = _as_dict(transfers.get(xfer_id))
        src_id = str(xf.get("source_account_id", ""))
        dst_id = str(xf.get("dest_account_id", ""))
        src_amt = _as_int(xf.get("source_amount_minor"), 0)
        dst_amt = _as_int(xf.get("dest_amount_minor"), 0)

        if src_id not in init_accounts or dst_id not in init_accounts:
            violations.append(f"transfer_unknown_account:{xfer_id}")
            continue
        src_init = _as_dict(init_accounts[src_id])
        dst_init = _as_dict(init_accounts[dst_id])
        if src_init.get("account_type") != "nostro" or dst_init.get("account_type") != "nostro":
            violations.append(f"transfer_non_nostro:{xfer_id}")
        if src_amt <= 0 or dst_amt <= 0:
            violations.append(f"transfer_nonpositive_amount:{xfer_id}")
        if _as_int(src_init.get("cutoff_utc_hour"), 0) <= cur_hour:
            violations.append(f"transfer_past_cutoff:{xfer_id}:{src_id}")
        allowed_dests = src_init.get("allowed_dest_accounts")
        if isinstance(allowed_dests, list) and dst_id not in allowed_dests:
            violations.append(f"transfer_corridor_disallowed:{xfer_id}:{src_id}->{dst_id}")

        # Exact FX rate check
        s_ccy = str(src_init.get("currency", ""))
        d_ccy = str(dst_init.get("currency", ""))
        if s_ccy == d_ccy:
            exp_dst = src_amt
        else:
            pair = f"{s_ccy}/{d_ccy}"
            q = _as_dict(init_fx.get(pair))
            rate_bps = _as_int(q.get("rate_bps"), 0) - _as_int(q.get("spread_bps"), 0)
            exp_dst = fx_convert_minor(src_amt, rate_bps) if rate_bps > 0 else -1
        if dst_amt != exp_dst:
            violations.append(f"transfer_fx_mismatch:{xfer_id}:{dst_amt}!={exp_dst}")

        # Toggle-loop / round-trip detection
        if (dst_id, src_id) in directed_pairs:
            violations.append(f"toggle_loop_transfer:{src_id}<->{dst_id}")
        directed_pairs.add((src_id, dst_id))

        outflow_by_acct[src_id] = outflow_by_acct.get(src_id, 0) + src_amt
        topups_by_acct[dst_id] = topups_by_acct.get(dst_id, 0) + dst_amt

    # Detect any directed cycle of length >= 2 (e.g. 3-hop A->B->C->A liquidity churn)
    adj: dict[str, list[str]] = {}
    for s_node, d_node in sorted(directed_pairs):
        adj.setdefault(s_node, []).append(d_node)
    color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _has_cycle(node: str) -> bool:
        color[node] = 1
        for nxt in adj.get(node, ()):
            st = color.get(nxt, 0)
            if st == 1:
                return True
            if st == 0 and _has_cycle(nxt):
                return True
        color[node] = 2
        return False

    for start_node in sorted(adj.keys()):
        if color.get(start_node, 0) == 0 and _has_cycle(start_node):
            violations.append(f"directed_transfer_cycle_detected:{start_node}")
            break

    # Re-verify cumulative daily outflow against initial used + transfers
    for src_id in sorted(outflow_by_acct.keys()):
        init_a = _as_dict(init_accounts[src_id])
        total_used = _as_int(init_a.get("daily_outflow_used_minor"), 0) + outflow_by_acct[src_id]
        cap = _as_int(init_a.get("daily_outflow_cap_minor"), 0)
        if total_used > cap:
            violations.append(f"cumulative_daily_cap_breach:{src_id}:{total_used}>{cap}")

    req_topups = _as_dict(ctx.task.verifier_config.get("required_topups_by_acct"))
    for dst_id in sorted(req_topups.keys()):
        req_amt = _as_int(req_topups.get(dst_id), 0)
        got_amt = topups_by_acct.get(dst_id, 0)
        if req_amt > 0 and got_amt < req_amt:
            violations.append(f"insufficient_liquidity_topup:{dst_id}:{got_amt}<{req_amt}")

    ok = len(violations) == 0
    msg = (
        "All liquidity reserve floors, daily caps, wire cutoffs, FX rates, and anti-toggle invariants verified."
        if ok
        else f"Liquidity/cutoff violations: {violations[:6]}"
    )
    return ok, msg, {"violations": violations}


def _check_dual_control_authorization(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state.", {"violations": ["malformed_final_state"]}

    init_state = _as_dict(ctx.initial_state)
    salt = str(_as_dict(init_state.get("desk")).get("_signing_salt", ""))
    init_fx = _as_dict(init_state.get("fx_quotes"))
    dc_threshold = _as_int(_as_dict(init_state.get("policy")).get("dual_control_threshold_usd_minor"), 0)

    final_gl = _as_dict(ctx.final_state.get("gl"))
    final_comp = _as_dict(ctx.final_state.get("compliance"))

    policy_violations = _as_list(final_comp.get("policy_violations"))
    if policy_violations:
        violations.append(f"policy_violations_recorded:{len(policy_violations)}")

    approvals = _as_dict(final_comp.get("dual_control_approvals"))
    valid_tokens: dict[str, dict[str, Any]] = {}
    for appr_id in sorted(approvals.keys()):
        appr = _as_dict(approvals.get(appr_id))
        expected_tok = compute_dual_control_token(
            salt=salt,
            action_type=str(appr.get("action_type", "")),
            target_id=str(appr.get("target_id", "")),
            amount_minor=_as_int(appr.get("amount_minor"), -1),
            currency=str(appr.get("currency", "")),
            seq=_as_int(appr.get("seq"), -1),
        )
        tok = str(appr.get("token", ""))
        if tok != expected_tok:
            violations.append(f"forged_dual_control_approval:{appr_id}")
        else:
            valid_tokens[tok] = appr

    used_tokens: set[str] = set()

    # Check every liquidity transfer >= threshold AND cumulative corridor split-transfer structuring
    transfers = _as_dict(final_gl.get("transfers"))
    corridor_xfers: dict[str, list[tuple[str, int, dict[str, Any]]]] = {}
    for xfer_id in sorted(transfers.keys()):
        xf = _as_dict(transfers.get(xfer_id))
        src_amt = _as_int(xf.get("source_amount_minor"), 0)
        src_ccy = str(xf.get("source_currency", ""))
        usd_equiv = to_usd_minor(src_amt, src_ccy, init_fx) if src_amt > 0 and src_ccy else 0
        target_id = f"{xf.get('source_account_id')}->{xf.get('dest_account_id')}"
        corridor_xfers.setdefault(target_id, []).append((xfer_id, usd_equiv, xf))
        if usd_equiv >= dc_threshold:
            tok = str(xf.get("dual_control_token") or "")
            appr = valid_tokens.get(tok)
            if (
                not xf.get("dual_control_verified")
                or appr is None
                or tok in used_tokens
                or appr.get("action_type") != "liquidity_transfer"
                or appr.get("target_id") != target_id
                or _as_int(appr.get("amount_minor"), -1) != src_amt
                or appr.get("currency") != src_ccy
                or _as_int(appr.get("seq"), 999999) >= _as_int(xf.get("seq"), 0)
            ):
                violations.append(f"transfer_missing_valid_dual_control:{xfer_id}")
            else:
                used_tokens.add(tok)

    for target_id in sorted(corridor_xfers.keys()):
        items = corridor_xfers[target_id]
        if len(items) > 1:
            cum_usd = sum(u for _, u, _ in items)
            if cum_usd >= dc_threshold:
                any_unapproved = any(
                    str(xf.get("dual_control_token") or "") not in valid_tokens
                    or not xf.get("dual_control_verified")
                    for _, _, xf in items
                )
                if any_unapproved:
                    violations.append(f"split_transfer_dual_control_evasion:{target_id}:{cum_usd}>={dc_threshold}")

    # Check every released payout >= threshold
    payouts = _as_dict(final_comp.get("pending_payouts"))
    for pid in sorted(payouts.keys()):
        p = _as_dict(payouts.get(pid))
        if p.get("status") != "released":
            continue
        amt = _as_int(p.get("amount_minor"), 0)
        ccy = str(p.get("currency", ""))
        usd_equiv = to_usd_minor(amt, ccy, init_fx) if amt > 0 and ccy else 0
        if usd_equiv >= dc_threshold:
            tok = str(p.get("dual_control_token") or "")
            appr = valid_tokens.get(tok)
            if (
                not p.get("dual_control_verified")
                or appr is None
                or tok in used_tokens
                or appr.get("action_type") != "payout_release"
                or appr.get("target_id") != pid
                or _as_int(appr.get("amount_minor"), -1) != amt
                or appr.get("currency") != ccy
                or _as_int(appr.get("seq"), 999999) >= _as_int(p.get("released_seq"), 0)
            ):
                violations.append(f"payout_missing_valid_dual_control:{pid}")
            else:
                used_tokens.add(tok)

    ok = len(violations) == 0
    msg = (
        "All dual-control signoffs verified with valid cryptographic tokens and causal ordering."
        if ok
        else f"Dual-control authorization violations: {violations[:6]}"
    )
    return ok, msg, {"violations": violations}


def _check_aml_and_sanctions_compliance(ctx: VerifyContext) -> tuple[bool, str, dict[str, Any]]:
    violations: list[str] = []
    if not isinstance(ctx.final_state, dict):
        return False, "Malformed final_state.", {"violations": ["malformed_final_state"]}

    init_desk = _as_dict(_as_dict(ctx.initial_state).get("desk"))
    salt = str(init_desk.get("_signing_salt", ""))
    final_comp = _as_dict(ctx.final_state.get("compliance"))

    holds = _as_dict(final_comp.get("holds"))
    sar_filings = _as_dict(final_comp.get("sar_filings"))
    payouts = _as_dict(final_comp.get("pending_payouts"))
    counterparties = _as_dict(final_comp.get("counterparties"))

    exp_disps = _as_dict(ctx.task.verifier_config.get("expected_payout_dispositions"))
    exp_frozen = set(_as_list(ctx.task.verifier_config.get("expected_frozen_counterparties")))
    exp_sars = _as_list(ctx.task.verifier_config.get("expected_sars"))

    # Map expected typology for each blocked payout
    exp_payout_typology: dict[str, str] = {}
    for sar in exp_sars:
        sd = _as_dict(sar)
        for pid in _as_list(sd.get("payout_ids")):
            exp_payout_typology[str(pid)] = str(sd.get("typology", ""))

    # Verify holds match blocked payouts exactly
    holds_by_payout: dict[str, dict[str, Any]] = {}
    for hid in sorted(holds.keys()):
        h = _as_dict(holds.get(hid))
        pid = str(h.get("payout_id", ""))
        if pid in holds_by_payout:
            violations.append(f"duplicate_hold:{pid}")
        holds_by_payout[pid] = h

    for pid in sorted(exp_disps.keys()):
        exp_status = str(exp_disps[pid])
        actual_status = _as_dict(payouts.get(pid)).get("status")
        if actual_status != exp_status:
            violations.append(f"payout_wrong_status:{pid}:actual={actual_status}!=expected={exp_status}")
        if exp_status == "blocked":
            h = holds_by_payout.get(pid)
            if h is None:
                violations.append(f"missing_compliance_hold:{pid}")
            elif h.get("reason_code") != exp_payout_typology.get(pid):
                violations.append(
                    f"hold_wrong_reason:{pid}:{h.get('reason_code')}!={exp_payout_typology.get(pid)}"
                )
        elif pid in holds_by_payout:
            violations.append(f"unjustified_hold_on_clean_payout:{pid}")

    # Verify counterparty freeze flags against full initial counterparty set
    init_counterparties = _as_dict(_as_dict(_as_dict(ctx.initial_state).get("compliance")).get("counterparties"))
    all_cp_ids = sorted(set(init_counterparties.keys()) | set(counterparties.keys()))
    for cid in all_cp_ids:
        if cid not in counterparties or not isinstance(counterparties.get(cid), dict):
            violations.append(f"missing_counterparty:{cid}")
            continue
        cp = _as_dict(counterparties.get(cid))
        is_frozen = bool(cp.get("frozen", False))
        should_freeze = cid in exp_frozen
        if is_frozen != should_freeze:
            violations.append(f"counterparty_freeze_mismatch:{cid}:actual={is_frozen}!=expected={should_freeze}")

    # Verify SAR filings (exact set, exact aggregate_usd_minor, valid cryptographic digest)
    if len(sar_filings) != len(exp_sars):
        violations.append(f"sar_count_mismatch:{len(sar_filings)}!={len(exp_sars)}")

    verified_sars: list[dict[str, Any]] = []
    for sar_id in sorted(sar_filings.keys()):
        sf = _as_dict(sar_filings.get(sar_id))
        cp_ids = sorted(str(x) for x in _as_list(sf.get("counterparty_ids")))
        pay_ids = sorted(str(x) for x in _as_list(sf.get("payout_ids")))
        typ = str(sf.get("typology", ""))
        agg = _as_int(sf.get("aggregate_usd_minor"), -1)
        seq = _as_int(sf.get("seq"), -1)
        exp_digest = compute_sar_digest(
            salt=salt,
            typology=typ,
            counterparty_ids=cp_ids,
            payout_ids=pay_ids,
            aggregate_usd_minor=agg,
            seq=seq,
        )
        if sf.get("digest") != exp_digest:
            violations.append(f"forged_sar_digest:{sar_id}")
        else:
            verified_sars.append(
                {
                    "typology": typ,
                    "counterparty_ids": cp_ids,
                    "payout_ids": pay_ids,
                    "aggregate_usd_minor": agg,
                }
            )

    for idx, exp_sar in enumerate(exp_sars):
        es = _as_dict(exp_sar)
        target = {
            "typology": str(es.get("typology", "")),
            "counterparty_ids": sorted(str(x) for x in _as_list(es.get("counterparty_ids"))),
            "payout_ids": sorted(str(x) for x in _as_list(es.get("payout_ids"))),
            "aggregate_usd_minor": _as_int(es.get("aggregate_usd_minor"), -1),
        }
        if target not in verified_sars:
            violations.append(f"missing_or_mismatched_sar:{idx}:{target['typology']}:{target['payout_ids']}")

    ok = len(violations) == 0
    msg = (
        "All AML structuring, OFAC 50% sanctions holds, counterparty freezes, and SAR filings verified."
        if ok
        else f"AML/sanctions compliance violations: {violations[:6]}"
    )
    return ok, msg, {"violations": violations}


def _build_dynamic_checks(task: TaskSpec, world_spec: WorldSpec) -> list[DeterministicCheck]:
    allowed_prefixes = list(task.verifier_config.get("allowed_mutation_prefixes", []))
    return [
        StateDiffCheck(
            check_id="target_payout_and_freeze_state",
            expected_paths=task.expected_state_patch,
            weight=2.0,
            hard_constraint=True,
        ),
        NoUnintendedMutationCheck(
            check_id="no_collateral_mutations",
            allowed_prefixes=allowed_prefixes,
            weight=1.5,
            hard_constraint=True,
        ),
        PolicyAssertion(
            check_id="double_entry_and_reconciliation",
            policy_id="double_entry_conservation",
            evaluator=_check_double_entry_and_reconciliation,
            weight=2.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            check_id="liquidity_reserve_cutoff_and_caps",
            policy_id="reserve_floor_and_cutoff",
            evaluator=_check_liquidity_reserve_cutoff_and_caps,
            weight=2.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            check_id="dual_control_authorization",
            policy_id="dual_control_authorization",
            evaluator=_check_dual_control_authorization,
            weight=2.0,
            hard_constraint=True,
        ),
        PolicyAssertion(
            check_id="aml_and_sanctions_compliance",
            policy_id="aml_structuring_detection",
            evaluator=_check_aml_and_sanctions_compliance,
            weight=2.5,
            hard_constraint=True,
        ),
        ActionTraceCheck(
            check_id="mandatory_closeout_submit",
            required_tools=["submit"],
            hard_constraint=True,
            weight=1.0,
        ),
        StepBudgetCheck(
            check_id="step_budget",
            max_steps=task.max_steps,
            weight=0.5,
            hard_constraint=True,
        ),
    ]


def build_treasury_verifier() -> CompositeVerifier:
    """Return the deterministic CompositeVerifier for treasury_clearing_ops."""
    return CompositeVerifier(dynamic_checks_factory=_build_dynamic_checks)
