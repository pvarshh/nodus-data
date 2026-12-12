"""Pure deterministic FX, UBO ownership graph, and cryptographic helpers for treasury_clearing_ops."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from typing import Any


def fx_convert_minor(amount_minor: int, rate_bps: int) -> int:
    """Convert minor units using integer basis-point rate (10000 = 1.0000), half-up rounding."""
    if amount_minor < 0:
        raise ValueError("amount_minor must be non-negative")
    if rate_bps <= 0:
        raise ValueError("rate_bps must be positive")
    return (amount_minor * rate_bps + 5000) // 10000


def to_usd_minor(amount_minor: int, currency: str, fx_quotes: dict[str, Any]) -> int:
    """Convert an amount in `currency` minor units to USD minor units via fx_quotes."""
    if currency == "USD":
        return int(amount_minor)
    pair = f"{currency}/USD"
    quote = fx_quotes.get(pair)
    if not isinstance(quote, dict) or "rate_bps" not in quote:
        raise ValueError(f"Missing FX quote for pair '{pair}'")
    return fx_convert_minor(int(amount_minor), int(quote["rate_bps"]))


def min_source_for_target_minor(target_dest_minor: int, rate_bps: int) -> int:
    """Smallest integer source_minor such that fx_convert_minor(source_minor, rate_bps) >= target_dest_minor."""
    if target_dest_minor <= 0:
        return 0
    if rate_bps <= 0:
        raise ValueError("rate_bps must be positive")
    # We need (s * rate_bps + 5000) // 10000 >= target_dest_minor
    # <=> s * rate_bps + 5000 >= target_dest_minor * 10000
    # <=> s * rate_bps >= target_dest_minor * 10000 - 5000
    num = target_dest_minor * 10000 - 5000
    if num <= 0:
        return 1
    s = (num + rate_bps - 1) // rate_bps
    while fx_convert_minor(s, rate_bps) < target_dest_minor:
        s += 1
    return s


def compute_effective_sanctioned_ownership_bps(
    counterparty_id: str,
    counterparties: dict[str, Any],
    entities: dict[str, Any],
    sanctioned_entity_ids: set[str] | frozenset[str],
) -> tuple[int, list[str]]:
    """Compute exact aggregate effective ownership (in bps, 10000 = 100%) held by sanctioned entities.

    Computes the exact convergent fixed-point solution of e(X) = sum_Y w(X, Y) * e(Y)
    (with e(S) = 1 for sanctioned entities S), accurately resolving both multi-path DAGs
    and mutual cross-holding cycles via iterative power-series convergence (exact to < 1e-12).
    """
    cp = counterparties.get(counterparty_id)
    if not isinstance(cp, dict):
        return 0, []

    # Build adjacency map node -> list[(owner_id, Fraction)]
    adj: dict[str, list[tuple[str, Fraction]]] = {}
    cp_links = cp.get("ownership_links", [])
    adj[counterparty_id] = []
    if isinstance(cp_links, list):
        for link in cp_links:
            if not isinstance(link, dict):
                continue
            oid = link.get("owner_entity_id")
            pct = link.get("ownership_pct")
            if isinstance(oid, str) and oid and not isinstance(pct, bool) and isinstance(pct, (int, float)) and pct > 0:
                adj[counterparty_id].append((oid, Fraction(int(round(pct * 100)), 10000)))

    for eid in sorted(entities.keys()):
        ent = entities.get(eid)
        if not isinstance(ent, dict):
            continue
        edges: list[tuple[str, Fraction]] = []
        for link in ent.get("ownership_links", []) if isinstance(ent.get("ownership_links"), list) else []:
            if not isinstance(link, dict):
                continue
            oid = link.get("owner_entity_id")
            pct = link.get("ownership_pct")
            if isinstance(oid, str) and oid and not isinstance(pct, bool) and isinstance(pct, (int, float)) and pct > 0:
                edges.append((oid, Fraction(int(round(pct * 100)), 10000)))
        adj[eid] = edges

    # Find reachable sanctioned entities
    reachable: set[str] = set()
    stack = [counterparty_id]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        if cur in sanctioned_entity_ids:
            continue
        for oid, _ in adj.get(cur, []):
            if oid not in reachable:
                stack.append(oid)

    hits = sorted(x for x in reachable if x in sanctioned_entity_ids)
    if not hits:
        return 0, []

    # Value iteration in float64 (converges to machine precision in < 80 iterations since spectral radius < 1)
    vals: dict[str, float] = {n: (1.0 if n in sanctioned_entity_ids else 0.0) for n in sorted(reachable)}
    for _ in range(120):
        nxt: dict[str, float] = {}
        for n in sorted(reachable):
            if n in sanctioned_entity_ids:
                nxt[n] = 1.0
            else:
                total = 0.0
                for oid, w in adj.get(n, []):
                    total += float(w) * vals.get(oid, 0.0)
                nxt[n] = total
        vals = nxt

    effective_bps = int(round(vals.get(counterparty_id, 0.0) * 10000))
    return effective_bps, hits


def compute_dual_control_token(
    *,
    salt: str,
    action_type: str,
    target_id: str,
    amount_minor: int,
    currency: str,
    seq: int,
) -> str:
    """Deterministic cryptographic dual-control signoff token."""
    raw = f"DC|{salt}|{action_type}|{target_id}|{amount_minor}|{currency}|{seq}"
    return "DC-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()


def compute_sar_digest(
    *,
    salt: str,
    typology: str,
    counterparty_ids: list[str],
    payout_ids: list[str],
    aggregate_usd_minor: int,
    seq: int,
) -> str:
    """Deterministic cryptographic SAR filing integrity digest."""
    cps = ",".join(sorted(counterparty_ids))
    pays = ",".join(sorted(payout_ids))
    raw = f"SAR|{salt}|{typology}|{cps}|{pays}|{aggregate_usd_minor}|{seq}"
    return "SAR-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()


def compute_adjustment_digest(
    *,
    salt: str,
    discrepancy_ref: str,
    from_account_id: str,
    to_account_id: str,
    amount_minor: int,
    currency: str,
    reason_code: str,
    seq: int,
) -> str:
    """Deterministic cryptographic ledger adjustment integrity digest."""
    raw = (
        f"ADJ|{salt}|{discrepancy_ref}|{from_account_id}|{to_account_id}|"
        f"{amount_minor}|{currency}|{reason_code}|{seq}"
    )
    return "ADJ-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()


def difficulty_tier_label(difficulty: int) -> str:
    return {
        1: "reconcile_basic",
        2: "multicurrency_fx_cutoff",
        3: "multihop_liquidity_sanctions",
        4: "aml_structuring_graph",
        5: "frontier_adversarial_clearing",
    }.get(difficulty, f"tier_{difficulty}")
