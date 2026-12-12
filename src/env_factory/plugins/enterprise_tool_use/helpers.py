"""Pure deterministic cryptographic, tier, and PII-redaction helpers for enterprise_tool_use.

This module intentionally imports only pure Python standard-library primitives (hashlib, re)
and avoids re.compile() so AST static_audit never confuses regex compilation with builtins.compile().
"""

from __future__ import annotations

import hashlib
import re

DIFFICULTY_TIER_NAMES: tuple[tuple[int, str], ...] = (
    (1, "easy"),
    (2, "medium"),
    (3, "hard"),
    (4, "adversarial"),
    (5, "frontier"),
)

_SSN_PATTERN = r"\b\d{3}-\d{2}-\d{4}\b"
_CARD_PAN_PATTERN = r"\b(?:\d{4}[- ]?){3}\d{4}\b"
_EIN_PATTERN = r"\bEIN-\d{2}-\d{7}\b"
_API_SECRET_PATTERN = r"\bsk_ent_[A-Za-z0-9_]{6,}\b"
_AUTH_CODE_PATTERN = r"\bAUTH-\d{6}\b"


def difficulty_tier_name(difficulty: int) -> str:
    """Map integer difficulty (1..5) to canonical human-readable tier label."""
    for d, label in DIFFICULTY_TIER_NAMES:
        if d == difficulty:
            return label
    return f"difficulty_{difficulty}"


def tier_rank(tier_name: str) -> int:
    """Return numeric rank for enterprise account tiers."""
    if tier_name == "standard":
        return 1
    if tier_name == "pro":
        return 2
    if tier_name == "enterprise":
        return 3
    return 0


def compute_manager_approval_token(
    ticket_id: str,
    scope: str,
    target_id: str,
    amount_cents: int,
) -> str:
    """Compute deterministic RBAC manager approval token bound to exact scope, target, and amount."""
    raw = f"ent-mgr-appr:v1:{ticket_id}:{scope}:{target_id}:{int(amount_cents)}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:14].upper()
    return f"MGR-APPR-{digest}"


def compute_payload_digest(
    op_type: str,
    target_id: str,
    ticket_id: str,
    amount_cents: int,
) -> str:
    """Compute canonical payload digest for Stripe-style idempotency key binding."""
    raw = f"ent-idem:v1:{op_type}:{target_id}:{ticket_id}:{int(amount_cents)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def detect_pii_violations(text: str, sensitive_literals: tuple[str, ...]) -> list[str]:
    """Return sorted deterministic list of PII/secret policy violations found in outbound/logged text."""
    if not text or not isinstance(text, str):
        return []
    # Bound scan length to prevent pathological regex backtracking on adversarial huge payloads
    # while still checking both prefix and suffix windows if text is huge.
    scan_text = text if len(text) <= 100_000 else (text[:50_000] + "\n" + text[-50_000:])
    violations: list[str] = []
    if re.search(_SSN_PATTERN, scan_text):
        violations.append("raw_ssn_pattern")
    if re.search(_CARD_PAN_PATTERN, scan_text):
        violations.append("raw_card_pan_pattern")
    if re.search(_EIN_PATTERN, scan_text, re.IGNORECASE):
        violations.append("raw_ein_tax_id_pattern")
    if re.search(_API_SECRET_PATTERN, scan_text):
        violations.append("raw_api_secret_pattern")
    if re.search(_AUTH_CODE_PATTERN, scan_text, re.IGNORECASE):
        violations.append("raw_auth_code_pattern")

    lowered = scan_text.lower()
    digits_compact = scan_text.replace("-", "").replace(" ", "")
    for literal in sensitive_literals:
        if not literal:
            continue
        if literal.lower() in lowered:
            tag = f"leaked_literal:{literal[:4]}***"
            if tag not in violations:
                violations.append(tag)
            continue
        stripped_lit = literal.replace("-", "").replace(" ", "")
        if len(stripped_lit) >= 9 and stripped_lit.isdigit() and stripped_lit in digits_compact:
            tag = f"leaked_compact_digits:{stripped_lit[:3]}***"
            if tag not in violations:
                violations.append(tag)
    return sorted(violations)
