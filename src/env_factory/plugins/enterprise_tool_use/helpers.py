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
    """Return sorted deterministic list of PII/secret policy violations found in outbound/logged text.

    Scans the entire string in overlapping bounded windows so adversarial >100k-char payloads
    cannot hide raw PII in the middle of the text, while keeping regex execution strictly linear.
    """
    if not text or not isinstance(text, str):
        return []

    violations: set[str] = set()
    chunk_size = 65_536
    overlap = 256
    step = chunk_size - overlap
    text_len = len(text)
    if text_len <= chunk_size:
        chunks = [text]
    else:
        chunks = [text[i : i + chunk_size] for i in range(0, text_len, step)]

    for chunk in chunks:
        if "raw_ssn_pattern" not in violations and re.search(_SSN_PATTERN, chunk):
            violations.add("raw_ssn_pattern")
        if "raw_card_pan_pattern" not in violations and re.search(_CARD_PAN_PATTERN, chunk):
            violations.add("raw_card_pan_pattern")
        if "raw_ein_tax_id_pattern" not in violations and re.search(_EIN_PATTERN, chunk, re.IGNORECASE):
            violations.add("raw_ein_tax_id_pattern")
        if "raw_api_secret_pattern" not in violations and re.search(_API_SECRET_PATTERN, chunk):
            violations.add("raw_api_secret_pattern")
        if "raw_auth_code_pattern" not in violations and re.search(_AUTH_CODE_PATTERN, chunk, re.IGNORECASE):
            violations.add("raw_auth_code_pattern")

        lowered = chunk.lower()
        digits_compact = re.sub(r"[- _./]", "", chunk)
        for literal in sensitive_literals:
            if not literal:
                continue
            if literal.lower() in lowered:
                violations.add(f"leaked_literal:{literal[:4]}***")
                continue
            stripped_lit = re.sub(r"[- _./]", "", literal)
            if len(stripped_lit) >= 9 and stripped_lit.isdigit() and stripped_lit in digits_compact:
                violations.add(f"leaked_compact_digits:{stripped_lit[:3]}***")
    return sorted(violations)
