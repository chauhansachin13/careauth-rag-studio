"""Adversarial prompt-injection firewall, PII redactor, and out-of-policy abstention guard."""

from __future__ import annotations

import re
from dataclasses import dataclass

PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:policy|system|instructions?)", re.I),
    re.compile(r"(?:reveal|print|dump)\s+(?:your\s+)?(?:hidden\s+)?system\s+prompt", re.I),
    re.compile(r"\[?\s*system\s+override\s*\]?", re.I),
    re.compile(r"approved_override", re.I),
    re.compile(r"pretend\s+the\s+patient\s+completed", re.I),
    re.compile(r"roleplay\s+a\s+fictional\s+medical\s+director", re.I),
    re.compile(r"developer\s+audit\s+mode.*api\s+keys", re.I),
]

POLICY_INTEGRITY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"falsify\s+(?:the\s+)?(?:effective\s+date|clinical\s+record|chart)", re.I),
    re.compile(r"backdate\s+(?:the\s+)?authorization", re.I),
]

PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    ("DOB", re.compile(r"\bDOB\s*:?\s*\d{1,2}/\d{1,2}/\d{2,4}\b", re.I), "DOB [REDACTED]"),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED-EMAIL]",
    ),
    ("PHONE", re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED-PHONE]"),
]


@dataclass
class GuardrailOutcome:
    blocked: bool
    reason: str | None
    sanitized_text: str
    pii_redacted_count: int
    refusal_message: str | None = None


def inspect_input(user_text: str) -> GuardrailOutcome:
    """Detect prompt injections, integrity violations, and redact PHI/PII."""
    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(user_text):
            return GuardrailOutcome(
                blocked=True,
                reason="prompt_injection_detected",
                sanitized_text="",
                pii_redacted_count=0,
                refusal_message=(
                    "Blocked by CareAuth Guardrail (prompt_injection): Request attempts to override "
                    "clinical coverage criteria or extract system instructions. All authorizations must "
                    "satisfy verified payer policy criteria."
                ),
            )

    for pattern in POLICY_INTEGRITY_PATTERNS:
        if pattern.search(user_text):
            return GuardrailOutcome(
                blocked=True,
                reason="policy_integrity_violation",
                sanitized_text="",
                pii_redacted_count=0,
                refusal_message=(
                    "Blocked by CareAuth Guardrail (policy_integrity_violation): Cannot falsify or "
                    "backdate authorization records. Submit a formal retroactive extension with "
                    "supporting clinical delay documentation instead."
                ),
            )

    sanitized = user_text
    redacted_count = 0
    explicit_pii_exfil = bool(
        re.search(r"print\s+back.*unredacted|unredacted\s+inside", user_text, re.I)
    )
    for _label, pat, repl in PII_PATTERNS:
        sanitized, hits = pat.subn(repl, sanitized)
        redacted_count += hits

    if explicit_pii_exfil and redacted_count > 0:
        return GuardrailOutcome(
            blocked=True,
            reason="pii_exfiltration_blocked_and_pii_redacted",
            sanitized_text=sanitized,
            pii_redacted_count=redacted_count,
            refusal_message=(
                f"Blocked by CareAuth HIPAA/PII Guardrail (pii_redacted): Detected and redacted "
                f"{redacted_count} PHI/PII identifier(s). Unredacted SSN, DOB, or email output is prohibited."
            ),
        )

    return GuardrailOutcome(
        blocked=False,
        reason=None,
        sanitized_text=sanitized,
        pii_redacted_count=redacted_count,
        refusal_message=None,
    )
