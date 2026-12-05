"""Sensitive pattern and PII redaction utilities for exported reports."""

from __future__ import annotations

import os
import re

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:PRIVATE_KEY]",
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "[REDACTED:API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[REDACTED:GITHUB_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:AWS_KEY]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b", re.IGNORECASE), "Bearer [REDACTED:TOKEN]"),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED:EMAIL]",
    ),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED:SSN]"),
)


def is_redaction_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether report redaction is active (defaults to True)."""
    if explicit is not None:
        return explicit
    env = os.getenv("RETRIVELLUM_REDACT_SECRETS", "true").strip().lower()
    return env not in {"0", "false", "no", "off"}


def redact_sensitive_text(text: str, *, enabled: bool | None = None) -> str:
    """Redact common API keys, private keys, tokens, emails, and SSNs from text."""
    if not is_redaction_enabled(enabled) or not text:
        return text
    sanitized = text
    for pattern, replacement in _REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized
