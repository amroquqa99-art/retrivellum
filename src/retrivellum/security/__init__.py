"""Security and privacy utilities for Retrivellum."""

from retrivellum.security.guards import (
    DEFAULT_MAX_INPUT_MB,
    PaidProviderBlockedError,
    SecurityGuardError,
    enforce_file_size_limit,
    ensure_paid_inference_authorized,
    ensure_safe_path,
    get_max_input_bytes,
    wrap_untrusted_evidence,
)
from retrivellum.security.redaction import is_redaction_enabled, redact_sensitive_text

__all__ = [
    "DEFAULT_MAX_INPUT_MB",
    "PaidProviderBlockedError",
    "SecurityGuardError",
    "enforce_file_size_limit",
    "ensure_paid_inference_authorized",
    "ensure_safe_path",
    "get_max_input_bytes",
    "is_redaction_enabled",
    "redact_sensitive_text",
    "wrap_untrusted_evidence",
]
