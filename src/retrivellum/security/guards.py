"""Path safety, input bounds, prompt-data isolation, and offline provider guards."""

from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_MAX_INPUT_MB = 50
BYTES_PER_MIB = 1024 * 1024

_CONTROL_TAG_RE = re.compile(r"</?untrusted_evidence[^>]*>", re.IGNORECASE)


class SecurityGuardError(ValueError):
    """Raised when an input path or file violates safety or resource bounds."""


class PaidProviderBlockedError(PermissionError):
    """Raised when a billable external provider is invoked in offline mode or without opt-in."""


def get_max_input_bytes(override_mb: int | None = None) -> int:
    """Resolve the maximum allowed input file size in bytes."""
    if override_mb is not None:
        if override_mb <= 0:
            msg = f"max_input_mb must be positive, got {override_mb}"
            raise SecurityGuardError(msg)
        return override_mb * BYTES_PER_MIB

    env_val = os.getenv("RETRIVELLUM_MAX_INPUT_MB")
    if env_val is not None:
        try:
            parsed = int(env_val)
        except ValueError as exc:
            msg = f"Invalid RETRIVELLUM_MAX_INPUT_MB value: {env_val!r}"
            raise SecurityGuardError(msg) from exc
        if parsed <= 0:
            msg = f"RETRIVELLUM_MAX_INPUT_MB must be positive, got {parsed}"
            raise SecurityGuardError(msg)
        return parsed * BYTES_PER_MIB

    return DEFAULT_MAX_INPUT_MB * BYTES_PER_MIB


def ensure_safe_path(path: Path, base_dir: Path | None = None) -> Path:
    """Resolve path safely and reject null bytes or traversal outside base_dir."""
    raw = str(path)
    if "\x00" in raw:
        msg = "Path contains null byte"
        raise SecurityGuardError(msg)

    resolved = path.resolve()
    if base_dir is not None:
        base_resolved = base_dir.resolve()
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            msg = f"Path '{path}' escapes allowed base directory '{base_dir}'"
            raise SecurityGuardError(msg) from exc
    return resolved


def enforce_file_size_limit(path: Path, max_bytes: int | None = None) -> int:
    """Verify that path is a regular file within the configured size limit."""
    limit = max_bytes if max_bytes is not None else get_max_input_bytes()
    if not path.exists():
        msg = f"Input file does not exist: {path}"
        raise FileNotFoundError(msg)
    if not path.is_file():
        msg = f"Input path is not a regular file: {path}"
        raise SecurityGuardError(msg)
    size = path.stat().st_size
    if size > limit:
        msg = f"Input file '{path}' ({size} bytes) exceeds maximum limit ({limit} bytes)"
        raise SecurityGuardError(msg)
    return size


def ensure_paid_inference_authorized(
    *,
    provider_name: str,
    explicit_opt_in: bool = False,
) -> None:
    """Block paid external inference calls unless offline=false and explicit opt-in is granted."""
    offline_raw = os.getenv("RETRIVELLUM_OFFLINE", "true").strip().lower()
    offline = offline_raw not in {"0", "false", "no", "off"}
    allow_paid_raw = os.getenv("RETRIVELLUM_ALLOW_PAID_INFERENCE", "false").strip().lower()
    allow_paid = allow_paid_raw in {"1", "true", "yes", "on"}

    if offline:
        msg = (
            f"Blocked external provider '{provider_name}': RETRIVELLUM_OFFLINE is enabled. "
            "Set RETRIVELLUM_OFFLINE=false and RETRIVELLUM_ALLOW_PAID_INFERENCE=true with "
            "explicit opt-in to authorize billable inference."
        )
        raise PaidProviderBlockedError(msg)
    if not allow_paid or not explicit_opt_in:
        msg = (
            f"Blocked external provider '{provider_name}': explicit authorization required "
            "(RETRIVELLUM_ALLOW_PAID_INFERENCE=true and explicit_opt_in=True)."
        )
        raise PaidProviderBlockedError(msg)


def wrap_untrusted_evidence(text: str) -> str:
    """Isolate untrusted retrieved/generated text inside non-executable data delimiters."""
    cleaned = _CONTROL_TAG_RE.sub("[STRIPPED_TAG]", text)
    return f"<untrusted_evidence>\n{cleaned}\n</untrusted_evidence>"
