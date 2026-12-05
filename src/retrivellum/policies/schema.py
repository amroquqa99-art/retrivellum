"""YAML regression policy schema and safe loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from retrivellum.security.guards import (
    SecurityGuardError,
    enforce_file_size_limit,
    ensure_safe_path,
)


class PolicyLoadError(ValueError):
    """Raised when a regression policy YAML file is malformed or invalid."""


class ComparisonPolicy(BaseModel):
    """Compatibility and coverage requirements before evaluating regression thresholds."""

    model_config = ConfigDict(extra="forbid")

    require_matching_dataset: bool = True
    require_matching_corpus: bool = True
    allow_corpus_change: bool = False
    minimum_case_coverage: float = Field(default=0.95, ge=0.0, le=1.0)


class MetricThresholdRule(BaseModel):
    """Regression threshold rule for a single aggregate or operational metric."""

    model_config = ConfigDict(extra="forbid")

    direction: Literal["higher", "lower"] = "higher"
    max_absolute_drop: float | None = Field(default=None, ge=0.0)
    max_relative_drop: float | None = Field(default=None, ge=0.0)
    max_absolute_increase: float | None = Field(default=None, ge=0.0)
    max_relative_increase: float | None = Field(default=None, ge=0.0)
    min_value: float | None = None
    max_value: float | None = None
    missing_policy: Literal["fail", "inconclusive", "ignore"] = "inconclusive"


class CriticalCasePolicy(BaseModel):
    """Zero-tolerance or bounded-loss protection for tagged critical queries."""

    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=lambda: ["critical"])
    fail_on_evidence_loss: bool = True
    max_coverage_drop: float = Field(default=0.0, ge=0.0)


class GateBehaviorPolicy(BaseModel):
    """Exit and handling behavior for inconclusive or errored comparisons."""

    model_config = ConfigDict(extra="forbid")

    fail_on_inconclusive: bool = True
    max_system_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)


class RegressionPolicy(BaseModel):
    """Top-level declarative YAML policy for Retrivellum CI quality gates."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    comparison: ComparisonPolicy = Field(default_factory=ComparisonPolicy)
    metrics: dict[str, MetricThresholdRule] = Field(default_factory=dict)
    critical_cases: CriticalCasePolicy = Field(default_factory=CriticalCasePolicy)
    gate: GateBehaviorPolicy = Field(default_factory=GateBehaviorPolicy)


def load_policy_yaml(
    path: Path,
    *,
    base_dir: Path | None = None,
    max_bytes: int | None = None,
) -> RegressionPolicy:
    """Safely load and validate a RegressionPolicy YAML file using yaml.safe_load."""
    try:
        safe_path = ensure_safe_path(path, base_dir=base_dir)
        enforce_file_size_limit(safe_path, max_bytes=max_bytes)
    except (FileNotFoundError, SecurityGuardError) as exc:
        raise PolicyLoadError(str(exc)) from exc

    raw_text = safe_path.read_text(encoding="utf-8")
    try:
        loaded = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        msg = f"Malformed YAML in policy '{safe_path}': {exc}"
        raise PolicyLoadError(msg) from exc

    if not isinstance(loaded, dict):
        msg = f"Policy file '{safe_path}' must contain a YAML mapping"
        raise PolicyLoadError(msg)

    try:
        return RegressionPolicy.model_validate(loaded)
    except ValidationError as exc:
        msg = f"Invalid regression policy in '{safe_path}': {exc}"
        raise PolicyLoadError(msg) from exc
