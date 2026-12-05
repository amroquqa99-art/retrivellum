"""Versioned Pydantic schemas for run manifests, compatibility checks, and comparison diffs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.schemas.trace import MeasurementKind, PipelineProvenance, RelevanceUnit


class RunManifest(BaseModel):
    """Reproducible summary manifest for an imported or executed RAG run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    run_id: str
    dataset_id: str | None = None
    dataset_version: str | None = None
    dataset_hash: str | None = None
    corpus_id: str | None = None
    corpus_version: str | None = None
    corpus_hash: str | None = None
    pipeline_config_hash: str
    git_commit_sha: str | None = None
    query_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    pipeline: PipelineProvenance = Field(default_factory=PipelineProvenance)
    missing_fields: list[str] = Field(default_factory=list)


class ComparisonCompatibility(BaseModel):
    """Pre-comparison compatibility verdict between baseline and candidate runs."""

    model_config = ConfigDict(extra="forbid")

    compatible: bool
    corpus_changed: bool = False
    scores_comparable: bool = False
    score_comparability_reason: str = ""
    incompatibilities: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MetricDelta(BaseModel):
    """Paired aggregate or per-query metric comparison between baseline and candidate."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    measurement_kind: MeasurementKind = "deterministic"
    relevance_unit: RelevanceUnit = "document"
    baseline_value: float | None = None
    candidate_value: float | None = None
    absolute_delta: float | None = None
    relative_delta: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    sample_count: int = Field(default=0, ge=0)


QueryComparisonStatus = Literal[
    "improved",
    "regressed",
    "unchanged",
    "incomparable",
    "missing_baseline",
    "missing_candidate",
    "system_error",
    "evaluation_error",
]


class PipelineConfigDiff(BaseModel):
    """Structured difference between baseline and candidate pipeline configurations."""

    model_config = ConfigDict(extra="forbid")

    changed_fields: dict[str, tuple[Any, Any]] = Field(default_factory=dict)
    raw_scores_comparable: bool = False
    raw_score_note: str = ""
