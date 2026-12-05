"""Versioned Pydantic schemas for framework-independent RAG execution traces."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TRACE_SCHEMA_VERSION = "1.0.0"

MeasurementKind = Literal["deterministic", "model_judged", "heuristic"]
RelevanceUnit = Literal["document", "chunk", "evidence_span", "response", "system"]
TraceStage = Literal["retrieval", "rerank", "context", "generation", "evaluation", "system"]


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        msg = f"{field_name} must be a non-empty string"
        raise ValueError(msg)
    return stripped


class ChunkingConfig(BaseModel):
    """Chunking strategy metadata recorded on a RAG pipeline trace."""

    model_config = ConfigDict(extra="allow")

    strategy: str | None = None
    chunk_size: int | None = Field(default=None, gt=0)
    chunk_overlap: int | None = Field(default=None, ge=0)
    unit: Literal["characters", "tokens", "sentences", "custom"] | None = None

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkingConfig:
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            msg = (
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"chunk_size ({self.chunk_size})"
            )
            raise ValueError(msg)
        return self


class PipelineProvenance(BaseModel):
    """Configuration provenance for the pipeline that produced a trace run."""

    model_config = ConfigDict(extra="allow")

    pipeline_name: str | None = None
    embedding_model: str | None = None
    embedding_version: str | None = None
    embedding_dimension: int | None = Field(default=None, gt=0)
    similarity_metric: Literal["cosine", "dot", "l2", "bm25", "hybrid", "custom"] | None = None
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval_strategy: str | None = None
    top_k: int | None = Field(default=None, gt=0)
    vector_db: dict[str, Any] = Field(default_factory=dict)
    reranker: dict[str, Any] = Field(default_factory=dict)
    generation_model: str | None = None
    prompt_template_version: str | None = None

    def missing_provenance_fields(self) -> list[str]:
        """Return core provenance fields that were not recorded."""
        tracked = {
            "embedding_model": self.embedding_model,
            "retrieval_strategy": self.retrieval_strategy,
            "chunking.strategy": self.chunking.strategy,
            "generation_model": self.generation_model,
            "prompt_template_version": self.prompt_template_version,
        }
        return [name for name, val in tracked.items() if val is None]


def are_similarity_scores_comparable(
    baseline: PipelineProvenance,
    candidate: PipelineProvenance,
) -> tuple[bool, str]:
    """Check whether raw retrieval similarity scores share an identical scale.

    Raw scores from different embedding models, versions, retrieval strategies,
    or similarity metrics must never be compared as if they share a unit scale.
    """
    if baseline.retrieval_strategy != candidate.retrieval_strategy:
        return (
            False,
            f"Retrieval strategy changed ({baseline.retrieval_strategy!r} -> "
            f"{candidate.retrieval_strategy!r})",
        )
    if baseline.embedding_model != candidate.embedding_model:
        return (
            False,
            f"Embedding model changed ({baseline.embedding_model!r} -> "
            f"{candidate.embedding_model!r})",
        )
    if baseline.embedding_version != candidate.embedding_version:
        return (
            False,
            f"Embedding version changed ({baseline.embedding_version!r} -> "
            f"{candidate.embedding_version!r})",
        )
    if baseline.similarity_metric != candidate.similarity_metric:
        return (
            False,
            f"Similarity metric changed ({baseline.similarity_metric!r} -> "
            f"{candidate.similarity_metric!r})",
        )
    if baseline.embedding_model is None or baseline.similarity_metric is None:
        return (
            False,
            "Missing embedding_model or similarity_metric provenance prevents score comparison",
        )
    return True, "Raw retrieval scores share identical model and similarity metric"


class RetrievedCandidate(BaseModel):
    """Single retrieved or reranked chunk candidate."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    document_version: str = "v1"
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, gt=0)
    content_hash: str | None = None
    retrieval_rank: int = Field(ge=1)
    retrieval_score: float | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = Field(default=None, ge=1)
    content_preview: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)

    @field_validator("chunk_id", "document_id", "document_version")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_offsets_and_missing(self) -> RetrievedCandidate:
        if (self.start_offset is None) != (self.end_offset is None):
            msg = "start_offset and end_offset must either both be provided or both be None"
            raise ValueError(msg)
        if (
            self.start_offset is not None
            and self.end_offset is not None
            and self.end_offset <= self.start_offset
        ):
            msg = (
                f"Invalid candidate span [{self.start_offset}, {self.end_offset}): "
                "end_offset must exceed start_offset"
            )
            raise ValueError(msg)
        recorded_missing = set(self.missing_fields)
        if self.start_offset is None:
            recorded_missing.add("source_offsets")
        if self.content_hash is None:
            recorded_missing.add("content_hash")
        if self.content_preview is None:
            recorded_missing.add("content_preview")
        self.missing_fields = sorted(recorded_missing)
        return self


class ContextItem(BaseModel):
    """Chunk or span actually placed into the generator prompt context."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    document_version: str = "v1"
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, gt=0)
    content_hash: str | None = None
    context_position: int = Field(ge=1)
    token_count: int | None = Field(default=None, ge=0)
    truncated: bool = False
    content_preview: str | None = None

    @field_validator("chunk_id", "document_id", "document_version")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_offsets(self) -> ContextItem:
        if (self.start_offset is None) != (self.end_offset is None):
            msg = "start_offset and end_offset must either both be provided or both be None"
            raise ValueError(msg)
        if (
            self.start_offset is not None
            and self.end_offset is not None
            and self.end_offset <= self.start_offset
        ):
            msg = (
                f"Invalid context span [{self.start_offset}, {self.end_offset}): "
                "end_offset must exceed start_offset"
            )
            raise ValueError(msg)
        return self


class StageDurations(BaseModel):
    """Stage execution latencies in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    retrieval_ms: float | None = Field(default=None, ge=0.0)
    rerank_ms: float | None = Field(default=None, ge=0.0)
    generation_ms: float | None = Field(default=None, ge=0.0)
    total_ms: float | None = Field(default=None, ge=0.0)


class TokenUsage(BaseModel):
    """Token consumption metrics for a query execution."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _populate_total(self) -> TokenUsage:
        if (
            self.total_tokens is None
            and self.prompt_tokens is not None
            and self.completion_tokens is not None
        ):
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self


class CostEstimate(BaseModel):
    """Estimated inference cost for a query execution."""

    model_config = ConfigDict(extra="forbid")

    currency: str = "USD"
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    pricing_source: str | None = None


class TraceError(BaseModel):
    """Structured pipeline or evaluation failure recorded on a query trace."""

    model_config = ConfigDict(extra="forbid")

    stage: TraceStage
    error_type: str
    message: str
    recoverable: bool = False

    @field_validator("error_type", "message")
    @classmethod
    def _validate_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))


class EvaluationScoreRecord(BaseModel):
    """Metric evaluation record distinguishing deterministic vs. model-judged measurements."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    value: float | None = None
    measurement_kind: MeasurementKind
    relevance_unit: RelevanceUnit = "document"
    evaluator_model: str | None = None
    evaluator_version: str | None = None
    evaluator_prompt_version: str | None = None
    evaluator_config: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None

    @field_validator("metric_name")
    @classmethod
    def _validate_metric_name(cls, value: str) -> str:
        return _require_non_empty(value, "metric_name")

    @model_validator(mode="after")
    def _validate_value_or_error(self) -> EvaluationScoreRecord:
        if self.value is None and self.error is None:
            msg = f"EvaluationScoreRecord '{self.metric_name}' must specify either value or error"
            raise ValueError(msg)
        return self


class QueryTrace(BaseModel):
    """Complete stage-by-stage execution trace for a single query."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question: str | None = None
    retrieved_candidates: list[RetrievedCandidate] = Field(default_factory=list)
    reranked_candidates: list[RetrievedCandidate] | None = None
    final_context: list[ContextItem] = Field(default_factory=list)
    generated_response: str | None = None
    citations: list[str] = Field(default_factory=list)
    stage_durations: StageDurations = Field(default_factory=StageDurations)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_estimate: CostEstimate = Field(default_factory=CostEstimate)
    errors: list[TraceError] = Field(default_factory=list)
    evaluation_results: list[EvaluationScoreRecord] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)

    @field_validator("query_id")
    @classmethod
    def _validate_query_id(cls, value: str) -> str:
        return _require_non_empty(value, "query_id")

    @model_validator(mode="after")
    def _record_missing_fields(self) -> QueryTrace:
        recorded = set(self.missing_fields)
        if self.question is None:
            recorded.add("question")
        if self.generated_response is None:
            recorded.add("generated_response")
        if self.stage_durations.total_ms is None and self.stage_durations.retrieval_ms is None:
            recorded.add("stage_durations")
        self.missing_fields = sorted(recorded)
        return self

    def has_stage_error(self, stage: TraceStage | None = None) -> bool:
        """Return True if any non-recoverable or matching stage error occurred."""
        if stage is None:
            return bool(self.errors)
        return any(err.stage == stage for err in self.errors)


class RunTrace(BaseModel):
    """Top-level trace bundle for a pipeline run across an evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = TRACE_SCHEMA_VERSION
    run_id: str
    dataset_id: str | None = None
    dataset_version: str | None = None
    dataset_hash: str | None = None
    corpus_id: str | None = None
    corpus_version: str | None = None
    corpus_hash: str | None = None
    pipeline_config_hash: str | None = None
    git_commit_sha: str | None = None
    pipeline: PipelineProvenance = Field(default_factory=PipelineProvenance)
    missing_fields: list[str] = Field(default_factory=list)
    provenance_notes: list[str] = Field(default_factory=list)
    queries: list[QueryTrace] = Field(default_factory=list)

    @field_validator("run_id", "schema_version")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_unique_queries_and_provenance(self) -> RunTrace:
        seen: set[str] = set()
        for q in self.queries:
            if q.query_id in seen:
                msg = f"Duplicate query_id '{q.query_id}' in RunTrace '{self.run_id}'"
                raise ValueError(msg)
            seen.add(q.query_id)

        if self.pipeline_config_hash is None:
            payload = json.dumps(
                self.pipeline.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            self.pipeline_config_hash = f"sha256:{sha256(payload).hexdigest()}"

        recorded = set(self.missing_fields)
        for field_name in ("dataset_hash", "corpus_hash", "git_commit_sha"):
            if getattr(self, field_name) is None:
                recorded.add(field_name)
        for prov_field in self.pipeline.missing_provenance_fields():
            recorded.add(f"pipeline.{prov_field}")
        self.missing_fields = sorted(recorded)
        return self
