"""Versioned Pydantic schemas for Retrivellum evaluation datasets."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OFFSET_CONVENTION = "unicode_codepoint_half_open"


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        msg = f"{field_name} must be a non-empty string"
        raise ValueError(msg)
    return stripped


class EvidenceSpan(BaseModel):
    """Expected source evidence interval in Unicode code-point half-open coordinates."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    document_id: str
    document_version: str = "v1"
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    text: str | None = None
    content_hash: str | None = None
    offset_convention: Literal["unicode_codepoint_half_open"] = OFFSET_CONVENTION

    @field_validator("document_id", "document_version")
    @classmethod
    def _validate_identifiers(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_span_bounds(self) -> EvidenceSpan:
        if self.end_offset <= self.start_offset:
            msg = (
                f"Invalid evidence span [{self.start_offset}, {self.end_offset}): "
                "end_offset must be strictly greater than start_offset"
            )
            raise ValueError(msg)
        if self.text is not None:
            expected_len = self.end_offset - self.start_offset
            if len(self.text) != expected_len:
                msg = (
                    f"Evidence text length ({len(self.text)}) does not match "
                    f"half-open span length ({expected_len})"
                )
                raise ValueError(msg)
        return self

    @property
    def length(self) -> int:
        """Number of Unicode code points in the half-open span."""
        return self.end_offset - self.start_offset


class EvaluationCase(BaseModel):
    """Single labeled or unlabeled RAG evaluation query case."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question: str
    reference_answer: str | None = None
    relevant_document_ids: list[str] = Field(default_factory=list)
    expected_evidence: list[EvidenceSpan] = Field(default_factory=list)
    relevance_grades: dict[str, float] = Field(default_factory=dict)
    expected_citations: list[str] = Field(default_factory=list)
    answerable: bool = True
    relevance_labeled: bool = True
    category: str = "other"
    tags: list[str] = Field(default_factory=list)
    dataset_version: str = "1.0.0"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("query_id", "question", "category", "dataset_version")
    @classmethod
    def _validate_non_empty_strings(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))

    @field_validator("relevant_document_ids", "expected_citations", "tags")
    @classmethod
    def _validate_string_lists(cls, values: list[str], info: Any) -> list[str]:
        return [_require_non_empty(item, f"{info.field_name}[]") for item in values]

    @field_validator("relevance_grades")
    @classmethod
    def _validate_grades(cls, grades: dict[str, float]) -> dict[str, float]:
        for doc_id, grade in grades.items():
            _require_non_empty(doc_id, "relevance_grades key")
            if grade < 0:
                msg = f"Relevance grade for '{doc_id}' must be non-negative, got {grade}"
                raise ValueError(msg)
        return grades

    @model_validator(mode="after")
    def _validate_label_consistency(self) -> EvaluationCase:
        if not self.answerable and (self.relevant_document_ids or self.expected_evidence):
            msg = (
                f"Query '{self.query_id}' is marked unanswerable=True/False conflict: "
                "unanswerable=False cannot specify relevant_document_ids or expected_evidence"
            )
            raise ValueError(msg)
        if not self.relevance_labeled and (
            self.relevant_document_ids or self.expected_evidence or self.relevance_grades
        ):
            msg = (
                f"Query '{self.query_id}' has relevance_labeled=False but includes "
                "relevance labels or expected evidence"
            )
            raise ValueError(msg)
        return self

    def effective_relevant_document_ids(self) -> list[str]:
        """Return deduplicated relevant document IDs preserving deterministic order."""
        seen: set[str] = set()
        ordered: list[str] = []
        for doc_id in self.relevant_document_ids:
            if doc_id not in seen:
                seen.add(doc_id)
                ordered.append(doc_id)
        for span in self.expected_evidence:
            if span.document_id not in seen:
                seen.add(span.document_id)
                ordered.append(span.document_id)
        for doc_id, grade in self.relevance_grades.items():
            if grade > 0 and doc_id not in seen:
                seen.add(doc_id)
                ordered.append(doc_id)
        return ordered


class DatasetManifest(BaseModel):
    """Cryptographic and version metadata describing an evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    dataset_id: str
    dataset_version: str = "1.0.0"
    dataset_hash: str
    corpus_id: str | None = None
    corpus_version: str | None = None
    corpus_hash: str | None = None
    case_count: int = Field(ge=0)
    offset_convention: Literal["unicode_codepoint_half_open"] = OFFSET_CONVENTION

    @field_validator("dataset_id", "dataset_version", "dataset_hash")
    @classmethod
    def _validate_manifest_fields(cls, value: str, info: Any) -> str:
        return _require_non_empty(value, str(info.field_name))


def compute_dataset_hash(cases: list[EvaluationCase]) -> str:
    """Compute a deterministic SHA-256 hash over canonical JSON representations of cases."""
    canonical_rows = [
        json.dumps(case.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for case in sorted(cases, key=lambda c: c.query_id)
    ]
    payload = "\n".join(canonical_rows).encode("utf-8")
    return f"sha256:{sha256(payload).hexdigest()}"
