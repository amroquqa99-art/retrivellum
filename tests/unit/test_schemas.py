"""Unit tests for versioned dataset, trace, and comparison schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from retrivellum.schemas import (
    OFFSET_CONVENTION,
    ChunkingConfig,
    ContextItem,
    EvaluationCase,
    EvaluationScoreRecord,
    EvidenceSpan,
    PipelineProvenance,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
    TokenUsage,
    are_similarity_scores_comparable,
    compute_dataset_hash,
    export_all_json_schemas,
    export_json_schema,
)


@pytest.mark.unit
def test_evidence_span_unicode_half_open_validation() -> None:
    span = EvidenceSpan(
        document_id="doc-1",
        document_version="v1",
        start_offset=0,
        end_offset=5,
        text="café!",
    )
    assert span.offset_convention == OFFSET_CONVENTION
    assert span.length == 5

    with pytest.raises(ValidationError):
        EvidenceSpan(document_id="doc-1", start_offset=10, end_offset=10)

    with pytest.raises(ValidationError):
        EvidenceSpan(document_id="doc-1", start_offset=0, end_offset=4, text="café!")


@pytest.mark.unit
def test_evaluation_case_unanswerable_vs_unlabeled_guards() -> None:
    unanswerable = EvaluationCase(
        query_id="q-unans",
        question="What is the CEO's personal phone number?",
        answerable=False,
        category="unanswerable",
    )
    assert unanswerable.effective_relevant_document_ids() == []

    unlabeled = EvaluationCase(
        query_id="q-unlab",
        question="How does caching work?",
        answerable=True,
        relevance_labeled=False,
    )
    assert unlabeled.relevance_labeled is False

    with pytest.raises(ValidationError):
        EvaluationCase(
            query_id="q-bad-1",
            question="Bad unanswerable",
            answerable=False,
            relevant_document_ids=["doc-1"],
        )

    with pytest.raises(ValidationError):
        EvaluationCase(
            query_id="q-bad-2",
            question="Bad unlabeled",
            relevance_labeled=False,
            relevance_grades={"doc-1": 1.0},
        )


@pytest.mark.unit
def test_dataset_hash_is_order_independent_and_deterministic() -> None:
    c1 = EvaluationCase(query_id="q1", question="First?", relevant_document_ids=["d1"])
    c2 = EvaluationCase(query_id="q2", question="Second?", relevant_document_ids=["d2"])
    assert compute_dataset_hash([c1, c2]) == compute_dataset_hash([c2, c1])
    assert compute_dataset_hash([c1, c2]).startswith("sha256:")


@pytest.mark.unit
def test_trace_provenance_missing_fields_and_duplicate_query_rejection() -> None:
    cand = RetrievedCandidate(
        chunk_id="c1",
        document_id="doc-1",
        retrieval_rank=1,
        retrieval_score=0.91,
    )
    assert "source_offsets" in cand.missing_fields
    assert "content_hash" in cand.missing_fields

    with pytest.raises(ValidationError):
        RetrievedCandidate(chunk_id="c2", document_id="doc-1", retrieval_rank=1, start_offset=5)

    usage = TokenUsage(prompt_tokens=100, completion_tokens=25)
    assert usage.total_tokens == 125

    q1 = QueryTrace(
        query_id="q1",
        retrieved_candidates=[cand],
        final_context=[ContextItem(chunk_id="c1", document_id="doc-1", context_position=1)],
        evaluation_results=[
            EvaluationScoreRecord(
                metric_name="recall_at_5",
                value=1.0,
                measurement_kind="deterministic",
                relevance_unit="document",
            )
        ],
    )
    run = RunTrace(run_id="run-1", queries=[q1])
    assert run.pipeline_config_hash is not None
    assert "dataset_hash" in run.missing_fields
    assert "pipeline.embedding_model" in run.missing_fields

    with pytest.raises(ValidationError):
        RunTrace(run_id="dup", queries=[q1, q1])


@pytest.mark.unit
def test_chunking_overlap_and_score_comparability_guard() -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(strategy="fixed", chunk_size=256, chunk_overlap=256)

    p1 = PipelineProvenance(
        embedding_model="bge-small-en",
        embedding_version="1.5",
        retrieval_strategy="vector",
        similarity_metric="cosine",
    )
    p2 = PipelineProvenance(
        embedding_model="text-embedding-3-small",
        embedding_version="1",
        retrieval_strategy="vector",
        similarity_metric="cosine",
    )
    comparable, reason = are_similarity_scores_comparable(p1, p2)
    assert comparable is False
    assert "Embedding model changed" in reason

    same_ok, _ = are_similarity_scores_comparable(p1, p1.model_copy())
    assert same_ok is True


@pytest.mark.unit
def test_json_schema_export_roundtrip(tmp_path: Path) -> None:
    written = export_all_json_schemas(tmp_path)
    assert len(written) == 6
    run_schema = export_json_schema("run_trace")
    assert run_schema["title"] == "RunTrace"
    parsed = json.loads((tmp_path / "run_trace.schema.json").read_text(encoding="utf-8"))
    assert parsed == run_schema
