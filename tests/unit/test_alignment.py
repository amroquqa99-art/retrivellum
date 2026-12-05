"""Comprehensive unit tests for source-level evidence alignment."""

from __future__ import annotations

import pytest

from retrivellum.alignment import (
    SpanInterval,
    align_query_evidence,
    merge_span_intervals,
    subtract_span_intervals,
    union_span_length,
)
from retrivellum.schemas import EvaluationCase, EvidenceSpan, QueryTrace, RetrievedCandidate


@pytest.mark.unit
def test_span_interval_union_and_subtraction() -> None:
    spans = [
        SpanInterval("d1", "v1", 0, 20),
        SpanInterval("d1", "v1", 15, 40),
        SpanInterval("d1", "v1", 50, 60),
    ]
    merged = merge_span_intervals(spans)
    assert [(s.start_offset, s.end_offset) for s in merged] == [(0, 40), (50, 60)]
    assert union_span_length(spans) == 50

    target = SpanInterval("d1", "v1", 10, 55)
    uncovered = subtract_span_intervals(target, merged)
    assert [(u.start_offset, u.end_offset) for u in uncovered] == [(40, 50)]


@pytest.mark.unit
def test_split_and_merged_chunks_across_chunking_boundaries() -> None:
    case = EvaluationCase(
        query_id="q-split",
        question="Refund terms?",
        relevant_document_ids=["doc1"],
        expected_evidence=[EvidenceSpan(document_id="doc1", start_offset=10, end_offset=90)],
    )
    # Baseline: one big chunk [0, 100)
    base_trace = QueryTrace(
        query_id="q-split",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="base-chunk-1",
                document_id="doc1",
                start_offset=0,
                end_offset=100,
                retrieval_rank=1,
            )
        ],
    )
    # Candidate: split into two smaller chunks [0, 50) and [45, 95)
    cand_trace = QueryTrace(
        query_id="q-split",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="cand-chunk-a",
                document_id="doc1",
                start_offset=0,
                end_offset=50,
                retrieval_rank=1,
            ),
            RetrievedCandidate(
                chunk_id="cand-chunk-b",
                document_id="doc1",
                start_offset=45,
                end_offset=95,
                retrieval_rank=2,
            ),
        ],
    )

    split_res = align_query_evidence(case, base_trace, cand_trace)
    assert split_res.split_groups == 1
    assert split_res.baseline_expected_coverage == 1.0
    assert split_res.candidate_expected_coverage == 1.0
    assert split_res.links[0].classification == "split"
    assert split_res.links[0].candidate_chunk_ids == ["cand-chunk-a", "cand-chunk-b"]

    # Reverse direction: 2 baseline chunks merged into 1 candidate chunk
    merge_res = align_query_evidence(case, cand_trace, base_trace)
    assert merge_res.merged_groups == 1
    assert merge_res.links[0].classification == "merged"
    assert merge_res.links[0].baseline_chunk_ids == ["cand-chunk-a", "cand-chunk-b"]


@pytest.mark.unit
def test_lost_gained_moved_reordered_and_partial_evidence() -> None:
    case = EvaluationCase(
        query_id="q-partial",
        question="SLA?",
        relevant_document_ids=["doc1"],
        expected_evidence=[EvidenceSpan(document_id="doc1", start_offset=20, end_offset=60)],
    )
    base = QueryTrace(
        query_id="q-partial",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="b1",
                document_id="doc1",
                start_offset=20,
                end_offset=60,
                retrieval_rank=1,
            ),
            RetrievedCandidate(
                chunk_id="b2-lost",
                document_id="doc2",
                start_offset=0,
                end_offset=30,
                retrieval_rank=2,
            ),
        ],
    )
    cand = QueryTrace(
        query_id="q-partial",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="c1-partial",
                document_id="doc1",
                start_offset=30,
                end_offset=60,
                retrieval_rank=2,
            ),
            RetrievedCandidate(
                chunk_id="c3-gained",
                document_id="doc3",
                start_offset=0,
                end_offset=25,
                retrieval_rank=1,
            ),
        ],
    )
    res = align_query_evidence(case, base, cand)
    assert res.baseline_expected_coverage == pytest.approx(1.0)
    assert res.candidate_expected_coverage == pytest.approx(0.75)
    assert res.coverage_delta == pytest.approx(-0.25)
    assert res.lost_chunk_ids == ["b2-lost"]
    assert res.gained_chunk_ids == ["c3-gained"]
    assert res.expected_span_details[0].status == "partially_retained"
    assert res.expected_span_details[0].uncovered_candidate_subspans == [(20, 30)]
    classifications = {link.classification for link in res.links}
    assert {"partially_retained", "lost", "gained"}.issubset(classifications)


@pytest.mark.unit
def test_cross_version_refuses_exact_offsets_without_mapper() -> None:
    case = EvaluationCase(
        query_id="q-ver",
        question="Retention?",
        relevant_document_ids=["doc1"],
        expected_evidence=[
            EvidenceSpan(
                document_id="doc1",
                document_version="v1",
                start_offset=10,
                end_offset=40,
            )
        ],
    )
    base = QueryTrace(
        query_id="q-ver",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="b1",
                document_id="doc1",
                document_version="v1",
                start_offset=10,
                end_offset=40,
                retrieval_rank=1,
                content_preview="Enterprise plans retain audit logs for 365 days",
            )
        ],
    )
    cand = QueryTrace(
        query_id="q-ver",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="c1",
                document_id="doc1",
                document_version="v2",
                start_offset=10,
                end_offset=40,
                retrieval_rank=1,
                content_preview="Enterprise plans retain audit logs for 365 days",
            )
        ],
    )

    no_map_res = align_query_evidence(case, base, cand)
    assert no_map_res.expected_span_details[0].status == "unverified"
    assert no_map_res.warnings

    # With an explicit version offset mapper, exact span alignment succeeds
    def _mapper(doc_id: str, v_from: str, v_to: str, start: int, end: int) -> tuple[int, int]:
        return (start, end)

    mapped_res = align_query_evidence(case, base, cand, version_mapper=_mapper)
    assert mapped_res.expected_span_details[0].status == "preserved"
    assert mapped_res.candidate_expected_coverage == 1.0


@pytest.mark.unit
def test_hash_and_ambiguous_approximate_alignment() -> None:
    base = QueryTrace(
        query_id="q-hash",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="b-hash",
                document_id="doc1",
                content_hash="sha256:abc",
                retrieval_rank=1,
            ),
            RetrievedCandidate(
                chunk_id="b-approx",
                document_id="doc2",
                retrieval_rank=2,
                content_preview="cloudstore refund eligibility period is thirty calendar days",
            ),
        ],
    )
    cand = QueryTrace(
        query_id="q-hash",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="c-hash",
                document_id="doc1",
                content_hash="sha256:abc",
                retrieval_rank=1,
            ),
            RetrievedCandidate(
                chunk_id="c-approx-1",
                document_id="doc2",
                retrieval_rank=2,
                content_preview="cloudstore refund eligibility period is thirty days total",
            ),
            RetrievedCandidate(
                chunk_id="c-approx-2",
                document_id="doc2",
                retrieval_rank=3,
                content_preview="cloudstore refund eligibility period spans thirty calendar",
            ),
        ],
    )

    res = align_query_evidence(None, base, cand, approx_threshold=0.5)
    by_cls = {link.classification: link for link in res.links}
    assert by_cls["preserved"].matching_method == "content_hash"
    assert by_cls["preserved"].verified is True
    assert "ambiguous" in by_cls
    assert by_cls["ambiguous"].verified is False
    assert res.ambiguous_count >= 1
