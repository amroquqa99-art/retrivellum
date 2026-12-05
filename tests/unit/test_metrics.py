"""Hand-calculated unit tests for retrieval, generation, and operational metrics."""

from __future__ import annotations

import math

import pytest

from retrivellum.evaluation import (
    abstention_accuracy,
    aggregate_retrieval_metrics,
    average_precision,
    citation_validity,
    compute_operational_metrics,
    compute_rank_displacement,
    duplicate_retrieval_rate,
    evaluate_query_generation,
    evaluate_query_retrieval,
    exact_match,
    expected_citation_coverage,
    hit_rate_at_k,
    ndcg_at_k,
    normalized_token_f1,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevant_evidence_retention_and_loss,
    span_evidence_coverage,
)
from retrivellum.schemas import (
    ContextItem,
    CostEstimate,
    EvaluationCase,
    EvidenceSpan,
    QueryTrace,
    RetrievedCandidate,
    StageDurations,
    TokenUsage,
    TraceError,
)


@pytest.mark.unit
def test_hand_calculated_ir_metrics_and_duplicate_deduplication() -> None:
    # Retrieved order with duplicate 'd1': ['d2', 'd1', 'd1', 'd3', 'd4']
    # Deduplicated: ['d2', 'd1', 'd3', 'd4']
    # Relevant: ['d1', 'd3', 'd5']
    retrieved = ["d2", "d1", "d1", "d3", "d4"]
    relevant = ["d1", "d3", "d5"]

    # Top-3 deduplicated: ['d2', 'd1', 'd3'] -> 2 hits out of 3
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    # Recall@3: 2 relevant found out of 3 total relevant
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert hit_rate_at_k(retrieved, relevant, 3) == 1.0
    # First relevant ('d1') is at rank 2 after dedup
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    # AP over deduped ['d2','d1','d3','d4'] -> hits at rank 2 (1/2) and rank 3 (2/3)
    expected_ap = ((1 / 2) + (2 / 3)) / 3
    assert average_precision(retrieved, relevant) == pytest.approx(expected_ap)

    # nDCG@3 with grades {'d1': 2.0, 'd3': 1.0, 'd5': 2.0}
    # Actual at ranks 1,2,3: [0, 2, 1] -> dcg = 0 + (2^2 - 1)/log2(3) + (2^1 - 1)/log2(4)
    # Ideal top 3: [2, 2, 1] -> idcg = 3/log2(2) + 3/log2(3) + 1/log2(4)
    dcg = 3.0 / math.log2(3) + 1.0 / math.log2(4)
    idcg = 3.0 / math.log2(2) + 3.0 / math.log2(3) + 1.0 / math.log2(4)
    assert ndcg_at_k(retrieved, {"d1": 2.0, "d3": 1.0, "d5": 2.0}, 3) == pytest.approx(dcg / idcg)


@pytest.mark.unit
def test_empty_results_and_missing_labels_edge_cases() -> None:
    assert precision_at_k([], ["d1"], 5) == 0.0
    assert recall_at_k([], ["d1"], 5) == 0.0
    assert hit_rate_at_k([], ["d1"], 5) == 0.0
    assert reciprocal_rank([], ["d1"]) == 0.0
    assert average_precision([], ["d1"]) == 0.0
    assert recall_at_k(["d1"], [], 5) is None
    assert ndcg_at_k(["d1"], {}, 5) is None
    assert ndcg_at_k(["d1"], {"d1": 0.0}, 5) is None


@pytest.mark.unit
def test_union_span_coverage_never_inflates_from_overlapping_chunks() -> None:
    expected = [
        EvidenceSpan(document_id="doc1", document_version="v1", start_offset=10, end_offset=30)
    ]
    cands = [
        RetrievedCandidate(
            chunk_id="c1",
            document_id="doc1",
            document_version="v1",
            start_offset=0,
            end_offset=20,
            retrieval_rank=1,
        ),
        RetrievedCandidate(
            chunk_id="c2",
            document_id="doc1",
            document_version="v1",
            start_offset=12,
            end_offset=20,
            retrieval_rank=2,
        ),
        # Duplicate chunk
        RetrievedCandidate(
            chunk_id="c2-dup",
            document_id="doc1",
            document_version="v1",
            start_offset=12,
            end_offset=20,
            retrieval_rank=3,
        ),
    ]
    # Union covers [10, 20) out of [10, 30) -> 10 / 20 = 0.5 (never inflated!)
    assert span_evidence_coverage(expected, cands) == pytest.approx(0.5)
    assert duplicate_retrieval_rate(cands) == pytest.approx(1 / 3)

    ret, loss = relevant_evidence_retention_and_loss(1.0, 0.5)
    assert ret == pytest.approx(0.5)
    assert loss == pytest.approx(0.5)


@pytest.mark.unit
def test_rank_displacement_and_query_evaluation() -> None:
    disp = compute_rank_displacement(["d1", "d2"], ["d3", "d1"], ["d1", "d2"])
    assert disp == {"d1": 1, "d2": None}

    case = EvaluationCase(
        query_id="q1",
        question="Refund?",
        reference_answer="30 days",
        relevant_document_ids=["d1"],
        expected_citations=["d1"],
        expected_evidence=[EvidenceSpan(document_id="d1", start_offset=0, end_offset=10)],
    )
    trace = QueryTrace(
        query_id="q1",
        retrieved_candidates=[
            RetrievedCandidate(
                chunk_id="c1",
                document_id="d1",
                start_offset=0,
                end_offset=10,
                retrieval_rank=1,
            )
        ],
        final_context=[ContextItem(chunk_id="c1", document_id="d1", context_position=1)],
        generated_response="30 days!",
        citations=["d1", "hallucinated-doc"],
    )
    ret_scores = {r.metric_name: r for r in evaluate_query_retrieval(case, trace, k=5)}
    assert ret_scores["recall_at_5"].value == 1.0
    assert ret_scores["evidence_coverage"].value == 1.0
    assert ret_scores["evidence_coverage"].relevance_unit == "evidence_span"

    agg = aggregate_retrieval_metrics({"q1": case}, [trace], k=5)
    assert agg["mrr"] == 1.0

    gen_scores = {r.metric_name: r for r in evaluate_query_generation(case, trace)}
    assert gen_scores["exact_match"].value == 1.0
    assert gen_scores["exact_match"].measurement_kind == "deterministic"
    assert gen_scores["citation_validity"].value == pytest.approx(0.5)
    assert gen_scores["expected_citation_coverage"].value == 1.0


@pytest.mark.unit
def test_generation_and_operational_metrics() -> None:
    assert exact_match("  30 Days! ", "30 days") == 1.0
    assert normalized_token_f1("30 calendar days", "30 days") == pytest.approx(
        2 * (2 / 3) * 1.0 / (5 / 3)
    )
    assert citation_validity([], {"d1"}) is None
    assert expected_citation_coverage(["d1"], []) is None

    unans = EvaluationCase(query_id="q-u", question="Secret?", answerable=False)
    assert (
        abstention_accuracy(unans, "I cannot answer because there is insufficient evidence.") == 1.0
    )
    assert abstention_accuracy(unans, "The secret is 42.") == 0.0

    traces = [
        QueryTrace(
            query_id="q1",
            stage_durations=StageDurations(retrieval_ms=10.0, rerank_ms=5.0, generation_ms=25.0),
            token_usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
            cost_estimate=CostEstimate(estimated_cost_usd=0.001),
        ),
        QueryTrace(
            query_id="q2",
            stage_durations=StageDurations(total_ms=100.0),
            token_usage=TokenUsage(prompt_tokens=200, completion_tokens=40),
            cost_estimate=CostEstimate(estimated_cost_usd=0.002),
            errors=[TraceError(stage="generation", error_type="Timeout", message="Timed out")],
        ),
    ]
    ops = compute_operational_metrics(traces)
    assert ops.query_count == 2
    assert ops.failure_count == 1
    assert ops.request_failure_rate == pytest.approx(0.5)
    assert ops.total_tokens == 360
    assert ops.total_estimated_cost_usd == pytest.approx(0.003)
    assert ops.p50_latency_ms == pytest.approx(70.0)
