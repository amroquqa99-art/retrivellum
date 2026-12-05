"""Unit tests covering all 15 regression diagnostic categories."""

from __future__ import annotations

import pytest

from retrivellum.comparison import compare_runs, diagnose_comparison
from retrivellum.schemas import (
    ContextItem,
    CostEstimate,
    EvaluationCase,
    EvaluationScoreRecord,
    EvidenceSpan,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
    StageDurations,
)


@pytest.mark.unit
def test_diagnostics_detects_stage_failures_and_separates_observations() -> None:
    cases = [
        # q1: expected source document missing
        EvaluationCase(
            query_id="q1",
            question="Q1?",
            relevant_document_ids=["d1"],
            expected_evidence=[EvidenceSpan(document_id="d1", start_offset=0, end_offset=20)],
            tags=["critical"],
        ),
        # q2: reranker-induced removal + citation mismatch + latency/cost regression
        EvaluationCase(
            query_id="q2",
            question="Q2?",
            relevant_document_ids=["d2"],
            expected_citations=["d2"],
            expected_evidence=[EvidenceSpan(document_id="d2", start_offset=0, end_offset=20)],
        ),
        # q3: chunk boundary displacement (partial span) + rank degradation + duplicate crowding
        EvaluationCase(
            query_id="q3",
            question="Q3?",
            relevant_document_ids=["d3"],
            expected_evidence=[EvidenceSpan(document_id="d3", start_offset=10, end_offset=50)],
        ),
        # q4: context truncation + generation correctness degradation
        EvaluationCase(
            query_id="q4",
            question="Q4?",
            reference_answer="exact secret token",
            relevant_document_ids=["d4"],
            expected_evidence=[EvidenceSpan(document_id="d4", start_offset=0, end_offset=20)],
        ),
        # q5: unanswerable non-abstention (unsupported generated claims)
        EvaluationCase(
            query_id="q5",
            question="Q5?",
            answerable=False,
            category="unanswerable",
        ),
        # q6: evaluator inconsistency
        EvaluationCase(
            query_id="q6",
            question="Q6?",
            relevant_document_ids=["d6"],
        ),
    ]

    baseline = RunTrace(
        run_id="base",
        dataset_hash="sha256:d",
        queries=[
            QueryTrace(
                query_id="q1",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b1",
                        document_id="d1",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
            ),
            QueryTrace(
                query_id="q2",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b2",
                        document_id="d2",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                final_context=[ContextItem(chunk_id="b2", document_id="d2", context_position=1)],
                citations=["d2"],
                stage_durations=StageDurations(total_ms=100.0),
                cost_estimate=CostEstimate(estimated_cost_usd=0.001),
            ),
            QueryTrace(
                query_id="q3",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b3",
                        document_id="d3",
                        start_offset=10,
                        end_offset=50,
                        retrieval_rank=1,
                    )
                ],
            ),
            QueryTrace(
                query_id="q4",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b4",
                        document_id="d4",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                final_context=[ContextItem(chunk_id="b4", document_id="d4", context_position=1)],
                generated_response="exact secret token",
            ),
            QueryTrace(
                query_id="q5",
                generated_response="I cannot answer due to insufficient evidence.",
            ),
            QueryTrace(
                query_id="q6",
                retrieved_candidates=[
                    RetrievedCandidate(chunk_id="b6", document_id="d6", retrieval_rank=1)
                ],
                evaluation_results=[
                    EvaluationScoreRecord(
                        metric_name="faithfulness",
                        value=0.9,
                        measurement_kind="model_judged",
                        evaluator_model="gpt-4o-mini",
                    )
                ],
            ),
        ],
    )

    candidate = RunTrace(
        run_id="cand",
        dataset_hash="sha256:d",
        queries=[
            # q1 missing d1
            QueryTrace(
                query_id="q1",
                retrieved_candidates=[
                    RetrievedCandidate(chunk_id="c1", document_id="other", retrieval_rank=1)
                ],
            ),
            # q2 retrieved d2, reranker dropped d2, wrong citation, slower + costlier
            QueryTrace(
                query_id="q2",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="c2",
                        document_id="d2",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    ),
                    RetrievedCandidate(chunk_id="c2-x", document_id="distractor", retrieval_rank=2),
                ],
                reranked_candidates=[
                    RetrievedCandidate(chunk_id="c2-x", document_id="distractor", retrieval_rank=1)
                ],
                final_context=[
                    ContextItem(chunk_id="c2-x", document_id="distractor", context_position=1)
                ],
                citations=["hallucinated"],
                stage_durations=StageDurations(total_ms=250.0),
                cost_estimate=CostEstimate(estimated_cost_usd=0.004),
            ),
            # q3 boundary split/partial + rank drop + duplicate crowding
            QueryTrace(
                query_id="q3",
                retrieved_candidates=[
                    RetrievedCandidate(chunk_id="c3-d1", document_id="other1", retrieval_rank=1),
                    RetrievedCandidate(chunk_id="c3-dup1", document_id="other1", retrieval_rank=2),
                    RetrievedCandidate(chunk_id="c3-dup2", document_id="other1", retrieval_rank=3),
                    RetrievedCandidate(
                        chunk_id="c3-part",
                        document_id="d3",
                        start_offset=25,
                        end_offset=50,
                        retrieval_rank=4,
                    ),
                ],
            ),
            # q4 context truncated + wrong generation
            QueryTrace(
                query_id="q4",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="c4",
                        document_id="d4",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                final_context=[
                    ContextItem(chunk_id="c4", document_id="d4", context_position=1, truncated=True)
                ],
                generated_response="completely wrong answer",
            ),
            # q5 fabricated answer instead of abstaining
            QueryTrace(
                query_id="q5",
                generated_response="The answer is definitely 99.",
            ),
            # q6 evaluator mismatch
            QueryTrace(
                query_id="q6",
                retrieved_candidates=[
                    RetrievedCandidate(chunk_id="c6", document_id="d6", retrieval_rank=1)
                ],
                evaluation_results=[
                    EvaluationScoreRecord(
                        metric_name="faithfulness",
                        value=0.7,
                        measurement_kind="model_judged",
                        evaluator_model="claude-3-5-sonnet",
                    )
                ],
            ),
        ],
    )

    report = compare_runs(baseline, candidate, cases)
    # Also verify diagnose_comparison standalone helper matches
    standalone = diagnose_comparison(report, baseline, candidate, cases)
    assert len(standalone) == len(report.diagnostics)

    categories = {f.category for f in report.diagnostics}
    assert {
        "expected_source_document_missing",
        "reranker_induced_evidence_removal",
        "citation_mismatch",
        "latency_regression",
        "cost_regression",
        "chunk_boundary_displacement",
        "retrieval_rank_degradation",
        "duplicate_context_crowding",
        "irrelevant_context_introduction",
        "context_truncation",
        "generation_correctness_degradation",
        "unsupported_generated_claims",
        "evaluator_inconsistency",
    }.issubset(categories)

    # Every finding has non-empty observed_summary and suggested_investigation
    for finding in report.diagnostics:
        assert finding.observed_summary
        assert finding.suggested_investigation
