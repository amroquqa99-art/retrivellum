"""Unit tests for baseline vs. candidate comparison engine and compatibility checks."""

from __future__ import annotations

import pytest

from retrivellum.comparison import ComparisonOptions, check_comparison_compatibility, compare_runs
from retrivellum.schemas import (
    ContextItem,
    EvaluationCase,
    EvaluationScoreRecord,
    EvidenceSpan,
    PipelineProvenance,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
    TraceError,
)


def _sample_case(qid: str, doc_id: str) -> EvaluationCase:
    return EvaluationCase(
        query_id=qid,
        question=f"Question {qid}?",
        reference_answer="30 days",
        relevant_document_ids=[doc_id],
        expected_evidence=[EvidenceSpan(document_id=doc_id, start_offset=0, end_offset=20)],
        tags=["critical"],
    )


@pytest.mark.unit
def test_compare_runs_tracks_improved_regressed_missing_and_errors() -> None:
    cases = [_sample_case("q1", "d1"), _sample_case("q2", "d2"), _sample_case("q3", "d3")]

    baseline = RunTrace(
        run_id="base",
        dataset_hash="sha256:same",
        corpus_hash="sha256:corpus1",
        pipeline=PipelineProvenance(
            embedding_model="bge-small",
            similarity_metric="cosine",
            retrieval_strategy="vector",
        ),
        queries=[
            QueryTrace(
                query_id="q1",
                question="Question q1?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b1",
                        document_id="d1",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                final_context=[ContextItem(chunk_id="b1", document_id="d1", context_position=1)],
                generated_response="30 days",
            ),
            QueryTrace(
                query_id="q2",
                question="Question q2?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b2",
                        document_id="wrong-doc",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                generated_response="unknown",
            ),
        ],
    )

    candidate = RunTrace(
        run_id="cand",
        dataset_hash="sha256:same",
        corpus_hash="sha256:corpus1",
        pipeline=PipelineProvenance(
            embedding_model="bge-small",
            similarity_metric="cosine",
            retrieval_strategy="hybrid",
        ),
        queries=[
            # q1 regressed: d1 dropped by reranker!
            QueryTrace(
                query_id="q1",
                question="Question q1?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="c1",
                        document_id="d1",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                reranked_candidates=[],
                generated_response="unknown",
            ),
            # q2 improved: now retrieves d2!
            QueryTrace(
                query_id="q2",
                question="Question q2?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="c2",
                        document_id="d2",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                generated_response="30 days",
            ),
            # q3 missing from baseline!
            QueryTrace(
                query_id="q3",
                question="Question q3?",
                errors=[TraceError(stage="retrieval", error_type="Timeout", message="Timed out")],
            ),
        ],
    )

    report = compare_runs(baseline, candidate, cases)
    assert report.compatibility.compatible is True
    assert report.compatibility.scores_comparable is False
    assert "retrieval_strategy" in report.config_diff.changed_fields

    by_id = {q.query_id: q for q in report.per_query}
    assert by_id["q1"].status == "regressed"
    assert by_id["q1"].ranking_diff is not None
    assert "d1" in by_id["q1"].ranking_diff.reranker_dropped_docs_candidate
    assert by_id["q2"].status == "improved"
    assert by_id["q3"].status == "missing_baseline"
    assert report.total_cases == 3
    assert report.evaluated_cases == 2
    assert report.case_coverage == pytest.approx(2 / 3)


@pytest.mark.unit
def test_compatibility_flags_mismatched_dataset_corpus_and_evaluators() -> None:
    base = RunTrace(
        run_id="b",
        dataset_hash="sha256:ds1",
        corpus_hash="sha256:c1",
        corpus_version="v1",
        queries=[
            QueryTrace(
                query_id="q1",
                question="What is X?",
                evaluation_results=[
                    EvaluationScoreRecord(
                        metric_name="faithfulness",
                        value=0.9,
                        measurement_kind="model_judged",
                        evaluator_model="gpt-4o-mini",
                    )
                ],
            )
        ],
    )
    cand = RunTrace(
        run_id="c",
        dataset_hash="sha256:ds2",
        corpus_hash="sha256:c2",
        corpus_version="v2",
        queries=[
            QueryTrace(
                query_id="q1",
                question="What is Y?",
                evaluation_results=[
                    EvaluationScoreRecord(
                        metric_name="faithfulness",
                        value=0.8,
                        measurement_kind="model_judged",
                        evaluator_model="claude-3-5-sonnet",
                    )
                ],
            )
        ],
    )
    compat = check_comparison_compatibility(base, cand)
    assert compat.compatible is False
    assert any("Dataset hash mismatch" in item for item in compat.incompatibilities)
    assert any("Corpus changed" in item for item in compat.incompatibilities)
    assert any("Question text mismatch" in item for item in compat.incompatibilities)

    # Corpus-change mode allows comparison with explicit limitations when dataset/questions match
    cand_same_ds = cand.model_copy(
        update={
            "dataset_hash": "sha256:ds1",
            "queries": [
                QueryTrace(query_id="q1", question="What is X?"),
            ],
        }
    )
    compat_allow = check_comparison_compatibility(
        base,
        cand_same_ds,
        options=ComparisonOptions(allow_corpus_change=True),
    )
    assert compat_allow.compatible is True
    assert compat_allow.corpus_changed is True
    assert compat_allow.limitations
