"""Unit tests for the controlled single-variable replay experiments engine."""

from __future__ import annotations

import pytest

from retrivellum.replay import ReplayExperimentConfig, run_controlled_replay
from retrivellum.schemas import (
    ContextItem,
    EvaluationCase,
    PipelineProvenance,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
)
from retrivellum.security import PaidProviderBlockedError


def _fixture_runs() -> tuple[list[EvaluationCase], RunTrace, RunTrace]:
    cases = [
        EvaluationCase(
            query_id="q1",
            question="What is the refund period?",
            reference_answer="30 calendar days",
            relevant_document_ids=["refund-policy"],
        )
    ]
    base = RunTrace(
        run_id="base",
        dataset_hash="sha256:d",
        pipeline=PipelineProvenance(
            embedding_model="mock",
            similarity_metric="hybrid",
            retrieval_strategy="hybrid",
            generation_model="mock-v1",
            prompt_template_version="v1",
        ),
        queries=[
            QueryTrace(
                query_id="q1",
                question="What is the refund period?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b1",
                        document_id="refund-policy",
                        start_offset=0,
                        end_offset=40,
                        retrieval_rank=1,
                        content_preview="Customers may request a refund within 30 calendar days.",
                    )
                ],
                final_context=[
                    ContextItem(
                        chunk_id="b1",
                        document_id="refund-policy",
                        context_position=1,
                        content_preview="Customers may request a refund within 30 calendar days.",
                    )
                ],
                generated_response="30 calendar days",
            )
        ],
    )
    cand = RunTrace(
        run_id="cand",
        dataset_hash="sha256:d",
        pipeline=PipelineProvenance(
            embedding_model="mock",
            similarity_metric="hybrid",
            retrieval_strategy="hybrid",
            generation_model="mock-v2",
            prompt_template_version="v2",
        ),
        queries=[
            QueryTrace(
                query_id="q1",
                question="What is the refund period?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="c1",
                        document_id="refund-policy",
                        start_offset=0,
                        end_offset=40,
                        retrieval_rank=1,
                        content_preview="Customers may request a refund within 30 calendar days.",
                    ),
                    RetrievedCandidate(
                        chunk_id="c2",
                        document_id="distractor",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=2,
                        content_preview="Unrelated reseller policy.",
                    ),
                ],
                # Reranker wrongly dropped refund-policy!
                reranked_candidates=[
                    RetrievedCandidate(
                        chunk_id="c2",
                        document_id="distractor",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                        content_preview="Unrelated reseller policy.",
                    )
                ],
                final_context=[
                    ContextItem(
                        chunk_id="c2",
                        document_id="distractor",
                        context_position=1,
                        content_preview="Unrelated reseller policy.",
                    )
                ],
                generated_response="Unrelated",
            )
        ],
    )
    return cases, base, cand


@pytest.mark.unit
def test_replay_without_reranker_recovers_dropped_evidence_and_tracks_limitations() -> None:
    cases, base, cand = _fixture_runs()
    res = run_controlled_replay(
        base,
        cand,
        cases,
        ReplayExperimentConfig(mode="without_reranker", seed=42),
    )
    assert res.reused_stages == ["retrieval"]
    assert res.modified_stages == ["rerank", "context", "generation"]
    assert res.replayed_trace.queries[0].reranked_candidates is None
    assert res.comparison.aggregate_deltas["recall_at_5"].candidate_value == 1.0
    assert any("causal" in lim.lower() for lim in res.limitations)


@pytest.mark.unit
def test_replay_context_swap_and_top_k_sweep_and_offline_guard() -> None:
    cases, base, cand = _fixture_runs()

    res_swap = run_controlled_replay(
        base,
        cand,
        cases,
        ReplayExperimentConfig(mode="baseline_context_candidate_generator"),
    )
    assert res_swap.replayed_trace.queries[0].generated_response == "30 calendar days"

    res_cand_ctx = run_controlled_replay(
        base,
        cand,
        cases,
        ReplayExperimentConfig(mode="candidate_context_baseline_generator"),
    )
    assert res_cand_ctx.original_run_id == "cand"

    res_topk = run_controlled_replay(
        base,
        cand,
        cases,
        ReplayExperimentConfig(mode="top_k_sweep", new_top_k=1),
    )
    assert len(res_topk.replayed_trace.queries[0].retrieved_candidates) == 1

    with pytest.raises(PaidProviderBlockedError):
        run_controlled_replay(
            base,
            cand,
            cases,
            ReplayExperimentConfig(
                mode="baseline_context_candidate_generator",
                use_paid_generator=True,
                explicit_opt_in=False,
            ),
        )
