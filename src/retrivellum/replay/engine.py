"""Controlled single-variable replay experiments engine for regression attribution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.adapters.offline import _deterministic_answer
from retrivellum.comparison.engine import ComparisonReport, compare_runs
from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.schemas.trace import (
    ContextItem,
    CostEstimate,
    PipelineProvenance,
    QueryTrace,
    RunTrace,
    TokenUsage,
    TraceStage,
)
from retrivellum.security.guards import ensure_paid_inference_authorized

ReplayExperimentMode = Literal[
    "baseline_context_candidate_generator",
    "candidate_context_baseline_generator",
    "without_reranker",
    "top_k_sweep",
]

ReplayGeneratorFn = Callable[[EvaluationCase, list[ContextItem], PipelineProvenance, int], str]


class ReplayExperimentConfig(BaseModel):
    """Configuration for a controlled single-variable replay experiment."""

    model_config = ConfigDict(extra="forbid")

    mode: ReplayExperimentMode
    new_top_k: int | None = Field(default=None, gt=0)
    max_context_chunks: int = Field(default=4, gt=0)
    seed: int = 42
    use_paid_generator: bool = False
    explicit_opt_in: bool = False
    generator_model_override: str | None = None


class ReplayExperimentResult(BaseModel):
    """Structured output and limitations from a controlled replay experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    mode: ReplayExperimentMode
    original_run_id: str
    replayed_run_id: str
    reused_stages: list[TraceStage] = Field(default_factory=list)
    modified_stages: list[TraceStage] = Field(default_factory=list)
    seed: int
    replayed_trace: RunTrace
    comparison: ComparisonReport
    estimated_cost_usd: float = 0.0
    limitations: list[str] = Field(default_factory=list)


def _rebuild_context_from_candidates(
    trace: QueryTrace,
    *,
    use_reranked: bool,
    top_k_limit: int | None,
    max_context_chunks: int,
) -> list[ContextItem]:
    source = (
        list(trace.reranked_candidates)
        if use_reranked and trace.reranked_candidates is not None
        else list(trace.retrieved_candidates)
    )
    if top_k_limit is not None:
        source = source[:top_k_limit]
    items: list[ContextItem] = []
    for pos, cand in enumerate(source[:max_context_chunks], start=1):
        items.append(
            ContextItem(
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                document_version=cand.document_version,
                start_offset=cand.start_offset,
                end_offset=cand.end_offset,
                content_hash=cand.content_hash,
                context_position=pos,
                token_count=len((cand.content_preview or "").split()),
                truncated=False,
                content_preview=cand.content_preview,
            )
        )
    return items


def run_controlled_replay(
    baseline: RunTrace,
    candidate: RunTrace,
    cases: Sequence[EvaluationCase],
    config: ReplayExperimentConfig,
    *,
    generator_fn: ReplayGeneratorFn | None = None,
) -> ReplayExperimentResult:
    """Execute a controlled single-variable replay experiment over captured trace stages."""
    if config.use_paid_generator:
        model_label = (
            config.generator_model_override or candidate.pipeline.generation_model or "llm"
        )
        ensure_paid_inference_authorized(
            provider_name=f"replay:{model_label}",
            explicit_opt_in=config.explicit_opt_in,
        )

    case_map = {c.query_id: c for c in cases}
    base_map = {q.query_id: q for q in baseline.queries}
    cand_map = {q.query_id: q for q in candidate.queries}

    reused_stages: list[TraceStage]
    modified_stages: list[TraceStage]
    reference_for_diff: RunTrace

    if config.mode == "baseline_context_candidate_generator":
        reused_stages = ["retrieval", "rerank", "context"]
        modified_stages = ["generation"]
        reference_for_diff = baseline
        gen_provenance = candidate.pipeline
    elif config.mode == "candidate_context_baseline_generator":
        reused_stages = ["retrieval", "rerank", "context"]
        modified_stages = ["generation"]
        reference_for_diff = candidate
        gen_provenance = baseline.pipeline
    elif config.mode == "without_reranker":
        reused_stages = ["retrieval"]
        modified_stages = ["rerank", "context", "generation"]
        reference_for_diff = candidate
        gen_provenance = candidate.pipeline
    else:  # top_k_sweep
        if config.new_top_k is None:
            msg = "ReplayExperimentConfig.new_top_k is required for mode='top_k_sweep'"
            raise ValueError(msg)
        reused_stages = ["retrieval"]
        modified_stages = ["context", "generation"]
        reference_for_diff = candidate
        gen_provenance = candidate.pipeline

    replayed_queries: list[QueryTrace] = []
    total_cost = 0.0

    for case in cases:
        bq = base_map.get(case.query_id)
        cq = cand_map.get(case.query_id)

        src_q = (bq or cq) if config.mode == "baseline_context_candidate_generator" else (cq or bq)

        if src_q is None:
            continue

        if config.mode in (
            "baseline_context_candidate_generator",
            "candidate_context_baseline_generator",
        ):
            new_retrieved = list(src_q.retrieved_candidates)
            new_reranked = (
                list(src_q.reranked_candidates) if src_q.reranked_candidates is not None else None
            )
            new_context = list(src_q.final_context)
        elif config.mode == "without_reranker":
            new_retrieved = list(src_q.retrieved_candidates)
            new_reranked = None
            new_context = _rebuild_context_from_candidates(
                src_q,
                use_reranked=False,
                top_k_limit=None,
                max_context_chunks=config.max_context_chunks,
            )
        else:  # top_k_sweep
            limit = config.new_top_k or 5
            new_retrieved = list(src_q.retrieved_candidates[:limit])
            new_reranked = (
                [
                    c
                    for c in src_q.reranked_candidates
                    if c.chunk_id in {r.chunk_id for r in new_retrieved}
                ]
                if src_q.reranked_candidates is not None
                else None
            )
            new_context = _rebuild_context_from_candidates(
                src_q,
                use_reranked=new_reranked is not None,
                top_k_limit=limit,
                max_context_chunks=config.max_context_chunks,
            )

        if generator_fn is not None:
            answer = generator_fn(case, new_context, gen_provenance, config.seed)
        else:
            answer = _deterministic_answer(case, new_context)

        citations = (
            list(dict.fromkeys(item.document_id for item in new_context[:2]))
            if case.answerable
            else []
        )
        prompt_tokens = sum(item.token_count or 0 for item in new_context) + len(
            case.question.split()
        )
        completion_tokens = len(answer.split())
        q_cost = 0.0
        total_cost += q_cost

        replayed_queries.append(
            QueryTrace(
                query_id=case.query_id,
                question=case.question,
                retrieved_candidates=new_retrieved,
                reranked_candidates=new_reranked,
                final_context=new_context,
                generated_response=answer,
                citations=citations,
                stage_durations=src_q.stage_durations,
                token_usage=TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                ),
                cost_estimate=CostEstimate(
                    currency="USD",
                    estimated_cost_usd=q_cost,
                    pricing_source="deterministic_replay"
                    if not config.use_paid_generator
                    else "paid_replay",
                ),
            )
        )

    new_pipeline = gen_provenance.model_copy(
        update={
            "pipeline_name": f"replay:{config.mode}",
            "top_k": config.new_top_k if config.mode == "top_k_sweep" else gen_provenance.top_k,
            "reranker": (
                {"enabled": False} if config.mode == "without_reranker" else gen_provenance.reranker
            ),
            "generation_model": (
                config.generator_model_override or gen_provenance.generation_model
            ),
        }
    )

    replayed_run_id = f"{reference_for_diff.run_id}__replay_{config.mode}"
    replayed_trace = RunTrace(
        run_id=replayed_run_id,
        dataset_id=reference_for_diff.dataset_id,
        dataset_version=reference_for_diff.dataset_version,
        dataset_hash=reference_for_diff.dataset_hash,
        corpus_id=reference_for_diff.corpus_id,
        corpus_version=reference_for_diff.corpus_version,
        corpus_hash=reference_for_diff.corpus_hash,
        pipeline=new_pipeline,
        provenance_notes=[
            f"Controlled replay experiment '{config.mode}' with seed={config.seed}; "
            f"reused_stages={reused_stages}, modified_stages={modified_stages}."
        ],
        queries=replayed_queries,
    )

    ordered_cases = [case_map[q.query_id] for q in replayed_queries if q.query_id in case_map]
    comparison = compare_runs(reference_for_diff, replayed_trace, ordered_cases)

    limitations = [
        "Controlled replay isolates a single stage change against cached upstream outputs; "
        "it does not establish definitive causal attribution if upstream retrieval or model "
        "generation exhibits nondeterminism.",
    ]
    if not config.use_paid_generator and generator_fn is None:
        limitations.append(
            "Generation was replayed using Retrivellum's deterministic mock generator offline."
        )

    return ReplayExperimentResult(
        experiment_name=f"{config.mode}:{replayed_run_id}",
        mode=config.mode,
        original_run_id=reference_for_diff.run_id,
        replayed_run_id=replayed_run_id,
        reused_stages=reused_stages,
        modified_stages=modified_stages,
        seed=config.seed,
        replayed_trace=replayed_trace,
        comparison=comparison,
        estimated_cost_usd=round(total_cost, 6),
        limitations=limitations,
    )
