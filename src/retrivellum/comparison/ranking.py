"""Ranked retrieval comparison and stage transition diffing."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.evaluation.retrieval import deduplicate_doc_ids
from retrivellum.schemas.trace import QueryTrace


class DocumentRankTransition(BaseModel):
    """Rank movement of a single document across pipeline stages and runs."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    baseline_retrieved_rank: int | None = None
    baseline_reranked_rank: int | None = None
    baseline_context_position: int | None = None
    candidate_retrieved_rank: int | None = None
    candidate_reranked_rank: int | None = None
    candidate_context_position: int | None = None
    effective_rank_delta: int | None = None
    dropped_at_rerank_candidate: bool = False
    truncated_from_context_candidate: bool = False


class QueryRankingDiff(BaseModel):
    """Summary of ranking and stage-transition differences for a single query."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    baseline_effective_docs: list[str] = Field(default_factory=list)
    candidate_effective_docs: list[str] = Field(default_factory=list)
    dropped_docs: list[str] = Field(default_factory=list)
    gained_docs: list[str] = Field(default_factory=list)
    reranker_dropped_docs_candidate: list[str] = Field(default_factory=list)
    context_truncated_docs_candidate: list[str] = Field(default_factory=list)
    transitions: list[DocumentRankTransition] = Field(default_factory=list)


def _rank_map(doc_ids: list[str]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for idx, doc_id in enumerate(doc_ids, start=1):
        if doc_id not in ranks:
            ranks[doc_id] = idx
    return ranks


def compare_query_rankings(
    baseline: QueryTrace,
    candidate: QueryTrace,
) -> QueryRankingDiff:
    """Compare document ranks and stage drop-offs between baseline and candidate traces."""
    b_ret = _rank_map(deduplicate_doc_ids(baseline.retrieved_candidates))
    b_rerank = (
        _rank_map(deduplicate_doc_ids(baseline.reranked_candidates))
        if baseline.reranked_candidates is not None
        else {}
    )
    b_ctx = _rank_map([item.document_id for item in baseline.final_context])
    b_eff_list = deduplicate_doc_ids(
        baseline.reranked_candidates
        if baseline.reranked_candidates is not None
        else baseline.retrieved_candidates
    )
    b_eff = _rank_map(b_eff_list)

    c_ret = _rank_map(deduplicate_doc_ids(candidate.retrieved_candidates))
    c_rerank = (
        _rank_map(deduplicate_doc_ids(candidate.reranked_candidates))
        if candidate.reranked_candidates is not None
        else {}
    )
    c_ctx = _rank_map([item.document_id for item in candidate.final_context])
    c_eff_list = deduplicate_doc_ids(
        candidate.reranked_candidates
        if candidate.reranked_candidates is not None
        else candidate.retrieved_candidates
    )
    c_eff = _rank_map(c_eff_list)

    all_docs = list(dict.fromkeys([*b_eff_list, *c_eff_list, *b_ret.keys(), *c_ret.keys()]))
    transitions: list[DocumentRankTransition] = []
    rerank_dropped: list[str] = []
    ctx_truncated: list[str] = []

    for doc_id in all_docs:
        b_rank = b_eff.get(doc_id)
        c_rank = c_eff.get(doc_id)
        eff_delta = (c_rank - b_rank) if (b_rank is not None and c_rank is not None) else None

        dropped_rerank = (
            candidate.reranked_candidates is not None and doc_id in c_ret and doc_id not in c_rerank
        )
        if dropped_rerank:
            rerank_dropped.append(doc_id)

        # Truncated if present in candidate effective stage, final_context is non-empty
        # (or explicitly truncated), and doc is missing from final_context or flagged truncated.
        has_trunc_item = any(
            item.document_id == doc_id and item.truncated for item in candidate.final_context
        )
        dropped_ctx = (
            doc_id in c_eff
            and bool(candidate.final_context)
            and (doc_id not in c_ctx or has_trunc_item)
        )
        if dropped_ctx:
            ctx_truncated.append(doc_id)

        transitions.append(
            DocumentRankTransition(
                document_id=doc_id,
                baseline_retrieved_rank=b_ret.get(doc_id),
                baseline_reranked_rank=b_rerank.get(doc_id),
                baseline_context_position=b_ctx.get(doc_id),
                candidate_retrieved_rank=c_ret.get(doc_id),
                candidate_reranked_rank=c_rerank.get(doc_id),
                candidate_context_position=c_ctx.get(doc_id),
                effective_rank_delta=eff_delta,
                dropped_at_rerank_candidate=dropped_rerank,
                truncated_from_context_candidate=dropped_ctx,
            )
        )

    dropped_docs = [d for d in b_eff_list if d not in c_eff]
    gained_docs = [d for d in c_eff_list if d not in b_eff]

    return QueryRankingDiff(
        query_id=baseline.query_id,
        baseline_effective_docs=b_eff_list,
        candidate_effective_docs=c_eff_list,
        dropped_docs=dropped_docs,
        gained_docs=gained_docs,
        reranker_dropped_docs_candidate=rerank_dropped,
        context_truncated_docs_candidate=ctx_truncated,
        transitions=transitions,
    )
