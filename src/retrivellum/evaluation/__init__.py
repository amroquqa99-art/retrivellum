"""Evaluation metrics and paired statistical analysis for Retrivellum."""

from retrivellum.evaluation.generation import (
    abstention_accuracy,
    citation_validity,
    evaluate_query_generation,
    exact_match,
    expected_citation_coverage,
    is_abstention_response,
    normalize_text,
    normalized_token_f1,
)
from retrivellum.evaluation.operational import OperationalSummary, compute_operational_metrics
from retrivellum.evaluation.ragas_adapter import (
    SUPPORTED_RAGAS_METRICS,
    RagasEvaluationAdapter,
)
from retrivellum.evaluation.retrieval import (
    DEFAULT_K,
    aggregate_retrieval_metrics,
    average_precision,
    compute_rank_displacement,
    deduplicate_doc_ids,
    duplicate_retrieval_rate,
    evaluate_query_retrieval,
    hit_rate_at_k,
    interval_union_length,
    merge_intervals,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevant_evidence_retention_and_loss,
    span_evidence_coverage,
)
from retrivellum.evaluation.statistics import (
    PairedComparisonStats,
    bootstrap_delta_ci,
    compute_paired_stats,
)

__all__ = [
    "DEFAULT_K",
    "SUPPORTED_RAGAS_METRICS",
    "OperationalSummary",
    "PairedComparisonStats",
    "RagasEvaluationAdapter",
    "abstention_accuracy",
    "aggregate_retrieval_metrics",
    "average_precision",
    "bootstrap_delta_ci",
    "citation_validity",
    "compute_operational_metrics",
    "compute_paired_stats",
    "compute_rank_displacement",
    "deduplicate_doc_ids",
    "duplicate_retrieval_rate",
    "evaluate_query_generation",
    "evaluate_query_retrieval",
    "exact_match",
    "expected_citation_coverage",
    "hit_rate_at_k",
    "interval_union_length",
    "is_abstention_response",
    "merge_intervals",
    "ndcg_at_k",
    "normalize_text",
    "normalized_token_f1",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "relevant_evidence_retention_and_loss",
    "span_evidence_coverage",
]
