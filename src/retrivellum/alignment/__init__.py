"""Chunk-ID-independent source-level evidence alignment engine."""

from retrivellum.alignment.coverage import (
    AlignedEvidenceLink,
    EvidenceClassification,
    QueryAlignmentResult,
    SpanCoverageItem,
    align_query_evidence,
)
from retrivellum.alignment.matching import (
    CandidateMatch,
    MatchingMethod,
    SemanticSimilarityFn,
    candidate_to_span,
    match_candidate_sets,
    score_candidate_pair,
)
from retrivellum.alignment.spans import (
    SpanInterval,
    VersionOffsetMapper,
    map_span_across_versions,
    merge_span_intervals,
    subtract_span_intervals,
    union_span_length,
)

__all__ = [
    "AlignedEvidenceLink",
    "CandidateMatch",
    "EvidenceClassification",
    "MatchingMethod",
    "QueryAlignmentResult",
    "SemanticSimilarityFn",
    "SpanCoverageItem",
    "SpanInterval",
    "VersionOffsetMapper",
    "align_query_evidence",
    "candidate_to_span",
    "map_span_across_versions",
    "match_candidate_sets",
    "merge_span_intervals",
    "score_candidate_pair",
    "subtract_span_intervals",
    "union_span_length",
]
