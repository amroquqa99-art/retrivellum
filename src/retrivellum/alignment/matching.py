"""Multi-tier chunk-ID-independent evidence matching."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from retrivellum.alignment.spans import SpanInterval, VersionOffsetMapper, map_span_across_versions
from retrivellum.schemas.trace import RetrievedCandidate

MatchingMethod = Literal[
    "offset_overlap",
    "content_hash",
    "exact_normalized_text",
    "approximate_lexical",
    "approximate_semantic",
    "version_mapped_offset",
    "unmatched",
]

SemanticSimilarityFn = Callable[[str, str], float]

_WS_RE = re.compile(r"\s+")


def _normalize_preview(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _token_jaccard(text_a: str, text_b: str) -> float:
    tokens_a = set(_normalize_preview(text_a).split())
    tokens_b = set(_normalize_preview(text_b).split())
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a.intersection(tokens_b))
    union = len(tokens_a.union(tokens_b))
    return inter / union if union > 0 else 0.0


def candidate_to_span(cand: RetrievedCandidate) -> SpanInterval | None:
    """Convert a RetrievedCandidate with offsets to a SpanInterval."""
    if cand.start_offset is None or cand.end_offset is None:
        return None
    return SpanInterval(
        document_id=cand.document_id,
        document_version=cand.document_version,
        start_offset=cand.start_offset,
        end_offset=cand.end_offset,
    )


class CandidateMatch(BaseModel):
    """Weighted alignment edge between a baseline candidate and candidate-run chunk."""

    model_config = ConfigDict(extra="forbid")

    baseline_chunk_id: str
    candidate_chunk_id: str
    document_id: str
    matching_method: MatchingMethod
    confidence: float
    verified: bool
    is_approximate: bool = False
    overlap_ratio_baseline: float = 0.0
    overlap_ratio_candidate: float = 0.0
    offset_shift: int | None = None
    rank_delta: int
    cross_version: bool = False
    note: str | None = None


def score_candidate_pair(
    base: RetrievedCandidate,
    cand: RetrievedCandidate,
    *,
    version_mapper: VersionOffsetMapper | None = None,
    semantic_similarity_fn: SemanticSimilarityFn | None = None,
    approx_threshold: float = 0.45,
) -> CandidateMatch | None:
    """Determine if two candidates refer to overlapping or matching source evidence."""
    if base.document_id != cand.document_id:
        return None

    cross_version = base.document_version != cand.document_version
    rank_delta = cand.retrieval_rank - base.retrieval_rank
    base_span = candidate_to_span(base)
    cand_span = candidate_to_span(cand)

    # Tier 1: Exact same document version + source span overlap
    if base_span is not None and cand_span is not None:
        if not cross_version:
            ov = base_span.overlap_length(cand_span)
            if ov > 0:
                ratio_b = ov / base_span.length
                ratio_c = ov / cand_span.length
                conf = min(1.0, max(ratio_b, ratio_c))
                return CandidateMatch(
                    baseline_chunk_id=base.chunk_id,
                    candidate_chunk_id=cand.chunk_id,
                    document_id=base.document_id,
                    matching_method="offset_overlap",
                    confidence=round(conf, 4),
                    verified=True,
                    is_approximate=False,
                    overlap_ratio_baseline=round(ratio_b, 4),
                    overlap_ratio_candidate=round(ratio_c, 4),
                    offset_shift=cand_span.start_offset - base_span.start_offset,
                    rank_delta=rank_delta,
                    cross_version=False,
                )
            return None

        # Cross-version offsets: only align via offsets if an explicit mapper is provided
        if version_mapper is not None:
            mapped, exact_ok = map_span_across_versions(
                base_span, cand.document_version, version_mapper
            )
            if exact_ok and mapped is not None:
                ov = mapped.overlap_length(cand_span)
                if ov > 0:
                    ratio_b = ov / mapped.length
                    ratio_c = ov / cand_span.length
                    return CandidateMatch(
                        baseline_chunk_id=base.chunk_id,
                        candidate_chunk_id=cand.chunk_id,
                        document_id=base.document_id,
                        matching_method="version_mapped_offset",
                        confidence=round(min(1.0, max(ratio_b, ratio_c)), 4),
                        verified=True,
                        is_approximate=False,
                        overlap_ratio_baseline=round(ratio_b, 4),
                        overlap_ratio_candidate=round(ratio_c, 4),
                        offset_shift=cand_span.start_offset - mapped.start_offset,
                        rank_delta=rank_delta,
                        cross_version=True,
                    )

    # Tier 2: Content hash match (verified even without offsets)
    if (
        base.content_hash is not None
        and cand.content_hash is not None
        and base.content_hash == cand.content_hash
    ):
        return CandidateMatch(
            baseline_chunk_id=base.chunk_id,
            candidate_chunk_id=cand.chunk_id,
            document_id=base.document_id,
            matching_method="content_hash",
            confidence=1.0,
            verified=True,
            is_approximate=False,
            overlap_ratio_baseline=1.0,
            overlap_ratio_candidate=1.0,
            rank_delta=rank_delta,
            cross_version=cross_version,
        )

    # Tier 3 & 4: Text-preview matching when offsets are unavailable or document version changed
    if base.content_preview is not None and cand.content_preview is not None:
        norm_b = _normalize_preview(base.content_preview)
        norm_c = _normalize_preview(cand.content_preview)
        if norm_b and norm_c:
            if norm_b == norm_c:
                return CandidateMatch(
                    baseline_chunk_id=base.chunk_id,
                    candidate_chunk_id=cand.chunk_id,
                    document_id=base.document_id,
                    matching_method="exact_normalized_text",
                    confidence=0.95 if not cross_version else 0.9,
                    verified=not cross_version,
                    is_approximate=cross_version,
                    overlap_ratio_baseline=1.0,
                    overlap_ratio_candidate=1.0,
                    rank_delta=rank_delta,
                    cross_version=cross_version,
                    note=(
                        "Cross-version normalized text match; verify offsets"
                        if cross_version
                        else None
                    ),
                )
            if norm_b in norm_c or norm_c in norm_b:
                shorter = min(len(norm_b), len(norm_c))
                longer = max(len(norm_b), len(norm_c))
                ratio = shorter / longer if longer > 0 else 0.0
                if ratio >= approx_threshold:
                    return CandidateMatch(
                        baseline_chunk_id=base.chunk_id,
                        candidate_chunk_id=cand.chunk_id,
                        document_id=base.document_id,
                        matching_method="exact_normalized_text",
                        confidence=round(0.85 * ratio, 4),
                        verified=not cross_version,
                        is_approximate=cross_version,
                        overlap_ratio_baseline=round(len(norm_c) / len(norm_b), 4)
                        if norm_c in norm_b
                        else 1.0,
                        overlap_ratio_candidate=round(len(norm_b) / len(norm_c), 4)
                        if norm_b in norm_c
                        else 1.0,
                        rank_delta=rank_delta,
                        cross_version=cross_version,
                    )

            lex_sim = _token_jaccard(base.content_preview, cand.content_preview)
            if lex_sim >= approx_threshold:
                return CandidateMatch(
                    baseline_chunk_id=base.chunk_id,
                    candidate_chunk_id=cand.chunk_id,
                    document_id=base.document_id,
                    matching_method="approximate_lexical",
                    confidence=round(min(0.8, lex_sim * 0.85), 4),
                    verified=False,
                    is_approximate=True,
                    rank_delta=rank_delta,
                    cross_version=cross_version,
                    note="Approximate lexical match; treat as unverified",
                )

            if semantic_similarity_fn is not None:
                sem_sim = float(semantic_similarity_fn(base.content_preview, cand.content_preview))
                if sem_sim >= approx_threshold:
                    return CandidateMatch(
                        baseline_chunk_id=base.chunk_id,
                        candidate_chunk_id=cand.chunk_id,
                        document_id=base.document_id,
                        matching_method="approximate_semantic",
                        confidence=round(min(0.8, sem_sim * 0.85), 4),
                        verified=False,
                        is_approximate=True,
                        rank_delta=rank_delta,
                        cross_version=cross_version,
                        note="Approximate semantic match; treat as unverified",
                    )

    return None


def match_candidate_sets(
    baseline_candidates: Sequence[RetrievedCandidate],
    candidate_candidates: Sequence[RetrievedCandidate],
    *,
    version_mapper: VersionOffsetMapper | None = None,
    semantic_similarity_fn: SemanticSimilarityFn | None = None,
    approx_threshold: float = 0.45,
) -> list[CandidateMatch]:
    """Compute all non-zero alignment edges between baseline and candidate chunks."""
    matches: list[CandidateMatch] = []
    for base in baseline_candidates:
        for cand in candidate_candidates:
            edge = score_candidate_pair(
                base,
                cand,
                version_mapper=version_mapper,
                semantic_similarity_fn=semantic_similarity_fn,
                approx_threshold=approx_threshold,
            )
            if edge is not None:
                matches.append(edge)
    return matches
