"""Union-based source evidence coverage and cross-run alignment classification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.alignment.matching import (
    CandidateMatch,
    MatchingMethod,
    SemanticSimilarityFn,
    candidate_to_span,
    match_candidate_sets,
)
from retrivellum.alignment.spans import (
    SpanInterval,
    VersionOffsetMapper,
    map_span_across_versions,
    merge_span_intervals,
    subtract_span_intervals,
    union_span_length,
)
from retrivellum.schemas.dataset import EvaluationCase, EvidenceSpan
from retrivellum.schemas.trace import QueryTrace, RetrievedCandidate

EvidenceClassification = Literal[
    "preserved",
    "gained",
    "lost",
    "partially_retained",
    "moved",
    "reordered",
    "split",
    "merged",
    "ambiguous",
]


class AlignedEvidenceLink(BaseModel):
    """Classified evidence alignment link across baseline and candidate runs."""

    model_config = ConfigDict(extra="forbid")

    classification: EvidenceClassification
    document_id: str
    baseline_chunk_ids: list[str] = Field(default_factory=list)
    candidate_chunk_ids: list[str] = Field(default_factory=list)
    matching_method: MatchingMethod | Literal["none"] = "none"
    confidence: float = 1.0
    verified: bool = True
    rank_delta: int | None = None
    offset_shift: int | None = None
    details: str = ""


class SpanCoverageItem(BaseModel):
    """Coverage summary for a single expected evidence span."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_version: str
    start_offset: int
    end_offset: int
    baseline_coverage: float
    candidate_coverage: float
    status: Literal[
        "preserved", "gained", "lost", "partially_retained", "unretrieved", "unverified"
    ]
    uncovered_candidate_subspans: list[tuple[int, int]] = Field(default_factory=list)
    note: str | None = None


class QueryAlignmentResult(BaseModel):
    """Full source-level evidence alignment report for a single query."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    baseline_expected_coverage: float | None = None
    candidate_expected_coverage: float | None = None
    coverage_delta: float | None = None
    expected_span_details: list[SpanCoverageItem] = Field(default_factory=list)
    links: list[AlignedEvidenceLink] = Field(default_factory=list)
    preserved_chunk_ids: list[str] = Field(default_factory=list)
    lost_chunk_ids: list[str] = Field(default_factory=list)
    gained_chunk_ids: list[str] = Field(default_factory=list)
    split_groups: int = 0
    merged_groups: int = 0
    ambiguous_count: int = 0
    warnings: list[str] = Field(default_factory=list)


def _select_candidates(trace: QueryTrace, stage: str) -> list[RetrievedCandidate]:
    if stage == "retrieved":
        return list(trace.retrieved_candidates)
    if stage == "reranked":
        return (
            list(trace.reranked_candidates)
            if trace.reranked_candidates is not None
            else list(trace.retrieved_candidates)
        )
    if stage == "final_context":
        return [
            RetrievedCandidate(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_version=item.document_version,
                start_offset=item.start_offset,
                end_offset=item.end_offset,
                content_hash=item.content_hash,
                retrieval_rank=item.context_position,
                content_preview=item.content_preview,
            )
            for item in trace.final_context
        ]
    # Default "effective": reranked if reranker ran, else retrieved
    return (
        list(trace.reranked_candidates)
        if trace.reranked_candidates is not None
        else list(trace.retrieved_candidates)
    )


def _compute_expected_span_coverage(
    expected_spans: Sequence[EvidenceSpan],
    baseline_cands: Sequence[RetrievedCandidate],
    candidate_cands: Sequence[RetrievedCandidate],
    version_mapper: VersionOffsetMapper | None,
) -> tuple[float | None, float | None, list[SpanCoverageItem], list[str]]:
    if not expected_spans:
        return None, None, [], []

    warnings: list[str] = []
    base_spans_all = [sp for c in baseline_cands if (sp := candidate_to_span(c)) is not None]
    cand_spans_all = [sp for c in candidate_cands if (sp := candidate_to_span(c)) is not None]

    base_merged = merge_span_intervals(base_spans_all)
    cand_merged = merge_span_intervals(cand_spans_all)

    items: list[SpanCoverageItem] = []
    total_len = 0
    total_base_covered = 0
    total_cand_covered = 0
    has_unverified_cross_version = False

    for exp in expected_spans:
        target = SpanInterval(
            document_id=exp.document_id,
            document_version=exp.document_version,
            start_offset=exp.start_offset,
            end_offset=exp.end_offset,
        )
        total_len += target.length

        # Baseline coverage
        base_overlaps = [
            ov for sp in base_merged if (ov := target.overlap_interval(sp)) is not None
        ]
        base_cov_len = union_span_length(base_overlaps)
        base_ratio = min(1.0, base_cov_len / target.length)
        total_base_covered += base_cov_len

        # Candidate coverage (checking cross-version compatibility)
        cand_same_doc_versions = {
            c.document_version for c in candidate_cands if c.document_id == exp.document_id
        }
        cand_target: SpanInterval | None = target
        note: str | None = None
        if cand_same_doc_versions and exp.document_version not in cand_same_doc_versions:
            target_ver = sorted(cand_same_doc_versions)[0]
            mapped_target, exact_ok = map_span_across_versions(target, target_ver, version_mapper)
            if not exact_ok or mapped_target is None:
                has_unverified_cross_version = True
                cand_target = None
                note = (
                    f"Document '{exp.document_id}' version changed "
                    f"({exp.document_version} -> {target_ver}) without offset mapping; "
                    "exact span coverage refused"
                )
                warnings.append(note)
            else:
                cand_target = mapped_target

        if cand_target is None:
            cand_ratio = 0.0
            uncovered_tuples: list[tuple[int, int]] = [(target.start_offset, target.end_offset)]
            status: Literal[
                "preserved", "gained", "lost", "partially_retained", "unretrieved", "unverified"
            ] = "unverified"
        else:
            cand_overlaps = [
                ov for sp in cand_merged if (ov := cand_target.overlap_interval(sp)) is not None
            ]
            cand_cov_len = union_span_length(cand_overlaps)
            cand_ratio = min(1.0, cand_cov_len / cand_target.length)
            total_cand_covered += cand_cov_len
            uncovered = subtract_span_intervals(cand_target, cand_merged)
            uncovered_tuples = [(u.start_offset, u.end_offset) for u in uncovered]

            if base_ratio == 0.0 and cand_ratio == 0.0:
                status = "unretrieved"
            elif base_ratio == 0.0 and cand_ratio > 0.0:
                status = "gained"
            elif base_ratio > 0.0 and cand_ratio == 0.0:
                status = "lost"
            elif cand_ratio < base_ratio and cand_ratio > 0.0:
                status = "partially_retained"
            else:
                status = "preserved"

        items.append(
            SpanCoverageItem(
                document_id=exp.document_id,
                document_version=exp.document_version,
                start_offset=exp.start_offset,
                end_offset=exp.end_offset,
                baseline_coverage=round(base_ratio, 4),
                candidate_coverage=round(cand_ratio, 4),
                status=status,
                uncovered_candidate_subspans=uncovered_tuples,
                note=note,
            )
        )

    agg_base = min(1.0, total_base_covered / total_len) if total_len > 0 else None
    agg_cand = (
        None
        if has_unverified_cross_version and total_cand_covered == 0
        else (min(1.0, total_cand_covered / total_len) if total_len > 0 else None)
    )
    return agg_base, agg_cand, items, warnings


def align_query_evidence(
    case: EvaluationCase | None,
    baseline_trace: QueryTrace,
    candidate_trace: QueryTrace,
    *,
    stage: str = "effective",
    version_mapper: VersionOffsetMapper | None = None,
    semantic_similarity_fn: SemanticSimilarityFn | None = None,
    approx_threshold: float = 0.45,
) -> QueryAlignmentResult:
    """Align retrieved/reranked/context evidence across baseline and candidate traces."""
    base_cands = _select_candidates(baseline_trace, stage)
    cand_cands = _select_candidates(candidate_trace, stage)

    edges = match_candidate_sets(
        base_cands,
        cand_cands,
        version_mapper=version_mapper,
        semantic_similarity_fn=semantic_similarity_fn,
        approx_threshold=approx_threshold,
    )

    by_base: dict[str, list[CandidateMatch]] = {}
    by_cand: dict[str, list[CandidateMatch]] = {}
    for edge in edges:
        by_base.setdefault(edge.baseline_chunk_id, []).append(edge)
        by_cand.setdefault(edge.candidate_chunk_id, []).append(edge)

    links: list[AlignedEvidenceLink] = []
    preserved_ids: list[str] = []
    lost_ids: list[str] = []
    gained_ids: list[str] = []
    split_groups = 0
    merged_groups = 0
    ambiguous_count = 0
    warnings: list[str] = []

    handled_base: set[str] = set()
    handled_cand: set[str] = set()

    # Check 1-to-many (split) and many-to-1 (merged) and ambiguous alignments
    for base in base_cands:
        if base.chunk_id in handled_base:
            continue
        b_edges = by_base.get(base.chunk_id, [])
        if not b_edges:
            lost_ids.append(base.chunk_id)
            handled_base.add(base.chunk_id)
            links.append(
                AlignedEvidenceLink(
                    classification="lost",
                    document_id=base.document_id,
                    baseline_chunk_ids=[base.chunk_id],
                    candidate_chunk_ids=[],
                    matching_method="none",
                    confidence=1.0,
                    verified=True,
                    details=f"Baseline chunk '{base.chunk_id}' has no matching candidate evidence",
                )
            )
            continue

        # Detect ambiguous approximate matches (multiple close unverified matches)
        approx_edges = [e for e in b_edges if e.is_approximate]
        if len(b_edges) > 1 and len(approx_edges) == len(b_edges):
            sorted_approx = sorted(approx_edges, key=lambda e: e.confidence, reverse=True)
            if abs(sorted_approx[0].confidence - sorted_approx[1].confidence) < 0.1:
                ambiguous_count += 1
                handled_base.add(base.chunk_id)
                cand_ids = [e.candidate_chunk_id for e in sorted_approx]
                handled_cand.update(cand_ids)
                links.append(
                    AlignedEvidenceLink(
                        classification="ambiguous",
                        document_id=base.document_id,
                        baseline_chunk_ids=[base.chunk_id],
                        candidate_chunk_ids=cand_ids,
                        matching_method=sorted_approx[0].matching_method,
                        confidence=sorted_approx[0].confidence,
                        verified=False,
                        details="Multiple approximate candidate matches with near-tied confidence",
                    )
                )
                continue

        # 1-to-many split: one baseline chunk matched to >= 2 candidate chunks
        if len(b_edges) >= 2:
            split_groups += 1
            handled_base.add(base.chunk_id)
            cand_ids = [e.candidate_chunk_id for e in b_edges]
            handled_cand.update(cand_ids)
            preserved_ids.append(base.chunk_id)
            avg_conf = sum(e.confidence for e in b_edges) / len(b_edges)
            links.append(
                AlignedEvidenceLink(
                    classification="split",
                    document_id=base.document_id,
                    baseline_chunk_ids=[base.chunk_id],
                    candidate_chunk_ids=cand_ids,
                    matching_method=b_edges[0].matching_method,
                    confidence=round(avg_conf, 4),
                    verified=all(e.verified for e in b_edges),
                    rank_delta=b_edges[0].rank_delta,
                    details=f"Baseline chunk split across {len(cand_ids)} candidate chunks",
                )
            )
            continue

        # Single candidate match: check if many baseline chunks merged into this candidate
        edge = b_edges[0]
        c_edges = by_cand.get(edge.candidate_chunk_id, [])
        if len(c_edges) >= 2:
            merged_groups += 1
            base_ids = [e.baseline_chunk_id for e in c_edges]
            handled_base.update(base_ids)
            handled_cand.add(edge.candidate_chunk_id)
            preserved_ids.extend(base_ids)
            avg_conf = sum(e.confidence for e in c_edges) / len(c_edges)
            links.append(
                AlignedEvidenceLink(
                    classification="merged",
                    document_id=base.document_id,
                    baseline_chunk_ids=base_ids,
                    candidate_chunk_ids=[edge.candidate_chunk_id],
                    matching_method=edge.matching_method,
                    confidence=round(avg_conf, 4),
                    verified=all(e.verified for e in c_edges),
                    rank_delta=edge.rank_delta,
                    details=(
                        f"{len(base_ids)} baseline chunks merged into '{edge.candidate_chunk_id}'"
                    ),
                )
            )
            continue

        # 1-to-1 alignment
        handled_base.add(base.chunk_id)
        handled_cand.add(edge.candidate_chunk_id)
        preserved_ids.append(base.chunk_id)

        if edge.is_approximate:
            classification: EvidenceClassification = "ambiguous"
            ambiguous_count += 1
            warnings.append(
                f"Chunk '{base.chunk_id}' aligned approximately via {edge.matching_method}"
            )
        elif edge.overlap_ratio_baseline < 0.999 and edge.matching_method in (
            "offset_overlap",
            "version_mapped_offset",
        ):
            classification = "partially_retained"
        elif edge.offset_shift is not None and edge.offset_shift != 0:
            classification = "moved"
        elif edge.rank_delta != 0:
            classification = "reordered"
        else:
            classification = "preserved"

        links.append(
            AlignedEvidenceLink(
                classification=classification,
                document_id=base.document_id,
                baseline_chunk_ids=[base.chunk_id],
                candidate_chunk_ids=[edge.candidate_chunk_id],
                matching_method=edge.matching_method,
                confidence=edge.confidence,
                verified=edge.verified,
                rank_delta=edge.rank_delta,
                offset_shift=edge.offset_shift,
                details=edge.note or f"Aligned via {edge.matching_method}",
            )
        )

    # Unmatched candidate chunks -> gained evidence
    for cand in cand_cands:
        if cand.chunk_id not in handled_cand:
            gained_ids.append(cand.chunk_id)
            links.append(
                AlignedEvidenceLink(
                    classification="gained",
                    document_id=cand.document_id,
                    baseline_chunk_ids=[],
                    candidate_chunk_ids=[cand.chunk_id],
                    matching_method="none",
                    confidence=1.0,
                    verified=True,
                    details=f"Candidate chunk '{cand.chunk_id}' introduced new evidence",
                )
            )

    expected_spans = case.expected_evidence if case is not None else []
    base_cov, cand_cov, span_details, span_warnings = _compute_expected_span_coverage(
        expected_spans, base_cands, cand_cands, version_mapper
    )
    warnings.extend(span_warnings)
    cov_delta = (
        round(cand_cov - base_cov, 4) if base_cov is not None and cand_cov is not None else None
    )

    return QueryAlignmentResult(
        query_id=baseline_trace.query_id,
        baseline_expected_coverage=round(base_cov, 4) if base_cov is not None else None,
        candidate_expected_coverage=round(cand_cov, 4) if cand_cov is not None else None,
        coverage_delta=cov_delta,
        expected_span_details=span_details,
        links=links,
        preserved_chunk_ids=preserved_ids,
        lost_chunk_ids=lost_ids,
        gained_chunk_ids=gained_ids,
        split_groups=split_groups,
        merged_groups=merged_groups,
        ambiguous_count=ambiguous_count,
        warnings=sorted(set(warnings)),
    )
