"""Unicode half-open interval algebra and cross-version offset guardrails."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SpanInterval:
    """Immutable half-open source span [start_offset, end_offset) on a document version."""

    document_id: str
    document_version: str
    start_offset: int
    end_offset: int

    def __post_init__(self) -> None:
        if self.start_offset < 0:
            msg = f"start_offset must be >= 0, got {self.start_offset}"
            raise ValueError(msg)
        if self.end_offset <= self.start_offset:
            msg = f"end_offset ({self.end_offset}) must exceed start_offset ({self.start_offset})"
            raise ValueError(msg)

    @property
    def length(self) -> int:
        """Code-point length of the span."""
        return self.end_offset - self.start_offset

    def overlap_length(self, other: SpanInterval) -> int:
        """Code-point overlap length if same document_id and document_version, else 0."""
        if self.document_id != other.document_id or self.document_version != other.document_version:
            return 0
        start = max(self.start_offset, other.start_offset)
        end = min(self.end_offset, other.end_offset)
        return max(0, end - start)

    def overlap_interval(self, other: SpanInterval) -> SpanInterval | None:
        """Return the intersecting SpanInterval, or None if disjoint/incompatible."""
        if self.document_id != other.document_id or self.document_version != other.document_version:
            return None
        start = max(self.start_offset, other.start_offset)
        end = min(self.end_offset, other.end_offset)
        if start >= end:
            return None
        return SpanInterval(self.document_id, self.document_version, start, end)

    def iou(self, other: SpanInterval) -> float:
        """Intersection-over-Union ratio for compatible spans."""
        ov = self.overlap_length(other)
        if ov == 0:
            return 0.0
        union = self.length + other.length - ov
        return ov / union if union > 0 else 0.0


def merge_span_intervals(spans: Sequence[SpanInterval]) -> list[SpanInterval]:
    """Merge overlapping or adjacent spans grouped by (document_id, document_version)."""
    grouped: dict[tuple[str, str], list[SpanInterval]] = {}
    for sp in spans:
        grouped.setdefault((sp.document_id, sp.document_version), []).append(sp)

    merged_all: list[SpanInterval] = []
    for (doc_id, doc_ver), group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda s: (s.start_offset, s.end_offset))
        cur_start, cur_end = ordered[0].start_offset, ordered[0].end_offset
        for sp in ordered[1:]:
            if sp.start_offset <= cur_end:
                cur_end = max(cur_end, sp.end_offset)
            else:
                merged_all.append(SpanInterval(doc_id, doc_ver, cur_start, cur_end))
                cur_start, cur_end = sp.start_offset, sp.end_offset
        merged_all.append(SpanInterval(doc_id, doc_ver, cur_start, cur_end))
    return merged_all


def union_span_length(spans: Sequence[SpanInterval]) -> int:
    """Total unique code points covered by the union of spans."""
    return sum(sp.length for sp in merge_span_intervals(spans))


def subtract_span_intervals(
    target: SpanInterval,
    covered: Sequence[SpanInterval],
) -> list[SpanInterval]:
    """Return sub-intervals of target not covered by any compatible span in covered."""
    relevant = merge_span_intervals(
        [
            sp
            for sp in covered
            if sp.document_id == target.document_id
            and sp.document_version == target.document_version
            and sp.overlap_length(target) > 0
        ]
    )
    if not relevant:
        return [target]

    uncovered: list[SpanInterval] = []
    cursor = target.start_offset
    for sp in relevant:
        if sp.start_offset > cursor:
            uncovered.append(
                SpanInterval(
                    target.document_id,
                    target.document_version,
                    cursor,
                    min(sp.start_offset, target.end_offset),
                )
            )
        cursor = max(cursor, sp.end_offset)
        if cursor >= target.end_offset:
            break
    if cursor < target.end_offset:
        uncovered.append(
            SpanInterval(target.document_id, target.document_version, cursor, target.end_offset)
        )
    return uncovered


VersionOffsetMapper = Callable[[str, str, str, int, int], tuple[int, int] | None]


def map_span_across_versions(
    span: SpanInterval,
    target_version: str,
    version_mapper: VersionOffsetMapper | None = None,
) -> tuple[SpanInterval | None, bool]:
    """Resolve whether exact offset comparison is valid against target_version.

    Returns (mapped_span, exact_mapping_available). Never fabricates an exact
    offset match across modified document versions without an explicit mapper.
    """
    if span.document_version == target_version:
        return span, True
    if version_mapper is None:
        return None, False
    mapped = version_mapper(
        span.document_id,
        span.document_version,
        target_version,
        span.start_offset,
        span.end_offset,
    )
    if mapped is None:
        return None, False
    start, end = mapped
    if start < 0 or end <= start:
        return None, False
    return SpanInterval(span.document_id, target_version, start, end), True
