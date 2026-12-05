"""Deterministic retrieval and evidence-coverage metrics for RAG traces."""

from __future__ import annotations

import math
from collections.abc import Sequence

from retrivellum.schemas.dataset import EvaluationCase, EvidenceSpan
from retrivellum.schemas.trace import EvaluationScoreRecord, QueryTrace, RetrievedCandidate

DEFAULT_K = 5


def deduplicate_doc_ids(candidates: Sequence[RetrievedCandidate]) -> list[str]:
    """Return unique document IDs in rank order (first occurrence wins)."""
    seen: set[str] = set()
    ordered: list[str] = []
    for cand in candidates:
        if cand.document_id not in seen:
            seen.add(cand.document_id)
            ordered.append(cand.document_id)
    return ordered


def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent half-open intervals [start, end)."""
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def interval_union_length(intervals: Sequence[tuple[int, int]]) -> int:
    """Compute total code-point length covered by merged half-open intervals."""
    return sum(end - start for start, end in merge_intervals(intervals))


def precision_at_k(
    retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int
) -> float:
    """Compute Precision@K over deduplicated document IDs (unit: document)."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    top_k = list(dict.fromkeys(retrieved_doc_ids))[:k]
    if not top_k:
        return 0.0
    relevant = set(relevant_doc_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(top_k)


def recall_at_k(
    retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int
) -> float | None:
    """Compute Recall@K over unique relevant documents, or None if no relevant labels exist."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    relevant = set(relevant_doc_ids)
    if not relevant:
        return None
    top_k = set(list(dict.fromkeys(retrieved_doc_ids))[:k])
    return len(top_k.intersection(relevant)) / len(relevant)


def hit_rate_at_k(
    retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int
) -> float | None:
    """Compute binary Hit Rate@K (1.0 if at least one relevant doc in top K, else 0.0)."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    relevant = set(relevant_doc_ids)
    if not relevant:
        return None
    top_k = set(list(dict.fromkeys(retrieved_doc_ids))[:k])
    return 1.0 if top_k.intersection(relevant) else 0.0


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str]
) -> float | None:
    """Compute Reciprocal Rank of the first relevant unique document."""
    relevant = set(relevant_doc_ids)
    if not relevant:
        return None
    deduped = list(dict.fromkeys(retrieved_doc_ids))
    for rank, doc_id in enumerate(deduped, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(
    retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str]
) -> float | None:
    """Compute Average Precision (AP) across deduplicated retrieved documents."""
    relevant = set(relevant_doc_ids)
    if not relevant:
        return None
    deduped = list(dict.fromkeys(retrieved_doc_ids))
    hits = 0
    sum_precisions = 0.0
    for rank, doc_id in enumerate(deduped, start=1):
        if doc_id in relevant:
            hits += 1
            sum_precisions += hits / rank
    return sum_precisions / len(relevant)


def ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    relevance_grades: dict[str, float],
    k: int,
) -> float | None:
    """Compute nDCG@K using exponential gain (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    if not relevance_grades:
        return None
    ideal_grades = sorted((g for g in relevance_grades.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return None

    def _dcg(gains: Sequence[float]) -> float:
        return sum(
            (math.pow(2.0, gain) - 1.0) / math.log2(rank + 1)
            for rank, gain in enumerate(gains, start=1)
        )

    idcg = _dcg(ideal_grades)
    if idcg == 0.0:
        return None

    deduped = list(dict.fromkeys(retrieved_doc_ids))[:k]
    actual_gains = [max(0.0, float(relevance_grades.get(doc_id, 0.0))) for doc_id in deduped]
    return _dcg(actual_gains) / idcg


def duplicate_retrieval_rate(candidates: Sequence[RetrievedCandidate]) -> float:
    """Fraction of retrieved candidates that duplicate an earlier document/span."""
    if not candidates:
        return 0.0
    seen_keys: set[tuple[str, int | None, int | None]] = set()
    duplicates = 0
    for cand in candidates:
        key = (cand.document_id, cand.start_offset, cand.end_offset)
        # If spans are absent, treat duplicate document_id as a duplicate candidate.
        if (
            cand.start_offset is None and any(k[0] == cand.document_id for k in seen_keys)
        ) or key in seen_keys:
            duplicates += 1
        else:
            seen_keys.add(key)
    return duplicates / len(candidates)


def span_evidence_coverage(
    expected_evidence: Sequence[EvidenceSpan],
    candidates: Sequence[RetrievedCandidate],
) -> float | None:
    """Compute union-interval coverage of expected evidence spans across retrieved candidates.

    Overlapping or duplicated retrieved chunks never inflate coverage above 1.0.
    Falls back to document-level matching only when candidate offsets are unavailable? No:
    when candidate offsets are missing, span overlap cannot be verified and returns 0.0
    unless no expected_evidence spans exist (returns None).
    """
    if not expected_evidence:
        return None

    expected_by_doc: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for span in expected_evidence:
        expected_by_doc.setdefault((span.document_id, span.document_version), []).append(
            (span.start_offset, span.end_offset)
        )

    total_expected_len = sum(
        interval_union_length(intervals) for intervals in expected_by_doc.values()
    )
    if total_expected_len == 0:
        return None

    covered_len = 0
    for (doc_id, doc_version), exp_intervals in expected_by_doc.items():
        merged_expected = merge_intervals(exp_intervals)
        cand_intervals = [
            (cand.start_offset, cand.end_offset)
            for cand in candidates
            if cand.document_id == doc_id
            and cand.document_version == doc_version
            and cand.start_offset is not None
            and cand.end_offset is not None
        ]
        if not cand_intervals:
            continue
        merged_cand = merge_intervals(cand_intervals)
        overlaps: list[tuple[int, int]] = []
        for es, ee in merged_expected:
            for cs, ce in merged_cand:
                ov_start = max(es, cs)
                ov_end = min(ee, ce)
                if ov_start < ov_end:
                    overlaps.append((ov_start, ov_end))
        covered_len += interval_union_length(overlaps)

    return min(1.0, covered_len / total_expected_len)


def relevant_evidence_retention_and_loss(
    baseline_coverage: float | None,
    candidate_coverage: float | None,
) -> tuple[float | None, float | None]:
    """Compute evidence retention ratio and loss fraction from baseline to candidate."""
    if baseline_coverage is None or candidate_coverage is None:
        return None, None
    if baseline_coverage == 0.0:
        return (1.0 if candidate_coverage >= 0.0 else 0.0), 0.0
    retention = min(1.0, candidate_coverage / baseline_coverage)
    loss = max(0.0, baseline_coverage - candidate_coverage)
    return retention, loss


def compute_rank_displacement(
    baseline_doc_ids: Sequence[str],
    candidate_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
) -> dict[str, int | None]:
    """Compute per-relevant-doc rank shift (candidate_rank - baseline_rank).

    Negative values indicate rank improvement; positive values indicate rank degradation.
    None indicates the document was absent in either baseline or candidate.
    """
    base_dedup = list(dict.fromkeys(baseline_doc_ids))
    cand_dedup = list(dict.fromkeys(candidate_doc_ids))
    base_ranks = {doc: idx for idx, doc in enumerate(base_dedup, start=1)}
    cand_ranks = {doc: idx for idx, doc in enumerate(cand_dedup, start=1)}

    displacements: dict[str, int | None] = {}
    for doc_id in dict.fromkeys(relevant_doc_ids):
        b_rank = base_ranks.get(doc_id)
        c_rank = cand_ranks.get(doc_id)
        if b_rank is None or c_rank is None:
            displacements[doc_id] = None
        else:
            displacements[doc_id] = c_rank - b_rank
    return displacements


def evaluate_query_retrieval(
    case: EvaluationCase,
    trace: QueryTrace,
    *,
    k: int = DEFAULT_K,
    stage: str = "effective",
) -> list[EvaluationScoreRecord]:
    """Evaluate all deterministic retrieval metrics for a single QueryTrace."""
    if stage == "reranked" and trace.reranked_candidates is not None:
        candidates = trace.reranked_candidates
    elif stage == "effective":
        candidates = (
            trace.reranked_candidates
            if trace.reranked_candidates is not None
            else trace.retrieved_candidates
        )
    else:
        candidates = trace.retrieved_candidates

    doc_ids = deduplicate_doc_ids(candidates)
    relevant_ids = case.effective_relevant_document_ids()
    grades = case.relevance_grades or {doc_id: 1.0 for doc_id in relevant_ids}

    records: list[EvaluationScoreRecord] = []

    if not case.answerable or not case.relevance_labeled:
        # Unanswerable or unlabeled queries still track duplicate retrieval rate.
        records.append(
            EvaluationScoreRecord(
                metric_name="duplicate_retrieval_rate",
                value=duplicate_retrieval_rate(candidates),
                measurement_kind="deterministic",
                relevance_unit="chunk",
            )
        )
        return records

    p_k = precision_at_k(doc_ids, relevant_ids, k)
    r_k = recall_at_k(doc_ids, relevant_ids, k)
    hr_k = hit_rate_at_k(doc_ids, relevant_ids, k)
    rr = reciprocal_rank(doc_ids, relevant_ids)
    ap = average_precision(doc_ids, relevant_ids)
    ndcg = ndcg_at_k(doc_ids, grades, k)
    ev_cov = span_evidence_coverage(case.expected_evidence, candidates)
    dup_rate = duplicate_retrieval_rate(candidates)

    records.append(
        EvaluationScoreRecord(
            metric_name=f"precision_at_{k}",
            value=p_k,
            measurement_kind="deterministic",
            relevance_unit="document",
        )
    )
    if r_k is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name=f"recall_at_{k}",
                value=r_k,
                measurement_kind="deterministic",
                relevance_unit="document",
            )
        )
    if hr_k is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name=f"hit_rate_at_{k}",
                value=hr_k,
                measurement_kind="deterministic",
                relevance_unit="document",
            )
        )
    if rr is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name="mrr",
                value=rr,
                measurement_kind="deterministic",
                relevance_unit="document",
            )
        )
    if ap is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name="map",
                value=ap,
                measurement_kind="deterministic",
                relevance_unit="document",
            )
        )
    if ndcg is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name=f"ndcg_at_{k}",
                value=ndcg,
                measurement_kind="deterministic",
                relevance_unit="document",
            )
        )
    if ev_cov is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name="evidence_coverage",
                value=ev_cov,
                measurement_kind="deterministic",
                relevance_unit="evidence_span",
            )
        )
    records.append(
        EvaluationScoreRecord(
            metric_name="duplicate_retrieval_rate",
            value=dup_rate,
            measurement_kind="deterministic",
            relevance_unit="chunk",
        )
    )
    return records


def aggregate_retrieval_metrics(
    cases_by_id: dict[str, EvaluationCase],
    traces: Sequence[QueryTrace],
    *,
    k: int = DEFAULT_K,
) -> dict[str, float]:
    """Compute mean deterministic retrieval metrics across evaluated traces."""
    buckets: dict[str, list[float]] = {}
    for trace in traces:
        case = cases_by_id.get(trace.query_id)
        if case is None:
            continue
        for rec in evaluate_query_retrieval(case, trace, k=k):
            if rec.value is not None:
                buckets.setdefault(rec.metric_name, []).append(rec.value)

    return {name: sum(vals) / len(vals) for name, vals in sorted(buckets.items()) if vals}
