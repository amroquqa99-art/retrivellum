"""Deterministic generation and citation evaluation metrics."""

from __future__ import annotations

import re
from collections import Counter

from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.schemas.trace import EvaluationScoreRecord, QueryTrace

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")

_ABSTENTION_PATTERNS = (
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not enough information",
    "insufficient information",
    "insufficient evidence",
    "do not have enough information",
    "don't have enough information",
    "no information available",
    "not mentioned in the provided",
    "not provided in the context",
    "cannot determine from the context",
    "i don't know",
    "i do not know",
)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace deterministically."""
    lowered = text.lower().strip()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _SPACE_RE.sub(" ", no_punct).strip()


def exact_match(prediction: str, reference: str) -> float:
    """Compute normalized Exact Match (1.0 or 0.0)."""
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def normalized_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-words token F1 over normalized text."""
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def citation_validity(citations: list[str], context_document_ids: set[str]) -> float | None:
    """Fraction of emitted citations that exist in the final prompt context."""
    if not citations:
        return None
    valid = sum(1 for cite in citations if cite in context_document_ids)
    return valid / len(citations)


def expected_citation_coverage(citations: list[str], expected_citations: list[str]) -> float | None:
    """Fraction of expected citations present in emitted citations."""
    if not expected_citations:
        return None
    cited = set(citations)
    expected = set(expected_citations)
    return len(cited.intersection(expected)) / len(expected)


def is_abstention_response(response: str) -> bool:
    """Detect explicit abstention phrasing in a generated answer."""
    lowered = response.lower()
    return any(pattern in lowered for pattern in _ABSTENTION_PATTERNS)


def abstention_accuracy(case: EvaluationCase, generated_response: str | None) -> float | None:
    """Evaluate whether unanswerable questions abstain and answerable ones attempt an answer."""
    if generated_response is None:
        return None
    abstained = is_abstention_response(generated_response)
    if not case.answerable:
        return 1.0 if abstained else 0.0
    return 0.0 if abstained else 1.0


def evaluate_query_generation(
    case: EvaluationCase,
    trace: QueryTrace,
) -> list[EvaluationScoreRecord]:
    """Compute deterministic generation and citation metrics for a QueryTrace."""
    records: list[EvaluationScoreRecord] = []
    response = trace.generated_response

    if response is not None and case.reference_answer is not None and case.answerable:
        records.append(
            EvaluationScoreRecord(
                metric_name="exact_match",
                value=exact_match(response, case.reference_answer),
                measurement_kind="deterministic",
                relevance_unit="response",
            )
        )
        records.append(
            EvaluationScoreRecord(
                metric_name="token_f1",
                value=normalized_token_f1(response, case.reference_answer),
                measurement_kind="deterministic",
                relevance_unit="response",
            )
        )

    abst = abstention_accuracy(case, response)
    if abst is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name="abstention_accuracy",
                value=abst,
                measurement_kind="deterministic",
                relevance_unit="response",
            )
        )

    context_doc_ids = {item.document_id for item in trace.final_context}
    cite_val = citation_validity(trace.citations, context_doc_ids)
    if cite_val is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name="citation_validity",
                value=cite_val,
                measurement_kind="deterministic",
                relevance_unit="response",
            )
        )

    cite_cov = expected_citation_coverage(trace.citations, case.expected_citations)
    if cite_cov is not None:
        records.append(
            EvaluationScoreRecord(
                metric_name="expected_citation_coverage",
                value=cite_cov,
                measurement_kind="deterministic",
                relevance_unit="response",
            )
        )

    return records
