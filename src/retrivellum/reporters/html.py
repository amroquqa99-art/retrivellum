"""Standalone offline Jinja2 HTML report generator with strict autoescaping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from retrivellum.comparison.engine import ComparisonReport
from retrivellum.policies.evaluator import GateEvaluationResult
from retrivellum.security.redaction import redact_sensitive_text

_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


def _build_sanitized_context(
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None,
    *,
    redact: bool | None,
) -> dict[str, Any]:
    """Prepare plain JSON-safe structures with optional secret/PII redaction."""

    def _clean(text: str | None) -> str:
        if text is None:
            return ""
        return redact_sensitive_text(text, enabled=redact)

    queries_ctx: list[dict[str, Any]] = []
    for q in report.per_query:
        align_links: list[dict[str, Any]] = []
        span_items: list[dict[str, Any]] = []
        base_cov: float | None = None
        cand_cov: float | None = None
        cov_delta: float | None = None

        if q.alignment is not None:
            base_cov = q.alignment.baseline_expected_coverage
            cand_cov = q.alignment.candidate_expected_coverage
            cov_delta = q.alignment.coverage_delta
            for sp in q.alignment.expected_span_details:
                span_items.append(
                    {
                        "document_id": sp.document_id,
                        "document_version": sp.document_version,
                        "start_offset": sp.start_offset,
                        "end_offset": sp.end_offset,
                        "baseline_coverage": sp.baseline_coverage,
                        "candidate_coverage": sp.candidate_coverage,
                        "status": sp.status,
                        "uncovered": sp.uncovered_candidate_subspans,
                        "note": _clean(sp.note),
                    }
                )
            for lk in q.alignment.links:
                align_links.append(
                    {
                        "classification": lk.classification,
                        "document_id": lk.document_id,
                        "baseline_chunks": ", ".join(lk.baseline_chunk_ids) or "—",
                        "candidate_chunks": ", ".join(lk.candidate_chunk_ids) or "—",
                        "method": lk.matching_method,
                        "confidence": lk.confidence,
                        "verified": lk.verified,
                        "details": _clean(lk.details),
                    }
                )

        findings_ctx = [
            {
                "category": f.category,
                "severity": f.severity,
                "stage": f.affected_stage,
                "observed": _clean(f.observed_summary),
                "hypothesis": _clean(f.hypothesized_cause),
                "next": _clean(f.suggested_investigation),
                "confidence": f.confidence,
            }
            for f in q.findings
        ]

        transitions_ctx = (
            [
                {
                    "document_id": t.document_id,
                    "base_rank": t.baseline_retrieved_rank,
                    "cand_rank": t.candidate_retrieved_rank,
                    "cand_rerank": t.candidate_reranked_rank,
                    "cand_ctx": t.candidate_context_position,
                    "delta": t.effective_rank_delta,
                    "rerank_dropped": t.dropped_at_rerank_candidate,
                    "ctx_truncated": t.truncated_from_context_candidate,
                }
                for t in q.ranking_diff.transitions
            ]
            if q.ranking_diff is not None
            else []
        )

        queries_ctx.append(
            {
                "query_id": q.query_id,
                "question": _clean(q.question),
                "status": q.status,
                "tags": q.tags,
                "category": q.category or "other",
                "base_cov": base_cov,
                "cand_cov": cand_cov,
                "cov_delta": cov_delta,
                "spans": span_items,
                "links": align_links,
                "transitions": transitions_ctx,
                "findings": findings_ctx,
                "notes": [_clean(n) for n in q.notes],
                "metric_deltas": [
                    {
                        "name": m_name,
                        "baseline": d.baseline_value,
                        "candidate": d.candidate_value,
                        "delta": d.absolute_delta,
                    }
                    for m_name, d in sorted(q.metric_deltas.items())
                ],
            }
        )

    violations_ctx = (
        [
            {
                "rule": v.rule,
                "severity": v.severity,
                "message": _clean(v.message),
            }
            for v in gate_result.violations
        ]
        if gate_result is not None
        else []
    )

    limitations = sorted(
        {
            _clean(item)
            for item in (
                *report.compatibility.limitations,
                *(
                    [report.compatibility.score_comparability_reason]
                    if not report.compatibility.scores_comparable
                    else []
                ),
            )
            if item
        }
    )

    return {
        "verdict": gate_result.verdict if gate_result is not None else "COMPARISON",
        "gate_summary": _clean(gate_result.summary) if gate_result is not None else "",
        "violations": violations_ctx,
        "report": report,
        "config_changed": [
            {"field": k, "baseline": str(v[0]), "candidate": str(v[1])}
            for k, v in sorted(report.config_diff.changed_fields.items())
        ],
        "queries": queries_ctx,
        "limitations": limitations,
    }


def render_html_report(
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
    *,
    redact: bool | None = None,
) -> str:
    """Render a standalone, offline, XSS-safe HTML regression report."""
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html", "xml", "j2"), default=True),
    )
    template = env.get_template("report.html.j2")
    context = _build_sanitized_context(report, gate_result, redact=redact)
    return template.render(**context)


def write_html_report(
    output_path: Path,
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
    *,
    redact: bool | None = None,
) -> Path:
    """Write standalone HTML report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_html_report(report, gate_result, redact=redact)
    output_path.write_text(html_text, encoding="utf-8")
    return output_path
