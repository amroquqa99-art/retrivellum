"""Rich terminal rendering for Retrivellum comparisons, explanations, and gates."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from retrivellum.comparison.engine import ComparisonReport, QueryComparisonResult
from retrivellum.policies.evaluator import GateEvaluationResult
from retrivellum.security.redaction import redact_sensitive_text


def render_comparison_terminal(
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
    *,
    console: Console | None = None,
    redact: bool | None = None,
) -> None:
    """Print an accessible summary of comparison metrics and diagnostics using Rich."""
    out = console or Console()

    verdict_text = gate_result.verdict if gate_result is not None else "COMPARED"
    style = "green" if verdict_text == "PASS" else ("red" if verdict_text == "FAIL" else "yellow")
    header = (
        f"Baseline: [bold]{report.baseline_manifest.run_id}[/bold]  ->  "
        f"Candidate: [bold]{report.candidate_manifest.run_id}[/bold]\n"
        f"Coverage: {report.evaluated_cases}/{report.total_cases} ({report.case_coverage:.1%}) | "
        f"Improved: {report.status_counts.get('improved', 0)} | "
        f"Regressed: {report.status_counts.get('regressed', 0)} | "
        f"Unchanged: {report.status_counts.get('unchanged', 0)}"
    )
    if gate_result is not None:
        header += f"\nGate Summary: {gate_result.summary}"
    out.print(Panel(header, title=f"Retrivellum [{verdict_text}]", border_style=style))

    metric_table = Table(title="Aggregate Metrics")
    metric_table.add_column("Metric", style="cyan")
    metric_table.add_column("Kind")
    metric_table.add_column("Baseline", justify="right")
    metric_table.add_column("Candidate", justify="right")
    metric_table.add_column("Delta", justify="right")

    for name, delta in sorted(report.aggregate_deltas.items()):
        b_str = f"{delta.baseline_value:.4f}" if delta.baseline_value is not None else "—"
        c_str = f"{delta.candidate_value:.4f}" if delta.candidate_value is not None else "—"
        d_str = f"{delta.absolute_delta:+.4f}" if delta.absolute_delta is not None else "—"
        metric_table.add_row(name, delta.measurement_kind, b_str, c_str, d_str)
    out.print(metric_table)

    if report.diagnostics:
        diag_table = Table(title="Top Diagnostic Findings")
        diag_table.add_column("Query", style="bold")
        diag_table.add_column("Severity")
        diag_table.add_column("Stage")
        diag_table.add_column("Category")
        diag_table.add_column("Observed")
        for finding in report.diagnostics[:12]:
            obs = redact_sensitive_text(finding.observed_summary, enabled=redact)
            diag_table.add_row(
                finding.query_id,
                finding.severity.upper(),
                finding.affected_stage,
                finding.category,
                obs,
            )
        out.print(diag_table)


def render_query_explanation_terminal(
    q_res: QueryComparisonResult,
    *,
    console: Console | None = None,
    redact: bool | None = None,
) -> None:
    """Print detailed per-query explanation including evidence alignment and findings."""
    out = console or Console()
    q_text = redact_sensitive_text(q_res.question or "", enabled=redact)
    out.print(
        Panel(
            f"[bold]{q_res.query_id}[/bold] ({q_res.status})\n{q_text}",
            title="Query Regression Explanation",
        )
    )

    if q_res.alignment is not None:
        align = q_res.alignment
        out.print(
            f"Evidence Coverage: baseline={align.baseline_expected_coverage} -> "
            f"candidate={align.candidate_expected_coverage} (delta={align.coverage_delta})"
        )
        link_table = Table(title="Evidence Alignment Links")
        link_table.add_column("Class")
        link_table.add_column("Doc")
        link_table.add_column("Baseline Chunks")
        link_table.add_column("Candidate Chunks")
        link_table.add_column("Method")
        for lk in align.links:
            link_table.add_row(
                lk.classification,
                lk.document_id,
                ", ".join(lk.baseline_chunk_ids) or "—",
                ", ".join(lk.candidate_chunk_ids) or "—",
                lk.matching_method,
            )
        out.print(link_table)

    if q_res.findings:
        for f in q_res.findings:
            obs = redact_sensitive_text(f.observed_summary, enabled=redact)
            hyp = redact_sensitive_text(f.hypothesized_cause or "", enabled=redact)
            out.print(
                f"  - [{f.severity.upper()}] {f.category} ({f.affected_stage}): "
                f"{obs} | Hypothesis: {hyp} | Next: {f.suggested_investigation}"
            )
