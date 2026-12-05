"""Concise Markdown regression report suitable for GitHub PRs and job summaries."""

from __future__ import annotations

from pathlib import Path

from retrivellum.comparison.engine import ComparisonReport
from retrivellum.policies.evaluator import GateEvaluationResult
from retrivellum.security.redaction import redact_sensitive_text


def _fmt_num(val: float | None, precision: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{precision}f}"


def _fmt_delta(val: float | None, precision: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:+.{precision}f}"


def render_markdown_report(
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
    *,
    redact: bool | None = None,
    max_queries: int = 15,
) -> str:
    """Render a concise Markdown summary of a ComparisonReport and optional GateEvaluationResult."""
    lines: list[str] = []
    verdict = gate_result.verdict if gate_result is not None else "COMPARISON"
    lines.append(f"# Retrivellum Regression Report — `{verdict}`")
    lines.append("")
    lines.append(
        f"- **Baseline:** `{report.baseline_manifest.run_id}` "
        f"(`{report.baseline_manifest.pipeline_config_hash[:19]}`)"
    )
    lines.append(
        f"- **Candidate:** `{report.candidate_manifest.run_id}` "
        f"(`{report.candidate_manifest.pipeline_config_hash[:19]}`)"
    )
    lines.append(
        f"- **Case Coverage:** {report.evaluated_cases}/{report.total_cases} "
        f"({report.case_coverage:.1%})"
    )
    err_total = report.status_counts.get("system_error", 0) + report.status_counts.get(
        "evaluation_error", 0
    )
    lines.append(
        f"- **Status Counts:** improved={report.status_counts.get('improved', 0)}, "
        f"regressed={report.status_counts.get('regressed', 0)}, "
        f"unchanged={report.status_counts.get('unchanged', 0)}, "
        f"errors={err_total}"
    )
    if gate_result is not None:
        lines.append(f"- **Gate Summary:** {gate_result.summary}")
    lines.append("")

    if gate_result is not None and gate_result.violations:
        lines.append("## Policy Violations")
        lines.append("")
        for v in gate_result.violations:
            msg = redact_sensitive_text(v.message, enabled=redact)
            lines.append(f"- **[{v.severity.upper()}] `{v.rule}`:** {msg}")
        lines.append("")

    if report.config_diff.changed_fields:
        lines.append("## Pipeline Configuration Diff")
        lines.append("")
        lines.append("| Field | Baseline | Candidate |")
        lines.append("|---|---|---|")
        for key, (b_val, c_val) in sorted(report.config_diff.changed_fields.items()):
            lines.append(f"| `{key}` | `{b_val}` | `{c_val}` |")
        lines.append("")

    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append("| Metric | Kind | Baseline | Candidate | Delta | 95% CI |")
    lines.append("|---|---|---|---|---|---|")
    for name, delta in sorted(report.aggregate_deltas.items()):
        ci = (
            f"[{delta.ci_lower:+.4f}, {delta.ci_upper:+.4f}]"
            if delta.ci_lower is not None and delta.ci_upper is not None
            else "—"
        )
        lines.append(
            f"| `{name}` | `{delta.measurement_kind}` | "
            f"{_fmt_num(delta.baseline_value)} | {_fmt_num(delta.candidate_value)} | "
            f"{_fmt_delta(delta.absolute_delta)} | {ci} |"
        )
    lines.append("")

    lines.append("## Operational Metrics")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate |")
    lines.append("|---|---|---|")
    lines.append(
        f"| P50 Latency (ms) | {_fmt_num(report.baseline_operational.p50_latency_ms, 1)} | "
        f"{_fmt_num(report.candidate_operational.p50_latency_ms, 1)} |"
    )
    lines.append(
        f"| P95 Latency (ms) | {_fmt_num(report.baseline_operational.p95_latency_ms, 1)} | "
        f"{_fmt_num(report.candidate_operational.p95_latency_ms, 1)} |"
    )
    lines.append(
        f"| Total Tokens | {report.baseline_operational.total_tokens} | "
        f"{report.candidate_operational.total_tokens} |"
    )
    lines.append(
        f"| Estimated Cost (USD) | ${report.baseline_operational.total_estimated_cost_usd:.6f} | "
        f"${report.candidate_operational.total_estimated_cost_usd:.6f} |"
    )
    lines.append(
        f"| Request Failure Rate | {report.baseline_operational.request_failure_rate:.2%} | "
        f"{report.candidate_operational.request_failure_rate:.2%} |"
    )
    lines.append("")

    regressed = [q for q in report.per_query if q.status == "regressed"]
    if regressed:
        lines.append("## Regressed Queries")
        lines.append("")
        lines.append("| Query ID | Evidence Coverage Delta | Top Diagnostic |")
        lines.append("|---|---|---|")
        for q in regressed[:max_queries]:
            cov_d = (
                _fmt_delta(q.alignment.coverage_delta, 2)
                if q.alignment and q.alignment.coverage_delta is not None
                else "—"
            )
            top_diag = q.findings[0].category if q.findings else "—"
            lines.append(f"| `{q.query_id}` | {cov_d} | `{top_diag}` |")
        if len(regressed) > max_queries:
            lines.append("")
            lines.append(f"_Showing {max_queries} of {len(regressed)} regressed queries._")
        lines.append("")

    if report.diagnostics:
        lines.append("## Diagnostic Findings (Top Observed Stage Issues)")
        lines.append("")
        for f in report.diagnostics[:max_queries]:
            obs = redact_sensitive_text(f.observed_summary, enabled=redact)
            lines.append(
                f"- **[{f.severity.upper()}] `{f.query_id}` (`{f.affected_stage}` / "
                f"`{f.category}`):** {obs}"
            )
        lines.append("")

    limitations = list(report.compatibility.limitations)
    if not report.compatibility.scores_comparable:
        limitations.append(report.compatibility.score_comparability_reason)
    if limitations:
        lines.append("## Known Limitations")
        lines.append("")
        for item in sorted(set(limitations)):
            lines.append(f"- {redact_sensitive_text(item, enabled=redact)}")
        lines.append("")

    return "\n".join(lines)


def write_markdown_report(
    output_path: Path,
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
    *,
    redact: bool | None = None,
) -> Path:
    """Write Markdown report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_markdown_report(report, gate_result, redact=redact), encoding="utf-8"
    )
    return output_path
