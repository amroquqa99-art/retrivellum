"""Quality gate evaluator enforcing regression policies and documented exit codes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.comparison.engine import ComparisonReport
from retrivellum.policies.schema import MetricThresholdRule, RegressionPolicy

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INCONCLUSIVE = 2
EXIT_INVALID_CONFIG = 3
EXIT_OPERATIONAL_FAILURE = 4

GateVerdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]


class PolicyViolation(BaseModel):
    """Single rule failure or inconclusive condition evaluated by the quality gate."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    severity: Literal["fail", "inconclusive"]
    metric_name: str | None = None
    query_id: str | None = None
    baseline_value: float | None = None
    candidate_value: float | None = None
    threshold: float | None = None
    message: str


class GateEvaluationResult(BaseModel):
    """Deterministic quality-gate verdict, exit code, and rule breakdown."""

    model_config = ConfigDict(extra="forbid")

    verdict: GateVerdict
    exit_code: int
    passed: bool
    violations: list[PolicyViolation] = Field(default_factory=list)
    checked_metrics: list[str] = Field(default_factory=list)
    case_coverage: float = 0.0
    summary: str


def _lookup_metric_pair(
    report: ComparisonReport,
    metric_name: str,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return (baseline, candidate, absolute_delta, relative_delta) from aggregate or ops."""
    if metric_name in report.aggregate_deltas:
        delta = report.aggregate_deltas[metric_name]
        return (
            delta.baseline_value,
            delta.candidate_value,
            delta.absolute_delta,
            delta.relative_delta,
        )

    ops_map: dict[str, tuple[float | None, float | None]] = {
        "p50_latency_ms": (
            report.baseline_operational.p50_latency_ms,
            report.candidate_operational.p50_latency_ms,
        ),
        "p95_latency_ms": (
            report.baseline_operational.p95_latency_ms,
            report.candidate_operational.p95_latency_ms,
        ),
        "request_failure_rate": (
            report.baseline_operational.request_failure_rate,
            report.candidate_operational.request_failure_rate,
        ),
        "total_estimated_cost_usd": (
            report.baseline_operational.total_estimated_cost_usd,
            report.candidate_operational.total_estimated_cost_usd,
        ),
    }
    if metric_name in ops_map:
        b_val, c_val = ops_map[metric_name]
        if b_val is not None and c_val is not None:
            abs_d = c_val - b_val
            rel_d = (abs_d / b_val) if abs(b_val) > 1e-12 else None
            return b_val, c_val, abs_d, rel_d
        return b_val, c_val, None, None

    return None, None, None, None


def _evaluate_metric_rule(
    metric_name: str,
    rule: MetricThresholdRule,
    report: ComparisonReport,
) -> list[PolicyViolation]:
    violations: list[PolicyViolation] = []
    b_val, c_val, abs_d, rel_d = _lookup_metric_pair(report, metric_name)

    if c_val is None:
        if rule.missing_policy == "ignore":
            return []
        sev: Literal["fail", "inconclusive"] = (
            "fail" if rule.missing_policy == "fail" else "inconclusive"
        )
        violations.append(
            PolicyViolation(
                rule=f"metrics.{metric_name}.missing",
                severity=sev,
                metric_name=metric_name,
                message=f"Required metric '{metric_name}' is missing from evaluation results.",
            )
        )
        return violations

    if rule.min_value is not None and c_val < rule.min_value:
        violations.append(
            PolicyViolation(
                rule=f"metrics.{metric_name}.min_value",
                severity="fail",
                metric_name=metric_name,
                baseline_value=b_val,
                candidate_value=c_val,
                threshold=rule.min_value,
                message=(
                    f"Metric '{metric_name}' candidate value {c_val:.4f} is below "
                    f"minimum floor {rule.min_value:.4f}."
                ),
            )
        )

    if rule.max_value is not None and c_val > rule.max_value:
        violations.append(
            PolicyViolation(
                rule=f"metrics.{metric_name}.max_value",
                severity="fail",
                metric_name=metric_name,
                baseline_value=b_val,
                candidate_value=c_val,
                threshold=rule.max_value,
                message=(
                    f"Metric '{metric_name}' candidate value {c_val:.4f} exceeds "
                    f"maximum ceiling {rule.max_value:.4f}."
                ),
            )
        )

    if abs_d is None:
        return violations

    if rule.direction == "higher":
        drop = -abs_d
        if rule.max_absolute_drop is not None and drop > rule.max_absolute_drop + 1e-12:
            violations.append(
                PolicyViolation(
                    rule=f"metrics.{metric_name}.max_absolute_drop",
                    severity="fail",
                    metric_name=metric_name,
                    baseline_value=b_val,
                    candidate_value=c_val,
                    threshold=rule.max_absolute_drop,
                    message=(
                        f"Metric '{metric_name}' dropped by {drop:.4f} "
                        f"(max_absolute_drop={rule.max_absolute_drop:.4f})."
                    ),
                )
            )
        if (
            rule.max_relative_drop is not None
            and rel_d is not None
            and (-rel_d) > rule.max_relative_drop + 1e-12
        ):
            violations.append(
                PolicyViolation(
                    rule=f"metrics.{metric_name}.max_relative_drop",
                    severity="fail",
                    metric_name=metric_name,
                    baseline_value=b_val,
                    candidate_value=c_val,
                    threshold=rule.max_relative_drop,
                    message=(
                        f"Metric '{metric_name}' dropped relatively by {-rel_d:.2%} "
                        f"(max_relative_drop={rule.max_relative_drop:.2%})."
                    ),
                )
            )
    else:
        increase = abs_d
        if rule.max_absolute_increase is not None and increase > rule.max_absolute_increase + 1e-12:
            violations.append(
                PolicyViolation(
                    rule=f"metrics.{metric_name}.max_absolute_increase",
                    severity="fail",
                    metric_name=metric_name,
                    baseline_value=b_val,
                    candidate_value=c_val,
                    threshold=rule.max_absolute_increase,
                    message=(
                        f"Metric '{metric_name}' increased by {increase:.4f} "
                        f"(max_absolute_increase={rule.max_absolute_increase:.4f})."
                    ),
                )
            )
        if (
            rule.max_relative_increase is not None
            and rel_d is not None
            and rel_d > rule.max_relative_increase + 1e-12
        ):
            violations.append(
                PolicyViolation(
                    rule=f"metrics.{metric_name}.max_relative_increase",
                    severity="fail",
                    metric_name=metric_name,
                    baseline_value=b_val,
                    candidate_value=c_val,
                    threshold=rule.max_relative_increase,
                    message=(
                        f"Metric '{metric_name}' increased relatively by {rel_d:.2%} "
                        f"(max_relative_increase={rule.max_relative_increase:.2%})."
                    ),
                )
            )

    return violations


def evaluate_quality_gate(
    report: ComparisonReport,
    policy: RegressionPolicy,
) -> GateEvaluationResult:
    """Evaluate a ComparisonReport against a RegressionPolicy."""
    violations: list[PolicyViolation] = []

    # 1. Compatibility checks
    if not report.compatibility.compatible:
        for reason in report.compatibility.incompatibilities:
            violations.append(
                PolicyViolation(
                    rule="comparison.compatibility",
                    severity="inconclusive",
                    message=f"Incompatible comparison: {reason}",
                )
            )

    # 2. Coverage floor
    if report.case_coverage + 1e-12 < policy.comparison.minimum_case_coverage:
        violations.append(
            PolicyViolation(
                rule="comparison.minimum_case_coverage",
                severity="inconclusive",
                candidate_value=report.case_coverage,
                threshold=policy.comparison.minimum_case_coverage,
                message=(
                    f"Evaluated case coverage {report.case_coverage:.2%} is below required "
                    f"minimum {policy.comparison.minimum_case_coverage:.2%}."
                ),
            )
        )

    # 3. System failure rate check
    cand_fail_rate = report.candidate_operational.request_failure_rate
    if cand_fail_rate > policy.gate.max_system_error_rate + 1e-12:
        violations.append(
            PolicyViolation(
                rule="gate.max_system_error_rate",
                severity="inconclusive",
                candidate_value=cand_fail_rate,
                threshold=policy.gate.max_system_error_rate,
                message=(
                    f"Candidate request failure rate {cand_fail_rate:.2%} exceeds "
                    f"allowed {policy.gate.max_system_error_rate:.2%}."
                ),
            )
        )

    # 4. Critical case protection
    critical_tags = set(policy.critical_cases.tags)
    if critical_tags and policy.critical_cases.fail_on_evidence_loss:
        for q_res in report.per_query:
            if not critical_tags.intersection(q_res.tags):
                continue
            if q_res.status in ("missing_baseline", "missing_candidate", "incomparable"):
                violations.append(
                    PolicyViolation(
                        rule="critical_cases.missing_or_incomparable",
                        severity="inconclusive",
                        query_id=q_res.query_id,
                        message=(f"Critical query '{q_res.query_id}' has status '{q_res.status}'."),
                    )
                )
                continue
            if q_res.alignment is not None and q_res.alignment.coverage_delta is not None:
                drop = -q_res.alignment.coverage_delta
                if drop > policy.critical_cases.max_coverage_drop + 1e-12:
                    violations.append(
                        PolicyViolation(
                            rule="critical_cases.fail_on_evidence_loss",
                            severity="fail",
                            metric_name="evidence_coverage",
                            query_id=q_res.query_id,
                            baseline_value=q_res.alignment.baseline_expected_coverage,
                            candidate_value=q_res.alignment.candidate_expected_coverage,
                            threshold=policy.critical_cases.max_coverage_drop,
                            message=(
                                f"Critical query '{q_res.query_id}' lost {drop:.2f} expected "
                                "evidence coverage."
                            ),
                        )
                    )
            elif any(f.category == "expected_source_document_missing" for f in q_res.findings):
                violations.append(
                    PolicyViolation(
                        rule="critical_cases.fail_on_evidence_loss",
                        severity="fail",
                        query_id=q_res.query_id,
                        message=(
                            f"Critical query '{q_res.query_id}' lost an expected source document."
                        ),
                    )
                )

    # 5. Metric threshold checks
    checked_metrics: list[str] = []
    for metric_name, rule in policy.metrics.items():
        checked_metrics.append(metric_name)
        violations.extend(_evaluate_metric_rule(metric_name, rule, report))

    has_fail = any(v.severity == "fail" for v in violations)
    has_inconclusive = any(v.severity == "inconclusive" for v in violations)

    if has_fail:
        verdict: GateVerdict = "FAIL"
        exit_code = EXIT_FAIL
        passed = False
        summary = f"Quality gate FAILED with {len(violations)} policy violation(s)."
    elif has_inconclusive:
        verdict = "INCONCLUSIVE"
        exit_code = EXIT_INCONCLUSIVE if policy.gate.fail_on_inconclusive else EXIT_PASS
        passed = not policy.gate.fail_on_inconclusive
        summary = f"Quality gate INCONCLUSIVE with {len(violations)} issue(s)."
    else:
        verdict = "PASS"
        exit_code = EXIT_PASS
        passed = True
        summary = "Quality gate PASSED all configured policy thresholds."

    return GateEvaluationResult(
        verdict=verdict,
        exit_code=exit_code,
        passed=passed,
        violations=violations,
        checked_metrics=checked_metrics,
        case_coverage=report.case_coverage,
        summary=summary,
    )
