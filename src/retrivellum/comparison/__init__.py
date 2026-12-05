"""Baseline vs. candidate comparison, ranking analysis, and regression diagnostics."""

from retrivellum.comparison.diagnostics import (
    DiagnosticCategory,
    DiagnosticFinding,
    SeverityLevel,
    diagnose_comparison,
    diagnose_query_regression,
)
from retrivellum.comparison.engine import (
    ComparisonOptions,
    ComparisonReport,
    QueryComparisonResult,
    check_comparison_compatibility,
    compare_runs,
    diff_pipeline_configs,
)
from retrivellum.comparison.ranking import (
    DocumentRankTransition,
    QueryRankingDiff,
    compare_query_rankings,
)

__all__ = [
    "ComparisonOptions",
    "ComparisonReport",
    "DiagnosticCategory",
    "DiagnosticFinding",
    "DocumentRankTransition",
    "QueryComparisonResult",
    "QueryRankingDiff",
    "SeverityLevel",
    "check_comparison_compatibility",
    "compare_query_rankings",
    "compare_runs",
    "diagnose_comparison",
    "diagnose_query_regression",
    "diff_pipeline_configs",
]
