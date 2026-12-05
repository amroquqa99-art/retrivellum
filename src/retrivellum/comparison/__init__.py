"""Baseline vs. candidate comparison and ranking analysis."""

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
    "DocumentRankTransition",
    "QueryComparisonResult",
    "QueryRankingDiff",
    "check_comparison_compatibility",
    "compare_query_rankings",
    "compare_runs",
    "diff_pipeline_configs",
]
