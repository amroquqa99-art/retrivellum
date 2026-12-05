"""Regression policy schemas and quality gate evaluator."""

from retrivellum.policies.evaluator import (
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_INVALID_CONFIG,
    EXIT_OPERATIONAL_FAILURE,
    EXIT_PASS,
    GateEvaluationResult,
    GateVerdict,
    PolicyViolation,
    evaluate_quality_gate,
)
from retrivellum.policies.schema import (
    ComparisonPolicy,
    CriticalCasePolicy,
    GateBehaviorPolicy,
    MetricThresholdRule,
    PolicyLoadError,
    RegressionPolicy,
    load_policy_yaml,
)

__all__ = [
    "EXIT_FAIL",
    "EXIT_INCONCLUSIVE",
    "EXIT_INVALID_CONFIG",
    "EXIT_OPERATIONAL_FAILURE",
    "EXIT_PASS",
    "ComparisonPolicy",
    "CriticalCasePolicy",
    "GateBehaviorPolicy",
    "GateEvaluationResult",
    "GateVerdict",
    "MetricThresholdRule",
    "PolicyLoadError",
    "PolicyViolation",
    "RegressionPolicy",
    "evaluate_quality_gate",
    "load_policy_yaml",
]
