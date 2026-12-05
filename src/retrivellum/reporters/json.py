"""Machine-readable JSON report serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from retrivellum.comparison.engine import ComparisonReport
from retrivellum.policies.evaluator import GateEvaluationResult


def render_json_report(
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
) -> str:
    """Serialize a ComparisonReport (and optional GateEvaluationResult) as JSON."""
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "comparison": report.model_dump(mode="json"),
    }
    if gate_result is not None:
        payload["gate"] = gate_result.model_dump(mode="json")
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def write_json_report(
    output_path: Path,
    report: ComparisonReport,
    gate_result: GateEvaluationResult | None = None,
) -> Path:
    """Write JSON report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_json_report(report, gate_result), encoding="utf-8")
    return output_path
