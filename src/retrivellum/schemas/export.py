"""JSON Schema export utilities for Retrivellum's portable dataset and trace contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from retrivellum.schemas.comparison import ComparisonCompatibility, MetricDelta, RunManifest
from retrivellum.schemas.dataset import DatasetManifest, EvaluationCase
from retrivellum.schemas.trace import RunTrace

SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "evaluation_case": EvaluationCase,
    "dataset_manifest": DatasetManifest,
    "run_trace": RunTrace,
    "run_manifest": RunManifest,
    "comparison_compatibility": ComparisonCompatibility,
    "metric_delta": MetricDelta,
}


def export_json_schema(model_name: str) -> dict[str, Any]:
    """Return the JSON Schema dictionary for a registered Retrivellum schema."""
    if model_name not in SCHEMA_MODELS:
        valid = ", ".join(sorted(SCHEMA_MODELS))
        msg = f"Unknown schema '{model_name}'. Available schemas: {valid}"
        raise KeyError(msg)
    return SCHEMA_MODELS[model_name].model_json_schema()


def export_all_json_schemas(output_dir: Path) -> list[Path]:
    """Write all registered JSON Schemas deterministically to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in sorted(SCHEMA_MODELS):
        schema_path = output_dir / f"{name}.schema.json"
        schema_payload = json.dumps(export_json_schema(name), indent=2, sort_keys=True) + "\n"
        schema_path.write_text(schema_payload, encoding="utf-8")
        written.append(schema_path)
    return written
