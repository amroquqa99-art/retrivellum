"""JSON and JSONL trace ingestion for baseline and candidate RAG runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from retrivellum.schemas.trace import PipelineProvenance, QueryTrace, RunTrace
from retrivellum.security.guards import enforce_file_size_limit, ensure_safe_path


class TraceLoadError(ValueError):
    """Raised when a trace file is malformed or incompatible with RunTrace."""


def load_run_trace(
    path: Path,
    *,
    run_id: str | None = None,
    pipeline: PipelineProvenance | None = None,
    base_dir: Path | None = None,
    max_bytes: int | None = None,
) -> RunTrace:
    """Load a RunTrace from a `.json` bundle or `.jsonl` trace file.

    Supported JSONL layouts:
    1. A single JSONL line containing a complete `RunTrace` (`queries` present).
    2. An optional header row (`{"type": "run_header", ...}` or `{"run_id": ...}` without
       `query_id`) followed by `QueryTrace` rows.
    3. Pure `QueryTrace` JSONL rows (synthesizes a `RunTrace` using `run_id` or file stem).
    """
    safe_path = ensure_safe_path(path, base_dir=base_dir)
    enforce_file_size_limit(safe_path, max_bytes=max_bytes)

    raw_text = safe_path.read_text(encoding="utf-8")
    stripped_text = raw_text.strip()
    if not stripped_text:
        msg = f"Trace file is empty: {safe_path}"
        raise TraceLoadError(msg)

    # Single JSON object (typical for `.json` or single-object files)
    if safe_path.suffix.lower() == ".json":
        try:
            trace = RunTrace.model_validate_json(stripped_text)
        except ValidationError as exc:
            msg = f"Invalid RunTrace JSON in {safe_path}: {exc}"
            raise TraceLoadError(msg) from exc
        if run_id is not None and trace.run_id != run_id:
            trace = trace.model_copy(update={"run_id": run_id})
        return trace

    header: dict[str, Any] = {}
    queries: list[QueryTrace] = []
    lines = [
        (idx, line.strip())
        for idx, line in enumerate(raw_text.splitlines(), start=1)
        if line.strip()
    ]

    if len(lines) == 1:
        line_no, payload = lines[0]
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError as exc:
            msg = f"Malformed JSON in {safe_path}:{line_no}: {exc.msg}"
            raise TraceLoadError(msg) from exc
        if isinstance(obj, dict) and "queries" in obj:
            try:
                return RunTrace.model_validate(obj)
            except ValidationError as exc:
                msg = f"Invalid RunTrace in {safe_path}:{line_no}: {exc}"
                raise TraceLoadError(msg) from exc

    for line_no, payload in lines:
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError as exc:
            msg = f"Malformed JSON in {safe_path}:{line_no}: {exc.msg}"
            raise TraceLoadError(msg) from exc
        if not isinstance(obj, dict):
            msg = f"Expected JSON object at {safe_path}:{line_no}"
            raise TraceLoadError(msg)

        if line_no == lines[0][0] and (
            obj.get("type") == "run_header" or ("run_id" in obj and "query_id" not in obj)
        ):
            header = {k: v for k, v in obj.items() if k != "type"}
            continue

        try:
            queries.append(QueryTrace.model_validate(obj))
        except ValidationError as exc:
            msg = f"Invalid QueryTrace at {safe_path}:{line_no}: {exc}"
            raise TraceLoadError(msg) from exc

    if run_id is not None:
        header["run_id"] = run_id
    elif "run_id" not in header:
        header["run_id"] = safe_path.stem

    if pipeline is not None and "pipeline" not in header:
        header["pipeline"] = pipeline.model_dump(mode="json")

    header["queries"] = [q.model_dump(mode="json") for q in queries]

    try:
        return RunTrace.model_validate(header)
    except ValidationError as exc:
        msg = f"Invalid RunTrace assembled from {safe_path}: {exc}"
        raise TraceLoadError(msg) from exc


def save_run_trace(trace: RunTrace, path: Path) -> Path:
    """Persist a RunTrace deterministically as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = trace.model_dump_json(indent=2) + "\n"
    path.write_text(payload, encoding="utf-8")
    return path
