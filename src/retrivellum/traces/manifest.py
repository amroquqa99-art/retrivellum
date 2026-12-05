"""Reproducible run manifest construction from RunTrace bundles."""

from __future__ import annotations

from retrivellum.schemas.comparison import RunManifest
from retrivellum.schemas.trace import RunTrace


def build_run_manifest(trace: RunTrace) -> RunManifest:
    """Create a deterministic RunManifest summary from a RunTrace."""
    error_count = sum(1 for query in trace.queries if query.errors)
    return RunManifest(
        schema_version=trace.schema_version,
        run_id=trace.run_id,
        dataset_id=trace.dataset_id,
        dataset_version=trace.dataset_version,
        dataset_hash=trace.dataset_hash,
        corpus_id=trace.corpus_id,
        corpus_version=trace.corpus_version,
        corpus_hash=trace.corpus_hash,
        pipeline_config_hash=trace.pipeline_config_hash or "",
        git_commit_sha=trace.git_commit_sha,
        query_count=len(trace.queries),
        error_count=error_count,
        pipeline=trace.pipeline,
        missing_fields=list(trace.missing_fields),
    )
