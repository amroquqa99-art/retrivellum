"""Operational metrics for latency, token consumption, cost, and error rates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from retrivellum.schemas.trace import QueryTrace


class OperationalSummary(BaseModel):
    """Aggregate operational metrics across a RunTrace."""

    model_config = ConfigDict(extra="forbid")

    query_count: int
    failure_count: int
    request_failure_rate: float
    retrieval_latency_p50_ms: float | None = None
    retrieval_latency_p95_ms: float | None = None
    rerank_latency_p50_ms: float | None = None
    rerank_latency_p95_ms: float | None = None
    generation_latency_p50_ms: float | None = None
    generation_latency_p95_ms: float | None = None
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_estimated_cost_usd: float = 0.0


def _percentile_ms(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), pct))


def compute_operational_metrics(traces: Sequence[QueryTrace]) -> OperationalSummary:
    """Compute latency percentiles, token totals, estimated costs, and failure rates."""
    if not traces:
        return OperationalSummary(
            query_count=0,
            failure_count=0,
            request_failure_rate=0.0,
        )

    retrieval_ms: list[float] = []
    rerank_ms: list[float] = []
    generation_ms: list[float] = []
    total_ms: list[float] = []

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_cost = 0.0
    failures = 0

    for trace in traces:
        if trace.errors:
            failures += 1
        dur = trace.stage_durations
        if dur.retrieval_ms is not None:
            retrieval_ms.append(dur.retrieval_ms)
        if dur.rerank_ms is not None:
            rerank_ms.append(dur.rerank_ms)
        if dur.generation_ms is not None:
            generation_ms.append(dur.generation_ms)
        if dur.total_ms is not None:
            total_ms.append(dur.total_ms)
        elif any(v is not None for v in (dur.retrieval_ms, dur.rerank_ms, dur.generation_ms)):
            inferred = (
                (dur.retrieval_ms or 0.0) + (dur.rerank_ms or 0.0) + (dur.generation_ms or 0.0)
            )
            total_ms.append(inferred)

        if trace.token_usage.prompt_tokens is not None:
            prompt_tokens += trace.token_usage.prompt_tokens
        if trace.token_usage.completion_tokens is not None:
            completion_tokens += trace.token_usage.completion_tokens
        if trace.token_usage.total_tokens is not None:
            total_tokens += trace.token_usage.total_tokens
        if trace.cost_estimate.estimated_cost_usd is not None:
            total_cost += trace.cost_estimate.estimated_cost_usd

    return OperationalSummary(
        query_count=len(traces),
        failure_count=failures,
        request_failure_rate=failures / len(traces),
        retrieval_latency_p50_ms=_percentile_ms(retrieval_ms, 50.0),
        retrieval_latency_p95_ms=_percentile_ms(retrieval_ms, 95.0),
        rerank_latency_p50_ms=_percentile_ms(rerank_ms, 50.0),
        rerank_latency_p95_ms=_percentile_ms(rerank_ms, 95.0),
        generation_latency_p50_ms=_percentile_ms(generation_ms, 50.0),
        generation_latency_p95_ms=_percentile_ms(generation_ms, 95.0),
        p50_latency_ms=_percentile_ms(total_ms, 50.0),
        p95_latency_ms=_percentile_ms(total_ms, 95.0),
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        total_estimated_cost_usd=round(total_cost, 8),
    )
