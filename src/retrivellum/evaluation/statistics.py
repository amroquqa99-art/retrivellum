"""Paired statistical comparisons and deterministic bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class PairedComparisonStats(BaseModel):
    """Paired statistical summary for a single metric across shared queries."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int
    mean_baseline: float
    mean_candidate: float
    mean_delta: float
    improved_count: int
    regressed_count: int
    unchanged_count: int
    ci_lower: float | None = None
    ci_upper: float | None = None
    confidence_level: float = 0.95
    note: str | None = None


def bootstrap_delta_ci(
    baseline_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float | None, float | None, str | None]:
    """Compute a deterministic paired percentile bootstrap CI on (candidate - baseline)."""
    if len(baseline_values) != len(candidate_values):
        msg = "baseline_values and candidate_values must have equal length for paired bootstrap"
        raise ValueError(msg)
    n = len(baseline_values)
    if n < 2:
        return None, None, "Insufficient paired samples (n < 2) for bootstrap confidence interval"
    if not (0.0 < confidence < 1.0):
        msg = f"confidence must be in (0, 1), got {confidence}"
        raise ValueError(msg)

    deltas = np.asarray(candidate_values, dtype=float) - np.asarray(baseline_values, dtype=float)
    if np.all(deltas == deltas[0]):
        val = float(deltas[0])
        return val, val, "Zero variance across paired deltas"

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    resample_means = deltas[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower = float(np.quantile(resample_means, alpha))
    upper = float(np.quantile(resample_means, 1.0 - alpha))
    return lower, upper, None


def compute_paired_stats(
    baseline_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    tolerance: float = 1e-12,
) -> PairedComparisonStats:
    """Compute paired comparison statistics and optional bootstrap CI."""
    if len(baseline_values) != len(candidate_values):
        msg = "baseline_values and candidate_values must have equal length"
        raise ValueError(msg)
    if not baseline_values:
        msg = "Cannot compute paired stats on empty sample sequence"
        raise ValueError(msg)

    base_arr = np.asarray(baseline_values, dtype=float)
    cand_arr = np.asarray(candidate_values, dtype=float)
    deltas = cand_arr - base_arr

    improved = 0
    regressed = 0
    unchanged = 0
    for delta in deltas:
        if abs(float(delta)) <= tolerance:
            unchanged += 1
        elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
            improved += 1
        else:
            regressed += 1

    ci_low, ci_high, note = bootstrap_delta_ci(
        baseline_values,
        candidate_values,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )

    return PairedComparisonStats(
        sample_count=len(baseline_values),
        mean_baseline=float(base_arr.mean()),
        mean_candidate=float(cand_arr.mean()),
        mean_delta=float(deltas.mean()),
        improved_count=improved,
        regressed_count=regressed,
        unchanged_count=unchanged,
        ci_lower=ci_low,
        ci_upper=ci_high,
        confidence_level=confidence,
        note=note,
    )
