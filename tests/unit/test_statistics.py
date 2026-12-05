"""Unit tests for paired statistical comparison and bootstrap confidence intervals."""

from __future__ import annotations

import pytest

from retrivellum.evaluation import bootstrap_delta_ci, compute_paired_stats


@pytest.mark.unit
def test_bootstrap_ci_deterministic_and_edge_cases() -> None:
    low, high, note = bootstrap_delta_ci([1.0], [0.5])
    assert low is None
    assert high is None
    assert note is not None

    low_z, high_z, note_z = bootstrap_delta_ci([1.0, 1.0, 1.0], [0.8, 0.8, 0.8])
    assert low_z == pytest.approx(-0.2)
    assert high_z == pytest.approx(-0.2)
    assert note_z == "Zero variance across paired deltas"

    b = [1.0, 1.0, 0.8, 0.9, 1.0, 0.7]
    c = [0.6, 0.8, 0.5, 0.9, 0.4, 0.5]
    ci1 = bootstrap_delta_ci(b, c, seed=42)
    ci2 = bootstrap_delta_ci(b, c, seed=42)
    assert ci1 == ci2
    assert ci1[0] is not None and ci1[1] is not None
    assert ci1[0] < ci1[1] < 0.0


@pytest.mark.unit
def test_compute_paired_stats_higher_and_lower_directions() -> None:
    stats = compute_paired_stats([0.8, 0.5, 0.9], [0.6, 0.7, 0.9], higher_is_better=True)
    assert stats.improved_count == 1
    assert stats.regressed_count == 1
    assert stats.unchanged_count == 1
    assert stats.mean_delta == pytest.approx(0.0)

    lat_stats = compute_paired_stats([100.0, 200.0], [80.0, 250.0], higher_is_better=False)
    assert lat_stats.improved_count == 1
    assert lat_stats.regressed_count == 1
