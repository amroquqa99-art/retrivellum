"""Unit tests for SQLite evaluation history persistence and parameterized queries."""

from __future__ import annotations

from pathlib import Path

import pytest

from retrivellum.comparison import compare_runs
from retrivellum.policies import RegressionPolicy, evaluate_quality_gate
from retrivellum.schemas import EvaluationCase, QueryTrace, RetrievedCandidate, RunTrace
from retrivellum.storage import SCHEMA_VERSION, HistoryStore


@pytest.mark.unit
def test_history_store_records_queries_filters_and_prevents_sql_injection(
    tmp_path: Path,
) -> None:
    db = tmp_path / "history.db"
    store = HistoryStore(db)
    assert SCHEMA_VERSION == 1

    cases = [
        EvaluationCase(
            query_id="q1",
            question="Q1?",
            relevant_document_ids=["d1"],
            tags=["critical"],
        )
    ]
    base = RunTrace(
        run_id="base-1",
        dataset_hash="sha256:d",
        queries=[
            QueryTrace(
                query_id="q1",
                retrieved_candidates=[
                    RetrievedCandidate(chunk_id="b1", document_id="d1", retrieval_rank=1)
                ],
            )
        ],
    )
    cand = RunTrace(
        run_id="cand'; DROP TABLE comparisons; --",
        dataset_hash="sha256:d",
        queries=[QueryTrace(query_id="q1", retrieved_candidates=[])],
    )
    report = compare_runs(base, cand, cases)
    gate = evaluate_quality_gate(report, RegressionPolicy())

    row_id = store.record_comparison(report, gate)
    assert row_id >= 1

    all_rows = store.list_comparisons()
    assert len(all_rows) == 1
    assert all_rows[0]["candidate_run_id"] == "cand'; DROP TABLE comparisons; --"
    assert all_rows[0]["verdict"] == gate.verdict

    filtered_none = store.list_comparisons(verdict="PASS")
    assert filtered_none == []

    filtered_match = store.list_comparisons(verdict=gate.verdict)
    assert len(filtered_match) == 1

    runs = store.list_runs()
    assert len(runs) == 2
