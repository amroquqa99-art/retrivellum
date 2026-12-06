"""SQLite evaluation history and run registry using parameterized queries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retrivellum.comparison.engine import ComparisonReport
from retrivellum.policies.evaluator import GateEvaluationResult
from retrivellum.schemas.comparison import RunManifest

SCHEMA_VERSION = 1


class HistoryStore:
    """Zero-server SQLite store for run manifests, comparison summaries, and gate verdicts."""

    def __init__(self, db_path: Path = Path(".retrivellum/history.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    dataset_id TEXT,
                    dataset_hash TEXT,
                    corpus_hash TEXT,
                    pipeline_config_hash TEXT NOT NULL,
                    query_count INTEGER NOT NULL,
                    error_count INTEGER NOT NULL,
                    manifest_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    baseline_run_id TEXT NOT NULL,
                    candidate_run_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    case_coverage REAL NOT NULL,
                    regressed_count INTEGER NOT NULL DEFAULT 0,
                    improved_count INTEGER NOT NULL DEFAULT 0,
                    aggregate_deltas_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(comparisons)").fetchall()
            }
            if "regressed_count" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comparisons ADD COLUMN regressed_count INTEGER NOT NULL DEFAULT 0"
                )
            if "improved_count" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comparisons ADD COLUMN improved_count INTEGER NOT NULL DEFAULT 0"
                )
            if "aggregate_deltas_json" not in existing_cols:
                conn.execute(
                    "ALTER TABLE comparisons "
                    "ADD COLUMN aggregate_deltas_json TEXT NOT NULL DEFAULT '{}'"
                )
            existing = conn.execute(
                "SELECT version FROM schema_migrations WHERE version = ?",
                (SCHEMA_VERSION,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, datetime.now(UTC).isoformat()),
                )
            conn.commit()

    def record_run(self, manifest: RunManifest) -> int:
        """Persist a RunManifest and return its inserted row ID."""
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (
                    created_at, run_id, dataset_id, dataset_hash, corpus_hash,
                    pipeline_config_hash, query_count, error_count, manifest_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    manifest.run_id,
                    manifest.dataset_id,
                    manifest.dataset_hash,
                    manifest.corpus_hash,
                    manifest.pipeline_config_hash,
                    manifest.query_count,
                    manifest.error_count,
                    manifest.model_dump_json(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def record_comparison(
        self,
        report: ComparisonReport,
        gate_result: GateEvaluationResult | None = None,
    ) -> int:
        """Persist baseline/candidate manifests and comparison/gate summary."""
        self.record_run(report.baseline_manifest)
        self.record_run(report.candidate_manifest)

        now = datetime.now(UTC).isoformat()
        verdict = gate_result.verdict if gate_result is not None else "COMPARISON"
        deltas_json = json.dumps(
            {k: v.model_dump(mode="json") for k, v in report.aggregate_deltas.items()},
            sort_keys=True,
        )
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO comparisons (
                    created_at, baseline_run_id, candidate_run_id, verdict,
                    case_coverage, regressed_count, improved_count, aggregate_deltas_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    report.baseline_manifest.run_id,
                    report.candidate_manifest.run_id,
                    verdict,
                    report.case_coverage,
                    report.status_counts.get("regressed", 0),
                    report.status_counts.get("improved", 0),
                    deltas_json,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def list_comparisons(
        self,
        *,
        limit: int = 20,
        verdict: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query recent comparison records safely with optional verdict filtering."""
        with closing(self._connect()) as conn:
            if verdict is not None:
                rows = conn.execute(
                    """
                    SELECT id, created_at, baseline_run_id, candidate_run_id,
                           verdict, case_coverage, regressed_count, improved_count
                    FROM comparisons
                    WHERE verdict = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (verdict, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, created_at, baseline_run_id, candidate_run_id,
                           verdict, case_coverage, regressed_count, improved_count
                    FROM comparisons
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(row) for row in rows]

    def list_runs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Query recent recorded runs."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, run_id, dataset_id, pipeline_config_hash,
                       query_count, error_count
                FROM runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]
