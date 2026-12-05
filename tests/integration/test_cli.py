"""Integration tests for all Retrivellum CLI commands and exit codes."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from retrivellum.cli import app

runner = CliRunner()


@pytest.mark.integration
def test_cli_init_dataset_validate_run_import_compare_explain_report_gate(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ds_path = repo_root / "datasets" / "synthetic" / "dataset.jsonl"
    corpus_path = repo_root / "datasets" / "synthetic" / "corpus.jsonl"

    # 1. init
    res_init = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert res_init.exit_code == 0
    policy_path = tmp_path / "retrivellum.yaml"
    assert policy_path.exists()

    # init again without --force -> exit code 3
    res_init_dup = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert res_init_dup.exit_code == 3

    # 2. dataset validate
    res_val = runner.invoke(
        app, ["dataset", "validate", str(ds_path), "--corpus", str(corpus_path), "--json"]
    )
    assert res_val.exit_code == 0
    val_json = json.loads(res_val.stdout)
    assert val_json["valid"] is True
    assert val_json["manifest"]["case_count"] == 32

    # 3. run baseline and candidate configs
    base_out = tmp_path / "baseline.json"
    cand_out = tmp_path / "candidate.json"
    res_base = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(repo_root / "examples" / "baseline" / "config.yaml"),
            "--output",
            str(base_out),
        ],
    )
    assert res_base.exit_code == 0
    assert base_out.exists()

    res_cand = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(repo_root / "examples" / "candidate" / "config.yaml"),
            "--output",
            str(cand_out),
        ],
    )
    assert res_cand.exit_code == 0
    assert cand_out.exists()

    # 4. import
    imported_out = tmp_path / "imported.json"
    res_imp = runner.invoke(
        app, ["import", str(base_out), "--output", str(imported_out), "--run-id", "base-copy"]
    )
    assert res_imp.exit_code == 0
    assert imported_out.exists()

    # 5. compare
    comp_out = tmp_path / "comparison.json"
    res_cmp = runner.invoke(
        app,
        [
            "compare",
            str(base_out),
            str(cand_out),
            "--dataset",
            str(ds_path),
            "--output",
            str(comp_out),
            "--json",
        ],
    )
    assert res_cmp.exit_code == 0
    cmp_payload = json.loads(res_cmp.stdout)
    assert cmp_payload["comparison"]["total_cases"] == 32

    # 6. explain
    res_exp = runner.invoke(app, ["explain", "--query", "q001", "--comparison", str(comp_out)])
    assert res_exp.exit_code == 0
    assert "q001" in res_exp.stdout

    # 7. report (html, markdown, json)
    html_out = tmp_path / "report.html"
    res_html = runner.invoke(
        app,
        [
            "report",
            "--comparison",
            str(comp_out),
            "--policy",
            str(policy_path),
            "--format",
            "html",
            "--output",
            str(html_out),
        ],
    )
    assert res_html.exit_code == 0
    assert "Retrivellum Regression Report" in html_out.read_text(encoding="utf-8")

    md_out = tmp_path / "report.md"
    res_md = runner.invoke(
        app,
        [
            "report",
            "--comparison",
            str(comp_out),
            "--format",
            "markdown",
            "--output",
            str(md_out),
        ],
    )
    assert res_md.exit_code == 0
    assert "# Retrivellum Regression Report" in md_out.read_text(encoding="utf-8")

    # 8. gate: baseline vs baseline -> PASS (0); baseline vs degraded candidate -> FAIL (1)
    res_gate_pass = runner.invoke(
        app,
        [
            "gate",
            "--policy",
            str(policy_path),
            str(base_out),
            str(base_out),
            "--dataset",
            str(ds_path),
        ],
    )
    # Typer gate command uses options --baseline / --candidate
    assert res_gate_pass.exit_code != 0  # missing --baseline/--candidate flags gives exit 2 (Typer)

    res_gate_ok = runner.invoke(
        app,
        [
            "gate",
            "--policy",
            str(policy_path),
            "--baseline",
            str(base_out),
            "--candidate",
            str(base_out),
            "--dataset",
            str(ds_path),
        ],
    )
    assert res_gate_ok.exit_code == 0

    res_gate_fail = runner.invoke(
        app,
        [
            "gate",
            "--policy",
            str(policy_path),
            "--comparison",
            str(comp_out),
            "--json",
        ],
    )
    assert res_gate_fail.exit_code == 1
    gate_json = json.loads(res_gate_fail.stdout)
    assert gate_json["gate"]["verdict"] == "FAIL"


@pytest.mark.integration
def test_cli_demo_and_history_work_offline_in_isolated_dir(tmp_path: Path) -> None:
    res_demo = runner.invoke(app, ["demo", "--output-dir", str(tmp_path)])
    assert res_demo.exit_code == 0
    assert (tmp_path / "retrivellum-demo-report.html").exists()
    assert (tmp_path / "baseline.json").exists()
    assert (tmp_path / "candidate.json").exists()
    assert (tmp_path / "comparison.json").exists()

    # History missing DB -> graceful exit 0
    missing_db = tmp_path / "nonexistent.db"
    res_hist_empty = runner.invoke(app, ["history", "--db", str(missing_db), "--json"])
    assert res_hist_empty.exit_code == 0
    assert json.loads(res_hist_empty.stdout) == []

    # History populated DB -> renders rows
    db_file = tmp_path / "history.db"
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute(
            "CREATE TABLE comparisons ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT, baseline_run_id TEXT, candidate_run_id TEXT, "
            "verdict TEXT, case_coverage REAL)"
        )
        conn.execute(
            "INSERT INTO comparisons "
            "(created_at, baseline_run_id, candidate_run_id, verdict, case_coverage) "
            "VALUES ('2026-12-05T15:00:00Z', 'b1', 'c1', 'FAIL', 1.0)"
        )
        conn.commit()
    res_hist = runner.invoke(app, ["history", "--db", str(db_file), "--json"])
    assert res_hist.exit_code == 0
    rows = json.loads(res_hist.stdout)
    assert len(rows) == 1
    assert rows[0]["verdict"] == "FAIL"
