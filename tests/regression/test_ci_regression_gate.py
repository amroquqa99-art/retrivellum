"""Regression tests verifying the GitHub Actions regression gate workflow."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from retrivellum.cli import app


@pytest.mark.regression
def test_regression_workflow_yaml_is_safe_and_minimal_permissions() -> None:
    wf_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "regression.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "read"}
    assert "pull_request_target" not in wf[True] if True in wf else True
    job = wf["jobs"]["offline-regression-gate"]
    assert job["env"]["RETRIVELLUM_OFFLINE"] == "true"
    assert job["env"]["RETRIVELLUM_ALLOW_PAID_INFERENCE"] == "false"


@pytest.mark.regression
def test_ci_regression_gate_end_to_end_pass_and_intentional_fail(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    runner = CliRunner()

    base_json = tmp_path / "baseline.json"
    cand_json = tmp_path / "candidate.json"
    assert (
        runner.invoke(
            app,
            [
                "run",
                "--config",
                str(repo_root / "examples" / "baseline" / "config.yaml"),
                "--output",
                str(base_json),
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "run",
                "--config",
                str(repo_root / "examples" / "candidate" / "config.yaml"),
                "--output",
                str(cand_json),
            ],
        ).exit_code
        == 0
    )

    policy = repo_root / "retrivellum.example.yaml"
    ds = repo_root / "datasets" / "synthetic" / "dataset.jsonl"

    pass_res = runner.invoke(
        app,
        [
            "gate",
            "--policy",
            str(policy),
            "--baseline",
            str(base_json),
            "--candidate",
            str(base_json),
            "--dataset",
            str(ds),
            "--report-html",
            str(tmp_path / "pass.html"),
            "--report-md",
            str(tmp_path / "pass.md"),
        ],
    )
    assert pass_res.exit_code == 0
    assert (tmp_path / "pass.html").exists()
    assert (tmp_path / "pass.md").exists()

    fail_res = runner.invoke(
        app,
        [
            "gate",
            "--policy",
            str(policy),
            "--baseline",
            str(base_json),
            "--candidate",
            str(cand_json),
            "--dataset",
            str(ds),
            "--report-html",
            str(tmp_path / "fail.html"),
            "--report-md",
            str(tmp_path / "fail.md"),
        ],
    )
    assert fail_res.exit_code == 1
    assert "FAIL" in (tmp_path / "fail.md").read_text(encoding="utf-8")
