"""Unit tests for HTML, Markdown, JSON, and terminal reporters + XSS/redaction."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from rich.console import Console

from retrivellum.comparison import compare_runs
from retrivellum.policies import RegressionPolicy, evaluate_quality_gate
from retrivellum.reporters import (
    render_comparison_terminal,
    render_html_report,
    render_json_report,
    render_markdown_report,
    render_query_explanation_terminal,
    write_html_report,
    write_json_report,
    write_markdown_report,
)
from retrivellum.schemas import (
    EvaluationCase,
    EvidenceSpan,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
)


@pytest.mark.unit
def test_html_report_escapes_xss_redacts_secrets_and_is_offline(tmp_path: Path) -> None:
    cases = [
        EvaluationCase(
            query_id="q1",
            question="Leak test <script>alert('xss')</script> alice@example.com?",
            relevant_document_ids=["d1"],
            expected_evidence=[EvidenceSpan(document_id="d1", start_offset=0, end_offset=10)],
        )
    ]
    base = RunTrace(
        run_id="base",
        dataset_hash="sha256:d",
        queries=[
            QueryTrace(
                query_id="q1",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b1",
                        document_id="d1",
                        start_offset=0,
                        end_offset=10,
                        retrieval_rank=1,
                        content_preview="sk-secretkey1234567890",
                    )
                ],
            )
        ],
    )
    cand = RunTrace(
        run_id="cand",
        dataset_hash="sha256:d",
        queries=[
            QueryTrace(
                query_id="q1",
                retrieved_candidates=[],
                generated_response="<img src=x onerror=alert(1)> sk-anothersecret123456",
            )
        ],
    )
    report = compare_runs(base, cand, cases)
    gate = evaluate_quality_gate(report, RegressionPolicy())

    html = render_html_report(report, gate)
    assert "<script>alert('xss')</script>" not in html
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in html
    assert "alice@example.com" not in html
    assert "[REDACTED:EMAIL]" in html
    # Zero external script/link CDN tags
    assert not re.search(r"<(script|link)\b[^>]*(src|href)\s*=\s*['\"]https?://", html, re.I)

    out_html = write_html_report(tmp_path / "report.html", report, gate)
    assert out_html.exists()


@pytest.mark.unit
def test_markdown_json_and_terminal_reporters(tmp_path: Path) -> None:
    cases = [EvaluationCase(query_id="q1", question="Q1?", relevant_document_ids=["d1"])]
    base = RunTrace(
        run_id="base",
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
        run_id="cand",
        dataset_hash="sha256:d",
        queries=[QueryTrace(query_id="q1", retrieved_candidates=[])],
    )
    report = compare_runs(base, cand, cases)
    gate = evaluate_quality_gate(report, RegressionPolicy())

    md = render_markdown_report(report, gate)
    assert "# Retrivellum Regression Report" in md
    assert "| `recall_at_5` |" in md

    js = render_json_report(report, gate)
    parsed = json.loads(js)
    assert parsed["comparison"]["baseline_manifest"]["run_id"] == "base"
    assert parsed["gate"]["verdict"] in {"PASS", "FAIL", "INCONCLUSIVE"}

    write_markdown_report(tmp_path / "report.md", report, gate)
    write_json_report(tmp_path / "report.json", report, gate)
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "report.json").exists()

    buf_console = Console(record=True, width=120)
    render_comparison_terminal(report, gate, console=buf_console)
    render_query_explanation_terminal(report.per_query[0], console=buf_console)
    rendered_text = buf_console.export_text()
    assert "Retrivellum" in rendered_text
    assert "q1" in rendered_text
