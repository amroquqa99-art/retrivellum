"""Unit tests for JSON and JSONL trace ingestion and run manifests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrivellum.schemas import PipelineProvenance, QueryTrace, RetrievedCandidate, RunTrace
from retrivellum.traces import TraceLoadError, build_run_manifest, load_run_trace, save_run_trace


@pytest.mark.unit
def test_load_and_save_json_run_trace(tmp_path: Path) -> None:
    trace = RunTrace(
        run_id="baseline-v1",
        dataset_id="synthetic",
        pipeline=PipelineProvenance(
            embedding_model="mock-embed",
            retrieval_strategy="bm25",
            generation_model="mock-llm",
            prompt_template_version="v1",
        ),
        queries=[
            QueryTrace(
                query_id="q001",
                question="Refund period?",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="c1",
                        document_id="refund-policy",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                        retrieval_score=1.0,
                    )
                ],
                generated_response="30 days",
            )
        ],
    )
    out = save_run_trace(trace, tmp_path / "run.json")
    loaded = load_run_trace(out)
    assert loaded.run_id == "baseline-v1"
    assert len(loaded.queries) == 1

    manifest = build_run_manifest(loaded)
    assert manifest.run_id == "baseline-v1"
    assert manifest.query_count == 1
    assert manifest.error_count == 0


@pytest.mark.unit
def test_load_jsonl_with_header_and_query_rows(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "candidate.jsonl"
    lines = [
        json.dumps(
            {
                "type": "run_header",
                "run_id": "candidate-v2",
                "dataset_id": "synthetic",
                "git_commit_sha": "abc1234",
            }
        ),
        json.dumps({"query_id": "q001", "generated_response": "30 days"}),
        json.dumps({"query_id": "q002", "generated_response": "10,000 requests"}),
    ]
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_run_trace(jsonl_path)
    assert loaded.run_id == "candidate-v2"
    assert loaded.git_commit_sha == "abc1234"
    assert [q.query_id for q in loaded.queries] == ["q001", "q002"]


@pytest.mark.unit
def test_load_jsonl_query_only_rows_uses_filename_and_rejects_empty(tmp_path: Path) -> None:
    q_only = tmp_path / "my_run.jsonl"
    q_only.write_text(json.dumps({"query_id": "q1"}) + "\n", encoding="utf-8")
    loaded = load_run_trace(q_only)
    assert loaded.run_id == "my_run"
    assert len(loaded.queries) == 1

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(TraceLoadError):
        load_run_trace(empty)
