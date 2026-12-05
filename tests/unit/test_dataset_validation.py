"""Unit tests for JSONL dataset validation, corpus offset checks, and security bounds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrivellum.datasets import (
    CorpusDocument,
    DatasetLoadError,
    load_corpus_jsonl,
    load_dataset_jsonl,
    validate_dataset,
)
from retrivellum.security import SecurityGuardError


@pytest.mark.unit
def test_synthetic_dataset_validates_cleanly_against_corpus() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dataset_path = repo_root / "datasets" / "synthetic" / "dataset.jsonl"
    corpus_path = repo_root / "datasets" / "synthetic" / "corpus.jsonl"

    result = validate_dataset(dataset_path, corpus_path=corpus_path)
    assert result.valid is True
    assert result.errors == []
    assert result.warnings == []
    assert len(result.cases) == 32
    assert result.manifest is not None
    assert result.manifest.case_count == 32
    assert result.manifest.dataset_hash.startswith("sha256:")
    assert result.manifest.corpus_hash is not None


@pytest.mark.unit
def test_validator_catches_duplicates_bad_json_and_invalid_offsets(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps(
            {
                "document_id": "doc-1",
                "document_version": "v1",
                "text": "Café refund within 30 days.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    dataset_file = tmp_path / "dataset.jsonl"
    rows = [
        json.dumps(
            {
                "query_id": "q1",
                "question": "Valid?",
                "relevant_document_ids": ["doc-1"],
                "expected_evidence": [
                    {
                        "document_id": "doc-1",
                        "document_version": "v1",
                        "start_offset": 0,
                        "end_offset": 4,
                        "text": "Café",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        # Duplicate query_id
        json.dumps(
            {"query_id": "q1", "question": "Duplicate?", "relevant_document_ids": ["doc-1"]}
        ),
        # Out-of-bounds offset
        json.dumps(
            {
                "query_id": "q2",
                "question": "Out of bounds?",
                "expected_evidence": [
                    {
                        "document_id": "doc-1",
                        "document_version": "v1",
                        "start_offset": 0,
                        "end_offset": 500,
                    }
                ],
            }
        ),
        # Version mismatch + wrong text slice
        json.dumps(
            {
                "query_id": "q3",
                "question": "Mismatch?",
                "expected_evidence": [
                    {
                        "document_id": "doc-1",
                        "document_version": "v2",
                        "start_offset": 0,
                        "end_offset": 4,
                        "text": "ABCD",
                    }
                ],
            }
        ),
        # Missing corpus doc
        json.dumps(
            {
                "query_id": "q4",
                "question": "Missing doc?",
                "relevant_document_ids": ["nonexistent"],
            }
        ),
        "{broken json",
        "[]",
    ]
    dataset_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    result = validate_dataset(dataset_file, corpus_path=corpus_file)
    assert result.valid is False
    codes = {issue.code for issue in result.errors}
    assert {
        "duplicate_query_id",
        "offset_out_of_bounds",
        "document_version_mismatch",
        "evidence_text_mismatch",
        "missing_corpus_document",
        "invalid_json",
        "invalid_row_type",
    }.issubset(codes)


@pytest.mark.unit
def test_validator_distinguishes_unanswerable_vs_missing_labels(tmp_path: Path) -> None:
    dataset_file = tmp_path / "labels.jsonl"
    dataset_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q-unans",
                        "question": "Unanswerable?",
                        "answerable": False,
                        "category": "unanswerable",
                    }
                ),
                json.dumps(
                    {
                        "query_id": "q-unlab",
                        "question": "Unlabeled?",
                        "answerable": True,
                        "relevance_labeled": False,
                    }
                ),
                json.dumps(
                    {
                        "query_id": "q-missing",
                        "question": "Answerable without labels?",
                        "answerable": True,
                        "relevance_labeled": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = validate_dataset(dataset_file)
    assert result.valid is True
    assert result.errors == []
    warning_by_qid = {w.query_id: w.code for w in result.warnings}
    assert "q-unans" not in warning_by_qid
    assert warning_by_qid["q-unlab"] == "unlabeled_query"
    assert warning_by_qid["q-missing"] == "missing_relevance_labels"


@pytest.mark.unit
def test_dataset_loader_enforces_size_and_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}_outside.jsonl"
    outside.write_text('{"query_id":"q1","question":"Q?"}\n', encoding="utf-8")
    try:
        res = validate_dataset(outside, base_dir=tmp_path)
        assert res.valid is False
        assert res.errors[0].code == "input_file_error"

        with pytest.raises(SecurityGuardError):
            load_dataset_jsonl(outside, base_dir=tmp_path)
    finally:
        outside.unlink(missing_ok=True)

    big_file = tmp_path / "big.jsonl"
    big_file.write_text('{"query_id":"q1","question":"' + ("x" * 200) + '"}\n', encoding="utf-8")
    with pytest.raises(SecurityGuardError):
        load_dataset_jsonl(big_file, max_bytes=50)

    corpus_dup = tmp_path / "dup_corpus.jsonl"
    doc = CorpusDocument(document_id="d1", text="hello")
    corpus_dup.write_text(doc.model_dump_json() + "\n" + doc.model_dump_json() + "\n")
    with pytest.raises(DatasetLoadError):
        load_corpus_jsonl(corpus_dup)
