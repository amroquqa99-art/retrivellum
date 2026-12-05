"""Streaming JSONL loaders for evaluation datasets and source corpora."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.security.guards import enforce_file_size_limit, ensure_safe_path


class CorpusDocument(BaseModel):
    """Source document used for corpus-backed offset validation and local retrieval."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_version: str = "v1"
    title: str | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """SHA-256 content hash of the document text."""
        return f"sha256:{sha256(self.text.encode('utf-8')).hexdigest()}"


class DatasetLoadError(ValueError):
    """Raised when a dataset or corpus file cannot be parsed."""


def load_corpus_jsonl(
    path: Path,
    *,
    base_dir: Path | None = None,
    max_bytes: int | None = None,
) -> dict[str, CorpusDocument]:
    """Load source corpus documents from a JSONL file keyed by document_id."""
    safe_path = ensure_safe_path(path, base_dir=base_dir)
    enforce_file_size_limit(safe_path, max_bytes=max_bytes)

    corpus: dict[str, CorpusDocument] = {}
    with safe_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                doc = CorpusDocument.model_validate_json(stripped)
            except ValidationError as exc:
                msg = f"Invalid corpus document at {safe_path}:{line_no}: {exc}"
                raise DatasetLoadError(msg) from exc
            if doc.document_id in corpus:
                msg = f"Duplicate document_id '{doc.document_id}' at {safe_path}:{line_no}"
                raise DatasetLoadError(msg)
            corpus[doc.document_id] = doc
    return corpus


def compute_corpus_hash(corpus: dict[str, CorpusDocument]) -> str:
    """Compute a deterministic SHA-256 hash over canonical corpus documents."""
    rows = [
        json.dumps(doc.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        for _, doc in sorted(corpus.items(), key=lambda item: item[0])
    ]
    payload = "\n".join(rows).encode("utf-8")
    return f"sha256:{sha256(payload).hexdigest()}"


def load_dataset_jsonl(
    path: Path,
    *,
    base_dir: Path | None = None,
    max_bytes: int | None = None,
) -> list[EvaluationCase]:
    """Load EvaluationCase records from a JSONL file strictly, failing on first error."""
    safe_path = ensure_safe_path(path, base_dir=base_dir)
    enforce_file_size_limit(safe_path, max_bytes=max_bytes)

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    with safe_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                case = EvaluationCase.model_validate_json(stripped)
            except ValidationError as exc:
                msg = f"Invalid evaluation case at {safe_path}:{line_no}: {exc}"
                raise DatasetLoadError(msg) from exc
            if case.query_id in seen_ids:
                msg = f"Duplicate query_id '{case.query_id}' at {safe_path}:{line_no}"
                raise DatasetLoadError(msg)
            seen_ids.add(case.query_id)
            cases.append(case)
    return cases
