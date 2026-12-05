"""Comprehensive dataset validation returning structured, line-numbered diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from retrivellum.datasets.loader import (
    CorpusDocument,
    DatasetLoadError,
    compute_corpus_hash,
    load_corpus_jsonl,
)
from retrivellum.schemas.dataset import DatasetManifest, EvaluationCase, compute_dataset_hash
from retrivellum.security.guards import (
    SecurityGuardError,
    enforce_file_size_limit,
    ensure_safe_path,
)


class ValidationIssue(BaseModel):
    """Single validation error or warning discovered in an evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    line_number: int | None = None
    query_id: str | None = None
    code: str
    message: str


class DatasetValidationResult(BaseModel):
    """Structured result from validating an evaluation dataset file."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    cases: list[EvaluationCase] = Field(default_factory=list)
    manifest: DatasetManifest | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        """Return only error-severity validation issues."""
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Return only warning-severity validation issues."""
        return [issue for issue in self.issues if issue.severity == "warning"]


def _validate_case_against_corpus(
    case: EvaluationCase,
    line_no: int,
    corpus: dict[str, CorpusDocument],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for doc_id in case.relevant_document_ids:
        if doc_id not in corpus:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line_number=line_no,
                    query_id=case.query_id,
                    code="missing_corpus_document",
                    message=f"relevant_document_ids references unknown document '{doc_id}'",
                )
            )

    for doc_id in case.relevance_grades:
        if doc_id not in corpus:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line_number=line_no,
                    query_id=case.query_id,
                    code="missing_graded_document",
                    message=f"relevance_grades references unknown document '{doc_id}'",
                )
            )

    for span in case.expected_evidence:
        doc = corpus.get(span.document_id)
        if doc is None:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line_number=line_no,
                    query_id=case.query_id,
                    code="missing_evidence_document",
                    message=f"expected_evidence references unknown document '{span.document_id}'",
                )
            )
            continue

        if span.document_version != doc.document_version:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line_number=line_no,
                    query_id=case.query_id,
                    code="document_version_mismatch",
                    message=(
                        f"expected_evidence for '{span.document_id}' specifies version "
                        f"'{span.document_version}', but corpus has '{doc.document_version}'"
                    ),
                )
            )

        doc_len = len(doc.text)
        if span.end_offset > doc_len:
            issues.append(
                ValidationIssue(
                    severity="error",
                    line_number=line_no,
                    query_id=case.query_id,
                    code="offset_out_of_bounds",
                    message=(
                        f"expected_evidence span [{span.start_offset}, {span.end_offset}) "
                        f"exceeds document '{span.document_id}' length ({doc_len})"
                    ),
                )
            )
            continue

        if span.text is not None:
            actual_slice = doc.text[span.start_offset : span.end_offset]
            if actual_slice != span.text:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line_number=line_no,
                        query_id=case.query_id,
                        code="evidence_text_mismatch",
                        message=(
                            f"expected_evidence text does not match corpus slice at "
                            f"'{span.document_id}'[{span.start_offset}:{span.end_offset}]"
                        ),
                    )
                )

    return issues


def validate_dataset(
    path: Path,
    *,
    corpus_path: Path | None = None,
    corpus: dict[str, CorpusDocument] | None = None,
    dataset_id: str | None = None,
    corpus_id: str | None = None,
    base_dir: Path | None = None,
    max_bytes: int | None = None,
) -> DatasetValidationResult:
    """Validate a JSONL evaluation dataset file and return structured diagnostics."""
    issues: list[ValidationIssue] = []

    try:
        safe_path = ensure_safe_path(path, base_dir=base_dir)
        enforce_file_size_limit(safe_path, max_bytes=max_bytes)
    except (FileNotFoundError, SecurityGuardError) as exc:
        issues.append(
            ValidationIssue(
                severity="error",
                code="input_file_error",
                message=str(exc),
            )
        )
        return DatasetValidationResult(valid=False, issues=issues)

    loaded_corpus = corpus
    if loaded_corpus is None and corpus_path is not None:
        try:
            loaded_corpus = load_corpus_jsonl(corpus_path, base_dir=base_dir, max_bytes=max_bytes)
        except (FileNotFoundError, SecurityGuardError, DatasetLoadError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="corpus_load_error",
                    message=str(exc),
                )
            )
            return DatasetValidationResult(valid=False, issues=issues)

    cases: list[EvaluationCase] = []
    seen_query_ids: set[str] = set()

    with safe_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                raw_obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line_number=line_no,
                        code="invalid_json",
                        message=f"Malformed JSON: {exc.msg}",
                    )
                )
                continue

            if not isinstance(raw_obj, dict):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line_number=line_no,
                        code="invalid_row_type",
                        message="Each JSONL line must be a JSON object",
                    )
                )
                continue

            raw_qid = raw_obj.get("query_id")
            qid_hint = raw_qid if isinstance(raw_qid, str) else None

            try:
                case = EvaluationCase.model_validate(raw_obj)
            except ValidationError as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line_number=line_no,
                        query_id=qid_hint,
                        code="schema_validation_error",
                        message=str(exc),
                    )
                )
                continue

            if case.query_id in seen_query_ids:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        line_number=line_no,
                        query_id=case.query_id,
                        code="duplicate_query_id",
                        message=f"Duplicate query_id '{case.query_id}'",
                    )
                )
                continue
            seen_query_ids.add(case.query_id)

            if not case.relevance_labeled:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        line_number=line_no,
                        query_id=case.query_id,
                        code="unlabeled_query",
                        message=(
                            f"Query '{case.query_id}' has relevance_labeled=False; "
                            "retrieval label metrics will exclude it"
                        ),
                    )
                )
            elif case.answerable and not case.effective_relevant_document_ids():
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        line_number=line_no,
                        query_id=case.query_id,
                        code="missing_relevance_labels",
                        message=(
                            f"Answerable query '{case.query_id}' has no relevant_document_ids, "
                            "expected_evidence, or positive relevance_grades"
                        ),
                    )
                )

            if loaded_corpus is not None:
                issues.extend(_validate_case_against_corpus(case, line_no, loaded_corpus))

            cases.append(case)

    if not cases and not any(i.severity == "error" for i in issues):
        issues.append(
            ValidationIssue(
                severity="error",
                code="empty_dataset",
                message="Dataset contains no evaluation cases",
            )
        )

    has_errors = any(issue.severity == "error" for issue in issues)
    manifest: DatasetManifest | None = None
    if not has_errors:
        resolved_dataset_id = dataset_id or safe_path.stem
        versions = sorted({case.dataset_version for case in cases})
        resolved_version = versions[0] if len(versions) == 1 else "mixed"
        corpus_versions = (
            sorted({doc.document_version for doc in loaded_corpus.values()})
            if loaded_corpus
            else []
        )
        manifest = DatasetManifest(
            dataset_id=resolved_dataset_id,
            dataset_version=resolved_version,
            dataset_hash=compute_dataset_hash(cases),
            corpus_id=corpus_id or (corpus_path.stem if corpus_path else None),
            corpus_version=(
                corpus_versions[0]
                if len(corpus_versions) == 1
                else ("mixed" if corpus_versions else None)
            ),
            corpus_hash=compute_corpus_hash(loaded_corpus) if loaded_corpus is not None else None,
            case_count=len(cases),
        )

    return DatasetValidationResult(
        valid=not has_errors,
        cases=cases,
        manifest=manifest,
        issues=issues,
    )
