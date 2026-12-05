"""Dataset loading and validation utilities."""

from retrivellum.datasets.loader import (
    CorpusDocument,
    DatasetLoadError,
    compute_corpus_hash,
    load_corpus_jsonl,
    load_dataset_jsonl,
)
from retrivellum.datasets.validator import (
    DatasetValidationResult,
    ValidationIssue,
    validate_dataset,
)

__all__ = [
    "CorpusDocument",
    "DatasetLoadError",
    "DatasetValidationResult",
    "ValidationIssue",
    "compute_corpus_hash",
    "load_corpus_jsonl",
    "load_dataset_jsonl",
    "validate_dataset",
]
