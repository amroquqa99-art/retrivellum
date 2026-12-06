"""Adapters, SDK trace recorder, and offline/optional RAG pipelines."""

from retrivellum.adapters.base import GeneratorAdapter, RetrieverAdapter, TraceRecorder
from retrivellum.adapters.offline import chunk_corpus, run_offline_pipeline
from retrivellum.adapters.optional import (
    BM25OptionalRetriever,
    LiteLLMOptionalGenerator,
    QdrantOptionalRetriever,
    SentenceTransformerOptionalEmbedder,
)

__all__ = [
    "BM25OptionalRetriever",
    "GeneratorAdapter",
    "LiteLLMOptionalGenerator",
    "QdrantOptionalRetriever",
    "RetrieverAdapter",
    "SentenceTransformerOptionalEmbedder",
    "TraceRecorder",
    "chunk_corpus",
    "run_offline_pipeline",
]
