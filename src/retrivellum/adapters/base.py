"""Framework-independent Python SDK and adapter protocols for external RAG pipelines."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Protocol, runtime_checkable

from retrivellum.schemas.trace import (
    ContextItem,
    CostEstimate,
    PipelineProvenance,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
    StageDurations,
    TokenUsage,
    TraceError,
)
from retrivellum.traces.loader import save_run_trace


@runtime_checkable
class RetrieverAdapter(Protocol):
    """Protocol implemented by external or optional retriever integrations."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedCandidate]:
        """Return ranked RetrievedCandidate chunks for query."""
        ...


@runtime_checkable
class GeneratorAdapter(Protocol):
    """Protocol implemented by external or optional answer generators."""

    def generate(
        self,
        query: str,
        context: list[ContextItem],
    ) -> tuple[str, TokenUsage, CostEstimate]:
        """Return (generated_response, token_usage, cost_estimate)."""
        ...


class TraceRecorder:
    """Ergonomic Python SDK for emitting Retrivellum RunTrace bundles from any RAG app."""

    def __init__(
        self,
        run_id: str,
        *,
        dataset_id: str | None = None,
        dataset_hash: str | None = None,
        corpus_id: str | None = None,
        corpus_version: str | None = None,
        corpus_hash: str | None = None,
        git_commit_sha: str | None = None,
        pipeline: PipelineProvenance | None = None,
    ) -> None:
        self.run_id = run_id
        self.dataset_id = dataset_id
        self.dataset_hash = dataset_hash
        self.corpus_id = corpus_id
        self.corpus_version = corpus_version
        self.corpus_hash = corpus_hash
        self.git_commit_sha = git_commit_sha
        self.pipeline = pipeline or PipelineProvenance()
        self._queries: list[QueryTrace] = []

    @staticmethod
    def make_candidate(
        *,
        chunk_id: str,
        document_id: str,
        retrieval_rank: int,
        document_version: str = "v1",
        start_offset: int | None = None,
        end_offset: int | None = None,
        text: str | None = None,
        retrieval_score: float | None = None,
        rerank_score: float | None = None,
        rerank_rank: int | None = None,
    ) -> RetrievedCandidate:
        """Build a RetrievedCandidate computing content_hash automatically when text is provided."""
        c_hash = f"sha256:{sha256(text.encode('utf-8')).hexdigest()}" if text is not None else None
        return RetrievedCandidate(
            chunk_id=chunk_id,
            document_id=document_id,
            document_version=document_version,
            start_offset=start_offset,
            end_offset=end_offset,
            content_hash=c_hash,
            retrieval_rank=retrieval_rank,
            retrieval_score=retrieval_score,
            rerank_score=rerank_score,
            rerank_rank=rerank_rank,
            content_preview=text,
        )

    def record_query(
        self,
        *,
        query_id: str,
        question: str | None = None,
        retrieved: list[RetrievedCandidate] | None = None,
        reranked: list[RetrievedCandidate] | None = None,
        final_context: list[ContextItem] | None = None,
        generated_response: str | None = None,
        citations: list[str] | None = None,
        stage_durations: StageDurations | None = None,
        token_usage: TokenUsage | None = None,
        cost_estimate: CostEstimate | None = None,
        errors: list[TraceError] | None = None,
    ) -> QueryTrace:
        """Record a single QueryTrace into this run bundle."""
        trace = QueryTrace(
            query_id=query_id,
            question=question,
            retrieved_candidates=retrieved or [],
            reranked_candidates=reranked,
            final_context=final_context or [],
            generated_response=generated_response,
            citations=citations or [],
            stage_durations=stage_durations or StageDurations(),
            token_usage=token_usage or TokenUsage(),
            cost_estimate=cost_estimate or CostEstimate(),
            errors=errors or [],
        )
        self._queries.append(trace)
        return trace

    def build(self) -> RunTrace:
        """Validate and assemble the complete RunTrace."""
        return RunTrace(
            run_id=self.run_id,
            dataset_id=self.dataset_id,
            dataset_hash=self.dataset_hash,
            corpus_id=self.corpus_id,
            corpus_version=self.corpus_version,
            corpus_hash=self.corpus_hash,
            git_commit_sha=self.git_commit_sha,
            pipeline=self.pipeline,
            queries=self._queries,
        )

    def save(self, path: Path) -> Path:
        """Build and write the RunTrace JSON artifact to disk."""
        return save_run_trace(self.build(), path)
