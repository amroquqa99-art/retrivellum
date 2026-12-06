"""Unit tests for TraceRecorder SDK and lazy-imported optional RAG adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from retrivellum.adapters import (
    BM25OptionalRetriever,
    LiteLLMOptionalGenerator,
    QdrantOptionalRetriever,
    SentenceTransformerOptionalEmbedder,
    TraceRecorder,
)
from retrivellum.datasets import CorpusDocument
from retrivellum.schemas import ContextItem, PipelineProvenance
from retrivellum.security import PaidProviderBlockedError
from retrivellum.traces import load_run_trace


@pytest.mark.unit
def test_trace_recorder_sdk_round_trip(tmp_path: Path) -> None:
    rec = TraceRecorder(
        run_id="sdk-run-1",
        dataset_id="ds-1",
        pipeline=PipelineProvenance(
            embedding_model="mock",
            retrieval_strategy="hybrid",
            generation_model="mock",
            prompt_template_version="v1",
        ),
    )
    cand = TraceRecorder.make_candidate(
        chunk_id="c1",
        document_id="refund-policy",
        start_offset=0,
        end_offset=14,
        text="30 days refund",
        retrieval_rank=1,
        retrieval_score=0.95,
    )
    rec.record_query(
        query_id="q001",
        question="Refund?",
        retrieved=[cand],
        final_context=[
            ContextItem(
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                start_offset=0,
                end_offset=14,
                context_position=1,
            )
        ],
        generated_response="30 days",
        citations=["refund-policy"],
    )
    out = rec.save(tmp_path / "sdk_trace.json")
    loaded = load_run_trace(out)
    assert loaded.run_id == "sdk-run-1"
    assert loaded.queries[0].retrieved_candidates[0].content_hash is not None


@pytest.mark.unit
def test_optional_adapters_fail_cleanly_or_block_paid_calls() -> None:
    # LiteLLM must always be blocked in offline mode before even importing litellm
    gen = LiteLLMOptionalGenerator(model="gpt-4o-mini", explicit_opt_in=False)
    with pytest.raises(PaidProviderBlockedError):
        gen.generate("Hello?", [])

    # Optional packages not installed in core dev env raise actionable ImportError
    for cls, args in (
        (BM25OptionalRetriever, ([CorpusDocument(document_id="d1", text="hello world")],)),
        (SentenceTransformerOptionalEmbedder, ()),
    ):
        try:
            cls(*args)  # type: ignore[arg-type]
        except ImportError as exc:
            assert "retrivellum[rag]" in str(exc)

    _ = QdrantOptionalRetriever
