"""Offline deterministic chunker, retriever, reranker, and mock generator for local runs & demo."""

from __future__ import annotations

import math
import re
from collections import Counter
from hashlib import sha256

import numpy as np

from retrivellum.config import PipelineRunConfig
from retrivellum.datasets.loader import (
    CorpusDocument,
    compute_corpus_hash,
    load_corpus_jsonl,
    load_dataset_jsonl,
)
from retrivellum.schemas.dataset import EvaluationCase, compute_dataset_hash
from retrivellum.schemas.trace import (
    ChunkingConfig,
    ContextItem,
    CostEstimate,
    PipelineProvenance,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
    StageDurations,
    TokenUsage,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _hash_embed(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic feature-hashing vector embedding requiring zero external models."""
    vec = np.zeros(dim, dtype=float)
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def chunk_corpus(
    corpus: dict[str, CorpusDocument],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, str, str, int, int, str]]:
    """Split corpus documents into deterministic half-open Unicode spans."""
    chunks: list[tuple[str, str, str, int, int, str]] = []
    step = max(1, chunk_size - chunk_overlap)
    for doc_id in sorted(corpus):
        doc = corpus[doc_id]
        text = doc.text
        n = len(text)
        if n == 0:
            continue
        start = 0
        part = 0
        while start < n:
            end = min(n, start + chunk_size)
            slice_text = text[start:end]
            chunk_id = f"{doc_id}#c{part}-{start}-{end}"
            c_hash = f"sha256:{sha256(slice_text.encode('utf-8')).hexdigest()}"
            chunks.append((chunk_id, doc_id, doc.document_version, start, end, slice_text))
            _ = c_hash
            if end >= n:
                break
            start += step
            part += 1
    return chunks


def _score_keyword(query_tokens: list[str], chunk_text: str, idf: dict[str, float]) -> float:
    c_tokens = _tokenize(chunk_text)
    if not c_tokens or not query_tokens:
        return 0.0
    counts = Counter(c_tokens)
    score = 0.0
    for q_tok in set(query_tokens):
        tf = counts.get(q_tok, 0)
        if tf > 0:
            score += (1.0 + math.log(tf)) * idf.get(q_tok, 1.0)
    return score / math.sqrt(len(c_tokens))


def _score_vector(query_vec: np.ndarray, chunk_text: str) -> float:
    c_vec = _hash_embed(chunk_text)
    return float(np.dot(query_vec, c_vec))


def _deterministic_answer(case: EvaluationCase, context_items: list[ContextItem]) -> str:
    if not case.answerable:
        return (
            "I cannot answer this question based on the provided context (insufficient evidence)."
        )
    if not context_items:
        return "I cannot answer because no relevant evidence was retrieved."
    combined = " ".join(item.content_preview or "" for item in context_items).lower()
    if case.reference_answer:
        ref_tokens = [t for t in _tokenize(case.reference_answer) if len(t) > 2]
        if ref_tokens and sum(1 for t in ref_tokens if t in combined) >= max(
            1, len(ref_tokens) // 2
        ):
            return case.reference_answer
    # Extractive fallback: return first non-empty preview snippet
    first = context_items[0].content_preview or ""
    return first[:160].strip() or "Insufficient context."


def run_offline_pipeline(
    config: PipelineRunConfig,
    *,
    cases: list[EvaluationCase] | None = None,
    corpus: dict[str, CorpusDocument] | None = None,
) -> RunTrace:
    """Execute a fully deterministic offline RAG pipeline run from config."""
    if config.generation_mode == "litellm":
        msg = (
            "PipelineRunConfig specifies generation_mode='litellm'; "
            "offline runner only executes generation_mode='deterministic_mock'."
        )
        raise ValueError(msg)

    loaded_cases = cases if cases is not None else load_dataset_jsonl(config.dataset_path)
    loaded_corpus = corpus if corpus is not None else load_corpus_jsonl(config.corpus_path)

    chunks = chunk_corpus(
        loaded_corpus,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    # Precompute document frequencies for keyword/hybrid scoring
    df: Counter[str] = Counter()
    for _, _, _, _, _, text in chunks:
        df.update(set(_tokenize(text)))
    num_chunks = max(1, len(chunks))
    idf = {tok: math.log(1.0 + num_chunks / (1.0 + freq)) for tok, freq in df.items()}

    similarity_metric = (
        "bm25"
        if config.retrieval_strategy == "keyword"
        else ("cosine" if config.retrieval_strategy == "vector" else "hybrid")
    )

    query_traces: list[QueryTrace] = []
    for case in loaded_cases:
        q_tokens = _tokenize(case.question)
        q_vec = _hash_embed(case.question)

        scored: list[tuple[float, str, str, str, int, int, str]] = []
        for chunk_id, doc_id, doc_ver, start, end, text in chunks:
            kw = _score_keyword(q_tokens, text, idf)
            vec = _score_vector(q_vec, text)
            if config.retrieval_strategy == "keyword":
                score = kw
            elif config.retrieval_strategy == "vector":
                score = vec
            elif config.retrieval_strategy == "degraded":
                # Deliberately down-weight exact keyword hits to simulate degraded retrieval
                score = vec * 0.65 + (0.05 if "reseller" in text.lower() else 0.0)
            else:
                score = 0.75 * kw + 0.25 * max(0.0, vec)
            scored.append((score, chunk_id, doc_id, doc_ver, start, end, text))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_raw = scored[: config.top_k]

        retrieved: list[RetrievedCandidate] = []
        for rank, (score, chunk_id, doc_id, doc_ver, start, end, text) in enumerate(
            top_raw, start=1
        ):
            c_hash = f"sha256:{sha256(text.encode('utf-8')).hexdigest()}"
            retrieved.append(
                RetrievedCandidate(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    document_version=doc_ver,
                    start_offset=start,
                    end_offset=end,
                    content_hash=c_hash,
                    retrieval_rank=rank,
                    retrieval_score=round(score, 6),
                    content_preview=text,
                )
            )

        reranked: list[RetrievedCandidate] | None = None
        if config.use_reranker:
            rerank_scored: list[tuple[float, RetrievedCandidate]] = []
            for cand in retrieved:
                if (
                    config.simulate_reranker_drop_doc is not None
                    and cand.document_id == config.simulate_reranker_drop_doc
                ):
                    continue
                preview = cand.content_preview or ""
                overlap_hits = sum(1 for t in set(q_tokens) if t in _tokenize(preview))
                rr_score = (cand.retrieval_score or 0.0) + 0.35 * overlap_hits
                rerank_scored.append((rr_score, cand))
            rerank_scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
            reranked = []
            for r_rank, (rr_score, cand) in enumerate(
                rerank_scored[: config.rerank_top_k], start=1
            ):
                reranked.append(
                    cand.model_copy(
                        update={
                            "rerank_score": round(rr_score, 6),
                            "rerank_rank": r_rank,
                        }
                    )
                )

        effective_cands = reranked if reranked is not None else retrieved
        final_context: list[ContextItem] = []
        for pos, cand in enumerate(effective_cands[: config.max_context_chunks], start=1):
            truncated = config.simulate_context_truncation and pos == 1
            preview = cand.content_preview
            if truncated and preview is not None:
                preview = preview[: max(10, len(preview) // 3)]
            final_context.append(
                ContextItem(
                    chunk_id=cand.chunk_id,
                    document_id=cand.document_id,
                    document_version=cand.document_version,
                    start_offset=cand.start_offset,
                    end_offset=cand.end_offset,
                    content_hash=cand.content_hash,
                    context_position=pos,
                    token_count=len(_tokenize(preview or "")),
                    truncated=truncated,
                    content_preview=preview,
                )
            )

        answer = _deterministic_answer(case, final_context)
        citations = list(dict.fromkeys(item.document_id for item in final_context[:2]))
        if not case.answerable:
            citations = []

        mult = config.simulate_latency_multiplier
        ret_ms = round(12.0 * mult, 2)
        rerank_ms = round(18.0 * mult, 2) if config.use_reranker else None
        gen_ms = round(35.0 * mult, 2)
        total_ms = round(ret_ms + (rerank_ms or 0.0) + gen_ms, 2)
        p_tokens = sum(item.token_count or 0 for item in final_context) + len(q_tokens)
        c_tokens = len(_tokenize(answer))

        query_traces.append(
            QueryTrace(
                query_id=case.query_id,
                question=case.question,
                retrieved_candidates=retrieved,
                reranked_candidates=reranked,
                final_context=final_context,
                generated_response=answer,
                citations=citations,
                stage_durations=StageDurations(
                    retrieval_ms=ret_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=gen_ms,
                    total_ms=total_ms,
                ),
                token_usage=TokenUsage(
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                ),
                cost_estimate=CostEstimate(
                    currency="USD",
                    estimated_cost_usd=0.0,
                    pricing_source="deterministic_mock",
                ),
            )
        )

    provenance = PipelineProvenance(
        pipeline_name=config.run_id,
        embedding_model=config.embedding_model,
        embedding_version="1",
        embedding_dimension=64,
        similarity_metric=similarity_metric,
        chunking=ChunkingConfig(
            strategy="sliding_window",
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            unit="characters",
        ),
        retrieval_strategy=config.retrieval_strategy,
        top_k=config.top_k,
        reranker={"enabled": config.use_reranker, "top_k": config.rerank_top_k},
        generation_model=config.generation_model,
        prompt_template_version=config.prompt_template_version,
    )

    return RunTrace(
        run_id=config.run_id,
        dataset_id=config.dataset_path.stem,
        dataset_version="1.0.0",
        dataset_hash=compute_dataset_hash(loaded_cases),
        corpus_id=config.corpus_path.stem,
        corpus_version="v1",
        corpus_hash=compute_corpus_hash(loaded_corpus),
        pipeline=provenance,
        queries=query_traces,
    )
