# Retrivellum Benchmark & Evaluation Methodology

## Dataset & Corpus

- **Dataset:** `datasets/synthetic/dataset.jsonl` (**32 evaluation cases**)
- **Corpus:** `datasets/synthetic/corpus.jsonl` (**12 synthetic policy & engineering documents**)
- **Case Categories:** `exact_fact`, `semantic`, `multi_doc`, `distractor`, and `unanswerable`, with Unicode code-point half-open `[start_offset, end_offset)` evidence spans and `critical` tags on high-impact policy/security queries.
- **Reproduce locally:**
  ```bash
  uv run python scripts/run_benchmark.py
  ```

## Reference Configurations Compared (Offline Deterministic Core)

| Configuration | Recall@5 | MRR | nDCG@5 | Evidence Coverage | Pipeline Run Time |
|---|---:|---:|---:|---:|---:|
| 1. Keyword (BM25-style) | 1.0000 | 0.9833 | 0.9636 | 0.9745 | 115.80 ms |
| 2. Vector (64-dim Hash Cosine) | 0.8500 | 0.7511 | 0.7683 | 0.8273 | 90.36 ms |
| 3. Hybrid (Keyword + Vector) | 1.0000 | 0.9833 | 0.9632 | 0.9745 | 89.13 ms |
| 4. Hybrid + Reranker (`rerank_top_k=4`) | 0.9778 | 0.9833 | 0.9508 | 0.9509 | 95.16 ms |
| 5. Deliberately Degraded | 0.6667 | 0.7000 | 0.6517 | 0.4847 | 74.85 ms |

## Regression Gate & Overhead Observations

- **Identical-Run Self-Check (`bench-hybrid-rerank` vs. itself):**
  - Gate Verdict: `PASS`
  - Regressed Queries: `0 / 32` (`0.0%` false-positive rate)
  - Comparison Time: `45.41 ms`
- **Degraded Candidate vs. Baseline (`bench-degraded` vs. `bench-hybrid-rerank`):**
  - Gate Verdict: `FAIL` (`8` policy violations)
  - Regressed Queries: `26 / 32`
  - Stage Diagnostic Findings Generated: `126`
  - Comparison Time: `49.12 ms`
  - Standalone HTML Report (`295,081` bytes): `46.01 ms`

## Scope & Limitations

1. **Synthetic Corpus:** The bundled 12-document, 32-case corpus is intentionally compact so CI runs in milliseconds offline; it does not claim generalization to multi-million-document enterprise corpora.
2. **Deterministic Vector Baseline:** Offline mode uses a 64-dimensional feature-hashing cosine scorer rather than neural dense embeddings; dense embedding behavior requires installing `retrivellum[rag]` (`sentence-transformers` / `qdrant-client`).
3. **Statistical Inference:** Paired bootstrap confidence intervals reflect variance across the 32 queries in this synthetic benchmark; no broader population significance is claimed.
