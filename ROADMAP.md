# Roadmap

Retrivellum strictly separates **implemented** functionality from **planned** and **experimental** work.

## Completed — `v0.1.0` (Released)

- Versioned Pydantic v2 dataset (`EvaluationCase`, `EvidenceSpan`) and trace (`RunTrace`, `QueryTrace`) schemas with JSON Schema export.
- Streaming JSONL dataset & corpus validation with Unicode code-point half-open `[start_offset, end_offset)` bounds checking.
- Deterministic retrieval metrics (`precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `mrr`, `map`, `ndcg_at_k`, `duplicate_retrieval_rate`, `span_evidence_coverage`), deterministic generation/citation metrics (`exact_match`, `token_f1`, `citation_validity`, `expected_citation_coverage`, `abstention_accuracy`), operational P50/P95 latency/token/cost summaries, and paired seeded bootstrap confidence intervals.
- Chunk-ID-independent source-span alignment engine with union-interval coverage, 1-to-many split & many-to-1 merged chunk detection, and cross-version offset guardrails.
- Baseline vs. candidate comparison engine and 15 stage-level diagnostic categories.
- Declarative `retrivellum.yaml` quality gates (`PASS`, `FAIL`, `INCONCLUSIVE`) with exit codes `0`–`4`.
- Standalone zero-CDN XSS-escaped HTML reports, Markdown PR summaries, JSON exports, and Rich terminal output.
- Typer CLI (`init`, `dataset validate`, `run`, `import`, `compare`, `explain`, `report`, `gate`, `history`, `demo`) with bundled 32-case synthetic offline demo.
- `TraceRecorder` Python SDK and lazy-imported optional extras (`rank-bm25`, `sentence-transformers`, `qdrant-client`, `litellm`, `ragas`).
- Controlled single-variable replay experiments and local SQLite evaluation history (`HistoryStore`).
- Automated GitHub Actions CI, security audit, offline regression gate, Dockerfile, and PyPI Trusted Publishing release workflow.

## Planned — `v0.2.x` (P2 Enhancements)

- **Community Contributor Good First Issues:**
  - Minimal LangChain retriever trace export example ([#22](https://github.com/jeromeprince777/retrivellum/issues/22))
  - LlamaIndex `NodeWithScore` mapping recipe ([#23](https://github.com/jeromeprince777/retrivellum/issues/23))
  - CLI shell completion generation flags ([#24](https://github.com/jeromeprince777/retrivellum/issues/24))
- **OpenTelemetry Trace Ingestion:** Import OTel retrieval/generation spans directly into `RunTrace`.
- **Custom Evaluator Plugin Registry:** Entry-point plugin interface for domain-specific deterministic checks.

## Experimental / Future Exploration

- Optional FastAPI evaluation server and interactive Next.js trace comparison UI.
- Automated retrieval parameter sweep optimization (chunk size, overlap, top-K).
- Multimodal RAG evidence alignment (page/region coordinates).
- Distributed evaluation workers for multi-thousand-query corpora.
