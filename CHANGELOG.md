# Changelog

All notable changes to **Retrivellum** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-06

### Added
- **Branding & Governance:** Migrated working title `RAGDiff` to permanent name `Retrivellum`; added branding record (`docs/branding.md`), competitive analysis (`docs/competitive-analysis.md`), architecture ADR (`docs/decisions/0001-core-architecture.md`), `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, and issue/PR templates.
- **Schemas & Validation:** Added versioned Pydantic v2 schemas for JSONL evaluation datasets (`EvaluationCase`, `EvidenceSpan`, `DatasetManifest`) and framework-independent RAG traces (`RunTrace`, `QueryTrace`, `PipelineProvenance`, `RetrievedCandidate`, `ContextItem`), JSON Schema export, streaming loaders, line-numbered corpus offset validation, and a 32-case synthetic dataset.
- **Evaluation Metrics & Statistics:** Added deterministic retrieval metrics (`precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `mrr`, `map`, `ndcg_at_k`, `evidence_coverage`, `duplicate_retrieval_rate`, `compute_rank_displacement`), deterministic generation/citation metrics (`exact_match`, `normalized_token_f1`, `citation_validity`, `expected_citation_coverage`, `abstention_accuracy`), operational P50/P95 latency/token/cost summaries, and paired seeded bootstrap confidence intervals.
- **Source-Level Evidence Alignment:** Added chunk-ID-independent Unicode code-point half-open `[start_offset, end_offset)` alignment with union-interval coverage, 1-to-many split & many-to-1 merged chunk detection, cross-version offset guardrails, and approximate/ambiguous match flagging.
- **Comparison & Regression Diagnostics:** Added pre-comparison compatibility validation, stage-transition ranking diffs, and 15 evidence-backed diagnostic categories separating observed stage transitions from hypothesized causes.
- **Quality Gates & Reporters:** Added YAML regression policies (`yaml.safe_load`) with documented exit codes (`0`–`4`), standalone zero-CDN XSS-escaped HTML reports, Markdown PR summaries, JSON exports, Rich terminal views, and default secret/PII redaction.
- **CLI & Offline Demo:** Added `retrivellum` Typer CLI (`init`, `dataset validate`, `run`, `import`, `compare`, `explain`, `report`, `gate`, `history`, `demo`) with bundled synthetic corpus/dataset for zero-API offline demos.
- **Integrations, Replay & Storage:** Added `TraceRecorder` Python SDK, lazy-imported optional extras (`rank-bm25`, `sentence-transformers`, `qdrant-client`, `litellm`, `ragas`), controlled single-variable replay experiments, SQLite evaluation history (`HistoryStore`), CI regression workflow (`.github/workflows/regression.yml`), Dockerfile, and release workflow.
