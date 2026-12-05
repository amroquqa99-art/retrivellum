# Retrivellum

**Every retrieval change. Explained.**

> **Status:** Active v0.1.0 MVP sprint in progress.

**Retrivellum** is an open-source, framework-independent RAG regression testing and debugging toolkit that compares pipeline versions, aligns source-level retrieval evidence across chunk boundaries, diagnoses stage-by-stage quality regressions, and enforces automated CI quality gates — **without requiring paid API credentials, cloud infrastructure, or a mandatory vector database.**

---

## Why Retrivellum?

When a RAG pipeline regresses after changing chunk size, embedding models, top-K, or rerankers, aggregate LLM-judge scores tell you *something* dropped, not *what evidence disappeared or why*.

Retrivellum focuses on deterministic, evidence-backed retrieval debugging:

- **Source-Level Evidence Alignment:** Matches retrieved evidence independently of chunk IDs using stable source document IDs, document versions, Unicode half-open offsets `[start_offset, end_offset)`, content hashes, and union-interval coverage.
- **Stage-by-Stage Regression Diagnostics:** Distinguishes retrieval misses, chunk boundary displacement, rank degradation, reranker-induced evidence removal, context truncation, duplicate crowding, and generation regressions.
- **Zero-API Core:** Runs completely offline on portable JSONL evaluation datasets and retrieval traces.
- **Configurable CI Quality Gates:** Enforces YAML regression policies (`PASS`, `FAIL`, `INCONCLUSIVE`) with predictable exit codes (`0`–`4`) and standalone, zero-CDN HTML reports.
- **Optional Integrations:** Pluggable extras for Sentence Transformers, Qdrant, BM25, LiteLLM, and Ragas without bloating the core package.

## Documentation

- [Branding & Migration Record](docs/branding.md)
- [Competitive Analysis](docs/competitive-analysis.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

## License

MIT License — see [LICENSE](LICENSE).
