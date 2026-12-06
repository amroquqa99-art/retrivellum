# Retrivellum

**Every retrieval change. Explained.**

**Retrivellum** is an open-source, framework-independent RAG regression testing and debugging toolkit that compares pipeline versions, aligns source-level retrieval evidence across chunk boundaries, diagnoses stage-by-stage quality regressions, and enforces automated CI quality gates — **without requiring paid API credentials, cloud infrastructure, or a mandatory vector database.**

---

## Why Retrivellum?

When you change chunk sizes, overlap, embedding models, top-K, or rerankers, aggregate LLM-judge scores only tell you *that* something shifted. Retrivellum explains **what source evidence was lost, displaced, split, merged, dropped by a reranker, or truncated before generation**:

- **Chunk-ID-Independent Source-Span Alignment:** Aligns evidence across runs using `(document_id, document_version, start_offset, end_offset)` in Unicode code-point half-open coordinates `[start, end)` and computes union-interval coverage so overlapping chunks never inflate scores.
- **15 Stage-Level Diagnostic Categories:** Distinguishes retrieval misses, chunk boundary displacement, rank degradation, reranker-induced evidence removal, context truncation, duplicate crowding, citation mismatches, latency/cost regressions, and unanswerable non-abstention — strictly separating **observed stage transitions** from **hypothesized causes**.
- **100% Offline Deterministic Core:** Datasets, traces, metrics, alignment, diagnostics, policies, reports, and `retrivellum demo` run locally without API keys or external services.
- **CI Quality Gates with Predictable Exit Codes:** Declarative `retrivellum.yaml` policies return `PASS` (`0`), `FAIL` (`1`), `INCONCLUSIVE` (`2`), `INVALID_CONFIG` (`3`), or `OPERATIONAL_FAILURE` (`4`), emitting standalone zero-CDN HTML reports and concise Markdown PR summaries.
- **Framework-Independent Integration:** Import JSON/JSONL traces from any RAG stack, emit traces via the `TraceRecorder` Python SDK, or install optional `retrivellum[rag,eval]` extras lazily.

---

## Installation

```bash
# Recommended CLI installation
uv tool install retrivellum

# Or inside a project environment
uv add retrivellum
```

Optional integrations (never installed in core):

```bash
uv pip install "retrivellum[rag]"   # rank-bm25, sentence-transformers, qdrant-client, litellm
uv pip install "retrivellum[eval]"  # ragas
```

---

## Quick Start (Zero API Keys Required)

Run the bundled 32-case offline regression demonstration in any directory:

```bash
retrivellum demo
```

This runs a hybrid baseline against a degraded candidate (smaller chunks, reranker dropping `refund-policy`, context truncation, latency increase), prints a Rich summary, evaluates the quality gate, and writes `retrivellum-demo-report.html`.

### Core CLI Workflow

```bash
retrivellum init
retrivellum dataset validate datasets/synthetic/dataset.jsonl --corpus datasets/synthetic/corpus.jsonl
retrivellum run --config examples/baseline/config.yaml --output baseline.json
retrivellum run --config examples/candidate/config.yaml --output candidate.json
retrivellum compare baseline.json candidate.json --dataset datasets/synthetic/dataset.jsonl --output comparison.json
retrivellum explain --query q001 --comparison comparison.json
retrivellum report --comparison comparison.json --format html --output report.html
retrivellum gate --policy retrivellum.example.yaml --comparison comparison.json
retrivellum history
```

---

## Architecture

```text
Evaluation Dataset (JSONL) ──┐
                             ├──> Validator & Manifests ──> Deterministic Retrieval & Gen Metrics
Baseline / Candidate Traces ─┘              │
                                            ├──> Source-Level Evidence Alignment
                                            │      (Unicode half-open spans, union coverage)
                                            ▼
                                  Comparison & Ranking Engine
                                            │
                                            ├──> 15 Stage Diagnostic Rules
                                            ├──> YAML Quality Gate (Exit Codes 0–4)
                                            └──> Standalone HTML / Markdown / JSON / Rich Reports
```

See [docs/architecture.md](docs/architecture.md) and [docs/decisions/0001-core-architecture.md](docs/decisions/0001-core-architecture.md).

---

## Supported Metrics

| Category | Metrics | Measurement Kind | Relevance Unit |
|---|---|---|---|
| **Retrieval** | `precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `mrr`, `map`, `ndcg_at_k` | `deterministic` | `document` |
| **Evidence Span** | `evidence_coverage`, retention, loss, `duplicate_retrieval_rate` | `deterministic` | `evidence_span` / `chunk` |
| **Generation & Citations** | `exact_match`, `token_f1`, `citation_validity`, `expected_citation_coverage`, `abstention_accuracy` | `deterministic` | `response` |
| **Operational** | Stage & total P50/P95 latency, prompt/completion tokens, estimated USD cost, request failure rate | `deterministic` | `system` |
| **Optional Semantic** | Ragas `faithfulness`, `response_relevancy`, `context_precision`, `context_recall`, `factual_correctness` | `model_judged` | `response` |

See [docs/evaluation-methodology.md](docs/evaluation-methodology.md).

---

## Trace Format & SDK Integration

External RAG pipelines can emit JSONL traces or use the lightweight `TraceRecorder` SDK — see [docs/trace-schema.md](docs/trace-schema.md) and [docs/integrations.md](docs/integrations.md).

```python
from pathlib import Path
from retrivellum.adapters import TraceRecorder

recorder = TraceRecorder(run_id="candidate-v2")
cand = TraceRecorder.make_candidate(
    chunk_id="c1",
    document_id="refund-policy",
    start_offset=96,
    end_offset=185,
    text="request a full refund within 30 calendar days of initial purchase",
    retrieval_rank=1,
)
recorder.record_query(query_id="q001", retrieved=[cand], generated_response="30 calendar days")
recorder.save(Path("candidate.json"))
```

---

## GitHub Actions Quality Gate

Add [.github/workflows/regression.yml](.github/workflows/regression.yml) to run `retrivellum gate` offline on pull requests, publish a Markdown `GITHUB_STEP_SUMMARY`, and upload a sanitized standalone HTML report artifact with minimal `contents: read` permissions.

---

## Benchmark Summary (32-Case Synthetic Corpus)

Measured offline via `uv run python scripts/run_benchmark.py` (see [docs/benchmark.md](docs/benchmark.md)):

| Configuration | Recall@5 | MRR | nDCG@5 | Evidence Coverage |
|---|---:|---:|---:|---:|
| Keyword (BM25-style) | 1.0000 | 0.9833 | 0.9636 | 0.9745 |
| Vector (64-dim Hash Cosine) | 0.8500 | 0.7511 | 0.7683 | 0.8273 |
| Hybrid (Keyword + Vector) | 1.0000 | 0.9833 | 0.9632 | 0.9745 |
| Hybrid + Reranker (`rerank_top_k=4`) | 0.9778 | 0.9833 | 0.9508 | 0.9509 |
| Deliberately Degraded | 0.6667 | 0.7000 | 0.6517 | 0.4847 |

- Identical-run false-positive rate: `0.0%` (`PASS`, `45.41 ms`)
- Degraded vs. baseline detection: `FAIL` (`26 / 32` regressed queries flagged, `126` stage findings, `49.12 ms`)

---

## Known Limitations & Roadmap

- **Limitations:** Offline vector retrieval uses deterministic feature hashing; neural dense retrieval and LLM-judged semantic metrics require optional extras (`retrivellum[rag,eval]`). Exact cross-version span comparison requires an explicit offset mapping.
- **P2 Roadmap:** FastAPI service, interactive Next.js UI, OpenTelemetry span ingestion, LangChain/LlamaIndex first-party callbacks, and multimodal evaluation.

## Security, Contributing & License

- [Security Policy](SECURITY.md) — local-first, offline paid-provider guards, HTML XSS escaping, secret/PII redaction, `yaml.safe_load`.
- [Contributing Guide](CONTRIBUTING.md)
- [Branding & Migration Record](docs/branding.md)
- [Competitive Analysis](docs/competitive-analysis.md)
- MIT License — [LICENSE](LICENSE)
