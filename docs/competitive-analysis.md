# Competitive Analysis & Differentiation Hypothesis

## Summary

Most RAG evaluation tools fall into one of three categories: **metric libraries** (Ragas), **LLM unit-test runners** (DeepEval, Promptfoo), or **production observability platforms** (Arize Phoenix, Langfuse). Benchmark datasets such as **RAGBench** standardize offline scoring schemas, while lightweight runners such as **ProofRAG** simplify dataset generation and threshold gates.

Retrivellum is built specifically for **retrieval regression debugging and evidence-level diffing across pipeline changes** — answering *what evidence was lost, displaced, split, merged, or dropped by a reranker or truncation boundary* without requiring paid LLM judges, cloud backends, or a mandatory vector database.

---

## Tool Comparison Matrix

| Capability | Ragas | DeepEval | Promptfoo | Arize Phoenix | Langfuse | RAGBench (TRACe) | ProofRAG | **Retrivellum (Target)** |
|---|---|---|---|---|---|---|---|---|
| **Primary Category** | Metric library | Pytest-native eval runner | Config-driven prompt & security runner | OTel tracing & eval UI | LLM observability & scoring platform | Benchmark dataset & TRACe framework | Lightweight RAG regression CLI | Retrieval regression & evidence-alignment toolkit |
| **Offline / Zero-API Core** | Partial (most metrics require LLM judge) | Partial (judge-heavy for RAG triad) | Partial (evals often call provider APIs) | Yes (local UI, evaluates traces) | Self-hosted Docker stack required | Dataset / research methodology | Partial | **Yes (100% deterministic core offline)** |
| **Install Footprint** | Heavy ML / LangChain / LLM deps | Medium–heavy Python + Confident AI hooks | Node.js / npm CLI | Python + Phoenix server/UI | Python/JS SDK + Postgres/ClickHouse/Docker | Dataset download | Lightweight CLI | **Core: Pydantic, Typer, NumPy/SciPy, Jinja2** |
| **Source-Span Evidence Alignment** | Chunk/text level only | Chunk/text level only | Output assertions | Span tracing (no cross-chunk alignment) | Trace logging (no span diffing) | Sentence-level TRACe annotations | Chunk/threshold diff | **Flagship: Chunk-ID-independent Unicode span alignment** |
| **Chunking Strategy Diffing** | Manual score comparison | Manual score comparison | N/A | Visual trace inspection | Manual trace comparison | Architecture benchmarking | Basic score diff | **1-to-many & many-to-1 split/merged chunk detection** |
| **Stage-by-Stage Diagnostics** | No | Agent trajectory only | No | OTel span waterfalls | Trace waterfalls | Component metrics (T/R/A/C) | No | **Observed stage attribution (retrieval -> rerank -> context -> gen)** |
| **Portable Trace Format** | Python Dataset objects | TestCase objects | Promptfoo JSON/YAML | OpenTelemetry spans | Langfuse Trace schema | TRACe JSON schema | Internal JSON | **Versioned JSONL/JSON trace schema + JSON Schema export** |
| **CI/CD Quality Gates** | Custom Python scripts | `deepeval test run` | `promptfoo eval` (JUnit/JSON) | Post-hoc / notebook evals | Async scoring / SDK hooks | Offline benchmarking | CLI gate | **Declarative YAML policy + deterministic exit codes (0–4)** |
| **Standalone Offline HTML Report** | No | Cloud dashboard oriented | Local web viewer | Server UI | Server UI | No | Static HTML scorecard | **Zero-CDN escaped HTML report with span highlights** |

---

## Detailed Tool Notes & Observed Limitations

### 1. Ragas
- **Strengths:** Standardized RAG metrics (Context Precision, Context Recall, Faithfulness, Answer Relevancy) with broad community adoption.
- **Limitations:** Python library rather than a regression diffing CLI; relies heavily on LLM-as-a-judge calls for core metrics, introducing cost, latency, and nondeterminism in CI; cannot align evidence across differing chunking boundaries.

### 2. DeepEval
- **Strengths:** Pytest-native `assert_test()` ergonomics, 50+ metrics including G-Eval and agentic metrics, native CI integration.
- **Limitations:** Judge-heavy workflows add latency and API cost per PR; strongly oriented toward Confident AI cloud dashboards; lacks deterministic source-span alignment or stage-level retrieval diff diagnostics.

### 3. Promptfoo
- **Strengths:** Fast YAML configuration, strong CI/CD ergonomics (`--fail-on-error`), security red-teaming, deterministic regex/JSON assertions, multi-model matrix comparison.
- **Limitations:** Primarily input/output prompt testing; does not model retrieval stages (candidates -> reranked -> truncated context) or cross-chunk source evidence coverage.

### 4. Arize Phoenix
- **Strengths:** OpenTelemetry-native span visualization, local-first UI, strong debugging for complex agentic and vector retrieval flows.
- **Limitations:** Observability-first rather than a lightweight PR regression gate; requires running the Phoenix server/UI and does not natively compute paired baseline-vs-candidate evidence alignment diffs.

### 5. Langfuse
- **Strengths:** Full-stack open-source LLM observability, prompt management, cost/latency tracking, and production-to-dataset feedback loops.
- **Limitations:** Requires backend infrastructure (Docker / Postgres / ClickHouse or cloud); focused on live trace collection and scoring rather than offline chunk-boundary regression diagnostics.

### 6. RAGBench (TRACe)
- **Strengths:** Large (~100k sample) multi-domain benchmark and the explainable TRACe schema (Utilization, Relevance, Adherence, Completeness).
- **Limitations:** A research benchmark and annotation schema, not an operational CLI/CI regression gate or pipeline diff engine.

### 7. ProofRAG
- **Strengths:** Lightweight CLI focused on golden dataset bootstrapping, baseline score thresholds, and static HTML scorecards.
- **Limitations:** Compares aggregate scores rather than performing chunk-ID-independent Unicode span alignment, stage-by-stage failure diagnosis, or controlled single-variable replay experiments.

---

## Differentiation Hypothesis (To Validate via Benchmarks)

Retrivellum hypothesizes that **chunk-ID-independent source-span alignment combined with stage-level trace diffing** explains *why* a RAG change regressed far faster and more reliably than aggregate LLM-judge scores alone:

1. **Chunk-ID-Independent Evidence Alignment:** Tracks source coverage across changing chunk sizes/overlaps using Unicode code-point half-open intervals `[start_offset, end_offset)`, union coverage (preventing duplicate chunk inflation), and 1-to-many / many-to-1 split/merge matching.
2. **Stage-by-Stage Attribution:** Distinguishes retrieval misses, rank degradation, reranker drops, context truncation, duplicate crowding, and generation regressions without conflating observed transitions with speculative root causes.
3. **Zero-API Deterministic CI Core:** Runs entirely offline on portable JSONL traces in milliseconds, while optionally integrating Ragas, LiteLLM, Sentence Transformers, BM25, and Qdrant when explicitly enabled.
4. **Controlled Single-Variable Replay:** Replays generation or reranking using captured upstream stages to isolate context regressions from model/prompt regressions.
5. **Developer-First GitHub Regression Reports:** Emits standalone, XSS-safe, zero-CDN HTML reports and concise Markdown PR summaries backed by deterministic exit codes (`0` PASS, `1` FAIL, `2` INCONCLUSIVE, `3` INVALID, `4` ERROR).
