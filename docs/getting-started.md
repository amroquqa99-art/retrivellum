# Getting Started with Retrivellum

## Prerequisites

- **Python:** 3.11, 3.12, or 3.13
- **Recommended package runner:** [uv](https://docs.astral.sh/uv/) (or `pip`)
- **API keys required for core usage:** None (`RETRIVELLUM_OFFLINE=true` by default)

## Installation

### From PyPI (CLI Tool)

```bash
uv tool install retrivellum
retrivellum --version
```

Or with `pip`:

```bash
pip install retrivellum
```

### Optional Integrations

Core Retrivellum intentionally installs only lightweight packages (`pydantic`, `typer`, `rich`, `numpy`, `scipy`, `jinja2`, `pyyaml`). Install optional extras only if you need them:

```bash
# Reference retrieval/LLM adapters (rank-bm25, sentence-transformers, qdrant-client, litellm)
uv pip install "retrivellum[rag]"

# Optional model-judged evaluation adapter (ragas)
uv pip install "retrivellum[eval]"
```

### Docker

```bash
docker build -t retrivellum:0.1.0 .
docker run --rm retrivellum:0.1.0 --version
docker run --rm -v "${PWD}:/workspace" retrivellum:0.1.0 demo --output-dir /workspace/demo-out
```

### From Source

```bash
git clone https://github.com/jeromeprince777/retrivellum.git
cd retrivellum
uv sync --locked
uv run retrivellum --version
```

## 60-Second Offline Demonstration

Run the bundled 32-case synthetic regression demonstration from any directory:

```bash
retrivellum demo --output-dir ./demo-out
```

This executes:
1. A strong `hybrid` baseline (`chunk_size=260`, `chunk_overlap=60`, `top_k=5`, reranker enabled).
2. A regressed `vector` candidate (`chunk_size=120`, `chunk_overlap=15`, `top_k=3`, `rerank_top_k=2`, reranker dropping `refund-policy`, first-chunk context truncation, and `1.35x` latency multiplier).
3. Paired comparison, Unicode span alignment, stage diagnostics, and quality-gate evaluation.
4. Generation of `./demo-out/retrivellum-demo-report.html`, `baseline.json`, `candidate.json`, and `comparison.json`.

## Step-by-Step Workflow on Your Own Pipeline

1. **Initialize a regression policy:**
   ```bash
   retrivellum init
   ```
2. **Validate your JSONL dataset and source corpus offsets:**
   ```bash
   retrivellum dataset validate datasets/synthetic/dataset.jsonl \
     --corpus datasets/synthetic/corpus.jsonl
   ```
3. **Import traces from your existing RAG system (or run offline configs):**
   ```bash
   retrivellum import my_baseline_traces.jsonl --output baseline.json
   retrivellum import my_candidate_traces.jsonl --output candidate.json
   ```
4. **Compare runs and inspect a regressed query:**
   ```bash
   retrivellum compare baseline.json candidate.json --dataset dataset.jsonl --output comparison.json
   retrivellum explain --query q001 --comparison comparison.json
   ```
5. **Enforce the CI quality gate and export reports:**
   ```bash
   retrivellum gate \
     --policy retrivellum.yaml \
     --comparison comparison.json \
     --report-html report.html \
     --report-md summary.md
   ```
