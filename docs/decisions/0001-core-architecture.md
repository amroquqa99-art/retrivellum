# ADR 0001: Core Architecture and Dependency Isolation

- **Status:** Accepted
- **Date:** 2026-12-05
- **Issue:** #2

## Context

RAG evaluation and regression tools frequently bundle heavy machine-learning frameworks (`torch`, `transformers`, `sentence-transformers`), vector database clients, and LLM provider SDKs into their base installation. This slows CI installation, inflates container sizes, and encourages nondeterministic LLM-judge tests in routine pull requests.

## Decision

1. **Minimal Core Dependencies:** Base `retrivellum` depends only on `pydantic`, `typer`, `rich`, `numpy`, `scipy`, `jinja2`, and `pyyaml`, plus Python's standard library (`sqlite3`, `hashlib`, `json`, `re`, `pathlib`).
2. **Optional Extras with Lazy Imports:** Integrations (`qdrant-client`, `sentence-transformers`, `rank-bm25`, `litellm`, `ragas`) live in `[project.optional-dependencies]` (`rag`, `eval`, `all`) and are imported lazily inside adapter modules with clear installation error messages when absent.
3. **Offline-First Safety:** Paid inference calls are disabled by default (`RETRIVELLUM_OFFLINE=true`, `RETRIVELLUM_ALLOW_PAID_INFERENCE=false`) and require explicit opt-in authorization.
4. **Versioned Portable JSONL/JSON Schemas:** All dataset and trace ingestion operates on documented Pydantic schemas rather than framework-specific in-memory objects.

## Consequences

- `uv sync --locked` and CI test runs complete in seconds without GPU or model downloads.
- External RAG applications in any framework (LangChain, LlamaIndex, custom Python, Node/Go services) can emit Retrivellum JSONL traces without adopting a specific runtime stack.
- Optional ML/LLM integrations require defensive runtime import checks and dedicated mocked unit tests.
