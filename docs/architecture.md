# Retrivellum Architecture

## Overview

Retrivellum is a modular, local-first RAG regression testing and debugging toolkit built around portable schemas, chunk-ID-independent source-span alignment, stage-by-stage trace comparison, and deterministic CI quality gates.

```text
Evaluation Dataset (JSONL) ──┐
                             ├──> Trace Validator & Manifest ──> Retrieval & Gen Metrics
Baseline / Candidate Traces ─┘              │
                                            ├──> Source-Level Evidence Alignment
                                            │         (Unicode half-open spans, union coverage)
                                            ▼
                                  Comparison & Ranking Engine
                                            │
                                            ├──> Stage-Level Regression Diagnostics
                                            ├──> Policy Quality Gate (PASS / FAIL / INCONCLUSIVE)
                                            └──> Reporters (Terminal, JSON, Markdown, Offline HTML)
```

## Module Layout (`src/retrivellum/`)

| Package | Responsibility |
|---|---|
| `schemas/` | Versioned Pydantic v2 schemas for evaluation datasets, RAG traces, manifests, and comparison diffs. |
| `datasets/` | Streaming JSONL dataset loader, offset/ID/reference validator, and size/path guards. |
| `traces/` | Baseline/candidate JSONL & JSON trace ingestion, manifest hashing, and provenance validation. |
| `alignment/` | Source-span interval algebra, multi-tier matching (`spans`, `matching`), and union-based coverage (`coverage`). |
| `evaluation/` | Deterministic retrieval metrics (`retrieval`), deterministic generation metrics (`generation`), operational metrics, and paired bootstrap statistics (`statistics`). |
| `comparison/` | Compatibility pre-checks (`engine`), ranked retrieval diffs (`ranking`), and evidence-backed stage diagnostics (`diagnostics`). |
| `policies/` | Safe YAML policy schema and deterministic quality-gate evaluator with exit codes `0`–`4`. |
| `replay/` | Controlled single-variable replay experiments with offline mock safety guards. |
| `adapters/` | External framework trace recorder protocol and lazy-imported optional RAG pipeline adapters. |
| `storage/` | Local SQLite evaluation history and run registry. |
| `security/` | Path traversal guards, input bounds, secret/PII redaction, and offline paid-provider enforcement. |
| `reporters/` | Terminal (`rich`), JSON, Markdown, and standalone offline Jinja2 HTML reporters. |
| `cli.py` | Typer CLI (`retrivellum`) exposing all validation, run, compare, explain, gate, history, and demo commands. |

## Core Invariants

1. **Chunk-ID Independence:** Evidence alignment operates on `(document_id, document_version, start_offset, end_offset, content_hash)` rather than ephemeral chunk identifiers.
2. **Unicode Code-Point Half-Open Spans:** All source offsets follow Python/Unicode code-point `[start_offset, end_offset)` semantics.
3. **No Silent Drops:** Missing baseline/candidate queries, retrieval errors, and evaluation errors are surfaced explicitly in comparison and gate outputs.
4. **Observed vs. Hypothesized Attribution:** Diagnostics strictly separate observed stage transitions (e.g., evidence present after retrieval but removed by reranker) from hypothesized root causes.
5. **Zero-API Core:** Core packages (`pydantic`, `typer`, `rich`, `numpy`, `scipy`, `jinja2`, `pyyaml`) require no external LLM calls or vector databases.
