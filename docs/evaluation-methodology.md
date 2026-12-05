# Evaluation Methodology

## Measurement Classification

Retrivellum strictly separates three classes of measurements:

1. **Deterministic (`measurement_kind="deterministic"`):** Exact mathematical calculations over retrieved documents, source-span intervals, normalized tokens, citations, and latency/token logs. Zero LLM calls required.
2. **Heuristic (`measurement_kind="heuristic"`):** Deterministic rule-based approximations (for example, approximate span text alignment when source offsets are missing).
3. **Model-Judged (`measurement_kind="model_judged"`):** Optional LLM-as-a-judge scores (such as Ragas Faithfulness or Factual Correctness), always tagged with `evaluator_model`, `evaluator_version`, and any evaluation errors.

## Relevance Units

| Metric | Relevance Unit | Deduplication / Edge-Case Behavior |
|---|---|---|
| `precision_at_k` | `document` | Deduplicates `document_id` at first occurrence; returns `0.0` on empty retrieval. |
| `recall_at_k` | `document` | Deduplicates `document_id`; returns `None` if no relevant documents exist. |
| `hit_rate_at_k` | `document` | Binary `1.0`/`0.0`; returns `None` if unlabeled/unanswerable. |
| `mrr` / `map` | `document` | Deduplicated rank order; prevents duplicate chunk crowding from inflating scores. |
| `ndcg_at_k` | `document` | Uses $(2^{rel_i} - 1) / \log_2(i + 1)$ divided by ideal DCG@K. |
| `evidence_coverage` | `evidence_span` | Union of overlapping `[start_offset, end_offset)` intervals; bounded to `[0.0, 1.0]`. |
| `duplicate_retrieval_rate` | `chunk` | Fraction of retrieved candidates duplicating an earlier `(document_id, start, end)`. |
| `exact_match` / `token_f1` | `response` | Lowercased, punctuation-stripped whitespace-normalized comparison. |
| `citation_validity` | `response` | Fraction of emitted citations actually present in `final_context`. |
| `abstention_accuracy` | `response` | Verifies abstention on `answerable=False` and non-abstention on `answerable=True`. |

## Operational Methodology

- **Latency Percentiles:** Linear interpolation (`numpy.percentile`) over non-null query latencies. When `total_ms` is absent, stage durations (`retrieval_ms + rerank_ms + generation_ms`) are summed when available.
- **Paired Bootstrap Confidence Intervals:** Uses deterministic seeded percentile bootstrap resampling (`seed=42`, `n_resamples=2000`) over paired per-query deltas (`candidate - baseline`). Returns `(None, None)` when paired sample count `< 2`.
