# Configuration Reference

## 1. Environment Variables (`RETRIVELLUM_*`)

| Variable | Default | Description |
|---|---|---|
| `RETRIVELLUM_OFFLINE` | `true` | Blocks all external paid LLM/judge calls (`EnsurePaidInferenceAuthorized` raises `PaidProviderBlockedError`). Set to `false` only when intentionally enabling external providers. |
| `RETRIVELLUM_ALLOW_PAID_INFERENCE` | `false` | Second required opt-in flag (`true`) before `LiteLLMOptionalGenerator`, `RagasEvaluationAdapter`, or paid replay can execute. |
| `RETRIVELLUM_REDACT_SECRETS` | `true` | Redacts API keys (`sk-*`, `gh[pousr]_*`, `AKIA*`), Bearer tokens, PEM private keys, email addresses, and SSN patterns in exported HTML/Markdown reports. |
| `RETRIVELLUM_MAX_INPUT_MB` | `50` | Maximum allowed file size in MiB for dataset, corpus, trace, and policy YAML loaders. |
| `RETRIVELLUM_HISTORY_DB` | `.retrivellum/history.db` | Default path for the local SQLite evaluation history registry. |

See [.env.example](../.env.example).

## 2. Regression Policy (`retrivellum.yaml`)

Policies are parsed with `yaml.safe_load` and validated by `RegressionPolicy` (`src/retrivellum/policies/schema.py`). See [retrivellum.example.yaml](../retrivellum.example.yaml).

```yaml
version: 1

comparison:
  require_matching_dataset: true
  require_matching_corpus: true
  allow_corpus_change: false
  minimum_case_coverage: 0.95

metrics:
  recall_at_5:
    direction: higher          # "higher" or "lower"
    max_absolute_drop: 0.03    # fail if (baseline - candidate) > 0.03
    # max_relative_drop: 0.10
    # min_value: 0.80
    missing_policy: inconclusive  # "fail" | "inconclusive" | "ignore"

  p95_latency_ms:
    direction: lower
    max_relative_increase: 0.20
    # max_absolute_increase: 50.0
    # max_value: 500.0

critical_cases:
  tags:
    - critical
  fail_on_evidence_loss: true
  max_coverage_drop: 0.0

gate:
  fail_on_inconclusive: true
  max_system_error_rate: 0.05
```

### Rule Semantics
- `comparison.minimum_case_coverage`: If `evaluated_cases / total_cases` falls below this floor, the gate returns `INCONCLUSIVE` (exit code `2` when `fail_on_inconclusive: true`).
- `critical_cases`: Any query carrying one of `tags` fails immediately (`FAIL`, exit code `1`) if its `evidence_coverage` drops more than `max_coverage_drop` or an expected source document goes missing.
- `missing_policy`: Prevents missing mandatory metrics from silently passing (`inconclusive` by default).

## 3. Pipeline Run Config (`PipelineRunConfig`)

Used by `retrivellum run --config <file.yaml>` (`src/retrivellum/config.py`):

| Field | Default | Description |
|---|---|---|
| `version` | `1` | Schema version (must be `1`). |
| `run_id` | required | Unique identifier recorded on `RunTrace`. |
| `dataset_path` | required | Path to evaluation JSONL dataset. |
| `corpus_path` | required | Path to source corpus JSONL documents. |
| `output_path` | `None` | Optional default destination for `RunTrace` JSON. |
| `retrieval_strategy` | `hybrid` | `"keyword"`, `"vector"`, `"hybrid"`, or `"degraded"`. |
| `chunk_size` | `280` | Chunk window size in Unicode code points (`> 20`). |
| `chunk_overlap` | `60` | Overlap in code points (`< chunk_size`). |
| `top_k` | `5` | Retrieval candidate cutoff (`> 0`). |
| `use_reranker` | `true` | Enables deterministic reranking stage. |
| `rerank_top_k` | `4` | Post-rerank candidate cutoff. |
| `max_context_chunks` | `4` | Context items passed to generation. |
| `generation_mode` | `deterministic_mock` | Offline runner permits `"deterministic_mock"` only. |
| `simulate_reranker_drop_doc` | `None` | Controlled fault-injection: drops a document ID during reranking. |
| `simulate_context_truncation` | `false` | Controlled fault-injection: truncates the first context item. |
| `simulate_latency_multiplier` | `1.0` | Multiplies recorded stage latencies for latency-gate testing. |
