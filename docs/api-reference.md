# Python API Reference

All public modules under `retrivellum` carry PEP 561 type annotations (`py.typed`) verified with Pyright.

## `retrivellum.schemas`

Core Pydantic v2 contracts:
- Dataset: `EvaluationCase`, `EvidenceSpan`, `DatasetManifest`, `OFFSET_CONVENTION`, `compute_dataset_hash`
- Trace: `RunTrace`, `QueryTrace`, `PipelineProvenance`, `ChunkingConfig`, `RetrievedCandidate`, `ContextItem`, `StageDurations`, `TokenUsage`, `CostEstimate`, `TraceError`, `EvaluationScoreRecord`, `are_similarity_scores_comparable`
- Comparison: `RunManifest`, `ComparisonCompatibility`, `MetricDelta`, `PipelineConfigDiff`, `QueryComparisonStatus`
- Schema Export: `SCHEMA_MODELS`, `export_json_schema`, `export_all_json_schemas`

## `retrivellum.datasets` & `retrivellum.traces`

- `load_corpus_jsonl(path, *, base_dir=None, max_bytes=None) -> dict[str, CorpusDocument]`
- `load_dataset_jsonl(path, *, base_dir=None, max_bytes=None) -> list[EvaluationCase]`
- `validate_dataset(path, *, corpus_path=None, ...) -> DatasetValidationResult`
- `load_run_trace(path, *, run_id=None, pipeline=None, ...) -> RunTrace`
- `save_run_trace(trace, path) -> Path`
- `build_run_manifest(trace) -> RunManifest`

## `retrivellum.alignment`

Chunk-ID-independent source-span alignment:
- `SpanInterval`, `merge_span_intervals`, `union_span_length`, `subtract_span_intervals`, `map_span_across_versions`
- `score_candidate_pair`, `match_candidate_sets`, `CandidateMatch`
- `align_query_evidence(case, baseline_trace, candidate_trace, *, stage="effective", version_mapper=None, semantic_similarity_fn=None, approx_threshold=0.45) -> QueryAlignmentResult`

## `retrivellum.evaluation`

- Retrieval: `precision_at_k`, `recall_at_k`, `hit_rate_at_k`, `reciprocal_rank`, `average_precision`, `ndcg_at_k`, `duplicate_retrieval_rate`, `span_evidence_coverage`, `relevant_evidence_retention_and_loss`, `compute_rank_displacement`, `evaluate_query_retrieval`, `aggregate_retrieval_metrics`
- Generation: `exact_match`, `normalized_token_f1`, `citation_validity`, `expected_citation_coverage`, `abstention_accuracy`, `evaluate_query_generation`
- Operational & Statistics: `compute_operational_metrics`, `bootstrap_delta_ci`, `compute_paired_stats`
- Optional Model-Judged: `RagasEvaluationAdapter`, `SUPPORTED_RAGAS_METRICS`

## `retrivellum.comparison`

- `check_comparison_compatibility(baseline, candidate, cases=None, options=None) -> ComparisonCompatibility`
- `diff_pipeline_configs(baseline, candidate) -> PipelineConfigDiff`
- `compare_query_rankings(baseline, candidate) -> QueryRankingDiff`
- `compare_runs(baseline, candidate, cases=None, *, options=None, version_mapper=None) -> ComparisonReport`
- `diagnose_query_regression(...) -> list[DiagnosticFinding]`
- `diagnose_comparison(report, baseline, candidate, cases=None) -> list[DiagnosticFinding]`

## `retrivellum.policies`

- `load_policy_yaml(path, *, base_dir=None, max_bytes=None) -> RegressionPolicy`
- `evaluate_quality_gate(report, policy) -> GateEvaluationResult`
- Exit code constants: `EXIT_PASS` (`0`), `EXIT_FAIL` (`1`), `EXIT_INCONCLUSIVE` (`2`), `EXIT_INVALID_CONFIG` (`3`), `EXIT_OPERATIONAL_FAILURE` (`4`)

## `retrivellum.reporters`

- `render_html_report` / `write_html_report`
- `render_markdown_report` / `write_markdown_report`
- `render_json_report` / `write_json_report`
- `render_comparison_terminal` / `render_query_explanation_terminal`

## `retrivellum.adapters`, `retrivellum.replay`, `retrivellum.storage`, `retrivellum.security`

- `TraceRecorder`, `RetrieverAdapter`, `GeneratorAdapter`, `run_offline_pipeline`
- Lazy optional adapters: `BM25OptionalRetriever`, `SentenceTransformerOptionalEmbedder`, `QdrantOptionalRetriever`, `LiteLLMOptionalGenerator`
- Controlled replay: `run_controlled_replay(baseline, candidate, cases, config, *, generator_fn=None) -> ReplayExperimentResult`
- Persistence: `HistoryStore(db_path)`
- Security: `ensure_safe_path`, `enforce_file_size_limit`, `ensure_paid_inference_authorized`, `redact_sensitive_text`, `wrap_untrusted_evidence`
