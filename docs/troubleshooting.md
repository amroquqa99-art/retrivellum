# Troubleshooting

## Gate Exits with Code `2` (`INCONCLUSIVE`)

**Causes:**
1. `case_coverage` is below `comparison.minimum_case_coverage` (default `0.95`) because queries are missing from baseline or candidate or hit runtime errors.
2. `dataset_hash` or `corpus_hash` differs between baseline and candidate runs.
3. A metric listed in `retrivellum.yaml` is missing from evaluated traces (e.g., `p95_latency_ms` when `stage_durations` were omitted, or `evidence_coverage` when `expected_evidence` spans are absent).

**Fix:**
- Inspect `compatibility.incompatibilities` and `violations` via `retrivellum gate --json`.
- If corpus edits were intentional, pass `--allow-corpus-change` on `compare` or set `comparison.allow_corpus_change: true` in `retrivellum.yaml` (noting exact span alignment requires an explicit `version_mapper`).
- Set `missing_policy: ignore` only for optional metrics.

## `PaidProviderBlockedError` When Calling `LiteLLMOptionalGenerator`, `RagasEvaluationAdapter`, or Replay

Retrivellum blocks external paid inference by default to prevent accidental spend in CI or local evaluation.

**Fix:** Only when intentionally running live inference, set:
```bash
export RETRIVELLUM_OFFLINE=false
export RETRIVELLUM_ALLOW_PAID_INFERENCE=true
```
and pass `explicit_opt_in=True` in code.

## `ImportError: Optional dependency '...' is not installed`

Optional integrations (`rank_bm25`, `sentence_transformers`, `qdrant_client`, `litellm`, `ragas`) are excluded from the core wheel.

**Fix:**
```bash
uv pip install "retrivellum[rag]"
uv pip install "retrivellum[eval]"
```

## `SecurityGuardError: Input file exceeds maximum limit` or Path Traversal

Loaders enforce a default 50 MiB limit (`RETRIVELLUM_MAX_INPUT_MB`) and reject paths escaping `base_dir` or containing null bytes.

**Fix:** Increase `RETRIVELLUM_MAX_INPUT_MB` if evaluating large trace bundles, or ensure relative paths resolve inside your workspace directory.

## `unverified` Status on Expected Evidence Spans

When `document_version` changes between `EvaluationCase.expected_evidence` and a candidate's `RetrievedCandidate`, Retrivellum refuses to assume character offsets remain aligned and marks coverage `unverified`.

**Fix:** Re-annotate `expected_evidence` against the updated document version or supply a `VersionOffsetMapper` to `align_query_evidence` / `compare_runs`.
