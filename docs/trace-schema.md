# Retrivellum Dataset & Trace Schemas

## Offset Convention

All character offsets in Retrivellum datasets and traces use **Unicode code-point offsets and half-open intervals** `[start_offset, end_offset)`:

- `start_offset >= 0`
- `end_offset > start_offset`
- In Python, `source_text[start_offset:end_offset]` extracts the exact referenced span.
- If `EvidenceSpan.text` is supplied, its length in Unicode code points must equal `end_offset - start_offset`.

## Evaluation Dataset Schema (`EvaluationCase`)

Datasets use JSONL (one JSON object per line). Each `EvaluationCase` distinguishes **unanswerable questions** from **questions lacking relevance labels**:

- `answerable: false` means the corpus does not contain an answer; `relevant_document_ids` and `expected_evidence` must be empty.
- `relevance_labeled: false` means ground-truth retrieval labels were not annotated for that query.

Example JSONL row:

```json
{
  "query_id": "q001",
  "question": "What is the refund eligibility period?",
  "reference_answer": "30 days",
  "relevant_document_ids": ["refund-policy"],
  "expected_evidence": [
    {
      "document_id": "refund-policy",
      "document_version": "v1",
      "start_offset": 120,
      "end_offset": 185
    }
  ],
  "answerable": true,
  "category": "exact_fact",
  "tags": ["policy", "critical"],
  "dataset_version": "1.0.0"
}
```

## RAG Trace Schema (`RunTrace` & `QueryTrace`)

`RunTrace` records run-level provenance (`dataset_hash`, `corpus_hash`, `pipeline_config_hash`, `git_commit_sha`, `pipeline`) and explicitly tracks any unpopulated fields in `missing_fields`.

Each `QueryTrace` captures stage-by-stage execution:

1. `retrieved_candidates` (`list[RetrievedCandidate]`)
2. `reranked_candidates` (`list[RetrievedCandidate] | None` — `None` indicates no reranker ran; `[]` indicates the reranker filtered out every candidate)
3. `final_context` (`list[ContextItem]`, tracking `context_position` and `truncated`)
4. `generated_response` & `citations`
5. `stage_durations`, `token_usage`, `cost_estimate`
6. `errors` (`TraceError` with explicit `stage`)
7. `evaluation_results` (`EvaluationScoreRecord` distinguishing `"deterministic"`, `"model_judged"`, and `"heuristic"`).

## Score Comparability Guardrail

`are_similarity_scores_comparable(baseline, candidate)` prevents raw retrieval scores from different embedding models, versions, or similarity metrics (`cosine`, `dot`, `l2`, `bm25`, `hybrid`) from being treated as sharing an identical scale.

## Exporting JSON Schemas

```python
from pathlib import Path
from retrivellum.schemas import export_all_json_schemas

export_all_json_schemas(Path("schemas/"))
```
