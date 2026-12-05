"""Baseline vs. candidate comparison engine with strict compatibility validation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.alignment import QueryAlignmentResult, VersionOffsetMapper, align_query_evidence
from retrivellum.comparison.diagnostics import DiagnosticFinding, diagnose_query_regression
from retrivellum.comparison.ranking import QueryRankingDiff, compare_query_rankings
from retrivellum.evaluation.generation import evaluate_query_generation
from retrivellum.evaluation.operational import OperationalSummary, compute_operational_metrics
from retrivellum.evaluation.retrieval import DEFAULT_K, evaluate_query_retrieval
from retrivellum.evaluation.statistics import compute_paired_stats
from retrivellum.schemas.comparison import (
    ComparisonCompatibility,
    MetricDelta,
    PipelineConfigDiff,
    QueryComparisonStatus,
    RunManifest,
)
from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.schemas.trace import (
    EvaluationScoreRecord,
    QueryTrace,
    RunTrace,
    TraceError,
    are_similarity_scores_comparable,
)
from retrivellum.traces.manifest import build_run_manifest

_LOWER_IS_BETTER_METRICS = frozenset(
    {
        "duplicate_retrieval_rate",
        "retrieval_ms",
        "rerank_ms",
        "generation_ms",
        "total_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "estimated_cost_usd",
        "request_failure_rate",
    }
)


class ComparisonOptions(BaseModel):
    """Configuration options controlling baseline vs. candidate comparison."""

    model_config = ConfigDict(extra="forbid")

    require_matching_dataset: bool = True
    require_matching_corpus: bool = True
    allow_corpus_change: bool = False
    k: int = Field(default=DEFAULT_K, gt=0)
    approx_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    bootstrap_resamples: int = Field(default=2000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    seed: int = 42


class QueryComparisonResult(BaseModel):
    """Per-query comparison output combining metrics, alignment, rankings, and errors."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    question: str | None = None
    tags: list[str] = Field(default_factory=list)
    category: str | None = None
    answerable: bool = True
    status: QueryComparisonStatus
    baseline_metrics: dict[str, EvaluationScoreRecord] = Field(default_factory=dict)
    candidate_metrics: dict[str, EvaluationScoreRecord] = Field(default_factory=dict)
    metric_deltas: dict[str, MetricDelta] = Field(default_factory=dict)
    alignment: QueryAlignmentResult | None = None
    ranking_diff: QueryRankingDiff | None = None
    baseline_errors: list[TraceError] = Field(default_factory=list)
    candidate_errors: list[TraceError] = Field(default_factory=list)
    findings: list[DiagnosticFinding] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    """Complete aggregate and per-query comparison between baseline and candidate runs."""

    model_config = ConfigDict(extra="forbid")

    baseline_manifest: RunManifest
    candidate_manifest: RunManifest
    compatibility: ComparisonCompatibility
    config_diff: PipelineConfigDiff
    aggregate_deltas: dict[str, MetricDelta] = Field(default_factory=dict)
    baseline_operational: OperationalSummary
    candidate_operational: OperationalSummary
    status_counts: dict[str, int] = Field(default_factory=dict)
    total_cases: int = Field(ge=0)
    evaluated_cases: int = Field(ge=0)
    case_coverage: float = Field(ge=0.0, le=1.0)
    per_query: list[QueryComparisonResult] = Field(default_factory=list)
    diagnostics: list[DiagnosticFinding] = Field(default_factory=list)


def diff_pipeline_configs(baseline: RunTrace, candidate: RunTrace) -> PipelineConfigDiff:
    """Compute structured differences between baseline and candidate PipelineProvenance."""
    base_dict = baseline.pipeline.model_dump(mode="json")
    cand_dict = candidate.pipeline.model_dump(mode="json")
    changed: dict[str, tuple[Any, Any]] = {}

    all_keys = sorted(set(base_dict.keys()).union(cand_dict.keys()))
    for key in all_keys:
        b_val = base_dict.get(key)
        c_val = cand_dict.get(key)
        if b_val != c_val:
            changed[key] = (b_val, c_val)

    scores_ok, reason = are_similarity_scores_comparable(baseline.pipeline, candidate.pipeline)
    return PipelineConfigDiff(
        changed_fields=changed,
        raw_scores_comparable=scores_ok,
        raw_score_note=reason,
    )


def check_comparison_compatibility(
    baseline: RunTrace,
    candidate: RunTrace,
    cases: Sequence[EvaluationCase] | None = None,
    options: ComparisonOptions | None = None,
) -> ComparisonCompatibility:
    """Validate dataset, corpus, schema, evaluator, and question compatibility."""
    opts = options or ComparisonOptions()
    incompatibilities: list[str] = []
    warnings: list[str] = []
    limitations: list[str] = []
    corpus_changed = False

    base_major = baseline.schema_version.split(".")[0]
    cand_major = candidate.schema_version.split(".")[0]
    if base_major != cand_major:
        incompatibilities.append(
            f"Incompatible trace schema major versions: "
            f"{baseline.schema_version} vs {candidate.schema_version}"
        )

    if opts.require_matching_dataset:
        if baseline.dataset_hash and candidate.dataset_hash:
            if baseline.dataset_hash != candidate.dataset_hash:
                incompatibilities.append(
                    f"Dataset hash mismatch: {baseline.dataset_hash} vs {candidate.dataset_hash}"
                )
        elif (
            baseline.dataset_id
            and candidate.dataset_id
            and baseline.dataset_id != candidate.dataset_id
        ):
            incompatibilities.append(
                f"Dataset ID mismatch: '{baseline.dataset_id}' vs '{candidate.dataset_id}'"
            )

    # Corpus comparison check
    corpus_hash_mismatch = (
        baseline.corpus_hash is not None
        and candidate.corpus_hash is not None
        and baseline.corpus_hash != candidate.corpus_hash
    )
    corpus_ver_mismatch = (
        baseline.corpus_version is not None
        and candidate.corpus_version is not None
        and baseline.corpus_version != candidate.corpus_version
    )
    if corpus_hash_mismatch or corpus_ver_mismatch:
        corpus_changed = True
        msg = (
            f"Corpus changed between runs "
            f"(version {baseline.corpus_version!r} -> {candidate.corpus_version!r}, "
            f"hash {baseline.corpus_hash!r} -> {candidate.corpus_hash!r})"
        )
        if opts.allow_corpus_change or not opts.require_matching_corpus:
            limitations.append(
                f"{msg}; span-exact comparison requires explicit version offset mappings"
            )
            warnings.append(msg)
        else:
            incompatibilities.append(msg)

    # Evaluator provenance consistency on pre-recorded model-judged metrics
    base_by_id = {q.query_id: q for q in baseline.queries}
    cand_by_id = {q.query_id: q for q in candidate.queries}
    shared_ids = sorted(set(base_by_id.keys()).intersection(cand_by_id.keys()))

    for qid in shared_ids:
        bq = base_by_id[qid]
        cq = cand_by_id[qid]
        if (
            bq.question is not None
            and cq.question is not None
            and bq.question.strip() != cq.question.strip()
        ):
            incompatibilities.append(
                f"Question text mismatch for query '{qid}' between baseline and candidate"
            )
            break

        b_judged = {
            r.metric_name: (r.evaluator_model, r.evaluator_version, r.evaluator_prompt_version)
            for r in bq.evaluation_results
            if r.measurement_kind == "model_judged"
        }
        for r in cq.evaluation_results:
            if r.measurement_kind == "model_judged" and r.metric_name in b_judged:
                c_sig = (r.evaluator_model, r.evaluator_version, r.evaluator_prompt_version)
                if b_judged[r.metric_name] != c_sig:
                    incompatibilities.append(
                        f"Evaluator configuration changed for '{r.metric_name}' on query '{qid}': "
                        f"{b_judged[r.metric_name]} vs {c_sig}"
                    )
                    break

    if cases is not None:
        case_map = {c.query_id: c for c in cases}
        for qid, q in base_by_id.items():
            if qid in case_map and q.question is not None and q.question != case_map[qid].question:
                incompatibilities.append(
                    f"Baseline question mismatch against dataset for query '{qid}'"
                )
                break
        for qid, q in cand_by_id.items():
            if qid in case_map and q.question is not None and q.question != case_map[qid].question:
                incompatibilities.append(
                    f"Candidate question mismatch against dataset for query '{qid}'"
                )
                break

    if not shared_ids:
        incompatibilities.append("No overlapping query IDs between baseline and candidate runs")

    scores_ok, score_reason = are_similarity_scores_comparable(
        baseline.pipeline, candidate.pipeline
    )
    if not scores_ok:
        limitations.append(f"Raw retrieval score comparison disabled: {score_reason}")

    return ComparisonCompatibility(
        compatible=len(incompatibilities) == 0,
        corpus_changed=corpus_changed,
        scores_comparable=scores_ok,
        score_comparability_reason=score_reason,
        incompatibilities=incompatibilities,
        warnings=warnings,
        limitations=limitations,
    )


def _compute_query_metrics(
    case: EvaluationCase | None,
    trace: QueryTrace,
    k: int,
) -> dict[str, EvaluationScoreRecord]:
    records: dict[str, EvaluationScoreRecord] = {}
    if case is not None:
        for rec in evaluate_query_retrieval(case, trace, k=k):
            records[rec.metric_name] = rec
        for rec in evaluate_query_generation(case, trace):
            records[rec.metric_name] = rec

    # Preserve pre-computed model-judged/custom records without overwriting deterministic metrics
    for rec in trace.evaluation_results:
        if rec.metric_name not in records:
            records[rec.metric_name] = rec

    if trace.stage_durations.total_ms is not None:
        records["total_ms"] = EvaluationScoreRecord(
            metric_name="total_ms",
            value=trace.stage_durations.total_ms,
            measurement_kind="deterministic",
            relevance_unit="system",
        )
    if trace.cost_estimate.estimated_cost_usd is not None:
        records["estimated_cost_usd"] = EvaluationScoreRecord(
            metric_name="estimated_cost_usd",
            value=trace.cost_estimate.estimated_cost_usd,
            measurement_kind="deterministic",
            relevance_unit="system",
        )
    return records


def _classify_query_status(
    deltas: dict[str, MetricDelta],
    alignment: QueryAlignmentResult | None,
    tolerance: float = 1e-6,
) -> QueryComparisonStatus:
    primary_metrics = [
        "evidence_coverage",
        "recall_at_5",
        "recall_at_3",
        "recall_at_10",
        "mrr",
        "ndcg_at_5",
        "exact_match",
        "token_f1",
        "abstention_accuracy",
    ]
    regressed = False
    improved = False

    if alignment is not None and alignment.coverage_delta is not None:
        if alignment.coverage_delta < -tolerance:
            regressed = True
        elif alignment.coverage_delta > tolerance:
            improved = True

    for name, delta in deltas.items():
        if delta.absolute_delta is None:
            continue
        if name not in primary_metrics and not name.startswith(("recall_at_", "ndcg_at_")):
            continue
        if delta.absolute_delta < -tolerance:
            regressed = True
        elif delta.absolute_delta > tolerance:
            improved = True

    if regressed:
        return "regressed"
    if improved:
        return "improved"
    return "unchanged"


def compare_runs(
    baseline: RunTrace,
    candidate: RunTrace,
    cases: Sequence[EvaluationCase] | None = None,
    *,
    options: ComparisonOptions | None = None,
    version_mapper: VersionOffsetMapper | None = None,
) -> ComparisonReport:
    """Compare baseline and candidate RunTrace bundles across metrics, alignment, and rankings."""
    opts = options or ComparisonOptions()
    case_map = {c.query_id: c for c in cases} if cases is not None else {}

    compatibility = check_comparison_compatibility(baseline, candidate, cases, opts)
    config_diff = diff_pipeline_configs(baseline, candidate)

    base_by_id = {q.query_id: q for q in baseline.queries}
    cand_by_id = {q.query_id: q for q in candidate.queries}

    ordered_qids: list[str] = list(
        dict.fromkeys([*case_map.keys(), *base_by_id.keys(), *cand_by_id.keys()])
    )

    per_query: list[QueryComparisonResult] = []
    metric_pairs: dict[str, tuple[list[float], list[float], str, str]] = {}
    status_counts: dict[str, int] = {}
    evaluated_cases = 0

    for qid in ordered_qids:
        case = case_map.get(qid)
        bq = base_by_id.get(qid)
        cq = cand_by_id.get(qid)

        question = (
            case.question
            if case is not None
            else (bq.question if bq and bq.question else (cq.question if cq else None))
        )
        tags = list(case.tags) if case is not None else []
        category = case.category if case is not None else None
        answerable = case.answerable if case is not None else True

        if bq is None:
            status: QueryComparisonStatus = "missing_baseline"
            status_counts[status] = status_counts.get(status, 0) + 1
            per_query.append(
                QueryComparisonResult(
                    query_id=qid,
                    question=question,
                    tags=tags,
                    category=category,
                    answerable=answerable,
                    status=status,
                    candidate_errors=list(cq.errors) if cq else [],
                    notes=["Query missing from baseline run"],
                )
            )
            continue

        if cq is None:
            status = "missing_candidate"
            status_counts[status] = status_counts.get(status, 0) + 1
            per_query.append(
                QueryComparisonResult(
                    query_id=qid,
                    question=question,
                    tags=tags,
                    category=category,
                    answerable=answerable,
                    status=status,
                    baseline_errors=list(bq.errors),
                    notes=["Query missing from candidate run"],
                )
            )
            continue

        b_metrics = _compute_query_metrics(case, bq, opts.k)
        c_metrics = _compute_query_metrics(case, cq, opts.k)

        has_eval_error = any(
            r.error is not None for r in (*b_metrics.values(), *c_metrics.values())
        )
        has_sys_error = bool(bq.errors or cq.errors)

        alignment = align_query_evidence(
            case,
            bq,
            cq,
            version_mapper=version_mapper,
            approx_threshold=opts.approx_threshold,
        )
        ranking_diff = compare_query_rankings(bq, cq)

        q_deltas: dict[str, MetricDelta] = {}
        shared_metrics = sorted(set(b_metrics.keys()).intersection(c_metrics.keys()))
        for m_name in shared_metrics:
            b_rec = b_metrics[m_name]
            c_rec = c_metrics[m_name]
            if b_rec.value is not None and c_rec.value is not None:
                abs_d = c_rec.value - b_rec.value
                rel_d = (abs_d / b_rec.value) if abs(b_rec.value) > 1e-12 else None
                q_deltas[m_name] = MetricDelta(
                    metric_name=m_name,
                    measurement_kind=c_rec.measurement_kind,
                    relevance_unit=c_rec.relevance_unit,
                    baseline_value=b_rec.value,
                    candidate_value=c_rec.value,
                    absolute_delta=round(abs_d, 6),
                    relative_delta=round(rel_d, 6) if rel_d is not None else None,
                    sample_count=1,
                )
                if not has_sys_error:
                    b_list, c_list, _, _ = metric_pairs.setdefault(
                        m_name,
                        ([], [], c_rec.measurement_kind, c_rec.relevance_unit),
                    )
                    b_list.append(b_rec.value)
                    c_list.append(c_rec.value)

        notes: list[str] = list(alignment.warnings)
        if not compatibility.compatible:
            status = "incomparable"
            notes.extend(compatibility.incompatibilities)
        elif has_sys_error:
            status = "system_error"
            notes.append("System or pipeline stage error occurred during execution")
        elif has_eval_error:
            status = "evaluation_error"
            notes.append("Evaluator error recorded on query metrics")
        else:
            evaluated_cases += 1
            status = _classify_query_status(q_deltas, alignment)

        status_counts[status] = status_counts.get(status, 0) + 1
        q_result = QueryComparisonResult(
            query_id=qid,
            question=question,
            tags=tags,
            category=category,
            answerable=answerable,
            status=status,
            baseline_metrics=b_metrics,
            candidate_metrics=c_metrics,
            metric_deltas=q_deltas,
            alignment=alignment,
            ranking_diff=ranking_diff,
            baseline_errors=list(bq.errors),
            candidate_errors=list(cq.errors),
            notes=sorted(set(notes)),
        )
        q_findings = diagnose_query_regression(q_result, case, bq, cq)
        q_result = q_result.model_copy(update={"findings": q_findings})
        per_query.append(q_result)

    aggregate_deltas: dict[str, MetricDelta] = {}
    for m_name, (b_vals, c_vals, m_kind, rel_unit) in sorted(metric_pairs.items()):
        higher_is_better = m_name not in _LOWER_IS_BETTER_METRICS
        stats = compute_paired_stats(
            b_vals,
            c_vals,
            higher_is_better=higher_is_better,
            n_resamples=opts.bootstrap_resamples,
            confidence=opts.confidence_level,
            seed=opts.seed,
        )
        rel_delta = (
            (stats.mean_delta / stats.mean_baseline) if abs(stats.mean_baseline) > 1e-12 else None
        )
        aggregate_deltas[m_name] = MetricDelta(
            metric_name=m_name,
            measurement_kind=m_kind,  # type: ignore[arg-type]
            relevance_unit=rel_unit,  # type: ignore[arg-type]
            baseline_value=round(stats.mean_baseline, 6),
            candidate_value=round(stats.mean_candidate, 6),
            absolute_delta=round(stats.mean_delta, 6),
            relative_delta=round(rel_delta, 6) if rel_delta is not None else None,
            ci_lower=round(stats.ci_lower, 6) if stats.ci_lower is not None else None,
            ci_upper=round(stats.ci_upper, 6) if stats.ci_upper is not None else None,
            sample_count=stats.sample_count,
        )

    total_cases = len(ordered_qids)
    coverage = (evaluated_cases / total_cases) if total_cases > 0 else 0.0
    all_diagnostics = [finding for q_res in per_query for finding in q_res.findings]

    return ComparisonReport(
        baseline_manifest=build_run_manifest(baseline),
        candidate_manifest=build_run_manifest(candidate),
        compatibility=compatibility,
        config_diff=config_diff,
        aggregate_deltas=aggregate_deltas,
        baseline_operational=compute_operational_metrics(baseline.queries),
        candidate_operational=compute_operational_metrics(candidate.queries),
        status_counts=status_counts,
        total_cases=total_cases,
        evaluated_cases=evaluated_cases,
        case_coverage=round(coverage, 6),
        per_query=per_query,
        diagnostics=all_diagnostics,
    )
