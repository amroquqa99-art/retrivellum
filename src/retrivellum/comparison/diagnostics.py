"""Evidence-backed stage-level regression diagnosis engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from retrivellum.evaluation.retrieval import span_evidence_coverage
from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.schemas.trace import QueryTrace, RunTrace, TraceStage

if TYPE_CHECKING:
    from retrivellum.comparison.engine import ComparisonReport, QueryComparisonResult

DiagnosticCategory = Literal[
    "expected_source_document_missing",
    "relevant_evidence_span_missing",
    "chunk_boundary_displacement",
    "retrieval_rank_degradation",
    "reranker_induced_evidence_removal",
    "context_truncation",
    "duplicate_context_crowding",
    "irrelevant_context_introduction",
    "generation_correctness_degradation",
    "unsupported_generated_claims",
    "citation_mismatch",
    "latency_regression",
    "cost_regression",
    "evaluator_inconsistency",
    "insufficient_evidence",
]

SeverityLevel = Literal["critical", "high", "medium", "low", "info"]


class DiagnosticFinding(BaseModel):
    """Structured regression finding strictly separating observations from hypotheses."""

    model_config = ConfigDict(extra="forbid")

    category: DiagnosticCategory
    query_id: str
    severity: SeverityLevel
    affected_stage: TraceStage
    observed_summary: str
    hypothesized_cause: str | None = None
    baseline_evidence: list[str] = Field(default_factory=list)
    candidate_evidence: list[str] = Field(default_factory=list)
    associated_metric_changes: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    suggested_investigation: str


def _metric_delta_map(q_res: QueryComparisonResult, keys: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        if k in q_res.metric_deltas and q_res.metric_deltas[k].absolute_delta is not None:
            val = q_res.metric_deltas[k].absolute_delta
            if val is not None:
                out[k] = val
    return out


def diagnose_query_regression(
    q_res: QueryComparisonResult,
    case: EvaluationCase | None,
    baseline_trace: QueryTrace | None,
    candidate_trace: QueryTrace | None,
    *,
    latency_relative_threshold: float = 0.25,
    cost_relative_threshold: float = 0.25,
) -> list[DiagnosticFinding]:
    """Generate evidence-backed stage diagnostic findings for a single query comparison."""
    findings: list[DiagnosticFinding] = []
    qid = q_res.query_id

    if baseline_trace is None or candidate_trace is None:
        side = "baseline" if baseline_trace is None else "candidate"
        findings.append(
            DiagnosticFinding(
                category="insufficient_evidence",
                query_id=qid,
                severity="high",
                affected_stage="system",
                observed_summary=f"Query '{qid}' is missing from {side} trace.",
                hypothesized_cause="Partial run execution or query filtering discrepancy.",
                confidence=1.0,
                suggested_investigation=(
                    "Verify both runs executed the exact same dataset query IDs."
                ),
            )
        )
        return findings

    relevant_docs = set(case.effective_relevant_document_ids()) if case is not None else set()
    is_critical = "critical" in q_res.tags

    # 1. Expected source document missing in candidate retrieval
    base_ret_docs = {c.document_id for c in baseline_trace.retrieved_candidates}
    cand_ret_docs = {c.document_id for c in candidate_trace.retrieved_candidates}
    missing_relevant_docs = sorted(relevant_docs.intersection(base_ret_docs) - cand_ret_docs)
    if missing_relevant_docs:
        findings.append(
            DiagnosticFinding(
                category="expected_source_document_missing",
                query_id=qid,
                severity="critical" if is_critical else "high",
                affected_stage="retrieval",
                observed_summary=(
                    f"Relevant document(s) {missing_relevant_docs} were retrieved in baseline "
                    "but absent from candidate retrieved_candidates."
                ),
                hypothesized_cause=(
                    "Retrieval query formulation, embedding shift, index filter, or top-K "
                    "cutoff excluded the expected document."
                ),
                baseline_evidence=[
                    f"{c.chunk_id} ({c.document_id}@{c.retrieval_rank})"
                    for c in baseline_trace.retrieved_candidates
                    if c.document_id in missing_relevant_docs
                ],
                candidate_evidence=[
                    f"{c.chunk_id} ({c.document_id}@{c.retrieval_rank})"
                    for c in candidate_trace.retrieved_candidates[:5]
                ],
                associated_metric_changes=_metric_delta_map(
                    q_res, ["recall_at_5", "mrr", "evidence_coverage"]
                ),
                confidence=0.95,
                suggested_investigation=(
                    "Inspect retriever index contents, top_k, and similarity scores for the "
                    "missing document IDs."
                ),
            )
        )

    # 2. Reranker-induced evidence removal
    if candidate_trace.reranked_candidates is not None:
        cand_reranked_docs = {c.document_id for c in candidate_trace.reranked_candidates}
        rerank_dropped = sorted(relevant_docs.intersection(cand_ret_docs) - cand_reranked_docs)
        if rerank_dropped:
            findings.append(
                DiagnosticFinding(
                    category="reranker_induced_evidence_removal",
                    query_id=qid,
                    severity="critical" if is_critical else "high",
                    affected_stage="rerank",
                    observed_summary=(
                        f"Relevant document(s) {rerank_dropped} appeared in candidate "
                        "retrieved_candidates but were absent from reranked_candidates."
                    ),
                    hypothesized_cause=(
                        "Reranker scored distractor passages higher or rerank cutoff "
                        "dropped the relevant passage."
                    ),
                    baseline_evidence=[
                        f"{c.chunk_id} ({c.document_id})"
                        for c in baseline_trace.retrieved_candidates
                        if c.document_id in rerank_dropped
                    ],
                    candidate_evidence=[
                        f"retrieved:{c.chunk_id}({c.document_id}@{c.retrieval_rank})"
                        for c in candidate_trace.retrieved_candidates
                        if c.document_id in rerank_dropped
                    ],
                    associated_metric_changes=_metric_delta_map(
                        q_res, ["recall_at_5", "mrr", "evidence_coverage"]
                    ),
                    confidence=0.95,
                    suggested_investigation=(
                        "Run controlled replay without reranking or widen reranker top_k."
                    ),
                )
            )
        elif case is not None and case.expected_evidence:
            ret_cov = span_evidence_coverage(
                case.expected_evidence, candidate_trace.retrieved_candidates
            )
            rerank_cov = span_evidence_coverage(
                case.expected_evidence, candidate_trace.reranked_candidates
            )
            if ret_cov is not None and rerank_cov is not None and rerank_cov < ret_cov - 1e-6:
                findings.append(
                    DiagnosticFinding(
                        category="reranker_induced_evidence_removal",
                        query_id=qid,
                        severity="high",
                        affected_stage="rerank",
                        observed_summary=(
                            f"Candidate evidence span coverage dropped from {ret_cov:.2f} in "
                            f"retrieval to {rerank_cov:.2f} after reranking."
                        ),
                        hypothesized_cause=(
                            "Reranker filtered out chunks covering part of the expected span."
                        ),
                        associated_metric_changes={
                            "evidence_coverage": round(rerank_cov - ret_cov, 4)
                        },
                        confidence=0.9,
                        suggested_investigation=(
                            "Inspect rerank scores on dropped relevant chunks."
                        ),
                    )
                )

    # 3. Context truncation
    if candidate_trace.final_context:
        cand_eff = (
            candidate_trace.reranked_candidates
            if candidate_trace.reranked_candidates is not None
            else candidate_trace.retrieved_candidates
        )
        eff_rel_docs = {c.document_id for c in cand_eff if c.document_id in relevant_docs}
        ctx_docs = {item.document_id for item in candidate_trace.final_context}
        truncated_rel = sorted(eff_rel_docs - ctx_docs)
        explicit_trunc = [
            item.chunk_id
            for item in candidate_trace.final_context
            if item.truncated and item.document_id in relevant_docs
        ]
        if truncated_rel or explicit_trunc:
            findings.append(
                DiagnosticFinding(
                    category="context_truncation",
                    query_id=qid,
                    severity="high",
                    affected_stage="context",
                    observed_summary=(
                        "Relevant evidence in candidate retrieval/rerank was omitted or "
                        f"truncated in final_context (dropped={truncated_rel}, "
                        f"truncated_chunks={explicit_trunc})."
                    ),
                    hypothesized_cause=("Prompt context token budget or max_context_chunks limit."),
                    candidate_evidence=[
                        f"{item.chunk_id}({item.document_id}, truncated={item.truncated})"
                        for item in candidate_trace.final_context
                    ],
                    associated_metric_changes=_metric_delta_map(
                        q_res, ["exact_match", "token_f1", "citation_validity"]
                    ),
                    confidence=0.92,
                    suggested_investigation=(
                        "Increase context token budget or prioritize top relevant chunks."
                    ),
                )
            )

    # 4. Relevant evidence span missing & 5. Chunk boundary displacement
    if q_res.alignment is not None:
        align = q_res.alignment
        partial_links = [lk for lk in align.links if lk.classification == "partially_retained"]
        moved_links = [lk for lk in align.links if lk.classification == "moved"]
        lost_expected = [
            sp for sp in align.expected_span_details if sp.status in ("lost", "partially_retained")
        ]

        if (partial_links or moved_links) and (
            align.coverage_delta is not None and align.coverage_delta < -1e-6
        ):
            findings.append(
                DiagnosticFinding(
                    category="chunk_boundary_displacement",
                    query_id=qid,
                    severity="high" if is_critical else "medium",
                    affected_stage="retrieval",
                    observed_summary=(
                        f"Expected evidence coverage changed by {align.coverage_delta:+.2f} "
                        "while source document remained retrieved with shifted chunk bounds."
                    ),
                    hypothesized_cause=(
                        "Chunk size or overlap change split the answer span across boundaries."
                    ),
                    baseline_evidence=[
                        f"{lk.baseline_chunk_ids} -> {lk.candidate_chunk_ids} ({lk.classification})"
                        for lk in (*partial_links, *moved_links)
                    ],
                    associated_metric_changes={"evidence_coverage": align.coverage_delta},
                    confidence=0.88,
                    suggested_investigation=(
                        "Inspect uncovered_candidate_subspans and adjust chunk_size/overlap."
                    ),
                )
            )
        elif lost_expected and not missing_relevant_docs:
            findings.append(
                DiagnosticFinding(
                    category="relevant_evidence_span_missing",
                    query_id=qid,
                    severity="high" if is_critical else "medium",
                    affected_stage="retrieval",
                    observed_summary=(
                        f"{len(lost_expected)} expected evidence span(s) lost or degraded in "
                        "candidate despite document chunks being present."
                    ),
                    hypothesized_cause=(
                        "Retrieved chunks from the document did not cover the target offset range."
                    ),
                    candidate_evidence=[
                        f"{sp.document_id}[{sp.start_offset}:{sp.end_offset}] "
                        f"cov={sp.candidate_coverage}"
                        for sp in lost_expected
                    ],
                    associated_metric_changes=_metric_delta_map(q_res, ["evidence_coverage"]),
                    confidence=0.9,
                    suggested_investigation="Verify chunk boundaries around uncovered offsets.",
                )
            )

    # 6. Retrieval rank degradation
    if q_res.ranking_diff is not None:
        degraded_rel = [
            t
            for t in q_res.ranking_diff.transitions
            if t.document_id in relevant_docs
            and t.effective_rank_delta is not None
            and t.effective_rank_delta > 0
        ]
        if degraded_rel:
            rank_notes = ", ".join(
                f"{t.document_id} (+{t.effective_rank_delta})" for t in degraded_rel
            )
            findings.append(
                DiagnosticFinding(
                    category="retrieval_rank_degradation",
                    query_id=qid,
                    severity="medium",
                    affected_stage="retrieval",
                    observed_summary=f"Relevant document(s) dropped in rank: {rank_notes}",
                    hypothesized_cause=(
                        "Competing distractors or scoring change pushed relevant chunks lower."
                    ),
                    associated_metric_changes=_metric_delta_map(q_res, ["mrr", "ndcg_at_5"]),
                    confidence=0.9,
                    suggested_investigation=(
                        "Inspect newly higher-ranked documents in candidate trace."
                    ),
                )
            )

    # 7. Duplicate context crowding
    cand_dup_delta = q_res.metric_deltas.get("duplicate_retrieval_rate")
    if (
        cand_dup_delta is not None
        and (cand_dup_delta.candidate_value or 0.0) >= 0.25
        and ((cand_dup_delta.absolute_delta or 0.0) > 0.1)
    ):
        findings.append(
            DiagnosticFinding(
                category="duplicate_context_crowding",
                query_id=qid,
                severity="medium",
                affected_stage="retrieval",
                observed_summary=(
                    f"Duplicate retrieval rate increased from "
                    f"{cand_dup_delta.baseline_value:.2f} to "
                    f"{cand_dup_delta.candidate_value:.2f}."
                ),
                hypothesized_cause=(
                    "High chunk overlap or missing per-document deduplication crowded top-K."
                ),
                associated_metric_changes={
                    "duplicate_retrieval_rate": cand_dup_delta.absolute_delta or 0.0
                },
                confidence=0.9,
                suggested_investigation=(
                    "Enable MMR or per-document chunk deduplication before top-K cutoff."
                ),
            )
        )

    # 8. Irrelevant context introduction
    if q_res.ranking_diff is not None and relevant_docs:
        new_irrelevant = [d for d in q_res.ranking_diff.gained_docs if d not in relevant_docs]
        prec_delta = q_res.metric_deltas.get("precision_at_5")
        if new_irrelevant and prec_delta is not None and (prec_delta.absolute_delta or 0.0) < -1e-6:
            findings.append(
                DiagnosticFinding(
                    category="irrelevant_context_introduction",
                    query_id=qid,
                    severity="medium",
                    affected_stage="retrieval",
                    observed_summary=(
                        f"Candidate introduced non-relevant document(s) {new_irrelevant[:5]} "
                        f"and precision_at_5 dropped by {prec_delta.absolute_delta:+.2f}."
                    ),
                    hypothesized_cause=(
                        "Broader matching or distractor chunks outranked relevant passages."
                    ),
                    candidate_evidence=new_irrelevant[:5],
                    associated_metric_changes={"precision_at_5": prec_delta.absolute_delta or 0.0},
                    confidence=0.85,
                    suggested_investigation=(
                        "Review distractor documents and tighten relevance cutoff or reranker."
                    ),
                )
            )

    # 9. Generation correctness degradation
    f1_delta = q_res.metric_deltas.get("token_f1")
    em_delta = q_res.metric_deltas.get("exact_match")
    gen_drop = (f1_delta is not None and (f1_delta.absolute_delta or 0.0) < -0.1) or (
        em_delta is not None and (em_delta.absolute_delta or 0.0) < -0.5
    )
    if gen_drop:
        retrieval_unchanged = (
            q_res.alignment is not None
            and (q_res.alignment.coverage_delta is None or q_res.alignment.coverage_delta >= -1e-6)
            and not missing_relevant_docs
        )
        hypothesis = (
            "Prompt template or generation model behavior changed despite preserved context."
            if retrieval_unchanged
            else "Upstream retrieval or context degradation may have degraded the answer."
        )
        findings.append(
            DiagnosticFinding(
                category="generation_correctness_degradation",
                query_id=qid,
                severity="high" if is_critical else "medium",
                affected_stage="generation",
                observed_summary=(
                    "Answer quality dropped on deterministic generation metrics "
                    f"(token_f1 delta={f1_delta.absolute_delta if f1_delta else None}, "
                    f"exact_match delta={em_delta.absolute_delta if em_delta else None})."
                ),
                hypothesized_cause=hypothesis,
                associated_metric_changes=_metric_delta_map(q_res, ["exact_match", "token_f1"]),
                confidence=0.85 if retrieval_unchanged else 0.7,
                suggested_investigation=(
                    "Run controlled replay with baseline context + candidate generator."
                ),
            )
        )

    # 10. Unsupported generated claims
    faith_delta = q_res.metric_deltas.get("faithfulness")
    abst_rec = q_res.candidate_metrics.get("abstention_accuracy")
    if (faith_delta is not None and (faith_delta.absolute_delta or 0.0) < -0.1) or (
        case is not None and not case.answerable and abst_rec is not None and abst_rec.value == 0.0
    ):
        findings.append(
            DiagnosticFinding(
                category="unsupported_generated_claims",
                query_id=qid,
                severity="high",
                affected_stage="generation",
                observed_summary=(
                    "Candidate response failed abstention on an unanswerable query or dropped "
                    "on recorded faithfulness."
                ),
                hypothesized_cause=(
                    "Generator extrapolated beyond retrieved context instead of abstaining."
                ),
                associated_metric_changes=_metric_delta_map(
                    q_res, ["faithfulness", "abstention_accuracy"]
                ),
                confidence=0.85,
                suggested_investigation=(
                    "Inspect system prompt grounding and abstention instructions."
                ),
            )
        )

    # 11. Citation mismatch
    cite_val = q_res.candidate_metrics.get("citation_validity")
    cite_cov = q_res.candidate_metrics.get("expected_citation_coverage")
    if (cite_val is not None and cite_val.value is not None and cite_val.value < 1.0) or (
        cite_cov is not None and cite_cov.value is not None and cite_cov.value < 1.0
    ):
        findings.append(
            DiagnosticFinding(
                category="citation_mismatch",
                query_id=qid,
                severity="medium",
                affected_stage="generation",
                observed_summary=(
                    f"Citation mismatch observed: validity={cite_val.value if cite_val else None}, "
                    f"expected_coverage={cite_cov.value if cite_cov else None}."
                ),
                hypothesized_cause=(
                    "Generator cited unretrieved documents or omitted expected source citations."
                ),
                candidate_evidence=list(candidate_trace.citations),
                associated_metric_changes=_metric_delta_map(
                    q_res, ["citation_validity", "expected_citation_coverage"]
                ),
                confidence=0.95,
                suggested_investigation=(
                    "Verify citation formatting rules and final_context document IDs."
                ),
            )
        )

    # 12. Latency regression
    lat_delta = q_res.metric_deltas.get("total_ms")
    if (
        lat_delta is not None
        and lat_delta.relative_delta is not None
        and lat_delta.relative_delta > latency_relative_threshold
    ):
        findings.append(
            DiagnosticFinding(
                category="latency_regression",
                query_id=qid,
                severity="medium",
                affected_stage="system",
                observed_summary=(
                    f"End-to-end latency increased from {lat_delta.baseline_value:.1f}ms to "
                    f"{lat_delta.candidate_value:.1f}ms ({lat_delta.relative_delta:+.1%})."
                ),
                hypothesized_cause=(
                    "Added reranking stage, larger top-K, or slower generator model."
                ),
                associated_metric_changes={"total_ms": lat_delta.absolute_delta or 0.0},
                confidence=0.95,
                suggested_investigation=(
                    "Compare stage_durations (retrieval_ms, rerank_ms, generation_ms)."
                ),
            )
        )

    # 13. Cost regression
    cost_delta = q_res.metric_deltas.get("estimated_cost_usd")
    if (
        cost_delta is not None
        and cost_delta.relative_delta is not None
        and cost_delta.relative_delta > cost_relative_threshold
    ):
        findings.append(
            DiagnosticFinding(
                category="cost_regression",
                query_id=qid,
                severity="medium",
                affected_stage="generation",
                observed_summary=(
                    f"Estimated inference cost increased from ${cost_delta.baseline_value:.6f} "
                    f"to ${cost_delta.candidate_value:.6f} ({cost_delta.relative_delta:+.1%})."
                ),
                hypothesized_cause=(
                    "Larger prompt context token count or pricier generation/rerank model."
                ),
                associated_metric_changes={"estimated_cost_usd": cost_delta.absolute_delta or 0.0},
                confidence=0.95,
                suggested_investigation=(
                    "Inspect token_usage.prompt_tokens and model pricing metadata."
                ),
            )
        )

    # 14. Evaluator inconsistency
    b_judges = {
        r.metric_name: (r.evaluator_model, r.evaluator_version, r.evaluator_prompt_version)
        for r in baseline_trace.evaluation_results
        if r.measurement_kind == "model_judged"
    }
    for r in candidate_trace.evaluation_results:
        if r.measurement_kind == "model_judged" and r.metric_name in b_judges:
            c_sig = (r.evaluator_model, r.evaluator_version, r.evaluator_prompt_version)
            if b_judges[r.metric_name] != c_sig:
                findings.append(
                    DiagnosticFinding(
                        category="evaluator_inconsistency",
                        query_id=qid,
                        severity="high",
                        affected_stage="evaluation",
                        observed_summary=(
                            f"Model-judged metric '{r.metric_name}' used different evaluator "
                            f"configs: {b_judges[r.metric_name]} vs {c_sig}."
                        ),
                        hypothesized_cause=(
                            "Evaluator model or prompt template drifted between runs."
                        ),
                        confidence=1.0,
                        suggested_investigation=(
                            "Pin identical evaluator_model and evaluator_version for both runs."
                        ),
                    )
                )

    # 15. Insufficient evidence
    has_unverified_spans = (
        case is not None
        and bool(case.expected_evidence)
        and q_res.alignment is not None
        and any(sp.status == "unverified" for sp in q_res.alignment.expected_span_details)
    )
    if (
        q_res.status in ("system_error", "evaluation_error")
        or has_unverified_spans
        or (q_res.status == "regressed" and not findings)
    ):
        findings.append(
            DiagnosticFinding(
                category="insufficient_evidence",
                query_id=qid,
                severity="low" if q_res.status == "regressed" else "high",
                affected_stage="system",
                observed_summary=(
                    "Full automated diagnosis is limited by trace errors, missing source "
                    "offsets, or unverified cross-version evidence."
                ),
                hypothesized_cause=(
                    "Missing chunk offsets or runtime errors prevented deterministic alignment."
                ),
                confidence=0.8,
                suggested_investigation=(
                    "Record source start_offset/end_offset and resolve runtime errors."
                ),
            )
        )

    return findings


def diagnose_comparison(
    report: ComparisonReport,
    baseline: RunTrace,
    candidate: RunTrace,
    cases: Sequence[EvaluationCase] | None = None,
) -> list[DiagnosticFinding]:
    """Run evidence-backed regression diagnostics across all queries in a ComparisonReport."""
    case_map = {c.query_id: c for c in cases} if cases is not None else {}
    base_map = {q.query_id: q for q in baseline.queries}
    cand_map = {q.query_id: q for q in candidate.queries}

    all_findings: list[DiagnosticFinding] = []
    for q_res in report.per_query:
        q_findings = diagnose_query_regression(
            q_res,
            case_map.get(q_res.query_id),
            base_map.get(q_res.query_id),
            cand_map.get(q_res.query_id),
        )
        all_findings.extend(q_findings)
    return all_findings
