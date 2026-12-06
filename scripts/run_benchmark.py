"""Reproducible 32-case offline benchmark across five reference retrieval configurations."""

from __future__ import annotations

import json
import time
from pathlib import Path

from retrivellum.adapters.offline import run_offline_pipeline
from retrivellum.comparison import compare_runs
from retrivellum.config import PipelineRunConfig
from retrivellum.datasets import load_corpus_jsonl, load_dataset_jsonl
from retrivellum.evaluation import aggregate_retrieval_metrics
from retrivellum.policies import RegressionPolicy, evaluate_quality_gate
from retrivellum.reporters import render_html_report


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ds_path = repo_root / "datasets" / "synthetic" / "dataset.jsonl"
    corpus_path = repo_root / "datasets" / "synthetic" / "corpus.jsonl"

    cases = load_dataset_jsonl(ds_path)
    corpus = load_corpus_jsonl(corpus_path)
    cases_by_id = {c.query_id: c for c in cases}

    configs = [
        (
            "1. Keyword (BM25-style)",
            PipelineRunConfig(
                run_id="bench-keyword",
                dataset_path=ds_path,
                corpus_path=corpus_path,
                retrieval_strategy="keyword",
                chunk_size=260,
                chunk_overlap=60,
                top_k=5,
                use_reranker=False,
                max_context_chunks=4,
            ),
        ),
        (
            "2. Vector (Hash-Embedding Cosine)",
            PipelineRunConfig(
                run_id="bench-vector",
                dataset_path=ds_path,
                corpus_path=corpus_path,
                retrieval_strategy="vector",
                chunk_size=260,
                chunk_overlap=60,
                top_k=5,
                use_reranker=False,
                max_context_chunks=4,
            ),
        ),
        (
            "3. Hybrid (Keyword + Vector)",
            PipelineRunConfig(
                run_id="bench-hybrid",
                dataset_path=ds_path,
                corpus_path=corpus_path,
                retrieval_strategy="hybrid",
                chunk_size=260,
                chunk_overlap=60,
                top_k=5,
                use_reranker=False,
                max_context_chunks=4,
            ),
        ),
        (
            "4. Hybrid + Reranker",
            PipelineRunConfig(
                run_id="bench-hybrid-rerank",
                dataset_path=ds_path,
                corpus_path=corpus_path,
                retrieval_strategy="hybrid",
                chunk_size=260,
                chunk_overlap=60,
                top_k=5,
                use_reranker=True,
                rerank_top_k=4,
                max_context_chunks=4,
            ),
        ),
        (
            "5. Deliberately Degraded",
            PipelineRunConfig(
                run_id="bench-degraded",
                dataset_path=ds_path,
                corpus_path=corpus_path,
                retrieval_strategy="degraded",
                chunk_size=120,
                chunk_overlap=15,
                top_k=3,
                use_reranker=True,
                rerank_top_k=2,
                max_context_chunks=2,
                simulate_reranker_drop_doc="refund-policy",
                simulate_context_truncation=True,
                simulate_latency_multiplier=1.35,
            ),
        ),
    ]

    policy = RegressionPolicy.model_validate(
        {
            "version": 1,
            "metrics": {
                "recall_at_5": {"direction": "higher", "max_absolute_drop": 0.03},
                "mrr": {"direction": "higher", "max_absolute_drop": 0.05},
                "evidence_coverage": {"direction": "higher", "max_absolute_drop": 0.02},
                "p95_latency_ms": {"direction": "lower", "max_relative_increase": 0.20},
            },
            "critical_cases": {"tags": ["critical"], "fail_on_evidence_loss": True},
        }
    )

    runs = {}
    results = []
    for label, cfg in configs:
        t0 = time.perf_counter()
        trace = run_offline_pipeline(cfg, cases=cases, corpus=corpus)
        run_ms = (time.perf_counter() - t0) * 1000.0
        agg = aggregate_retrieval_metrics(cases_by_id, trace.queries, k=5)
        runs[cfg.run_id] = trace
        results.append(
            {
                "label": label,
                "run_id": cfg.run_id,
                "run_ms": round(run_ms, 2),
                "recall_at_5": round(agg.get("recall_at_5", 0.0), 4),
                "mrr": round(agg.get("mrr", 0.0), 4),
                "ndcg_at_5": round(agg.get("ndcg_at_5", 0.0), 4),
                "evidence_coverage": round(agg.get("evidence_coverage", 0.0), 4),
            }
        )

    baseline = runs["bench-hybrid-rerank"]
    degraded = runs["bench-degraded"]

    # Self-comparison (false-positive check)
    t_cmp0 = time.perf_counter()
    self_report = compare_runs(baseline, baseline, cases)
    self_cmp_ms = (time.perf_counter() - t_cmp0) * 1000.0
    self_gate = evaluate_quality_gate(self_report, policy)

    # Degraded comparison (regression detection + HTML report timing)
    t_deg0 = time.perf_counter()
    deg_report = compare_runs(baseline, degraded, cases)
    deg_cmp_ms = (time.perf_counter() - t_deg0) * 1000.0
    deg_gate = evaluate_quality_gate(deg_report, policy)

    t_html0 = time.perf_counter()
    html_out = render_html_report(deg_report, deg_gate)
    html_ms = (time.perf_counter() - t_html0) * 1000.0

    summary = {
        "case_count": len(cases),
        "document_count": len(corpus),
        "configurations": results,
        "self_check": {
            "verdict": self_gate.verdict,
            "regressed_queries": self_report.status_counts.get("regressed", 0),
            "false_positive_rate": self_report.status_counts.get("regressed", 0) / len(cases),
            "compare_ms": round(self_cmp_ms, 2),
        },
        "degraded_vs_baseline": {
            "verdict": deg_gate.verdict,
            "regressed_queries": deg_report.status_counts.get("regressed", 0),
            "diagnostics_count": len(deg_report.diagnostics),
            "violations_count": len(deg_gate.violations),
            "compare_ms": round(deg_cmp_ms, 2),
            "html_report_ms": round(html_ms, 2),
            "html_bytes": len(html_out.encode("utf-8")),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
