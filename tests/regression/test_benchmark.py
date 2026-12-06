"""Regression test verifying the 5-configuration 32-case benchmark suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from retrivellum.adapters.offline import run_offline_pipeline
from retrivellum.comparison import compare_runs
from retrivellum.config import PipelineRunConfig
from retrivellum.datasets import load_corpus_jsonl, load_dataset_jsonl
from retrivellum.policies import RegressionPolicy, evaluate_quality_gate


@pytest.mark.regression
def test_benchmark_five_configs_and_zero_false_positive_self_check() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ds_path = repo_root / "datasets" / "synthetic" / "dataset.jsonl"
    corpus_path = repo_root / "datasets" / "synthetic" / "corpus.jsonl"
    cases = load_dataset_jsonl(ds_path)
    corpus = load_corpus_jsonl(corpus_path)
    assert len(cases) >= 30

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
    for strategy in ("keyword", "vector", "hybrid"):
        cfg = PipelineRunConfig(
            run_id=f"bench-{strategy}",
            dataset_path=ds_path,
            corpus_path=corpus_path,
            retrieval_strategy=strategy,
            use_reranker=False,
        )
        runs[strategy] = run_offline_pipeline(cfg, cases=cases, corpus=corpus)

    rerank_cfg = PipelineRunConfig(
        run_id="bench-hybrid-rerank",
        dataset_path=ds_path,
        corpus_path=corpus_path,
        retrieval_strategy="hybrid",
        use_reranker=True,
        rerank_top_k=4,
    )
    baseline = run_offline_pipeline(rerank_cfg, cases=cases, corpus=corpus)

    degraded_cfg = PipelineRunConfig(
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
    )
    degraded = run_offline_pipeline(degraded_cfg, cases=cases, corpus=corpus)

    # Zero false positives on self-comparison
    self_report = compare_runs(baseline, baseline, cases)
    self_gate = evaluate_quality_gate(self_report, policy)
    assert self_gate.verdict == "PASS"
    assert self_report.status_counts.get("regressed", 0) == 0

    # Degraded config must fail gate and detect regressions
    deg_report = compare_runs(baseline, degraded, cases)
    deg_gate = evaluate_quality_gate(deg_report, policy)
    assert deg_gate.verdict == "FAIL"
    assert deg_report.status_counts.get("regressed", 0) > 0
