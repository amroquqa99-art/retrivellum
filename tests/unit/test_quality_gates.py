"""Unit tests for YAML regression policies and CI quality gates."""

from __future__ import annotations

from pathlib import Path

import pytest

from retrivellum.comparison import compare_runs
from retrivellum.policies import (
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_PASS,
    PolicyLoadError,
    RegressionPolicy,
    evaluate_quality_gate,
    load_policy_yaml,
)
from retrivellum.schemas import (
    EvaluationCase,
    EvidenceSpan,
    QueryTrace,
    RetrievedCandidate,
    RunTrace,
    StageDurations,
)


def _make_pair(
    cand_has_doc: bool = True,
    cand_latency_ms: float = 100.0,
    extra_cand_query: bool = False,
) -> tuple[list[EvaluationCase], RunTrace, RunTrace]:
    cases = [
        EvaluationCase(
            query_id="q1",
            question="Q1?",
            relevant_document_ids=["d1"],
            expected_evidence=[EvidenceSpan(document_id="d1", start_offset=0, end_offset=20)],
            tags=["critical"],
        )
    ]
    base = RunTrace(
        run_id="base",
        dataset_hash="sha256:d",
        queries=[
            QueryTrace(
                query_id="q1",
                retrieved_candidates=[
                    RetrievedCandidate(
                        chunk_id="b1",
                        document_id="d1",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ],
                stage_durations=StageDurations(total_ms=100.0),
            )
        ],
    )
    cand_queries = [
        QueryTrace(
            query_id="q1",
            retrieved_candidates=(
                [
                    RetrievedCandidate(
                        chunk_id="c1",
                        document_id="d1",
                        start_offset=0,
                        end_offset=20,
                        retrieval_rank=1,
                    )
                ]
                if cand_has_doc
                else [RetrievedCandidate(chunk_id="c1x", document_id="wrong", retrieval_rank=1)]
            ),
            stage_durations=StageDurations(total_ms=cand_latency_ms),
        )
    ]
    if extra_cand_query:
        cand_queries.append(QueryTrace(query_id="q-extra"))
    cand = RunTrace(run_id="cand", dataset_hash="sha256:d", queries=cand_queries)
    return cases, base, cand


@pytest.mark.unit
def test_load_example_policy_yaml_and_reject_invalid_yaml(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[2] / "retrivellum.example.yaml"
    policy = load_policy_yaml(example)
    assert policy.version == 1
    assert "recall_at_5" in policy.metrics
    assert policy.critical_cases.fail_on_evidence_loss is True

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("version: 99\nunknown_key: true\n", encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy_yaml(bad_yaml)

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text(": [unclosed\n", encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy_yaml(malformed)


@pytest.mark.unit
def test_gate_pass_fail_and_inconclusive_exit_codes() -> None:
    policy = load_policy_yaml(Path(__file__).resolve().parents[2] / "retrivellum.example.yaml")

    # PASS case
    cases, base, cand = _make_pair(cand_has_doc=True, cand_latency_ms=115.0)
    report_ok = compare_runs(base, cand, cases)
    res_ok = evaluate_quality_gate(report_ok, policy)
    assert res_ok.verdict == "PASS"
    assert res_ok.exit_code == EXIT_PASS
    assert res_ok.passed is True

    # FAIL case: critical evidence lost + recall drop + latency > 20%
    cases_f, base_f, cand_f = _make_pair(cand_has_doc=False, cand_latency_ms=150.0)
    report_fail = compare_runs(base_f, cand_f, cases_f)
    res_fail = evaluate_quality_gate(report_fail, policy)
    assert res_fail.verdict == "FAIL"
    assert res_fail.exit_code == EXIT_FAIL
    assert res_fail.passed is False
    assert any(v.rule == "critical_cases.fail_on_evidence_loss" for v in res_fail.violations)
    assert any(
        v.rule == "metrics.p95_latency_ms.max_relative_increase" for v in res_fail.violations
    )

    # INCONCLUSIVE case: coverage below 0.95
    cases_i, base_i, cand_i = _make_pair(cand_has_doc=True, extra_cand_query=True)
    report_inc = compare_runs(base_i, cand_i, cases_i)
    res_inc = evaluate_quality_gate(report_inc, policy)
    assert res_inc.verdict == "INCONCLUSIVE"
    assert res_inc.exit_code == EXIT_INCONCLUSIVE
    assert res_inc.passed is False

    # Missing mandatory metric yields INCONCLUSIVE (never PASS)
    strict_policy = RegressionPolicy.model_validate(
        {
            "version": 1,
            "metrics": {"faithfulness": {"direction": "higher", "max_absolute_drop": 0.05}},
        }
    )
    res_missing = evaluate_quality_gate(report_ok, strict_policy)
    assert res_missing.verdict == "INCONCLUSIVE"
    assert res_missing.exit_code == EXIT_INCONCLUSIVE
