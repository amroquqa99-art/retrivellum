"""Unit tests for the optional Ragas semantic evaluation adapter."""

from __future__ import annotations

import pytest

from retrivellum.evaluation import SUPPORTED_RAGAS_METRICS, RagasEvaluationAdapter
from retrivellum.schemas import ContextItem, EvaluationCase, QueryTrace
from retrivellum.security import PaidProviderBlockedError


@pytest.mark.unit
def test_ragas_adapter_blocks_paid_calls_offline_and_requires_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = RagasEvaluationAdapter(explicit_opt_in=False)
    case = EvaluationCase(query_id="q1", question="What is SLA?", reference_answer="99.95%")
    trace = QueryTrace(
        query_id="q1",
        final_context=[ContextItem(chunk_id="c1", document_id="sla", context_position=1)],
        generated_response="99.95%",
    )

    with pytest.raises(PaidProviderBlockedError):
        adapter.evaluate_query(case, trace)

    # Even if offline=false + explicit opt-in, missing ragas raises ImportError
    monkeypatch.setenv("RETRIVELLUM_OFFLINE", "false")
    monkeypatch.setenv("RETRIVELLUM_ALLOW_PAID_INFERENCE", "true")
    live_adapter = RagasEvaluationAdapter(explicit_opt_in=True)
    with pytest.raises(ImportError, match="retrivellum\\[eval\\]"):
        live_adapter.evaluate_query(case, trace)


@pytest.mark.unit
def test_ragas_adapter_mocked_tags_model_judged_and_records_errors() -> None:
    def _mock_eval(case: EvaluationCase, trace: QueryTrace, metrics: object) -> dict[str, float]:
        return {"faithfulness": 0.92, "context_recall": 0.88}

    adapter = RagasEvaluationAdapter(
        evaluator_model="mock-judge-v1",
        metrics=["faithfulness", "context_recall"],
        mock_evaluator=_mock_eval,
    )
    case = EvaluationCase(query_id="q1", question="Refund?")
    trace = QueryTrace(query_id="q1", generated_response="30 days")
    records = adapter.evaluate_query(case, trace)
    assert len(records) == 2
    assert all(r.measurement_kind == "model_judged" for r in records)
    assert all(r.evaluator_model == "mock-judge-v1" for r in records)

    def _broken_eval(case: EvaluationCase, trace: QueryTrace, metrics: object) -> dict[str, float]:
        raise RuntimeError("Judge timeout")

    err_adapter = RagasEvaluationAdapter(
        metrics=list(SUPPORTED_RAGAS_METRICS[:2]),
        mock_evaluator=_broken_eval,
    )
    err_records = err_adapter.evaluate_query(case, trace)
    assert all(r.value is None and r.error == "Judge timeout" for r in err_records)
