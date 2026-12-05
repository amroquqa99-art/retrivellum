"""Optional lazy-imported Ragas semantic evaluation adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any

from retrivellum.schemas.dataset import EvaluationCase
from retrivellum.schemas.trace import EvaluationScoreRecord, QueryTrace
from retrivellum.security.guards import ensure_paid_inference_authorized

SUPPORTED_RAGAS_METRICS = (
    "faithfulness",
    "response_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
)

RagasEvaluatorFn = Callable[[EvaluationCase, QueryTrace, Sequence[str]], dict[str, float]]


def _require_ragas() -> Any:
    try:
        return import_module("ragas")
    except ImportError as exc:
        msg = (
            "Optional dependency 'ragas' is not installed. "
            "Install it with: uv pip install 'retrivellum[eval]'"
        )
        raise ImportError(msg) from exc


class RagasEvaluationAdapter:
    """Adapter for running optional model-judged Ragas metrics safely."""

    def __init__(
        self,
        *,
        evaluator_model: str = "gpt-4o-mini",
        evaluator_version: str = "ragas-0.2",
        metrics: Sequence[str] = SUPPORTED_RAGAS_METRICS,
        explicit_opt_in: bool = False,
        mock_evaluator: RagasEvaluatorFn | None = None,
    ) -> None:
        invalid = [m for m in metrics if m not in SUPPORTED_RAGAS_METRICS]
        if invalid:
            msg = f"Unsupported Ragas metric(s): {invalid}"
            raise ValueError(msg)
        self.evaluator_model = evaluator_model
        self.evaluator_version = evaluator_version
        self.metrics = list(metrics)
        self.explicit_opt_in = explicit_opt_in
        self._mock_evaluator = mock_evaluator

    def evaluate_query(
        self,
        case: EvaluationCase,
        trace: QueryTrace,
    ) -> list[EvaluationScoreRecord]:
        """Evaluate a single query using Ragas or a deterministic test evaluator."""
        if self._mock_evaluator is not None:
            try:
                scores = self._mock_evaluator(case, trace, self.metrics)
                return [
                    EvaluationScoreRecord(
                        metric_name=name,
                        value=float(scores[name]) if name in scores else None,
                        measurement_kind="model_judged",
                        relevance_unit="response",
                        evaluator_model=self.evaluator_model,
                        evaluator_version=self.evaluator_version,
                        evaluator_config={"metrics": self.metrics, "mock": True},
                        error=None if name in scores else f"Metric '{name}' not returned",
                    )
                    for name in self.metrics
                ]
            except Exception as exc:
                return [
                    EvaluationScoreRecord(
                        metric_name=name,
                        value=None,
                        measurement_kind="model_judged",
                        relevance_unit="response",
                        evaluator_model=self.evaluator_model,
                        evaluator_version=self.evaluator_version,
                        evaluator_config={"metrics": self.metrics, "mock": True},
                        error=str(exc),
                    )
                    for name in self.metrics
                ]

        ensure_paid_inference_authorized(
            provider_name=f"ragas:{self.evaluator_model}",
            explicit_opt_in=self.explicit_opt_in,
        )
        ragas_mod = _require_ragas()
        contexts = [item.content_preview or "" for item in trace.final_context]
        sample = {
            "user_input": case.question,
            "retrieved_contexts": contexts,
            "response": trace.generated_response or "",
            "reference": case.reference_answer or "",
        }
        try:
            dataset_cls = getattr(ragas_mod, "EvaluationDataset", None)
            eval_fn = getattr(ragas_mod, "evaluate", None)
            if dataset_cls is None or eval_fn is None:
                msg = "Installed ragas package does not expose EvaluationDataset/evaluate"
                raise RuntimeError(msg)
            eval_ds = dataset_cls.from_list([sample])
            result = eval_fn(dataset=eval_ds)
            row = result.to_pandas().iloc[0].to_dict() if hasattr(result, "to_pandas") else {}
            return [
                EvaluationScoreRecord(
                    metric_name=name,
                    value=float(row[name]) if name in row else None,
                    measurement_kind="model_judged",
                    relevance_unit="response",
                    evaluator_model=self.evaluator_model,
                    evaluator_version=self.evaluator_version,
                    evaluator_config={"metrics": self.metrics},
                    error=None if name in row else f"Ragas result omitted '{name}'",
                )
                for name in self.metrics
            ]
        except Exception as exc:
            return [
                EvaluationScoreRecord(
                    metric_name=name,
                    value=None,
                    measurement_kind="model_judged",
                    relevance_unit="response",
                    evaluator_model=self.evaluator_model,
                    evaluator_version=self.evaluator_version,
                    evaluator_config={"metrics": self.metrics},
                    error=str(exc),
                )
                for name in self.metrics
            ]
