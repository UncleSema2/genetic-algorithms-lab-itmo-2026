"""Run an optimizer and evaluate its recorded fitness calls."""

from __future__ import annotations

from dataclasses import dataclass

from .metrics import BestSoFarCost, QualityMetric
from .optimization import OptimizationResult, Optimizer


@dataclass(frozen=True)
class EvaluationReport:
    instance: str
    result: OptimizationResult
    quality: float

    def as_dict(self) -> dict:
        """Return the run summary without duplicating the full evaluation history."""
        return {
            "instance": self.instance,
            "budget": self.result.budget,
            "evaluations": self.result.evaluations,
            "best_cost": self.result.best_cost,
            "quality": self.quality,
            "elapsed_seconds": self.result.elapsed_seconds,
            "best_permutation": list(self.result.best_permutation),
        }


def evaluate_optimizer(
    optimizer: Optimizer, metric: QualityMetric | None = None
) -> EvaluationReport:
    """Solve the instance and score the entire recorded run within its budget."""
    if metric is None:
        metric = BestSoFarCost()
    result = optimizer.solve()
    return EvaluationReport(
        optimizer.instance.name, result, metric.evaluate(result.history)
    )
