"""Quality of the best solution found within an evaluation budget."""

from __future__ import annotations

from abc import ABC, abstractmethod
from array import array
from collections.abc import Sequence
from math import isfinite
from numbers import Real


def _history_values(history: Sequence[float]) -> list[float]:
    try:
        length = len(history)
        recorded = history[:]
    except TypeError as exc:
        raise ValueError(
            "history must be a nonempty sequence of finite numbers"
        ) from exc
    if length == 0:
        raise ValueError("history must be nonempty")
    values = []
    for value in recorded:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("history must contain finite numbers")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError("history must contain finite numbers") from exc
        if not isfinite(value):
            raise ValueError("history must contain finite numbers")
        values.append(value)
    return values


class QualityMetric(ABC):
    """A final score for a complete run and its diagnostic progress curve."""

    @abstractmethod
    def evaluate(self, history: Sequence[float]) -> float:
        """Score all evaluations recorded during the budgeted run."""

    @abstractmethod
    def curve(self, history: Sequence[float]) -> tuple[range, array]:
        """Return diagnostic values for every evaluation in the complete run."""

    def plot(self, history: Sequence[float], ax=None):
        """Draw the full run's progress curve and return its Matplotlib axes."""
        evaluations, quality = self.curve(history)
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        ax.step(evaluations, quality, where="post")
        ax.set_xlabel("Число вычислений fitness")
        ax.set_ylabel("Лучшая стоимость")
        ax.grid(alpha=0.25)
        return ax


class BestSoFarCost(QualityMetric):
    """Minimum complete solution cost over the entire run; lower is better."""

    def evaluate(self, history: Sequence[float]) -> float:
        return min(_history_values(history))

    def curve(self, history: Sequence[float]) -> tuple[range, array]:
        """Return running minima; the final value is the run's official score."""
        values = _history_values(history)
        best = float("inf")
        quality = array("d")
        for value in values:
            best = min(best, value)
            quality.append(best)
        return range(1, len(quality) + 1), quality
