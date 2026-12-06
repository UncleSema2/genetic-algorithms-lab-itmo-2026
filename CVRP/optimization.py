"""Optimization interface and accounting for complete fitness evaluations."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from time import perf_counter

from .problem import make_fitness


class BudgetExhausted(RuntimeError):
    """No further fitness evaluation fits the budget."""


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def default_budget(instance) -> int:
    """Return the standard evaluation budget for an instance."""
    return 100 * _positive_integer(instance.n, "instance.n")


@dataclass(frozen=True)
class OptimizationResult:
    best_permutation: tuple[int, ...]
    best_cost: float
    history: array
    evaluations: int
    budget: int
    elapsed_seconds: float


class BudgetedObjective:
    """Count every successful call and retain its complete DP split fitness."""

    def __init__(self, instance, budget: int, backend: str = "cpp"):
        self.instance = instance
        self.budget = _positive_integer(budget, "budget")
        self._fitness = make_fitness(instance, backend=backend)
        self.history = array("d")
        self.best_permutation: tuple[int, ...] | None = None
        self.best_cost = float("inf")

    @property
    def evaluations(self) -> int:
        return len(self.history)

    @property
    def remaining(self) -> int:
        return self.budget - self.evaluations

    def evaluate(self, permutation: Sequence[int]) -> float:
        if self.evaluations >= self.budget:
            raise BudgetExhausted("fitness evaluation budget is exhausted")
        value = float(self._fitness(permutation))
        if not isfinite(value):
            raise ValueError("fitness must be finite")
        self.history.append(value)
        if value < self.best_cost:
            self.best_cost = value
            self.best_permutation = tuple(int(node) for node in permutation)
        return value

    __call__ = evaluate


class Optimizer(ABC):
    """Base class for a seeded, budget-limited optimization run."""

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
    ):
        self.instance = instance
        self.budget = (
            default_budget(instance)
            if budget is None
            else _positive_integer(budget, "budget")
        )
        self.seed = seed
        self.backend = backend

    def solve(self) -> OptimizationResult:
        """Start a fresh run and return the best officially evaluated point."""
        started = perf_counter()
        objective = BudgetedObjective(self.instance, self.budget, self.backend)
        rng = random.Random(self.seed)
        try:
            self._optimize(objective, rng)
        except BudgetExhausted:
            pass
        if objective.best_permutation is None:
            raise RuntimeError("optimizer must evaluate at least one permutation")
        return OptimizationResult(
            best_permutation=objective.best_permutation,
            best_cost=objective.best_cost,
            history=array("d", objective.history),
            evaluations=objective.evaluations,
            budget=objective.budget,
            elapsed_seconds=perf_counter() - started,
        )

    @abstractmethod
    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Run the search, using objective for every fitness evaluation."""
        raise NotImplementedError
