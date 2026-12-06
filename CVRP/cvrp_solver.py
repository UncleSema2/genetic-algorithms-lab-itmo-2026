"""Solver implementation for laboratory work 1."""

from __future__ import annotations

import random

from .optimization import BudgetedObjective, Optimizer


class CVRPSolver(Optimizer):
    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        raise NotImplementedError("Implement CVRPSolver._optimize")
