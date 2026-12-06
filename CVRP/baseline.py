"""Elitist (1+1)-EA baselines with random and greedy initialization."""

from __future__ import annotations

import random

from .greedy import nearest_neighbor_permutation
from .optimization import BudgetedObjective, Optimizer


class OnePlusOneEA(Optimizer):
    """Restart after max(100, 5*n) mutations without strict improvement."""

    def _initial_parent(self, rng: random.Random) -> list[int]:
        parent = list(range(self.instance.n))
        rng.shuffle(parent)
        return parent

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        n = self.instance.n
        patience = max(100, 5 * n)
        parent = self._initial_parent(rng)
        parent_cost = objective.evaluate(parent)
        stagnant = 0

        while objective.remaining:
            if stagnant >= patience:
                parent = list(range(n))
                rng.shuffle(parent)
                parent_cost = objective.evaluate(parent)
                stagnant = 0
                continue

            child = parent.copy()
            while True:
                i, j = sorted((rng.randrange(n), rng.randrange(n)))
                child[i : j + 1] = reversed(child[i : j + 1])
                if rng.randrange(2):
                    break

            child_cost = objective.evaluate(child)
            if child_cost < parent_cost:
                stagnant = 0
            else:
                stagnant += 1
            if child_cost <= parent_cost:
                parent, parent_cost = child, child_cost


class GreedyInitializedEA(OnePlusOneEA):
    """Use the nearest-neighbor order for the first evaluation; restart randomly."""

    def _initial_parent(self, rng: random.Random) -> list[int]:
        return nearest_neighbor_permutation(self.instance)
