"""Deterministic nearest-neighbor reference for solution quality."""

from __future__ import annotations

import random

from .optimization import BudgetedObjective, Optimizer
from .problem import ProblemInstance


def nearest_neighbor_permutation(instance: ProblemInstance) -> list[int]:
    """Visit the nearest customer that fits; reload at the depot if needed.

    Equal distances are resolved by customer index. The resulting order is
    subsequently evaluated with the project's optimal DP split, so its final
    route boundaries may differ from the construction's reload decisions.
    """
    unvisited = set(range(instance.n))
    permutation = []
    current = None
    remaining = instance.capacity
    while unvisited:
        distances = instance.depot_dist if current is None else instance.dist[current]
        nearest = min(
            (
                (distances[customer], customer)
                for customer in unvisited
                if instance.node_q[customer] <= remaining
            ),
            default=None,
        )
        if nearest is None:
            current = None
            remaining = instance.capacity
            continue
        _, customer = nearest
        permutation.append(customer)
        unvisited.remove(customer)
        remaining -= instance.node_q[customer]
        current = customer
    return permutation


class GreedyNearestNeighbor(Optimizer):
    """Construct one informed solution and register exactly one DP evaluation."""

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        objective.evaluate(nearest_neighbor_permutation(self.instance))
