"""Permutation algorithms preserved from the original pilot snapshot."""

import itertools
import math

from CVRP.greedy import nearest_neighbor_permutation
from CVRP.optimization import Optimizer


def shuffled(n, rng):
    p = list(range(n))
    rng.shuffle(p)
    return p


def mutate(parent, rng, count=1):
    child = parent.copy()
    n = len(child)
    for _ in range(count):
        i, j = sorted((rng.randrange(n), rng.randrange(n)))
        if rng.random() < 0.5:
            child[i : j + 1] = reversed(child[i : j + 1])
        else:
            child.insert(j, child.pop(i))
    return child


def poisson(mean, rng):
    limit = math.exp(-mean)
    p, k = 1.0, 0
    while p > limit:
        p *= rng.random()
        k += 1
    return k - 1


class NonElitistEA(Optimizer):
    """Comma selection: the best of four offspring always replaces its parent."""

    def _optimize(self, objective, rng):
        parent = shuffled(self.instance.n, rng)
        objective.evaluate(parent)
        while objective.remaining:
            children = []
            for _ in range(min(4, objective.remaining)):
                child = mutate(parent, rng, 1 + (rng.random() < 0.2))
                children.append((objective.evaluate(child), child))
            parent = min(children, key=lambda x: x[0])[1]


class SimulatedAnnealing(Optimizer):
    def _optimize(self, objective, rng):
        parent = shuffled(self.instance.n, rng)
        cost = objective.evaluate(parent)
        initial_temperature = max(cost / self.instance.n, 1e-9)
        while objective.remaining:
            child = mutate(parent, rng)
            value = objective.evaluate(child)
            temperature = initial_temperature * (
                0.001 ** (objective.evaluations / objective.budget)
            )
            if value <= cost or rng.random() < math.exp((cost - value) / temperature):
                parent, cost = child, value


class MutationEA(Optimizer):
    """One-fifth success adaptation, or its fixed-rate control."""

    adaptive = True

    def _optimize(self, objective, rng):
        parent = shuffled(self.instance.n, rng)
        cost = objective.evaluate(parent)
        theta, successes, count = 1.0, 0, 0
        self.trace = [(objective.evaluations, theta, objective.best_cost)]
        while objective.remaining:
            child = mutate(parent, rng, poisson(theta, rng))
            value = objective.evaluate(child)
            successes += value < cost
            count += 1
            if value <= cost:
                parent, cost = child, value
            if count == 50:
                if self.adaptive:
                    theta = min(
                        8.0, max(0.1, theta * math.exp(successes / count - 0.2))
                    )
                self.trace.append((objective.evaluations, theta, objective.best_cost))
                successes, count = 0, 0


class FixedMutationEA(MutationEA):
    adaptive = False


class EdgeEDA(Optimizer):
    """Sample permutations from smoothed directed adjacency frequencies of elites."""

    def _optimize(self, objective, rng):
        n = self.instance.n
        population = []
        for _ in range(min(30, objective.remaining)):
            p = shuffled(n, rng)
            population.append((objective.evaluate(p), p))
        while objective.remaining:
            elite = sorted(population, key=lambda x: x[0])[
                : max(1, len(population) // 3)
            ]
            counts = [[1] * n for _ in range(n)]
            for _, p in elite:
                for a, b in itertools.pairwise(p):
                    counts[a][b] += 5
            new = []
            for _ in range(min(30, objective.remaining)):
                remaining = list(range(n))
                first = rng.choice(remaining)
                remaining.remove(first)
                p = [first]
                while remaining:
                    weights = [counts[p[-1]][j] for j in remaining]
                    j = rng.choices(remaining, weights=weights, k=1)[0]
                    p.append(j)
                    remaining.remove(j)
                new.append((objective.evaluate(p), p))
            population = elite + new


class RouteCountQD(Optimizer):
    def _optimize(self, objective, rng):
        self.archive = {}

        def insert(p):
            value = objective.evaluate(p)
            routes = len(self.instance.routes(p))
            if routes not in self.archive or value < self.archive[routes][0]:
                self.archive[routes] = (value, p)

        insert(shuffled(self.instance.n, rng))
        while objective.remaining:
            parent = rng.choice(list(self.archive.values()))[1]
            insert(mutate(parent, rng, 1 + (rng.random() < 0.3)))


class BlackBoxEA(Optimizer):
    """Multi-start local search mixing inversion and insertion mutations."""

    def _optimize(self, objective, rng):
        n = self.instance.n
        parent = shuffled(n, rng)
        cost = objective.evaluate(parent)
        stagnant = 0
        while objective.remaining:
            if stagnant >= 12 * n:
                parent = shuffled(n, rng)
                cost = objective.evaluate(parent)
                stagnant = 0
                continue
            child = mutate(parent, rng, 1 if rng.random() < 0.9 else 2)
            value = objective.evaluate(child)
            stagnant = 0 if value < cost else stagnant + 1
            if value <= cost:
                parent, cost = child, value


class GrayBoxEA(Optimizer):
    """Greedy initialization and distance-guided insertion/inversion proposals."""

    def _optimize(self, objective, rng):
        instance = self.instance
        n = instance.n
        parent = nearest_neighbor_permutation(instance)
        cost = objective.evaluate(parent)
        neighbors = [
            sorted((j for j in range(n) if j != i), key=lambda j: instance.dist[i][j])[
                : min(20, n - 1)
            ]
            for i in range(n)
        ]
        while objective.remaining:
            child = parent.copy()
            if n > 1:
                i = rng.randrange(n)
                target = rng.choice(neighbors[child[i]])
                j = child.index(target)
                if rng.random() < 0.5:
                    a, b = sorted((i, j))
                    child[a : b + 1] = reversed(child[a : b + 1])
                else:
                    node = child.pop(i)
                    j = child.index(target)
                    child.insert(j + rng.randrange(2), node)
            value = objective.evaluate(child)
            if value <= cost:
                parent, cost = child, value
