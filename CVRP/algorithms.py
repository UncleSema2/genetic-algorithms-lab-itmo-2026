"""Budgeted permutation algorithms for the CVRP laboratory."""

import itertools
import math
from collections import Counter

from .greedy import nearest_neighbor_permutation
from .optimization import Optimizer


def shuffled(n, rng):
    p = list(range(n))
    rng.shuffle(p)
    return p


def mutate(parent, rng, count=1, *, symmetric=False):
    child = parent.copy()
    n = len(child)
    for _ in range(count):
        i, j = rng.randrange(n), rng.randrange(n)
        if rng.random() < 0.5:
            start, end = sorted((i, j))
            child[start : end + 1] = reversed(child[start : end + 1])
        else:
            if not symmetric and i > j:
                i, j = j, i
            child.insert(j, child.pop(i))
    return child


def relocate(permutation, start, length, destination):
    block = permutation[start : start + length]
    del permutation[start : start + length]
    permutation[destination:destination] = block


def poisson(mean, rng):
    limit = math.exp(-mean)
    p, k = 1.0, 0
    while p > limit:
        p *= rng.random()
        k += 1
    return k - 1


class NonElitistEA(Optimizer):
    """Comma selection: the best of four offspring always replaces its parent."""

    offspring = 4
    second_move_probability = 0.2

    def _optimize(self, objective, rng):
        parent = shuffled(self.instance.n, rng)
        objective.evaluate(parent)
        while objective.remaining:
            children = []
            for _ in range(min(self.offspring, objective.remaining)):
                child = mutate(
                    parent, rng, 1 + (rng.random() < self.second_move_probability)
                )
                children.append((objective.evaluate(child), child))
            parent = min(children, key=lambda x: x[0])[1]


class SimulatedAnnealing(Optimizer):
    final_temperature_ratio = 0.001

    def _optimize(self, objective, rng):
        parent = shuffled(self.instance.n, rng)
        cost = objective.evaluate(parent)
        initial_temperature = max(cost / self.instance.n, 1e-9)
        while objective.remaining:
            child = mutate(parent, rng, symmetric=True)
            value = objective.evaluate(child)
            temperature = initial_temperature * (
                self.final_temperature_ratio
                ** (objective.evaluations / objective.budget)
            )
            if value <= cost or rng.random() < math.exp((cost - value) / temperature):
                parent, cost = child, value


class MutationEA(Optimizer):
    """One-fifth success adaptation, or its fixed-rate control."""

    adaptive = True
    initial_theta = 1.0
    theta_min = 0.1
    theta_max = 8.0
    target_success = 0.2
    window = 50
    minimum_moves = 1

    @classmethod
    def update_theta(cls, theta, successes):
        if cls.adaptive:
            theta *= math.exp(successes / cls.window - cls.target_success)
        return min(cls.theta_max, max(cls.theta_min, theta))

    def _optimize(self, objective, rng):
        parent = shuffled(self.instance.n, rng)
        cost = objective.evaluate(parent)
        theta, successes, count = self.initial_theta, 0, 0
        self.trace = [(objective.evaluations, theta, objective.best_cost, 0)]
        self.floor_attempts = self.floor_zero_moves = 0
        while objective.remaining:
            moves = self.minimum_moves + poisson(theta, rng)
            if theta == self.theta_min:
                self.floor_attempts += 1
                self.floor_zero_moves += moves == 0
            child = mutate(parent, rng, moves)
            value = objective.evaluate(child)
            successes += value < cost
            count += 1
            if value <= cost:
                parent, cost = child, value
            if count == self.window:
                theta = self.update_theta(theta, successes)
                self.trace.append(
                    (objective.evaluations, theta, objective.best_cost, successes)
                )
                successes, count = 0, 0
        if count:
            self.trace.append(
                (objective.evaluations, theta, objective.best_cost, successes)
            )


class FixedMutationEA(MutationEA):
    adaptive = False


class SmallFixedMutationEA(FixedMutationEA):
    initial_theta = MutationEA.theta_min


class EdgeEDA(Optimizer):
    """Sample permutations from smoothed directed adjacency frequencies of elites."""

    offspring = 30
    elite_divisor = 3
    edge_bonus = 5

    def _optimize(self, objective, rng):
        n = self.instance.n
        population = []
        for _ in range(min(self.offspring, objective.remaining)):
            p = shuffled(n, rng)
            population.append((objective.evaluate(p), p))
        while objective.remaining:
            elite = sorted(population, key=lambda x: x[0])[
                : max(1, len(population) // self.elite_divisor)
            ]
            counts = [Counter() for _ in range(n)]
            for _, p in elite:
                for a, b in itertools.pairwise(p):
                    counts[a][b] += self.edge_bonus
            new = []
            for _ in range(min(self.offspring, objective.remaining)):
                p = self._sample(counts, n, rng)
                new.append((objective.evaluate(p), p))
            population = elite + new

    @staticmethod
    def _sample(counts, n, rng):
        remaining = list(range(n))
        position = list(range(n))
        permutation = []
        edges = ()
        while remaining:
            extra = [(node, weight) for node, weight in edges if position[node] >= 0]
            draw = rng.randrange(len(remaining) + sum(weight for _, weight in extra))
            if draw < len(remaining):
                node = remaining[draw]
            else:
                draw -= len(remaining)
                for node, weight in extra:
                    if draw < weight:
                        break
                    draw -= weight
            index = position[node]
            last = remaining.pop()
            if index < len(remaining):
                remaining[index] = last
                position[last] = index
            position[node] = -1
            permutation.append(node)
            edges = counts[node].items()
        return permutation


class RouteCountQD(Optimizer):
    second_move_probability = 0.3

    def _optimize(self, objective, rng):
        self.archive = {}

        def insert(p):
            value = objective.evaluate(p)
            routes = len(self.instance.routes(p, backend=self.backend))
            if routes not in self.archive or value < self.archive[routes][0]:
                self.archive[routes] = (value, p)

        insert(shuffled(self.instance.n, rng))
        while objective.remaining:
            parent = rng.choice(list(self.archive.values()))[1]
            insert(
                mutate(parent, rng, 1 + (rng.random() < self.second_move_probability))
            )


class BlackBoxEA(Optimizer):
    """Explore the neighborhood of good permutations using block moves and kicks."""

    patience = 4
    kick_size = 5

    @staticmethod
    def _proposal(parent, rng):
        child = parent.copy()
        n = len(child)
        if n < 2:
            return child
        if rng.random() < 0.5:
            i = rng.randrange(n)
            j = rng.randrange(n - 1)
            j += j >= i
            i, j = sorted((i, j))
            child[i : j + 1] = reversed(child[i : j + 1])
        else:
            length = rng.randint(1, min(3, n - 1))
            start = rng.randrange(n - length + 1)
            destination = rng.randrange(n - length)
            destination += destination >= start
            relocate(child, start, length, destination)
        return child

    def _optimize(self, objective, rng):
        n = self.instance.n
        parent = shuffled(n, rng)
        cost = objective.evaluate(parent)
        stagnant = 0
        while objective.remaining:
            if stagnant >= self.patience * n:
                parent = list(objective.best_permutation)
                for _ in range(self.kick_size):
                    parent = self._proposal(parent, rng)
                cost = objective.evaluate(parent)
                stagnant = 0
                continue
            child = self._proposal(parent, rng)
            value = objective.evaluate(child)
            stagnant = 0 if value < cost else stagnant + 1
            if value <= cost:
                parent, cost = child, value


class GrayBoxEA(Optimizer):
    """Greedy initialization and distance-guided insertion/inversion proposals."""

    neighbor_count = 20

    def _optimize(self, objective, rng):
        instance = self.instance
        n = instance.n
        parent = nearest_neighbor_permutation(instance)
        cost = objective.evaluate(parent)
        neighbors = [
            sorted((j for j in range(n) if j != i), key=lambda j: instance.dist[i][j])[
                : self.neighbor_count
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
