"""Repeat the 20 seeded runs for each method and test instance."""

import argparse
import gzip
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from CVRP.baseline import GreedyInitializedEA, OnePlusOneEA
from CVRP.cvrp_solver import (
    BlackBoxEA,
    EdgeEDA,
    FixedMutationEA,
    GrayBoxEA,
    MutationEA,
    NonElitistEA,
    RouteCountQD,
    SimulatedAnnealing,
    SmallFixedMutationEA,
)
from CVRP.problem import available_instances, load_instance

ALGORITHMS = (
    OnePlusOneEA,
    GreedyInitializedEA,
    NonElitistEA,
    SimulatedAnnealing,
    MutationEA,
    FixedMutationEA,
    SmallFixedMutationEA,
    EdgeEDA,
    RouteCountQD,
    BlackBoxEA,
    GrayBoxEA,
)

SEEDS = range(200, 220)
# Pilot, previous comparison, and examples used during development.
DEVELOPMENT = {
    "X-n101-k25",
    "X-n106-k14",
    "X-n139-k10",
    "X-n176-k26",
    "X-n186-k15",
    "X-n223-k34",
    "X-n242-k48",
    "X-n270-k35",
    "X-n303-k21",
    "X-n367-k17",
    "X-n429-k61",
    "X-n502-k39",
    "X-n548-k50",
    "X-n801-k40",
    "X-n876-k59",
}


def instance_size(name):
    return int(name.split("-n")[1].split("-")[0]) - 1


def select_instances():
    names = sorted(set(available_instances()) - DEVELOPMENT, key=instance_size)
    rng = random.Random(334912)
    return [
        rng.choice(names[i * len(names) // 10 : (i + 1) * len(names) // 10])
        for i in range(10)
    ]


def run_instance(name):
    instance = load_instance(name)
    trace_instance = select_instances()[0]
    rows = []
    for seed in SEEDS:
        for cls in ALGORITHMS:
            solver = cls(instance, seed=seed)
            result = solver.solve()
            if result.evaluations != 100 * instance.n:
                raise RuntimeError(
                    f"Incomplete budget for {name}, {seed}, {cls.__name__}"
                )
            row = {
                "instance": name,
                "seed": seed,
                "algorithm": cls.__name__,
                "cost": result.best_cost,
                "evaluations": result.evaluations,
            }
            if isinstance(solver, RouteCountQD):
                row["archive"] = {
                    k: cost for k, (cost, _) in sorted(solver.archive.items())
                }
            if (
                isinstance(solver, MutationEA)
                and name == trace_instance
                and seed == SEEDS[0]
            ):
                row["trace"] = solver.trace
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (
        ProcessPoolExecutor(args.workers) as pool,
        gzip.open(args.output, "xt", encoding="utf-8") as output,
    ):
        for rows in pool.map(run_instance, select_instances()):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=output)
