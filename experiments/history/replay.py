"""Reproduce the scores and diagnostics from the original 90-run pilot."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from CVRP.baseline import GreedyInitializedEA, OnePlusOneEA
from experiments.history.algorithms import (
    BlackBoxEA,
    EdgeEDA,
    FixedMutationEA,
    GrayBoxEA,
    MutationEA,
    NonElitistEA,
    RouteCountQD,
    SimulatedAnnealing,
)
from experiments.run import (
    PILOT_SEEDS,
    get_instance,
    positive_int,
    select_pilot_instances,
)

ALGORITHMS = (
    OnePlusOneEA,
    GreedyInitializedEA,
    NonElitistEA,
    SimulatedAnnealing,
    MutationEA,
    FixedMutationEA,
    EdgeEDA,
    RouteCountQD,
    BlackBoxEA,
    GrayBoxEA,
)
REFERENCE = Path(__file__).with_name("results.jsonl.gz")


def compute_run(job):
    name, seed, algorithm, backend = job
    instance = get_instance(name)
    solver = algorithm(instance, seed=seed, backend=backend)
    result = solver.solve()
    row = {
        "instance": name,
        "n": instance.n,
        "seed": seed,
        "algorithm": algorithm.__name__,
        "cost": result.best_cost,
        "evaluations": result.evaluations,
    }
    if isinstance(solver, RouteCountQD):
        row["archive"] = {
            str(count): cost for count, (cost, _) in solver.archive.items()
        }
    if isinstance(solver, MutationEA):
        row["trace"] = [list(point) for point in solver.trace]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=positive_int, default=3)
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    args = parser.parse_args()
    jobs = [
        (name, seed, algorithm, args.backend)
        for name in select_pilot_instances()
        for seed in PILOT_SEEDS
        for algorithm in ALGORITHMS
    ]
    with gzip.open(REFERENCE, "rt", encoding="utf-8") as stream:
        expected = [json.loads(line) for line in stream]
    with ProcessPoolExecutor(args.workers) as pool:
        for reference, observed in zip(
            expected, pool.map(compute_run, jobs), strict=True
        ):
            reference.pop("seconds")
            if reference != observed:
                raise ValueError(f"historical pilot mismatch: {observed}")
    print(f"{len(jobs)} historical pilot runs match the recorded data")


if __name__ == "__main__":
    main()
