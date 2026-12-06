"""Run an identical CVRP protocol for every method and write a complete result file."""

import argparse
import errno
import gzip
import hashlib
import io
import json
import platform
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from CVRP.algorithms import (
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
from CVRP.baseline import GreedyInitializedEA, OnePlusOneEA
from CVRP.problem import available_instances, load_bundled_instance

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
SELECTION_SEED = 334912
REPEATS = 20
FIRST_SEED = 200
PILOT_SELECTION_SEED = 2026
PILOT_SEEDS = (0, 1, 2)
PILOT_RANGES = ((100, 150), (150, 200), (200, 250))
DEVELOPMENT_INSTANCES = (
    "X-n101-k25",
    "X-n139-k10",
    "X-n186-k15",
    "X-n223-k34",
    "X-n270-k35",
    "X-n303-k21",
    "X-n367-k17",
    "X-n429-k61",
    "X-n502-k39",
    "X-n548-k50",
    "X-n801-k40",
    "X-n876-k59",
)
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_PILOT = PACKAGE_DIR / "pilot.jsonl.gz"
DEFAULT_RESULTS = PACKAGE_DIR / "results.jsonl.gz"
SOURCE_ROOT = PACKAGE_DIR.parent


class PilotMutationEA(MutationEA):
    minimum_moves = 0


def instance_size(name):
    return int(name.split("-n")[1].split("-")[0]) - 1


def select_pilot_instances():
    names = available_instances()
    rng = random.Random(PILOT_SELECTION_SEED)
    return [
        rng.choice([name for name in names if lo <= instance_size(name) < hi])
        for lo, hi in PILOT_RANGES
    ]


def select_instances():
    names = sorted(
        set(available_instances()) - development_instances(), key=instance_size
    )
    rng = random.Random(SELECTION_SEED)
    strata = [
        names[i * len(names) // 10 : (i + 1) * len(names) // 10] for i in range(10)
    ]
    return [rng.choice(group) for group in strata]


def development_instances():
    return set(select_pilot_instances()) | set(DEVELOPMENT_INSTANCES)


def seeds_for_repeats(repeats):
    # Consecutive seeds are fully specified and each repeat resets the RNG.
    return list(range(FIRST_SEED, FIRST_SEED + repeats))


def source_digest():
    paths = [
        *SOURCE_ROOT.glob("CVRP/*.py"),
        *SOURCE_ROOT.glob("CVRP/cpp/*.cpp"),
        *SOURCE_ROOT.glob("CVRP/dataset/*.xml"),
        Path(__file__).resolve(),
    ]
    entries = []
    for path in sorted(paths):
        source = path.read_bytes().replace(b"\r\n", b"\n")
        source_hash = hashlib.sha256(source).hexdigest()
        entries.append(f"{source_hash}  {path.relative_to(SOURCE_ROOT).as_posix()}")
    manifest = "\n".join(entries)
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def protocol(backend, repeats, pilot=False):
    algorithms = (PilotMutationEA,) if pilot else ALGORITHMS
    params = {
        cls.__name__: {
            key: value
            for base in reversed(cls.__mro__)
            for key, value in vars(base).items()
            if not key.startswith("_") and type(value) in (float, int, bool)
        }
        for cls in algorithms
    }
    return {
        "schema": 3,
        "series": "pilot" if pilot else "test",
        "source_sha256": source_digest(),
        "instances": select_pilot_instances() if pilot else select_instances(),
        "seeds": list(PILOT_SEEDS) if pilot else seeds_for_repeats(repeats),
        "selection_seed": PILOT_SELECTION_SEED if pilot else SELECTION_SEED,
        "excluded_instances": [] if pilot else sorted(development_instances()),
        "algorithms": [cls.__name__ for cls in algorithms],
        "parameters": params,
        "backend": backend,
        "python": platform.python_version(),
    }


@lru_cache(maxsize=1)
def get_instance(name):
    return load_bundled_instance(name)


def run_block(job):
    name, seeds, backend, algorithms = job
    instance = get_instance(name)
    rows = []
    for seed in seeds:
        for cls in algorithms:
            solver = cls(instance, seed=seed, backend=backend)
            result = solver.solve()
            if result.evaluations != 100 * instance.n:
                raise RuntimeError(f"{name}, {seed}, {cls.__name__}: incorrect budget")
            row = {
                "instance": name,
                "n": instance.n,
                "seed": seed,
                "algorithm": cls.__name__,
                "cost": result.best_cost,
                "budget": result.budget,
                "evaluations": result.evaluations,
                "permutation": result.best_permutation,
            }
            if isinstance(solver, RouteCountQD):
                row["archive"] = {
                    k: {"cost": cost, "permutation": p}
                    for k, (cost, p) in sorted(solver.archive.items())
                }
            if isinstance(solver, MutationEA):
                row["trace"] = solver.trace
                if isinstance(solver, PilotMutationEA):
                    row["floor_attempts"] = solver.floor_attempts
                    row["floor_zero_moves"] = solver.floor_zero_moves
            rows.append(row)
    return rows


def publish_file(source, destination):
    try:
        destination.hardlink_to(source)
        return
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV):
            raise
    with source.open("rb") as reader:
        writer = destination.open("xb")
        try:
            with writer:
                shutil.copyfileobj(reader, writer)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise



@contextmanager
def output_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as tmp:
        temporary = Path(tmp.name)
    try:
        if path.suffix == ".gz":
            with (
                temporary.open("wb") as raw,
                gzip.GzipFile(
                    filename="", fileobj=raw, mode="wb", mtime=0
                ) as compressed,
                io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream,
            ):
                yield stream
        else:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                yield stream
        publish_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def positive_int(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=positive_int)
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument(
        "--pilot", action="store_true", help="replay the unshifted mutation pilot"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.pilot and args.repeats is not None:
        parser.error("--pilot always uses seeds 0, 1, 2 and does not accept --repeats")
    repeats = REPEATS if args.repeats is None else args.repeats
    if not args.pilot and repeats < 2:
        parser.error("--repeats must be at least 2 for the test series")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    metadata = protocol(args.backend, repeats, args.pilot)
    instances, seeds = metadata["instances"], metadata["seeds"]
    algorithms = (PilotMutationEA,) if args.pilot else ALGORITHMS
    # Spread the expensive larger cases across workers from the start.
    jobs = [
        (name, seeds[i : i + 2], args.backend, algorithms)
        for i in range(0, len(seeds), 2)
        for name in reversed(instances)
    ]
    executor = ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()
    with executor as pool, output_file(args.output) as stream:
        digest = hashlib.sha256()
        header = json.dumps(metadata, sort_keys=True) + "\n"
        stream.write(header)
        digest.update(header.encode("utf-8"))
        blocks = pool.map(run_block, jobs) if pool else map(run_block, jobs)
        for (name, block_seeds, _, _), rows in zip(jobs, blocks, strict=True):
            for row in rows:
                line = json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                stream.write(line)
                digest.update(line.encode("utf-8"))
            print(name, *block_seeds, f"{len(rows)} runs", flush=True)
        stream.write(json.dumps({"sha256": digest.hexdigest()}) + "\n")


if __name__ == "__main__":
    main()
