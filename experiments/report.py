"""Validate the experiment log and build the Russian PDF report."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, median
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from CVRP.algorithms import MutationEA, shuffled
from CVRP.problem import load_bundled_instance
from experiments.run import (
    ALGORITHMS,
    DEFAULT_PILOT,
    DEFAULT_RESULTS,
    PilotMutationEA,
    protocol,
    publish_file,
)

plt.switch_backend("Agg")

BASELINES = ("OnePlusOneEA", "GreedyInitializedEA")
PRIMARY = (("BlackBoxEA", BASELINES[0]), ("GrayBoxEA", BASELINES[1]))
ROOT = Path(__file__).resolve().parents[1]


def validate_solution(instance, permutation, cost, route_count=None):
    if not math.isfinite(cost):
        raise ValueError(f"{instance.name}: non-finite fitness")
    if cost != instance.dynamic_programming_fitness(permutation):
        raise ValueError(
            f"{instance.name}: saved fitness does not match the permutation"
        )
    if route_count is not None and route_count != len(instance.routes(permutation)):
        raise ValueError(f"{instance.name}: incorrect QD archive key")


def validate_mutation_trace(row, solver, initial_cost):
    trace = row["trace"]
    budget = row["budget"]
    if (
        [t[0] for t in trace] != [*range(1, budget, solver.window), budget]
        or trace[0][1:] != [solver.initial_theta, initial_cost, 0]
        or trace[-1][2] != row["cost"]
    ):
        raise ValueError(f"{row['instance']}: inconsistent mutation trace")
    for (before, theta, cost, _), (
        after,
        next_theta,
        next_cost,
        successes,
    ) in itertools.pairwise(trace):
        size = after - before
        expected = (
            solver.update_theta(theta, successes) if size == solver.window else theta
        )
        if (
            type(successes) is not int
            or not 0 <= successes <= size
            or not math.isfinite(next_cost)
            or next_cost > cost
            or (next_cost < cost) != (successes > 0)
            or next_theta != expected
        ):
            raise ValueError(
                f"{row['instance']}: inconsistent mutation update at {after}"
            )


def floor_attempts(row):
    return sum(
        after[0] - before[0]
        for before, after in itertools.pairwise(row["trace"])
        if before[1] == MutationEA.theta_min
    )


def read_results(path, *, pilot=False):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        lines = list(stream)
    if len(lines) < 3:
        raise ValueError(f"{path}: incomplete result file")
    digest = hashlib.sha256()
    for line in lines[:-1]:
        digest.update(line.encode("utf-8"))
    if json.loads(lines[-1]) != {"sha256": digest.hexdigest()}:
        raise ValueError(f"{path}: result checksum mismatch")
    metadata = json.loads(lines[0])
    rows = [json.loads(line) for line in lines[1:-1]]
    seeds = metadata.get("seeds", [])
    backend = metadata.get("backend")
    if (
        backend not in ("cpp", "python")
        or len(seeds) < 2
        or not isinstance(metadata.get("python"), str)
    ):
        raise ValueError(
            f"{path}: expected a supported backend and at least two repeats"
        )
    expected_metadata = protocol(backend, len(seeds), pilot)
    # The reader can run under a different Python version than the recorded optimizer.
    expected_metadata["python"] = metadata["python"]
    published_sources = {
        "be60a78a89929b75620704544c6dcaf527fdb0dbbf142ad65ad794513fe438e9": "23e717e63f169506279ecaabee3953c16d6560ec8207e3cf18d371b6b3c5fc47",
        "9e667bacb9e195332e30ce89264ba64872e22dec282c49561525323bde077e26": "23e717e63f169506279ecaabee3953c16d6560ec8207e3cf18d371b6b3c5fc47",
    }
    if digest.hexdigest() in published_sources:
        expected_metadata["source_sha256"] = published_sources[digest.hexdigest()]
    if metadata != expected_metadata:
        raise ValueError(
            f"{path}: results do not match the benchmark sources or protocol"
        )
    names, algorithms = metadata["instances"], metadata["algorithms"]
    expected = {
        (name, seed, alg) for name in names for seed in seeds for alg in algorithms
    }
    observed = {(row["instance"], row["seed"], row["algorithm"]) for row in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError(
            f"Incomplete results, unexpected runs or duplicates: "
            f"{len(rows)} rows, {len(expected)} expected"
        )
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["instance"]].append(row)
    classes = {
        cls.__name__: cls for cls in ((PilotMutationEA,) if pilot else ALGORITHMS)
    }
    for name in names:
        instance = load_bundled_instance(name)
        budget = 100 * instance.n
        initial_costs = {
            seed: instance.dynamic_programming_fitness(
                shuffled(instance.n, Random(seed))
            )
            for seed in seeds
        }
        for row in by_name[name]:
            if (
                row["n"] != instance.n
                or row["evaluations"] != budget
                or row["budget"] != budget
            ):
                raise ValueError(f"{name}: incorrect evaluation budget")
            validate_solution(instance, row["permutation"], row["cost"])
            solver = classes[row["algorithm"]]
            if issubclass(solver, MutationEA):
                validate_mutation_trace(row, solver, initial_costs[row["seed"]])
            if pilot and (
                row["floor_attempts"] != floor_attempts(row)
                or not 0 <= row["floor_zero_moves"] <= row["floor_attempts"]
            ):
                raise ValueError(f"{name}: inconsistent pilot counts")
            if row["algorithm"] == "RouteCountQD":
                archive = row["archive"]
                if min(cell["cost"] for cell in archive.values()) != row["cost"]:
                    raise ValueError(f"{name}: incorrect minimum of the QD archive")
                for count, cell in archive.items():
                    validate_solution(
                        instance, cell["permutation"], cell["cost"], int(count)
                    )
    return metadata, rows


def sign_test(differences):
    wins = losses = 0
    for difference in differences:
        wins += difference < 0
        losses += difference > 0
    total = wins + losses
    p_value = min(
        1.0,
        2 * sum(math.comb(total, k) for k in range(min(wins, losses) + 1)) / 2**total,
    )
    return wins, losses, p_value


def holm(p_values):
    adjusted = {}
    previous = 0.0
    for i, pair in enumerate(sorted(p_values, key=p_values.get)):
        previous = max(previous, min(1.0, (len(p_values) - i) * p_values[pair]))
        adjusted[pair] = previous
    return adjusted


def tex_number(x, decimals=2):
    return f"{x:.{decimals}f}".replace(".", "{,}")


def table_row(*columns):
    return " & ".join(str(x) for x in columns) + r" \\"


def write_tables(work, metadata, rows):
    names = metadata["instances"]
    scores = defaultdict(dict)
    for row in rows:
        scores[row["instance"], row["algorithm"]][row["seed"]] = row["cost"]

    comparisons = [
        (cls.__name__, base)
        for cls in ALGORITHMS
        if cls.__name__ not in BASELINES
        for base in BASELINES
    ]
    controls = ("FixedMutationEA", "SmallFixedMutationEA")
    comparisons.extend(("MutationEA", control) for control in controls)
    effects, tests = {}, {}
    for pair in comparisons:
        method, base = pair
        effects[pair] = [
            100
            * (mean(scores[n, method].values()) / mean(scores[n, base].values()) - 1)
            for n in names
        ]
        tests[pair] = sign_test(effects[pair])
    adjusted = holm({pair: tests[pair][2] for pair in comparisons})
    paired = {
        (name, pair): sign_test(
            scores[name, pair[0]][seed] - scores[name, pair[1]][seed]
            for seed in metadata["seeds"]
        )
        for name in names
        for pair in PRIMARY
    }
    paired_adjusted = holm({key: value[2] for key, value in paired.items()})

    with (work / "instances.tex").open("w", encoding="utf-8") as stream:
        for i, name in enumerate(names, 1):
            n = next(row["n"] for row in rows if row["instance"] == name)
            print(table_row(i, name, n, 100 * n), file=stream)
        print(r"\bottomrule", file=stream)
    with (work / "comparisons.tex").open("w", encoding="utf-8") as stream:
        for method, base in comparisons:
            pair = method, base
            wins, losses, p_value = tests[pair]
            print(
                table_row(
                    method,
                    base,
                    tex_number(median(effects[pair])),
                    f"{wins}/{losses}",
                    tex_number(p_value, 4),
                    tex_number(adjusted[pair], 4),
                ),
                file=stream,
            )
        print(r"\bottomrule", file=stream)
    with (work / "primary.tex").open("w", encoding="utf-8") as stream:
        for i, name in enumerate(names):
            cells = []
            for pair in PRIMARY:
                wins, losses, _ = paired[name, pair]
                cells.extend(
                    (
                        tex_number(effects[pair][i]),
                        f"{wins}/{losses}",
                        tex_number(paired_adjusted[name, pair], 6),
                    )
                )
            print(table_row(name, *cells), file=stream)
        print(r"\bottomrule", file=stream)
    with (work / "means.tex").open("w", encoding="utf-8") as stream:
        for name in names:
            for cls in ALGORITHMS:
                alg = cls.__name__
                values = scores[name, alg].values()
                spread = statistics.stdev(values)
                print(
                    table_row(
                        name, alg, tex_number(mean(values), 1), tex_number(spread, 1)
                    ),
                    file=stream,
                )
        print(r"\bottomrule", file=stream)
    with (work / "summary.tex").open("w", encoding="utf-8") as stream:
        seeds = metadata["seeds"]
        span = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}--{seeds[-1]}"
        print(r"\newcommand{\RunSeeds}{" + span + "}", file=stream)
        print(r"\newcommand{\RunRepeats}{" + str(len(seeds)) + "}", file=stream)
        print(r"\newcommand{\RunBackend}{" + metadata["backend"] + "}", file=stream)
        print(r"\newcommand{\RunPython}{" + metadata["python"] + "}", file=stream)
        for macro, pair in zip(("Black", "Gray"), PRIMARY, strict=True):
            wins, losses, _ = tests[pair]
            print(r"\newcommand{\Win" + macro + "}{" + str(wins) + "}", file=stream)
            print(r"\newcommand{\Loss" + macro + "}{" + str(losses) + "}", file=stream)
            print(
                r"\newcommand{\Effect"
                + macro
                + "}{$"
                + tex_number(median(effects[pair]))
                + "$}",
                file=stream,
            )
            print(
                r"\newcommand{\P"
                + macro
                + "}{$"
                + tex_number(adjusted[pair], 4)
                + "$}",
                file=stream,
            )
            conclusion = (
                "Знаковый тест подтверждает преимущество после поправки Холма."
                if adjusted[pair] < 0.05 and wins > losses
                else "Знаковый тест не подтверждает преимущество на уровне 0,05 после поправки Холма."
            )
            print(
                r"\newcommand{\Conclusion" + macro + "}{" + conclusion + "}",
                file=stream,
            )
        for macro, pair in (
            ("BlackVsGreedy", ("BlackBoxEA", BASELINES[1])),
            ("GrayVsRandom", ("GrayBoxEA", BASELINES[0])),
        ):
            delta = tex_number(median(effects[pair]))
            print(r"\newcommand{\Effect" + macro + "}{" + delta + r"\%}", file=stream)
        for macro, alg in (
            ("NonElitist", "NonElitistEA"),
            ("Anneal", "SimulatedAnnealing"),
            ("Adaptive", "MutationEA"),
            ("Eda", "EdgeEDA"),
            ("Qd", "RouteCountQD"),
        ):
            deltas = [tex_number(median(effects[alg, b])) for b in BASELINES]
            print(
                r"\newcommand{\Effect"
                + macro
                + "}{$"
                + deltas[0]
                + r"\%$ и $"
                + deltas[1]
                + r"\%$}",
                file=stream,
            )
        for suffix, control in zip(("Control", "Small"), controls, strict=True):
            pair = ("MutationEA", control)
            wins, losses, _ = tests[pair]
            print(
                r"\newcommand{\Effect"
                + suffix
                + "}{$"
                + tex_number(median(effects[pair]))
                + r"\%$}",
                file=stream,
            )
            print(
                r"\newcommand{\P"
                + suffix
                + "}{$"
                + tex_number(adjusted[pair], 4)
                + "$}",
                file=stream,
            )
            print(
                r"\newcommand{\Signs" + suffix + "}{" + f"{wins}/{losses}" + "}",
                file=stream,
            )
            step = r"$\theta=1$" if suffix == "Control" else r"$\theta=0{,}1$"
            if adjusted[pair] >= 0.05:
                summary = f"Тест не выявил различия между адаптацией и фиксированным шагом {step}."
            elif wins > losses:
                summary = f"Адаптация чаще выигрывала у фиксированного шага {step}."
            else:
                summary = f"Фиксированный шаг {step} чаще выигрывал у адаптации."
            print(
                rf"\newcommand{{\{suffix}Conclusion}}{{{summary}}}",
                file=stream,
            )


def write_figures(work, metadata, rows):
    samples = {(r["instance"], r["seed"], r["algorithm"]): r for r in rows}
    names = metadata["instances"]
    seed = metadata["seeds"][0]
    name = names[0]
    fig, (cost_ax, theta_ax) = plt.subplots(
        2, 1, figsize=(7, 4.7), sharex=True, layout="constrained"
    )
    for alg, label, style in (
        ("MutationEA", "Адаптация", "-"),
        ("FixedMutationEA", "Фиксированный θ = 1", "--"),
        ("SmallFixedMutationEA", "Фиксированный θ = 0,1", ":"),
    ):
        x, theta, cost, _ = zip(*samples[name, seed, alg]["trace"])
        cost_ax.step(x, cost, where="post", label=label, linestyle=style)
        theta_ax.step(x, theta, where="post", linestyle=style)
    cost_ax.set_ylabel("Лучшая длина")
    cost_ax.legend()
    theta_ax.set_ylabel("Параметр θ")
    theta_ax.set_xlabel("Число вычислений функции приспособленности")
    for ax in (cost_ax, theta_ax):
        ax.grid(alpha=0.25)
    fig.savefig(work / "adaptation.pdf")
    plt.close(fig)

    with (work / "qd.tex").open("w", encoding="utf-8") as stream:
        for name in names:
            keys = [
                sorted(map(int, samples[name, s, "RouteCountQD"]["archive"]))
                for s in metadata["seeds"]
            ]
            sizes = [len(k) for k in keys]
            best = min(
                samples[name, seed, "RouteCountQD"]["archive"].items(),
                key=lambda item: item[1]["cost"],
            )
            print(
                table_row(
                    name,
                    sizes[0],
                    tex_number(median(sizes), 1),
                    f"{min(sizes)}--{max(sizes)}",
                    best[0],
                ),
                file=stream,
            )
        print(r"\bottomrule", file=stream)
    fig, axes = plt.subplots(5, 2, figsize=(7, 7.7), layout="constrained")
    for name, ax in zip(names, axes.flat, strict=True):
        archive = samples[name, seed, "RouteCountQD"]["archive"]
        counts = sorted(map(int, archive))
        ax.scatter(counts, [archive[str(k)]["cost"] for k in counts], s=10)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.supxlabel("Число выездов")
    fig.supylabel("Лучшая длина в ячейке")
    fig.savefig(work / "archive.pdf")
    plt.close(fig)
    with (work / "figure-case.tex").open("w", encoding="utf-8") as stream:
        print(r"\newcommand{\FigureInstance}{" + names[0] + "}", file=stream)
        print(r"\newcommand{\FigureSeed}{" + str(seed) + "}", file=stream)
        adaptive = samples[names[0], seed, "MutationEA"]
        floor = next(
            (
                t
                for t, theta, _, _ in adaptive["trace"]
                if theta == MutationEA.theta_min
            ),
            None,
        )
        floor_note = (
            f"Параметр достигает нижней границы 0,1 к оценке {floor}."
            if floor is not None
            else "Параметр остаётся выше нижней границы 0,1 в течение запуска."
        )
        archives = [list(map(int, row["archive"])) for row in rows if "archive" in row]
        archive_sizes = [len(keys) for keys in archives]
        gaps = sum(max(keys) - min(keys) + 1 - len(keys) for keys in archives)
        adaptive_rows = [row for row in rows if row["algorithm"] == "MutationEA"]
        floor_share = median(
            100 * floor_attempts(row) / (row["budget"] - 1) for row in adaptive_rows
        )
        print(r"\newcommand{\FloorNote}{" + floor_note + "}", file=stream)
        print(
            r"\newcommand{\FloorShare}{" + tex_number(floor_share, 1) + r"\%}",
            file=stream,
        )
        print(r"\newcommand{\QDGaps}{" + str(gaps) + "}", file=stream)
        print(r"\newcommand{\QDArchives}{" + str(len(archives)) + "}", file=stream)
        print(
            r"\newcommand{\QDRange}{"
            + f"{min(archive_sizes)}--{max(archive_sizes)}"
            + "}",
            file=stream,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--pilot-input", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    metadata, rows = read_results(args.input)
    _, pilot_rows = read_results(args.pilot_input, pilot=True)
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        for file in ("report.tex", "bibliography.bib"):
            shutil.copyfile(ROOT / "report" / file, work / file)
        write_tables(work, metadata, rows)
        write_figures(work, metadata, rows)
        attempts = sum(row["floor_attempts"] for row in pilot_rows)
        zeros = sum(row["floor_zero_moves"] for row in pilot_rows)
        with (work / "pilot-summary.tex").open("w", encoding="utf-8") as stream:
            print(r"\newcommand{\PilotTrials}{" + str(attempts) + "}", file=stream)
            print(r"\newcommand{\PilotZeros}{" + str(zeros) + "}", file=stream)
            print(
                r"\newcommand{\PilotRate}{"
                + tex_number(100 * zeros / attempts, 1)
                + r"\%}",
                file=stream,
            )
        subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-halt-on-error",
                "-interaction=nonstopmode",
                "report.tex",
            ],
            cwd=work,
            check=True,
        )
        publish_file(work / "report.pdf", destination)


if __name__ == "__main__":
    main()
