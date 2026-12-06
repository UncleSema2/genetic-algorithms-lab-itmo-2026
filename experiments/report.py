"""Build the CVRP laboratory report from the saved runs."""

import argparse
import gzip
import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from experiments.run import ALGORITHMS, SEEDS, instance_size, select_instances

plt.switch_backend("Agg")

BASELINES = ("OnePlusOneEA", "GreedyInitializedEA")
PRIMARY = (("BlackBoxEA", BASELINES[0]), ("GrayBoxEA", BASELINES[1]))
ROOT = Path(__file__).resolve().parents[1]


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


def write_tables(work, names, rows):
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
            scores[name, pair[0]][seed] - scores[name, pair[1]][seed] for seed in SEEDS
        )
        for name in names
        for pair in PRIMARY
    }
    paired_adjusted = holm({key: value[2] for key, value in paired.items()})

    with (work / "instances.tex").open("w", encoding="utf-8") as stream:
        for i, name in enumerate(names, 1):
            n = instance_size(name)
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
                spread = stdev(values)
                print(
                    table_row(
                        name, alg, tex_number(mean(values), 1), tex_number(spread, 1)
                    ),
                    file=stream,
                )
        print(r"\bottomrule", file=stream)


def write_figures(work, names, rows):
    samples = {(r["instance"], r["seed"], r["algorithm"]): r for r in rows}
    seed = SEEDS[0]
    name = names[0]
    fig, (cost_ax, theta_ax) = plt.subplots(
        2, 1, figsize=(7, 4.7), sharex=True, layout="constrained"
    )
    for alg, label, style in (
        ("MutationEA", "Адаптация", "-"),
        ("FixedMutationEA", "Фиксированный θ = 1", "--"),
        ("SmallFixedMutationEA", "Фиксированный θ = 0,1", ":"),
    ):
        x, theta, cost = zip(*samples[name, seed, alg]["trace"])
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
                for s in SEEDS
            ]
            sizes = [len(k) for k in keys]
            best = min(
                samples[name, seed, "RouteCountQD"]["archive"].items(),
                key=lambda item: item[1],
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
        ax.scatter(counts, [archive[str(k)] for k in counts], s=10)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.supxlabel("Число выездов")
    fig.supylabel("Лучшая длина в ячейке")
    fig.savefig(work / "archive.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("results.jsonl.gz")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.input, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    names = select_instances()
    expected = {
        (name, seed, cls.__name__)
        for name in names
        for seed in SEEDS
        for cls in ALGORITHMS
    }
    observed = {(row["instance"], row["seed"], row["algorithm"]) for row in rows}
    if expected != observed or len(rows) != len(expected):
        raise ValueError("Expected one result per instance, seed and algorithm")
    if any(row["evaluations"] != 100 * instance_size(row["instance"]) for row in rows):
        raise ValueError("Incorrect evaluation budget")
    with TemporaryDirectory(dir=args.output.resolve().parent) as temp:
        work = Path(temp)
        for file in ("report.tex", "bibliography.bib"):
            shutil.copyfile(ROOT / "report" / file, work / file)
        write_tables(work, names, rows)
        write_figures(work, names, rows)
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
        shutil.copyfile(work / "report.pdf", args.output)


if __name__ == "__main__":
    main()
