"""Generate a compact Russian report and figures from run.py output."""

import argparse
import collections
import gzip
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
with gzip.open(
    Path(__file__).with_name("results.jsonl.gz"), "rt", encoding="utf-8"
) as stream:
    rows = [json.loads(line) for line in stream]
by = collections.defaultdict(list)
for r in rows:
    by[(r["instance"], r["algorithm"])].append(r["cost"])
names = sorted({r["instance"] for r in rows})
algs = list(dict.fromkeys(r["algorithm"] for r in rows))


def page(pdf, title, lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.09, 0.95, title, size=16, weight="bold", va="top")
    fig.text(0.09, 0.90, "\n".join(lines), size=9, va="top", linespacing=1.45)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


with args.output.open("xb") as output, PdfPages(output) as pdf:
    page(
        pdf,
        "Эволюционные алгоритмы для CVRP",
        [
            "ФИО, группа, ИСУ: заполнить перед сдачей",
            "",
            "Аннотация. Реализованы алгоритмы поиска на перестановках,",
            "включая EDA, QD, адаптацию мутации и два специальных алгоритма.",
            "Эксперименты сравнивают лучшую оценку за ограниченный бюджет.",
            "",
            "Постановка. Для каждой перестановки динамическое программирование",
            "находит разбиение на допустимые маршруты минимальной длины.",
            "Все кандидаты оцениваются через BudgetedObjective.evaluate;",
            "бюджет B = 100n, включая начальную точку и рестарты.",
            "",
            "Методика. Из встроенной библиотеки случайно выбрано по одному",
            "экземпляру в диапазонах n = 100–149, 150–199 и 200–249;",
            "генератор random.Random(2026), сортированный список исходных имён.",
            "Выбор до сравнения; параметры заданы заранее, без настройки на тесте.",
            "Независимые запуски: seed = 0, 1, 2. Это небольшой разведочный",
            "эксперимент, ограничивающий статистическую силу выводов.",
            "Экземпляры: " + ", ".join(names),
            "Прототипы используются без изменений. Метрика — минимум за запуск.",
            "",
            "Код, список запусков и сырые результаты: experiments/history/replay.py и results.jsonl.gz.",
        ],
    )
    page(
        pdf,
        "Алгоритмы",
        [
            "Неэлитический EA: из четырёх мутантов выбирается лучший, даже",
            "если он хуже родителя. Мутация — инверсия или вставка.",
            "Отжиг: та же мутация; ухудшение Δ принимается с exp(−Δ/T),",
            "T = (f начального решения / n) × 0,001^(t/B).",
            "",
            "Адаптация: R ~ Poisson(θ) мутаций. Каждые 50 оценок:",
            "θ ← clip(θ exp(p − 0,2), 0,1, 8), где p — доля строгих улучшений.",
            "Контроль использует θ = 1; равные решения принимаются.",
            "",
            "EDA: 30 выборок, лучшая треть популяции строит матрицу частот",
            "соседства; сглаженные частоты задают вероятности следующего клиента.",
            "QD: архив хранит лучший путь для каждого числа маршрутов, полученного",
            "после оценки через routes; родитель равновероятно выбирается из архива.",
            "",
            "Black-box EA: случайная точка; инверсия/вставка, 10% двойных мутаций;",
            "принять потомка при f ≤ f родителя; рестарт после 12n неулучшений.",
            "Gray-box EA: жадное начало; случайно выбирается клиент и один из",
            "20 ближайших по матрице расстояний, затем инверсия или вставка;",
            "потомок принимается при f ≤ f родителя. Других данных не использует.",
            "Оба алгоритма сохраняют глобально лучшее оценённое решение.",
        ],
    )
    lines = ["Средняя стоимость по трём seed (меньше — лучше):", ""]
    for name in names:
        lines.append(name)
        for alg in algs:
            if (name, alg) in by:
                lines.append(f"  {alg:24s} {statistics.mean(by[name, alg]):.1f}")
        lines.append("")
    page(pdf, "Результаты по экземплярам", lines)
    lines = ["Сравнение по среднему значению на каждом экземпляре:", ""]
    for alg, base in [
        ("BlackBoxEA", "OnePlusOneEA"),
        ("GrayBoxEA", "GreedyInitializedEA"),
    ]:
        diffs = [
            (statistics.mean(by[n, alg]) / statistics.mean(by[n, base]) - 1) * 100
            for n in names
        ]
        wins = sum(x < 0 for x in diffs)
        # Two-sided exact sign test; instances are the independent units.
        nonzero = [x for x in diffs if x != 0]
        w = sum(x < 0 for x in nonzero)
        p = (
            min(
                1.0,
                2
                * sum(
                    math.comb(len(nonzero), i)
                    for i in range(min(w, len(nonzero) - w) + 1)
                )
                / 2 ** len(nonzero),
            )
            if nonzero
            else 1.0
        )
        lines += [
            f"{alg} против {base}:",
            f"  относительные отличия (%): {[round(x, 2) for x in diffs]}",
            f"  побед: {wins}/{len(names)}, двусторонний знаковый тест p={p:.3f}",
            "",
        ]
    lines += [
        "Нулевая гипотеза знакового теста: знаки различий равновероятны.",
        "Независимые единицы — экземпляры, а не повторы одного экземпляра.",
        "При трёх экземплярах даже три победы дают p = 0,25;",
        "подтвердить статистическое превосходство нельзя.",
        "",
        "Выводы ограничены выборкой. QD показывает набор занятых ячеек",
        "ниже; пустые значения числа маршрутов не означают невозможность.",
        "Для уверенных выводов нужны больше случайных экземпляров и повторов.",
    ]
    page(pdf, "Статистическое сравнение и выводы", lines)
    comparisons = [
        (a, b)
        for a in algs
        if a not in ("OnePlusOneEA", "GreedyInitializedEA")
        for b in ("OnePlusOneEA", "GreedyInitializedEA")
    ]
    comparisons.append(("MutationEA", "FixedMutationEA"))
    lines = ["Медиана относительной разницы средних по экземплярам, %:", ""]
    for a, b in comparisons:
        diff = [
            (statistics.mean(by[n, a]) / statistics.mean(by[n, b]) - 1) * 100
            for n in names
        ]
        lines.append(f"{a} / {b}: {statistics.median(diff):+.2f}%")
    lines += [
        "",
        "Отрицательная разница соответствует улучшению.",
        "Сравнения разведочные; множественная проверка гипотез не выполнялась.",
    ]
    page(pdf, "Сравнение всех методов", lines)
    lines = []
    for name in names:
        q = [
            r
            for r in rows
            if r["instance"] == name and r["algorithm"] == "RouteCountQD"
        ]
        for r in q:
            lines.append(
                f"{name}, seed {r['seed']}: {', '.join(sorted(r['archive'], key=int))} ({len(r['archive'])} ячеек)"
            )
    page(pdf, "Заполненность архива QD", lines)
    page(
        pdf,
        "Литература",
        [
            "1. Ralphs et al. On the capacitated vehicle routing problem.",
            "Mathematical Programming 94, 343–359 (2003).",
            "2. Uchoa et al. New benchmark instances for the CVRP.",
            "European Journal of Operational Research 257(3), 845–858 (2017).",
            "DOI: 10.1016/j.ejor.2016.08.012. Библиография: report/bibliography.bib.",
        ],
    )
    trace = next(r for r in rows if r["algorithm"] == "MutationEA")
    x, theta, cost = zip(*trace["trace"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, cost, color="tab:blue")
    ax.set_xlabel("Число вычислений")
    ax.set_ylabel("Лучшее значение", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(x, theta, color="tab:red")
    ax2.set_ylabel("θ", color="tab:red")
    ax.set_title(f"Адаптация шага: {trace['instance']}, seed {trace['seed']}")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
print(args.output)
