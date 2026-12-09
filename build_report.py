# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["matplotlib==3.10.8", "typst==0.14.9"]
# ///
"""Собирает графики и report.pdf из сохранённых результатов экспериментов."""

import csv
from pathlib import Path

import matplotlib as mpl
import typst
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
COLORS = {"X": "#227276", "Y": "#a4492b", "Z": "#514687"}


def rank_plot():
    with (RESULTS / "table_3_movielens.csv").open() as file:
        scores = {(r["method"], r["model"]): float(r["mean"]) for r in csv.DictReader(file)
                  if r["metric"] == "Recall@10"}
    methods = ["Exact", "Sampled", "BV 0.1"]
    orders = [sorted(COLORS, key=lambda model: scores[method, model], reverse=True)
              for method in methods]
    fig = Figure(figsize=(7, 2.25), layout="constrained")
    ax = fig.subplots()
    for model, color in COLORS.items():
        positions = [order.index(model) + 1 for order in orders]
        ax.plot(range(3), positions, color=color, marker="o", markersize=7, lw=2)
        for x, rank in enumerate(positions):
            ax.annotate(model, (x, rank), xytext=(0, 0), textcoords="offset points",
                        ha="center", va="center", weight="bold", color="white", fontsize=9,
                        bbox=dict(boxstyle="round,pad=.24", facecolor=color, edgecolor="none"))
    ax.set_xticks(range(3), ["Полный каталог", "100 негативов", "100 негативов + BV (γ = 0,1)"])
    ax.set_yticks([1, 2, 3], ["1-е место", "2-е место", "3-е место"])
    ax.set(xlim=(-.28, 2.36), ylim=(3.34, .68))
    ax.grid(axis="y", color="#dbe4e6", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(RESULTS / "recall_order.svg", metadata={"Date": None})


def budget_plot():
    with (RESULTS / "hypothesis_runs.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["hypothesis"] == "H1"]
    fig = Figure(figsize=(7, 2.2), layout="constrained")
    ax = fig.subplots()
    for strategy, color, offset in [("5x100", "#a4492b", -.18), ("1x500", "#227276", .18)]:
        margins = [float(r["X"]) - float(r["Y"]) for r in rows if r["protocol"] == strategy]
        counts = [sum(d > 0 for d in margins), sum(d < 0 for d in margins), margins.count(0)]
        bars = ax.bar([i + offset for i in range(3)], counts, width=.33,
                      color=color, label=strategy.replace("x", " × "))
        ax.bar_label(bars, padding=3)
    ax.set_xticks(range(3), ["X выше Y", "Y выше X", "Ничья"])
    ax.set(ylabel="Число повторов", ylim=(0, 115), yticks=[0, 25, 50, 75, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe4e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(RESULTS / "budget_difference.svg", metadata={"Date": None})


def main():
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "movielens-report"}):
        rank_plot()
        budget_plot()
    # Matplotlib поставляет DejaVu Sans и DejaVu Sans Mono с кириллицей.
    fonts = Path(mpl.get_data_path()) / "fonts" / "ttf"
    pdf = typst.compile(str(ROOT / "report.typ"), root=str(ROOT), font_paths=[str(fonts)],
                        ignore_system_fonts=True)
    (ROOT / "report.pdf").write_bytes(pdf)
    print(f"Готово: {ROOT / 'report.pdf'}")


if __name__ == "__main__":
    main()
