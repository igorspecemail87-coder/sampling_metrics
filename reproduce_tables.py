# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy==2.2.6", "matplotlib==3.10.8"]
# ///
"""Таблицы 1 и 2 из On Sampled Metrics for Item Recommendation (KDD 2020).

Запуск: .venv/bin/python reproduce_tables.py или uv run reproduce_tables.py.
Изображения сохраняются в results/ рядом со скриптом.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


CATALOG_SIZE = 10_000
NEGATIVES = 99
REPEATS = 1000
SEED = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"
COLUMNS = ("Модель", "Исходные ранги", "AUC", "AP", "NDCG", "Recall@10")
RANKS = {
    "A": [100, 100, 100, 100, 100],
    "B": [40, 40, 8437, 9266, 4482],
    "C": [212, 2, 743, 5342, 1548],
}


def metrics(ranks, candidate_count):
    """Возвращает средние по пяти примерам. У каждого один релевантный объект."""
    return {
        "AUC": ((candidate_count - ranks) / (candidate_count - 1)).mean(axis=-1),
        "AP": (1 / ranks).mean(axis=-1),
        "NDCG": (1 / np.log2(ranks + 1)).mean(axis=-1),
        "Recall@10": (ranks <= 10).mean(axis=-1),
    }


def output_table(title, subtitle, rows, filename):
    print(title)
    print(" | ".join(COLUMNS))
    for row in rows:
        print(" | ".join(row))

    fig = Figure(figsize=(12, 3.2), facecolor="white")
    fig.text(0.035, 0.84, title, fontsize=21, weight="bold", color="#17334a")
    fig.text(0.035, 0.72, subtitle, fontsize=12, color="#40586b")
    ax = fig.add_axes([0.035, 0.08, 0.93, 0.55])
    ax.set_axis_off()
    table = ax.table(
        cellText=rows, colLabels=COLUMNS, cellLoc="center",
        colWidths=[0.09, 0.25, 0.165, 0.165, 0.165, 0.165], bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#23475c")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#edf3f6" if row % 2 else "#f8fafb")
            cell.set_text_props(color="#17334a")
        if col == 1:
            cell.set_text_props(ha="left")

    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / filename, dpi=240)


def main():
    exact_rows = []
    sampled_rows = []
    rng = np.random.default_rng(SEED)
    for model, positions in RANKS.items():
        ranks = np.array(positions)
        row_labels = [model, ", ".join(map(str, positions))]
        exact = metrics(ranks, CATALOG_SIZE)
        exact_rows.append(row_labels + [f"{v:.3f}" for v in exact.values()])

        # При выборе с возвращением каждый негатив обгоняет цель с вероятностью p.
        p = (ranks - 1) / (CATALOG_SIZE - 1)
        sampled_ranks = 1 + rng.binomial(NEGATIVES, p, size=(REPEATS, len(ranks)))
        per_run = metrics(sampled_ranks, NEGATIVES + 1)
        cells = [f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" for v in per_run.values()]
        sampled_rows.append(row_labels + cells)

    output_table("Таблица 1. Оценка по полному каталогу",
                 f"{CATALOG_SIZE:,} объектов · Один релевантный объект на пример".replace(",", " "),
                 exact_rows, "table_1_exact.png")
    print()
    output_table("Таблица 2. Оценка по выборке",
                 f"{NEGATIVES} негативов с возвращением · Среднее ± стандартное отклонение по {REPEATS} повторам",
                 sampled_rows, "table_2_sampled.png")


if __name__ == "__main__":
    main()
