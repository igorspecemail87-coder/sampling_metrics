# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.2.6", "scipy==1.16.3", "matplotlib==3.10.8"]
# ///
"""Таблицы 3 и 4 из On Sampled Metrics for Item Recommendation. Запуск: uv run reproduce_movielens.py"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import nnls
from scipy.stats import binom

from movielens_models import als_scores, item_scores, item_similarities, items_above_target, load_split


M = 100
REPEATS = 100
SEED = 42
MODELS = ("X", "Y", "Z")
METRICS = ("Recall@10", "NDCG@10", "AP", "AUC")
GAMMAS = (1, 0.1, 0.01, 0.001)
METHODS = ("Exact", "Sampled", "Rank Estimate", "CLS", *(f"BV {g}" for g in GAMMAS))
RESULTS = Path(__file__).resolve().parent / "results"


def metric_values(rank, n):
    top10 = rank <= 10
    return np.stack((top10, top10 / np.log2(1 + rank), 1 / rank, (n - rank) / (n - 1)), axis=-1)


def correction_tables(n):
    """По одному весу для каждого наблюдаемого ранга, отдельно для каждой метрики."""
    ranks = np.arange(1, n + 1)
    sampled = np.arange(1, M + 2)
    truth = metric_values(ranks, n)
    prob = binom.pmf(sampled - 1, M, (ranks[:, None] - 1) / (n - 1))
    tables = {
        "Sampled": metric_values(sampled, M + 1),
        "Rank Estimate": metric_values(1 + (n - 1) * (sampled - 1) // M, n),
    }

    # Убывающие веса CLS задаём свободной константой и неотрицательными
    # разностями соседних весов. Центрирование исключает свободную константу.
    cdf = np.cumsum(prob[:, :-1], axis=1)
    center = cdf.mean(axis=0)
    design = cdf - center
    cls = np.empty_like(tables["Sampled"])
    for j in range(3):
        y = truth[:, j]
        steps, _ = nnls(design, y - y.mean())
        intercept = y.mean() - center.dot(steps)
        cls[:, j] = intercept + np.r_[np.cumsum(steps[::-1])[::-1], 0]
    cls[:, 3] = tables["Sampled"][:, 3]  # Для линейной AUC смещение уже нулевое.
    tables["CLS"] = cls

    # У равномерного prior общий множитель 1/n сокращается в формуле (25).
    gram = prob.T.dot(prob)
    diagonal = np.diag(prob.sum(axis=0))
    rhs = prob.T.dot(truth)
    for gamma in GAMMAS:
        tables[f"BV {gamma}"] = np.linalg.solve((1 - gamma) * gram + gamma * diagonal, rhs)
    return tables


def sample_counts(train, target, ahead_by_model, rng):
    """Число негативов выше цели для каждой модели, повтора и пользователя."""
    counts = np.empty((len(ahead_by_model), REPEATS, len(target)), dtype=np.int32)
    for user, test_item in enumerate(target):
        eligible = np.ones(train.shape[1], dtype=bool)
        start, end = train.indptr[user:user + 2]
        eligible[train.indices[start:end]] = False
        eligible[test_item] = False
        item_ids = rng.choice(np.flatnonzero(eligible), size=(REPEATS, M), replace=True)
        for model, ahead in enumerate(ahead_by_model):
            counts[model, :, user] = ahead[user, item_ids].sum(axis=1)
    return counts


def evaluate(ranks, sizes, above):
    """Форма ranks: модель × пользователь. Внутри повтора усредняем по пользователям."""
    exact = metric_values(ranks, sizes).mean(axis=1)
    totals = {name: np.zeros((len(MODELS), REPEATS, len(METRICS))) for name in METHODS[1:]}
    # Исключение истории даёт каждому пользователю своё число кандидатов n.
    for n in np.unique(sizes):
        positions = above[:, :, sizes == n]
        for method, weights in correction_tables(n).items():
            totals[method] += weights[positions].sum(axis=2)
    runs = {name: total / len(sizes) for name, total in totals.items()}
    if not np.isfinite(exact).all() or not all(np.isfinite(v).all() for v in runs.values()):
        raise ValueError("Неконечное значение метрики")
    return exact, runs


def save_table_3(exact, runs):
    result = {"Exact": (exact, np.zeros_like(exact))}
    for name, values in runs.items():
        result[name] = (values.mean(axis=1), values.std(axis=1, ddof=1))
    rows = []
    with (RESULTS / "table_3_movielens.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "model", "method", "mean", "sd"])
        for j, metric in enumerate(METRICS):
            for i, model in enumerate(MODELS):
                row = [metric, model]
                for method, (mean, sd) in result.items():
                    writer.writerow([metric, model, method, mean[i, j], sd[i, j]])
                    cell = f"{100 * mean[i, j]:.2f}"
                    if method != "Exact":
                        cell += f" ± {100 * sd[i, j]:.2f}"
                    row.append(cell)
                rows.append(row)

    save_table_image(
        "Таблица 3. Оценка рекомендаций на MovieLens 1M",
        f"6 040 пользователей · {M} негативов · {REPEATS} повторов · Метрики × 100, среднее ± SD",
        ["Метрика", "Модель", *METHODS], rows, len(MODELS), "table_3_movielens.png",
    )


def save_table_4(exact, runs):
    rows = []
    with (RESULTS / "table_4_movielens.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model_a", "model_b", "metric", "exact_winner", "method", "correct_runs", "total_runs"])
        for a, b in combinations(range(len(MODELS)), 2):
            for j, metric in enumerate(METRICS):
                direction = np.sign(exact[a, j] - exact[b, j])
                winner = MODELS[a] if direction > 0 else MODELS[b] if direction < 0 else "="
                row = [f"{MODELS[a]} / {MODELS[b]}", metric, winner]
                for method, values in runs.items():
                    # Один знак на повтор после усреднения по всем пользователям.
                    observed = np.sign(values[a, :, j] - values[b, :, j])
                    correct = np.count_nonzero(observed == direction)
                    writer.writerow([MODELS[a], MODELS[b], metric, winner, method, correct, len(observed)])
                    row.append(str(correct))
                rows.append(row)

    save_table_image(
        "Таблица 4. Как часто оценка правильно упорядочивает пару моделей",
        f"Число совпадений с полным каталогом из {REPEATS} повторов · {M} негативов на пользователя",
        ["Пара", "Метрика", "Точный лидер", *METHODS[1:]], rows, len(METRICS), "table_4_movielens.png",
    )


def save_table_image(title, subtitle, headers, rows, group_size, filename):
    fig = Figure(figsize=(16, 6), facecolor="white")
    fig.text(0.025, 0.91, title, fontsize=21, weight="bold", color="#17334a")
    fig.text(0.025, 0.85, subtitle, fontsize=13, color="#40586b")
    ax = fig.add_axes([0.025, 0.055, 0.95, 0.75])
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#23475c")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#edf3f6" if (row - 1) // group_size % 2 == 0 else "#f8fafb")
    fig.savefig(RESULTS / filename, dpi=210)
    print(title)
    print(" | ".join(headers))
    for row in rows:
        print(" | ".join(row))


def model_rankings(train, target):
    ranks = []
    ahead_by_model = []
    cosine = item_similarities(train)
    for model in MODELS:
        print(f"Модель {model}: вычисление точных рангов…", flush=True)
        if model == "X":
            scores = als_scores(train, np.random.default_rng(SEED))
        else:
            scores = item_scores(train, cosine, model)
        tie_rng = np.random.default_rng(SEED + 1)
        ahead = items_above_target(scores, train, target, tie_rng)
        ahead_by_model.append(ahead)
        ranks.append(1 + ahead.sum(axis=1))
        del scores
    return np.array(ranks), ahead_by_model


def main():
    train, target = load_split()
    print(f"MovieLens: {train.nnz} обучающих взаимодействий, {len(target)} тестовых.", flush=True)
    sizes = train.shape[1] - np.diff(train.indptr)
    ranks, ahead_by_model = model_rankings(train, target)
    assert ((1 <= ranks) & (ranks <= sizes)).all()
    RESULTS.mkdir(exist_ok=True)
    np.savetxt(RESULTS / "movielens_ranks.csv",
               np.column_stack((np.arange(len(target)), sizes, ranks.T)),
               fmt="%d", delimiter=",", header="user_id,candidates,rank_X,rank_Y,rank_Z", comments="")
    print(f"Оценка на {M} негативах, {REPEATS} повторов…", flush=True)
    above = sample_counts(train, target, ahead_by_model, np.random.default_rng(SEED + 2))
    exact, runs = evaluate(ranks, sizes, above)
    save_table_3(exact, runs)
    save_table_4(exact, runs)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
