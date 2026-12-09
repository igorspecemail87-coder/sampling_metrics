# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.2.6", "scipy==1.16.3", "matplotlib==3.10.8"]
# ///
"""Проверка двух гипотез о выборочном Recall@10 на MovieLens 1M."""

import csv
import json
from itertools import combinations

import numpy as np
from scipy.stats import binom

from movielens_models import load_split
from reproduce_movielens import M, MODELS, REPEATS, RESULTS, SEED, evaluate, model_rankings, sample_counts


PAIRS = tuple(combinations(range(len(MODELS)), 2))
K = 10


def budget_experiment(train, target, masks):
    """Сравнивает топ-10 из 501 кандидата со средним пяти оценок из 101 кандидата."""
    rng = np.random.default_rng(SEED)
    pooled = np.zeros((REPEATS, len(masks)), dtype=int)
    separate = np.zeros_like(pooled)
    for user, test_item in enumerate(target):
        eligible = np.ones(train.shape[1], dtype=bool)
        start, end = train.indptr[user:user + 2]
        eligible[train.indices[start:end]] = False
        eligible[test_item] = False
        ids = rng.choice(np.flatnonzero(eligible), size=(REPEATS, 5, M), replace=True)
        for model, mask in enumerate(masks):
            above = mask[user, ids].sum(axis=2)
            pooled[:, model] += above.sum(axis=1) < K
            separate[:, model] += (above < K).sum(axis=1)
    return {"1x500": pooled / len(target), "5x100": separate / (5 * len(target))}


def ordering(scores, exact):
    # scores: повтор × модель. Ничья при строгом точном порядке считается промахом.
    return np.column_stack([
        np.sign(scores[:, a] - scores[:, b]) == np.sign(exact[a] - exact[b])
        for a, b in PAIRS
    ])


def summarize_scores(scores, exact):
    pairs = ordering(scores, exact)
    best = np.argmax(exact)
    won = scores[:, best] > np.delete(scores, best, axis=1).max(axis=1)
    return {
        "mean": scores.mean(axis=0).tolist(),
        "mae": np.abs(scores - exact).mean(axis=0).tolist(),
        "sd": scores.std(axis=0, ddof=1).tolist(),
        "pair_correct": pairs.sum(axis=0).tolist(),
        "winner_correct": int(won.sum()),
        "order_correct": int(pairs.all(axis=1).sum()),
    }


def summarize_budget(runs, exact, ranks, sizes):
    summary = {}
    agreements = {}
    p = (ranks - 1) / (sizes - 1)
    for name, scores in runs.items():
        agreements[name] = ordering(scores, exact).mean(axis=1)
        m = 5 * M if name == "1x500" else M
        summary[name] = summarize_scores(scores, exact)
        summary[name]["expected_recall"] = binom.cdf(K - 1, m, p).mean(axis=1).tolist()
    gain = agreements["1x500"] - agreements["5x100"]
    summary["pair_accuracy_gain"] = float(gain.mean())
    # Три сравнения одного повтора зависимы. Единица расчёта ошибки Монте-Карло — повтор.
    summary["pair_gain_mcse"] = float(gain.std(ddof=1) / np.sqrt(len(gain)))
    return summary


def user_item_experiment(ranks, sizes, counts):
    """Фиксированные модели, близкие ожидаемые бюджеты оценок (пользователь, фильм)."""
    users = len(sizes)
    item_budget = users * (M + 1)
    # Выбираем число пользователей заранее. У каждого одинаковая вероятность включения.
    subset_size = min(users, item_budget * users // int(sizes.sum()))
    rng = np.random.default_rng(SEED)
    full_hits = ranks <= K
    full_scores = np.empty((REPEATS, len(MODELS)))
    full_costs = np.empty(REPEATS, dtype=int)
    for repeat in range(REPEATS):
        selected = rng.choice(users, size=subset_size, replace=False)
        full_scores[repeat] = full_hits[:, selected].mean(axis=1)
        full_costs[repeat] = sizes[selected].sum()

    exact, sampled = evaluate(ranks, sizes, counts)
    reference = exact[:, 0]
    runs = {
        "sample_items": sampled["Sampled"][:, :, 0].T,
        "sample_users": full_scores,
        "sample_items_bv": sampled["BV 0.1"][:, :, 0].T,
    }
    methods = {}
    for name, scores in runs.items():
        summary = summarize_scores(scores, reference)
        differences = np.column_stack([scores[:, a] - scores[:, b] for a, b in PAIRS])
        exact_differences = np.array([reference[a] - reference[b] for a, b in PAIRS])
        summary["pair_mean_error"] = (differences.mean(axis=0) - exact_differences).tolist()
        summary["pair_sd"] = differences.std(axis=0, ddof=1).tolist()
        summary["pair_ties"] = (differences == 0).sum(axis=0).tolist()
        methods[name] = summary
    experiment = {
        "user_seed": SEED, "negative_seed": SEED + 2, "negatives": M,
        "sampled_users": subset_size, "scores_per_model_item_sampling": item_budget,
        "mean_catalog_size": float(sizes.mean()),
        "expected_cost_user_sampling": float(subset_size * sizes.mean()),
        "observed_cost_user_sampling": {
            "mean": float(full_costs.mean()), "min": int(full_costs.min()), "max": int(full_costs.max()),
        },
        "methods": methods,
    }
    return experiment, runs, full_costs


def main():
    train, target = load_split()
    sizes = train.shape[1] - np.diff(train.indptr)
    ranks, masks = model_rankings(train, target)
    exact_recall = (ranks <= K).mean(axis=1)
    budget = budget_experiment(train, target, masks)
    counts = sample_counts(train, target, masks, np.random.default_rng(SEED + 2))
    print("Сравнение выборки фильмов и выборки пользователей…", flush=True)
    user_item, user_item_runs, full_costs = user_item_experiment(ranks, sizes, counts)

    RESULTS.mkdir(exist_ok=True)
    summary = {
        "models": MODELS, "pairs": [MODELS[a] + MODELS[b] for a, b in PAIRS],
        "users": len(target), "repeats": REPEATS, "exact_recall": exact_recall.tolist(),
        "budget": summarize_budget(budget, exact_recall, ranks, sizes),
        "user_vs_item": user_item,
    }
    (RESULTS / "hypotheses.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (RESULTS / "hypothesis_runs.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["hypothesis", "protocol", "method", "repeat", *MODELS, "candidate_scores"])
        for name, scores in budget.items():
            for i, row in enumerate(scores, 1):
                writer.writerow(["H1", name, "Sampled", i, *row, ""])
        for name, scores in user_item_runs.items():
            method = {"sample_items": "Sampled", "sample_users": "Exact", "sample_items_bv": "BV 0.1"}[name]
            for i, row in enumerate(scores):
                cost = full_costs[i] if name == "sample_users" else user_item["scores_per_model_item_sampling"]
                writer.writerow(["H2", name, method, i + 1, *row, cost])
    print("Сохранены results/hypotheses.json и results/hypothesis_runs.csv")


if __name__ == "__main__":
    main()
