"""Данные MovieLens 1M и модели X, Y, Z из раздела 9 статьи."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.sparse import csr_matrix


DATA_DIR = Path(__file__).resolve().parent / "data" / "ml-1m"
SOURCE = "https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data"
HASHES = {
    "train": "7fb2920a6977c7e6f16517e76ffabebca7b5558a8189436e2c37bbb824532cd7",
    "test": "231ae11eb060b643a8c58c063cd17ffc743b54f569afb073d1abb6cf126b88b5",
}


def load_split():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for split, expected in HASHES.items():
        path = DATA_DIR / f"ml-1m.{split}.rating"
        if not path.exists() or sha256(path.read_bytes()).hexdigest() != expected:
            with urlopen(f"{SOURCE}/{path.name}", timeout=90) as response:
                data = response.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Контрольная сумма загруженного {path.name} не совпала")
            with NamedTemporaryFile(dir=DATA_DIR, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        # Любой рейтинг 1–5 означает наблюдаемое взаимодействие.
        pairs[split] = np.loadtxt(path, usecols=(0, 1), dtype=np.int32)

    users, items = pairs["train"].T
    test_users, test_items = pairs["test"].T
    shape = (6040, 3706)
    train = csr_matrix((np.ones(len(users)), (users, items)), shape=shape)
    assert train.nnz == 994169 and np.array_equal(np.sort(test_users), np.arange(shape[0]))
    target = np.empty(shape[0], dtype=np.int32)
    target[test_users] = test_items
    assert not train[np.arange(shape[0]), target].any()
    return train, target


def als_step(history, fixed):
    # Нормальные уравнения для квадратичной функции потерь из §9.
    base = 0.2 * fixed.T.dot(fixed) + 10 * np.eye(fixed.shape[1])
    updated = np.empty((history.shape[0], fixed.shape[1]))
    for i, (start, end) in enumerate(zip(history.indptr[:-1], history.indptr[1:])):
        observed = fixed[history.indices[start:end]]
        updated[i] = np.linalg.solve(base + observed.T.dot(observed), observed.sum(axis=0))
    return updated


def als_scores(train, rng):
    item_history = train.T.tocsr()
    items = rng.normal(0, 0.01, size=(train.shape[1], 16))
    for _ in range(40):
        users = als_step(train, items)
        items = als_step(item_history, users)
    return users.dot(items.T)


def item_similarities(train):
    overlap = (train.T @ train).toarray()
    norms = np.sqrt(overlap.diagonal())
    denominator = norms[:, None] * norms[None, :]
    np.divide(overlap, denominator, out=overlap, where=denominator > 0)
    np.fill_diagonal(overlap, 0)  # Соседи фильма — другие фильмы.
    return overlap


def item_scores(train, cosine, model):
    if model == "Y":
        weights = cosine ** 3
    elif model == "Z":
        # Соседи по строкам: k' = 10. У равных сходств первым идёт меньший ID.
        neighbors = np.argsort(-cosine, axis=1, kind="stable")[:, :10]
        weights = np.zeros_like(cosine)
        np.put_along_axis(weights, neighbors, np.take_along_axis(cosine, neighbors, axis=1), axis=1)
    else:
        raise ValueError(model)
    # Нормировка строки из (29) сокращается между числителем и знаменателем (30).
    totals = weights.sum(axis=1, keepdims=True)
    np.divide(weights, totals, out=weights, where=totals > 0)
    return train @ weights.T


def items_above_target(scores, train, target, rng):
    """Для каждого пользователя отмечает фильмы выше тестового в полном каталоге."""
    if not np.isfinite(scores).all():
        raise ValueError("Модель вернула неконечные оценки")
    rows = np.arange(len(target))
    scores[train.nonzero()] = -np.inf
    target_scores = scores[rows, target, None]
    ahead = scores > target_scores
    tied = scores == target_scores
    # Позиция цели равномерна внутри группы равных оценок и фиксируется до сэмплирования.
    tied_ahead = rng.integers(tied.sum(axis=1))
    tied[rows, target] = False
    for user in np.flatnonzero(tied_ahead):
        # Фиксируем порядок фильмов с равным баллом для этого пользователя.
        order = np.random.default_rng(user).permutation(train.shape[1])
        peers = order[tied[user, order]]
        ahead[user, peers[:tied_ahead[user]]] = True
    return ahead
