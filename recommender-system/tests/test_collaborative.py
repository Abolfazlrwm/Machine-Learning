"""
test_collaborative.py
-----------------------
Basic correctness tests + an evaluation run on MovieLens 100K
(train/test split -> RMSE, MAE, Precision@10, Recall@10).

Run with:  pytest tests/ -v -s
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from src.collaborative import ItemBasedCF, UserBasedCF


@pytest.fixture
def toy_ratings():
    """A tiny synthetic ratings set for fast unit tests."""
    data = {
        "user_id": [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
        "item_id": [10, 20, 30, 10, 20, 20, 30, 40, 10, 40],
        "rating":  [5,  3,  4,  4,  2,  5,  5,  1,  4,  2],
    }
    return pd.DataFrame(data)


def test_user_based_cf_fits_and_predicts(toy_ratings):
    model = UserBasedCF(k_neighbors=5).fit(toy_ratings)
    pred = model.predict(user_id=1, item_id=40)
    assert isinstance(pred, float)
    assert 1 <= pred <= 5 or pred == pred  # not NaN


def test_item_based_cf_fits_and_predicts(toy_ratings):
    model = ItemBasedCF(k_neighbors=5).fit(toy_ratings)
    pred = model.predict(user_id=2, item_id=30)
    assert isinstance(pred, float)


def test_recommend_excludes_rated_items(toy_ratings):
    model = ItemBasedCF(k_neighbors=5).fit(toy_ratings)
    recs = model.recommend(user_id=1, n=5)
    rated = {10, 20, 30}
    assert not (set(recs) & rated)


def test_cold_start_unknown_user_returns_fallback(toy_ratings):
    model = UserBasedCF().fit(toy_ratings)
    pred = model.predict(user_id=999, item_id=10)
    assert isinstance(pred, float)


def test_evaluate_returns_metrics(toy_ratings):
    model = ItemBasedCF(k_neighbors=5).fit(toy_ratings)
    metrics = model.evaluate(toy_ratings)
    assert "rmse" in metrics and "mae" in metrics


# ---------------------------------------------------------------------
# Full evaluation run on the real MovieLens 100K dataset.
# Skipped automatically if the dataset hasn't been downloaded yet.
# ---------------------------------------------------------------------

def test_full_movielens_evaluation():
    from src.data_loader import load_ratings

    try:
        ratings = load_ratings(download=False)
    except FileNotFoundError:
        pytest.skip("MovieLens data not downloaded yet — run "
                    "`python -m src.data_loader` first.")

    train = ratings.sample(frac=0.8, random_state=42)
    test = ratings.drop(train.index)
    # precision_recall_at_k calls recommend() per user — every CF candidate
    # is re-scored — so the ranking metrics run on a fixed 100-user sample
    # (mirrors src/main.py); RMSE/MAE cover the full held-out set.
    pr_users = test[test.user_id.isin(
        pd.Series(test.user_id.unique()).sample(100, random_state=42))]

    for name, cls in [("User-Based CF", UserBasedCF), ("Item-Based CF", ItemBasedCF)]:
        model = cls(k_neighbors=30).fit(train)
        metrics = model.evaluate(test)
        pr = model.precision_recall_at_k(pr_users, k=10)
        print(f"\n{name}: RMSE={metrics['rmse']:.4f}  MAE={metrics['mae']:.4f}  "
              f"Precision@10={pr['precision_at_k']:.4f}  Recall@10={pr['recall_at_k']:.4f}")
        assert metrics["rmse"] < 1.1
        assert metrics["n_evaluated"] > 10_000



def _dense_reference_user_cf(model, user_id, item_id):
    """The pre-optimisation algorithm on dense arrays (column slice per call)."""
    dense = model.matrix.toarray()
    u_idx, i_idx = model.user_index[user_id], model.item_index[item_id]
    item_ratings = dense[:, i_idx]
    rated = item_ratings > 0
    sims = model.similarity[u_idx][rated]
    positive = sims > 0
    if not rated.any() or not positive.any():
        return model._mean_rating_for_user(user_id)
    top = np.argsort(sims[positive])[-model.k_neighbors:]
    weights = sims[positive][top]
    deviations = item_ratings[rated][positive][top] - model.user_means[rated][positive][top]
    pred = model._mean_rating_for_user(user_id) + np.dot(weights, deviations) / weights.sum()
    return float(np.clip(pred, 0.5, 5.0))


def _dense_reference_item_cf(model, user_id, item_id):
    dense = model.matrix.toarray()
    u_idx, i_idx = model.user_index[user_id], model.item_index[item_id]
    user_ratings = dense[u_idx, :]
    rated = user_ratings > 0
    item_sims = model.similarity[i_idx][rated]
    top = np.argsort(item_sims)[-model.k_neighbors:]
    weights, ratings = item_sims[top], user_ratings[rated][top]
    if weights.sum() == 0:
        return model._mean_rating_for_user(user_id)
    return float(np.dot(weights, ratings) / np.sum(np.abs(weights)))


def test_sparse_fast_paths_match_the_dense_reference():
    rng = np.random.default_rng(5)
    rows = [(u, i, float(rng.integers(1, 11)) / 2)
            for u in range(1, 41) for i in rng.choice(np.arange(1, 121), 25, replace=False)]
    ratings = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
    user_cf = UserBasedCF(k_neighbors=7).fit(ratings)
    item_cf = ItemBasedCF(k_neighbors=7).fit(ratings)
    for user_id in range(1, 41, 3):
        for item_id in range(1, 121, 7):
            assert user_cf.predict(user_id, item_id) == _dense_reference_user_cf(user_cf, user_id, item_id)
            assert item_cf.predict(user_id, item_id) == _dense_reference_item_cf(item_cf, user_id, item_id)
