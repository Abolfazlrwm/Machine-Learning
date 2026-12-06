"""
collaborative.py
------------------
User-based and item-based Collaborative Filtering, built on top of a
sparse user-item matrix for scalability.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.base_recommender import BaseRecommender


class _CFBase(BaseRecommender):
    """Shared machinery for user-based and item-based CF: builds the
    sparse user-item matrix and id <-> index lookups."""

    def __init__(self, k_neighbors: int = 30):
        self.k_neighbors = k_neighbors
        self.user_ids = None
        self.item_ids = None
        self.user_index = {}
        self.item_index = {}
        self.matrix = None          # sparse user x item matrix (CSR, row = user)
        self._by_item = None        # same matrix in CSC (column = item) layout
        self.user_means = None
        self.similarity = None      # computed by subclass
        self._rated_items_by_user = {}

    def fit(self, ratings_df: pd.DataFrame) -> "_CFBase":
        self.user_ids = np.sort(ratings_df.user_id.unique())
        self.item_ids = np.sort(ratings_df.item_id.unique())
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.item_index = {it: i for i, it in enumerate(self.item_ids)}

        rows = ratings_df.user_id.map(self.user_index)
        cols = ratings_df.item_id.map(self.item_index)
        self.matrix = csr_matrix(
            (ratings_df.rating, (rows, cols)),
            shape=(len(self.user_ids), len(self.item_ids)),
        )
        self.matrix.sort_indices()
        # Column access on CSR scans every row: predict() sliced one item
        # column per call, 71% of recommend() time. The CSC twin hands out
        # an item's raters directly (indices sorted -> same neighbour order).
        self._by_item = self.matrix.tocsc()
        self._by_item.sort_indices()

        dense_row_sums = np.asarray(self.matrix.sum(axis=1)).flatten().astype(float)
        counts = np.diff(self.matrix.tocsr().indptr)
        self.user_means = np.divide(
            dense_row_sums, counts,
            out=np.zeros_like(dense_row_sums, dtype=float),
            where=counts != 0,
        )

        # one groupby pass instead of a full boolean scan per user (O(N), not O(U*N))
        self._rated_items_by_user = (
            ratings_df.groupby("user_id")["item_id"].agg(set).to_dict()
        )

        self._compute_similarity()
        return self

    def _compute_similarity(self):
        raise NotImplementedError

    def _item_raters(self, i_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """(user rows, ratings) of everyone who rated item ``i_idx``."""
        start, end = self._by_item.indptr[i_idx], self._by_item.indptr[i_idx + 1]
        return self._by_item.indices[start:end], self._by_item.data[start:end]

    def _user_ratings(self, u_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """(item columns, ratings) of everything user ``u_idx`` rated."""
        start, end = self.matrix.indptr[u_idx], self.matrix.indptr[u_idx + 1]
        return self.matrix.indices[start:end], self.matrix.data[start:end]

    def _mean_rating_for_user(self, user_id: int) -> float:
        idx = self.user_index.get(user_id)
        if idx is None:
            return float(np.mean(self.user_means))
        return float(self.user_means[idx])


class UserBasedCF(_CFBase):
    """Predicts ratings using similarity between users.

    Similarity runs on *mean-centered* rating vectors — comparing raw
    vectors treats a missing rating as 0, which confuses "disliked" with
    "not seen" and punishes users who rate everything highly. Centering
    per user (and re-zeroing the unrated cells) is what the classic
    user-based CF recipe actually prescribes.
    """

    def _compute_similarity(self):
        centered = self.matrix.toarray().astype(float)
        rated = centered > 0  # ratings are 0.5-5.0, so 0 means "not rated"
        centered -= self.user_means[:, np.newaxis]
        centered[~rated] = 0.0
        self.similarity = cosine_similarity(centered)
        np.fill_diagonal(self.similarity, 0)

    def predict(self, user_id: int, item_id: int) -> float:
        if user_id not in self.user_index or item_id not in self.item_index:
            return self._mean_rating_for_user(user_id)

        u_idx = self.user_index[user_id]
        i_idx = self.item_index[item_id]

        raters, rater_ratings = self._item_raters(i_idx)
        rated = rater_ratings > 0
        if not rated.any():
            return self._mean_rating_for_user(user_id)
        raters = raters[rated]

        neighbor_sims = self.similarity[u_idx][raters]
        neighbor_ratings = rater_ratings[rated]
        neighbor_means = self.user_means[raters]

        # only positively-similar neighbours vote (an anti-neighbour's
        # dislike is noise for a k-NN vote); classic centered formula:
        # predict user_mean + Σ sim·(neighbour_rating − neighbour_mean) / Σ|sim|
        positive = neighbor_sims > 0
        if not positive.any():
            return self._mean_rating_for_user(user_id)

        top_k = np.argsort(neighbor_sims[positive])[-self.k_neighbors:]
        weights = neighbor_sims[positive][top_k]
        deviations = neighbor_ratings[positive][top_k] - neighbor_means[positive][top_k]

        prediction = self._mean_rating_for_user(user_id) + np.dot(weights, deviations) / weights.sum()
        return float(np.clip(prediction, 0.5, 5.0))

    def recommend(self, user_id: int, n: int = 10) -> list:
        if user_id not in self.user_index:
            return []
        rated = self._rated_items_by_user.get(user_id, set())
        candidates = [it for it in self.item_ids if it not in rated]
        scored = [(it, self.predict(user_id, it)) for it in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [it for it, _ in scored[:n]]


class ItemBasedCF(_CFBase):
    """Predicts ratings using similarity between items — generally
    more stable than user-based CF since item similarity changes
    less often than a user's own taste profile."""

    def _compute_similarity(self):
        self.similarity = cosine_similarity(self.matrix.T)
        np.fill_diagonal(self.similarity, 0)

    def predict(self, user_id: int, item_id: int) -> float:
        if user_id not in self.user_index or item_id not in self.item_index:
            return self._mean_rating_for_user(user_id)

        u_idx = self.user_index[user_id]
        i_idx = self.item_index[item_id]

        rated_items, user_ratings = self._user_ratings(u_idx)
        rated = user_ratings > 0
        if not rated.any():
            return self._mean_rating_for_user(user_id)

        item_sims = self.similarity[i_idx][rated_items[rated]]
        top_k = np.argsort(item_sims)[-self.k_neighbors:]

        weights = item_sims[top_k]
        ratings = user_ratings[rated][top_k]

        if weights.sum() == 0:
            return self._mean_rating_for_user(user_id)

        return float(np.dot(weights, ratings) / np.sum(np.abs(weights)))

    def recommend(self, user_id: int, n: int = 10) -> list:
        if user_id not in self.user_index:
            return []
        rated = self._rated_items_by_user.get(user_id, set())
        candidates = [it for it in self.item_ids if it not in rated]
        scored = [(it, self.predict(user_id, it)) for it in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [it for it, _ in scored[:n]]
