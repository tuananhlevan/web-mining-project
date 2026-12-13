"""Memory-Based Collaborative Filtering (Item-Item Cosine Similarity, adapted from Memory_based Filtering)."""

from __future__ import annotations

import time
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import build_rating_csr
from src.metrics import compute_ranking_metrics


class MemoryBasedCF:
    """
    Item-based Memory-Based Collaborative Filtering with mean-centered cosine similarity
    and top-K neighborhood aggregation. Supports instant live scoring from any user history!
    """

    def __init__(self, n_neighbors: int = 30):
        self.n_neighbors = n_neighbors
        self.similarity_matrix: np.ndarray | None = None
        self.item_means: np.ndarray | None = None
        self.global_mean: float = 3.5

    def fit(self, utility_csr: csr_matrix) -> "MemoryBasedCF":
        num_users, num_items = utility_csr.shape
        # Compute per-item mean rating on observed entries
        csc = utility_csr.tocsc()
        item_sums = np.asarray(csc.sum(axis=0)).ravel()
        item_counts = np.diff(csc.indptr)
        self.global_mean = float(utility_csr.data.mean()) if utility_csr.nnz > 0 else 3.5

        item_means = np.full(num_items, self.global_mean, dtype=np.float32)
        valid = item_counts > 0
        item_means[valid] = (item_sums[valid] / item_counts[valid]).astype(np.float32)
        self.item_means = item_means

        # Mean-center observed ratings by item mean (adjusted cosine / Pearson-like)
        norm_csc = csc.copy()
        for j in range(num_items):
            s, e = norm_csc.indptr[j], norm_csc.indptr[j + 1]
            if e > s:
                norm_csc.data[s:e] -= item_means[j]

        # Item-Item cosine similarity (num_items x num_items)
        sim = cosine_similarity(norm_csc.T, dense_output=True).astype(np.float32)
        # Shrinkage by co-rating support prevents noisy 1-user-overlap items from dominating Top-K
        binary = (csc > 0).astype(np.float32)
        co_counts = (binary.T @ binary).toarray().astype(np.float32)
        shrinkage = co_counts / (co_counts + 20.0)
        sim = sim * shrinkage
        np.fill_diagonal(sim, 0.0)
        # Keep only positive similarities for clean neighborhood ranking
        sim = np.maximum(sim, 0.0).astype(np.float32)
        self.similarity_matrix = sim
        return self

    def score_from_history(self, rated_items: Sequence[int], ratings: Sequence[float]) -> np.ndarray:
        """
        Score all catalog items for a user given their watched item indices and ratings (1..5).
        Works seamlessly for both existing users and new/updated users!
        """
        assert self.similarity_matrix is not None and self.item_means is not None
        num_items = self.similarity_matrix.shape[0]
        if len(rated_items) == 0:
            return self.item_means.copy()

        r_idx = np.asarray(rated_items, dtype=np.int64)
        r_vals = np.asarray(ratings, dtype=np.float32)
        # Weight by how positively the user rated each item relative to neutral baseline (2.5)
        # Combining item-centered residual + preference strength produces strong Top-K ranking
        user_mean = float(r_vals.mean())
        weights = np.clip(r_vals - min(user_mean - 0.5, 2.5), 0.1, 3.0)

        sim_slice = self.similarity_matrix[:, r_idx]  # (num_items, n_rated)
        k = min(self.n_neighbors, len(r_idx))
        if len(r_idx) > k:
            # Keep top-k most similar watched neighbors per candidate item
            part = np.argpartition(-sim_slice, k, axis=1)[:, :k]
            row_idx = np.arange(num_items)[:, None]
            top_sim = sim_slice[row_idx, part]
            top_w = weights[part]
            scores = (top_sim * top_w).sum(axis=1) / (np.abs(top_sim).sum(axis=1) + 0.5)
            # Blend slightly with raw weighted similarity sum so items supported by many liked neighbors rank higher
            scores = 0.65 * (top_sim * top_w).sum(axis=1) + 0.35 * scores
        else:
            scores = 0.65 * (sim_slice @ weights) + 0.35 * ((sim_slice @ weights) / (sim_slice.sum(axis=1) + 0.5))

        return scores.astype(np.float32)

    def score_batch_from_csr(self, user_indices: Sequence[int], utility_csr: csr_matrix) -> np.ndarray:
        num_items = self.similarity_matrix.shape[0]
        out = np.zeros((len(user_indices), num_items), dtype=np.float32)
        for row_i, u_idx in enumerate(user_indices):
            s, e = utility_csr.indptr[u_idx], utility_csr.indptr[u_idx + 1]
            out[row_i] = self.score_from_history(utility_csr.indices[s:e], utility_csr.data[s:e])
        return out

    def save(self, path: str, metrics: Dict[str, float] | None = None) -> None:
        assert self.similarity_matrix is not None and self.item_means is not None
        # Store similarity matrix in float16 (compact ~30MB, lossless for ranking)
        np.savez_compressed(
            path,
            similarity_matrix=self.similarity_matrix.astype(np.float16),
            item_means=self.item_means.astype(np.float32),
            global_mean=np.array([self.global_mean], dtype=np.float32),
            n_neighbors=np.array([self.n_neighbors], dtype=np.int32),
        )

    @classmethod
    def load(cls, path: str) -> "MemoryBasedCF":
        data = np.load(path)
        model = cls(n_neighbors=int(data["n_neighbors"][0]))
        model.similarity_matrix = data["similarity_matrix"].astype(np.float32)
        model.item_means = data["item_means"].astype(np.float32)
        model.global_mean = float(data["global_mean"][0])
        return model


def train_memory_cf(
    train_interactions: np.ndarray,
    train_user_pos: Dict[int, set],
    test_user_pos: Dict[int, set],
    num_users: int,
    num_items: int,
    save_path: str,
    n_neighbors: int = 30,
) -> Tuple[MemoryBasedCF, Dict[str, float]]:
    print(f"\n[Memory-Based CF] Computing Item-Item Cosine Similarity (K={n_neighbors})...")
    t0 = time.time()
    utility_csr = build_rating_csr(train_interactions, num_users, num_items)
    model = MemoryBasedCF(n_neighbors=n_neighbors).fit(utility_csr)
    print(f"  Similarity matrix computed in {time.time() - t0:.1f}s (shape={model.similarity_matrix.shape})")

    metrics = compute_ranking_metrics(
        lambda bu: model.score_batch_from_csr(bu, utility_csr),
        test_user_pos,
        train_user_pos,
        ks=(10, 20),
        batch_size=256,
    )
    print(
        f"[Memory-Based CF] Test Results -> NDCG@20: {metrics['NDCG@20']:.4f} | "
        f"Recall@20: {metrics['RECALL@20']:.4f} | MRR@20: {metrics['MRR@20']:.4f}"
    )
    model.save(save_path, metrics=metrics)
    return model, metrics
