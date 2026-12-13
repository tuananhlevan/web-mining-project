"""Content-Based Filtering (TF-IDF Genres + Release Decade + Per-User Ridge Regression, adapted from Content_based Filtering)."""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from src.data_loader import build_rating_csr
from src.metrics import compute_ranking_metrics


def build_item_content_features(movies_ordered: List[dict]) -> Tuple[np.ndarray, List[str]]:
    """
    Build L2-normalized content feature vectors for each movie from:
      1. TF-IDF over MovieLens 1M genres (faithful to the original Content_based Filtering repo)
      2. Release decade one-hot features (helps differentiate era preferences)
      3. Compact TF-IDF over directors & overview keywords (enriches fine-grained matching)
    """
    # 1. Genres TF-IDF (primary signal, weight 1.0)
    genres_list = [m["genres"] for m in movies_ordered]
    mlb = MultiLabelBinarizer()
    genre_bin = mlb.fit_transform(genres_list)
    genre_tfidf = TfidfTransformer(smooth_idf=True, norm="l2").fit_transform(genre_bin).toarray().astype(np.float32)

    # 2. Release decade one-hot (weight 0.35)
    decades = []
    for m in movies_ordered:
        y = m.get("year")
        decades.append(f"decade_{(y // 10) * 10}s" if y else "decade_unknown")
    mlb_dec = MultiLabelBinarizer()
    dec_bin = mlb_dec.fit_transform([[d] for d in decades]).astype(np.float32) * 0.35

    # 3. Compact text TF-IDF over title + directors + overview (top 128 terms, weight 0.45)
    corpus = [
        f"{m.get('directors', '')} {m.get('overview', '')}"
        for m in movies_ordered
    ]
    vec = TfidfVectorizer(max_features=128, stop_words="english", min_df=5)
    text_tfidf = vec.fit_transform(corpus).toarray().astype(np.float32) * 0.45

    feats = np.hstack([genre_tfidf, dec_bin, text_tfidf]).astype(np.float32)
    feats = normalize(feats, norm="l2", axis=1).astype(np.float32)
    feature_names = (
        [f"genre:{g}" for g in mlb.classes_]
        + list(mlb_dec.classes_)
        + [f"kw:{t}" for t in vec.get_feature_names_out()]
    )
    return feats, feature_names


class ContentBasedRecommender:
    """
    Per-user Ridge Regression over item TF-IDF content features (W, b),
    plus real-time online Ridge fitting for new users or live rating updates!
    """

    def __init__(self, num_users: int, item_features: np.ndarray, alpha: float = 1.0):
        self.num_users = num_users
        self.item_features = item_features.astype(np.float32)  # (num_items, d)
        self.d_features = item_features.shape[1]
        self.alpha = alpha
        self.W = np.zeros((self.d_features, num_users), dtype=np.float32)
        self.b = np.zeros((1, num_users), dtype=np.float32)
        self.global_mean = 3.5

    def fit(self, utility_csr) -> "ContentBasedRecommender":
        self.global_mean = float(utility_csr.data.mean()) if utility_csr.nnz > 0 else 3.5
        X_all = self.item_features
        eye_d = self.alpha * np.eye(self.d_features, dtype=np.float64)

        for u_idx in range(self.num_users):
            s, e = utility_csr.indptr[u_idx], utility_csr.indptr[u_idx + 1]
            if e <= s:
                self.b[0, u_idx] = self.global_mean
                continue
            m_idx = utility_csr.indices[s:e]
            y = utility_csr.data[s:e].astype(np.float64)
            X_u = X_all[m_idx].astype(np.float64)

            # Fast closed-form centered Ridge regression (exact match to sklearn Ridge)
            x_mean = X_u.mean(axis=0)
            y_mean = y.mean()
            Xc = X_u - x_mean
            yc = y - y_mean
            w = np.linalg.solve(Xc.T @ Xc + eye_d, Xc.T @ yc)
            intercept = y_mean - float(x_mean @ w)

            self.W[:, u_idx] = w.astype(np.float32)
            self.b[0, u_idx] = float(intercept)
        return self

    def score_batch(self, user_indices: Sequence[int]) -> np.ndarray:
        u_arr = np.asarray(user_indices, dtype=np.int64)
        # (num_items, d) @ (d, batch) -> transpose to (batch, num_items)
        return (self.item_features @ self.W[:, u_arr]).T + self.b[0, u_arr][:, None]

    def score_from_history(self, rated_items: Sequence[int], ratings: Sequence[float]) -> np.ndarray:
        """Fit a Ridge preference profile on-the-fly for a new or updated user history."""
        if len(rated_items) == 0:
            return np.full(self.item_features.shape[0], self.global_mean, dtype=np.float32)
        m_idx = np.asarray(rated_items, dtype=np.int64)
        y = np.asarray(ratings, dtype=np.float64)
        X_u = self.item_features[m_idx].astype(np.float64)

        if len(rated_items) == 1 or np.allclose(y, y[0]):
            # Single movie or all same rating -> cosine similarity to weighted liked centroid
            weights = np.clip(y - 2.0, 0.25, 3.0)
            profile = (X_u * weights[:, None]).sum(axis=0)
            norm = np.linalg.norm(profile) + 1e-8
            profile = profile / norm
            return (self.item_features @ profile.astype(np.float32)) * 2.0 + 3.0

        ridge = Ridge(alpha=self.alpha, fit_intercept=True)
        ridge.fit(X_u, y)
        return (self.item_features @ ridge.coef_.astype(np.float32) + float(ridge.intercept_)).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            W=self.W,
            b=self.b,
            item_features=self.item_features,
            global_mean=np.array([self.global_mean], dtype=np.float32),
            alpha=np.array([self.alpha], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str) -> "ContentBasedRecommender":
        data = np.load(path)
        item_features = data["item_features"].astype(np.float32)
        W = data["W"].astype(np.float32)
        model = cls(num_users=W.shape[1], item_features=item_features, alpha=float(data["alpha"][0]))
        model.W = W
        model.b = data["b"].astype(np.float32)
        model.global_mean = float(data["global_mean"][0])
        return model


def train_content_based(
    movies_ordered: List[dict],
    train_interactions: np.ndarray,
    train_user_pos: Dict[int, set],
    test_user_pos: Dict[int, set],
    num_users: int,
    num_items: int,
    save_path: str,
    alpha: float = 1.0,
) -> Tuple[ContentBasedRecommender, Dict[str, float]]:
    print(f"\n[Content-Based] Building TF-IDF item features & fitting per-user Ridge (alpha={alpha})...")
    t0 = time.time()
    item_features, _ = build_item_content_features(movies_ordered)
    utility_csr = build_rating_csr(train_interactions, num_users, num_items)

    model = ContentBasedRecommender(num_users=num_users, item_features=item_features, alpha=alpha)
    model.fit(utility_csr)
    print(f"  Fitted {num_users} user profiles ({item_features.shape[1]} features) in {time.time() - t0:.1f}s")

    metrics = compute_ranking_metrics(
        lambda bu: model.score_batch(bu),
        test_user_pos,
        train_user_pos,
        ks=(10, 20),
        batch_size=512,
    )
    print(
        f"[Content-Based] Test Results -> NDCG@20: {metrics['NDCG@20']:.4f} | "
        f"Recall@20: {metrics['RECALL@20']:.4f} | MRR@20: {metrics['MRR@20']:.4f}"
    )
    model.save(save_path)
    return model, metrics
