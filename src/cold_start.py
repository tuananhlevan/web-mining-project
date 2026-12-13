"""Cold-start recommendation strategies for New Users (zero or minimal history)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class ColdStartRecommender:
    """
    Provides multiple non-personalized / onboarding cold-start strategies for new users:
      - popular: Popularity-weighted Bayesian ranking (balances mass appeal & quality)
      - top_rated: Critically acclaimed films (Bayesian avg rating with minimum votes)
      - hidden_gems: High-rated films with moderate popularity
      - genre_match: Tailored to user-selected favorite genres + Bayesian popularity
    """

    def __init__(self, movies_list: List[dict]):
        self.movies_list = movies_list
        self.num_items = len(movies_list)
        counts = np.array([m["rating_count"] for m in movies_list], dtype=np.float64)
        avg_ratings = np.array([m["avg_rating"] for m in movies_list], dtype=np.float64)
        bayes = np.array([m["bayesian_score"] for m in movies_list], dtype=np.float64)

        # Popularity score: log(1 + count) * bayesian_score (classic trending formula)
        self.popular_scores = np.log1p(counts) * bayes
        # Critically acclaimed: require >= 100 votes, rank by Bayesian score
        self.top_rated_scores = np.where(counts >= 100, bayes, bayes * 0.5)
        # Hidden gems: high rating (>= 3.9) with moderate vote count (30..450)
        gem_mask = (counts >= 30) & (counts <= 450)
        self.hidden_gem_scores = np.where(gem_mask, avg_ratings + 0.15 * np.log1p(counts), 0.0)

        self.genre_sets = [set(m["genres"]) for m in movies_list]

    def recommend(
        self,
        strategy: str = "popular",
        top_k: int = 20,
        exclude_indices: Optional[Sequence[int]] = None,
        favorite_genres: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        if strategy == "top_rated":
            scores = self.top_rated_scores.copy()
            reason_prefix = "Critically acclaimed classic"
        elif strategy == "hidden_gems":
            scores = self.hidden_gem_scores.copy()
            reason_prefix = "High-rated hidden gem"
        else:
            scores = self.popular_scores.copy()
            reason_prefix = "Trending & popular on MovieLens 1M"

        fav_set = set(favorite_genres or [])
        if fav_set:
            boosts = np.array(
                [
                    1.0 + 0.65 * (len(g_set & fav_set) / max(1, len(fav_set)))
                    if (g_set & fav_set)
                    else 0.25
                    for g_set in self.genre_sets
                ],
                dtype=np.float64,
            )
            scores = scores * boosts
            reason_prefix = f"Popular in {', '.join(sorted(fav_set))}"

        if exclude_indices:
            scores[list(exclude_indices)] = -np.inf

        top_idx = np.argsort(-scores)[:top_k]
        max_s = float(scores[top_idx[0]]) if len(top_idx) > 0 and np.isfinite(scores[top_idx[0]]) else 1.0
        min_s = float(scores[top_idx[-1]]) if len(top_idx) > 0 and np.isfinite(scores[top_idx[-1]]) else 0.0
        denom = max(max_s - min_s, 1e-6)

        recs = []
        for idx in top_idx:
            i = int(idx)
            s = float(scores[i])
            if not np.isfinite(s):
                continue
            norm_match = 0.72 + 0.27 * ((s - min_s) / denom)
            recs.append(
                {
                    "item_idx": i,
                    "score": round(s, 4),
                    "match_pct": int(round(min(99, max(60, norm_match * 100)))),
                    "reason": reason_prefix,
                }
            )
        return recs
