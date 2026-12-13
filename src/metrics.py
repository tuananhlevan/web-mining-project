"""Unified Top-K ranking evaluation metrics (NDCG@K, Recall@K, Precision@K, MRR@K, HitRate@K)."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Sequence

import numpy as np


def compute_ranking_metrics(
    score_fn: Callable[[Sequence[int]], np.ndarray],
    test_user_pos: Dict[int, set],
    train_user_pos: Dict[int, set],
    ks: Sequence[int] = (10, 20),
    batch_size: int = 256,
) -> Dict[str, float]:
    """
    Evaluate a recommendation model with full-catalog ranking (masking training items).

    Args:
        score_fn: callable taking a list of user indices -> 2D numpy array of shape (len(batch), num_items).
        test_user_pos: dict[u_idx] -> set of ground-truth test item indices.
        train_user_pos: dict[u_idx] -> set of seen training item indices to mask out.
        ks: list of cutoff values (e.g. (10, 20)).
        batch_size: number of users evaluated per batch.
    """
    max_k = max(ks)
    users = sorted(u for u, pos in test_user_pos.items() if len(pos) > 0)

    discounts = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    cum_discounts = np.cumsum(discounts)

    totals = {
        k: {"ndcg": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0, "hr": 0.0}
        for k in ks
    }
    evaluated = 0

    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        scores = np.asarray(score_fn(batch_users), dtype=np.float64).copy()

        for row_i, u_idx in enumerate(batch_users):
            seen = train_user_pos.get(u_idx)
            if seen:
                scores[row_i, list(seen)] = -np.inf

            # Fast top-max_k extraction via argpartition
            row_scores = scores[row_i]
            top_part = np.argpartition(-row_scores, max_k)[:max_k]
            top_items = top_part[np.argsort(-row_scores[top_part])]

            gt = test_user_pos[u_idx]
            n_gt = len(gt)
            hits = np.array([1.0 if int(it) in gt else 0.0 for it in top_items], dtype=np.float64)

            for k in ks:
                hits_k = hits[:k]
                n_hits = float(hits_k.sum())
                totals[k]["precision"] += n_hits / k
                totals[k]["recall"] += n_hits / n_gt
                totals[k]["hr"] += 1.0 if n_hits > 0 else 0.0

                dcg = float(np.dot(hits_k, discounts[:k]))
                idcg = float(cum_discounts[min(n_gt, k) - 1])
                totals[k]["ndcg"] += dcg / idcg if idcg > 0 else 0.0

                hit_pos = np.flatnonzero(hits_k)
                if len(hit_pos) > 0:
                    totals[k]["mrr"] += 1.0 / (float(hit_pos[0]) + 1.0)

            evaluated += 1

    results: Dict[str, float] = {}
    for k in ks:
        for metric_name, val in totals[k].items():
            results[f"{metric_name.upper()}@{k}"] = round(val / max(1, evaluated), 4)
    return results
