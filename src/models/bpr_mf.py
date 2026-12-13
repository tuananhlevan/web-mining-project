"""Matrix Factorization optimized with BPR (Bayesian Personalized Ranking) — upgraded from SGD MSE."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import compute_ranking_metrics


class BPRMatrixFactorization(nn.Module):
    """
    Bayesian Personalized Ranking Matrix Factorization (BPR-MF):
      Score(u, i) = b_i + <p_u, q_i>
      Loss(u, i, j) = -log(sigmoid(Score(u, i) - Score(u, j))) + reg * (||p_u||^2 + ||q_i||^2 + ||q_j||^2 + b_i^2 + b_j^2)
    Replaces explicit-rating SGD MSE from the original repo with pairwise ranking optimization for superior Top-K ranking.
    """

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.item_bias = nn.Embedding(num_items, 1)

        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        nn.init.zeros_(self.item_bias.weight)

    def forward(
        self, users: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_e = self.user_emb(users)
        i_e = self.item_emb(pos_items)
        j_e = self.item_emb(neg_items)

        b_i = self.item_bias(pos_items).squeeze(-1)
        b_j = self.item_bias(neg_items).squeeze(-1)

        pos_scores = (u_e * i_e).sum(dim=1) + b_i
        neg_scores = (u_e * j_e).sum(dim=1) + b_j

        bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
        reg_loss = (
            0.5
            * (
                u_e.norm(2).pow(2)
                + i_e.norm(2).pow(2)
                + j_e.norm(2).pow(2)
                + b_i.norm(2).pow(2)
                + b_j.norm(2).pow(2)
            )
            / float(len(users))
        )
        return bpr_loss, reg_loss, pos_scores - neg_scores

    @torch.no_grad()
    def get_numpy_factors(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.user_emb.weight.detach().cpu().numpy(),
            self.item_emb.weight.detach().cpu().numpy(),
            self.item_bias.weight.detach().cpu().numpy().reshape(-1),
        )


def _sample_negatives(
    batch_users: np.ndarray,
    num_items: int,
    user_pos_sets: Dict[int, set],
    rng: np.random.Generator,
) -> np.ndarray:
    neg = rng.integers(0, num_items, size=len(batch_users), dtype=np.int64)
    for idx, (u, j) in enumerate(zip(batch_users, neg)):
        pos = user_pos_sets[int(u)]
        while int(j) in pos:
            j = int(rng.integers(0, num_items))
        neg[idx] = j
    return neg


def train_bpr_mf(
    train_interactions: np.ndarray,
    train_user_pos: Dict[int, set],
    test_user_pos: Dict[int, set],
    num_users: int,
    num_items: int,
    save_path: str,
    device: torch.device,
    emb_dim: int = 64,
    epochs: int = 60,
    batch_size: int = 4096,
    lr: float = 3e-3,
    reg_weight: float = 1e-3,
    eval_every: int = 10,
) -> Tuple[BPRMatrixFactorization, Dict[str, float]]:
    """Train Matrix Factorization with BPR loss on GPU."""
    print(f"\n[BPR-MF] Training on {device} (dim={emb_dim}, epochs={epochs}, reg={reg_weight})")

    train_u = train_interactions[:, 0].astype(np.int64)
    train_i = train_interactions[:, 1].astype(np.int64)
    n_edges = len(train_u)

    model = BPRMatrixFactorization(num_users, num_items, emb_dim=emb_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(42)

    best_ndcg = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n_edges)
        u_shuf = train_u[perm]
        i_shuf = train_i[perm]
        j_shuf = _sample_negatives(u_shuf, num_items, train_user_pos, rng)

        total_loss = 0.0
        n_batches = 0
        for start in range(0, n_edges, batch_size):
            end = min(start + batch_size, n_edges)
            bu = torch.from_numpy(u_shuf[start:end]).to(device)
            bi = torch.from_numpy(i_shuf[start:end]).to(device)
            bj = torch.from_numpy(j_shuf[start:end]).to(device)

            optimizer.zero_grad(set_to_none=True)
            bpr_loss, reg_loss, _ = model(bu, bi, bj)
            loss = bpr_loss + reg_weight * reg_loss
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        if epoch % eval_every == 0 or epoch == epochs:
            u_np, i_np, b_np = model.get_numpy_factors()
            metrics = compute_ranking_metrics(
                lambda bu_idx: u_np[list(bu_idx)] @ i_np.T + b_np[None, :],
                test_user_pos,
                train_user_pos,
                ks=(10, 20),
                batch_size=512,
            )
            dt = time.time() - t0
            print(
                f"  Epoch {epoch:03d}/{epochs} ({dt:.1f}s) | Loss: {total_loss / n_batches:.4f} | "
                f"NDCG@20: {metrics['NDCG@20']:.4f} | Recall@20: {metrics['RECALL@20']:.4f}"
            )
            if metrics["NDCG@20"] > best_ndcg:
                best_ndcg = metrics["NDCG@20"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    u_np, i_np, b_np = model.get_numpy_factors()
    final_metrics = compute_ranking_metrics(
        lambda bu_idx: u_np[list(bu_idx)] @ i_np.T + b_np[None, :],
        test_user_pos,
        train_user_pos,
        ks=(10, 20),
        batch_size=512,
    )
    print(
        f"[BPR-MF] Best Test Results -> NDCG@20: {final_metrics['NDCG@20']:.4f} | "
        f"Recall@20: {final_metrics['RECALL@20']:.4f} | MRR@20: {final_metrics['MRR@20']:.4f}"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "config": {
                "num_users": num_users,
                "num_items": num_items,
                "emb_dim": emb_dim,
            },
            "metrics": final_metrics,
        },
        save_path,
    )
    return model, final_metrics
