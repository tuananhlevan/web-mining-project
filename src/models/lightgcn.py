"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation (adapted from lightgcn)."""

from __future__ import annotations

import time
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import compute_ranking_metrics


def build_normalized_bipartite_adj(
    users: np.ndarray,
    items: np.ndarray,
    num_users: int,
    num_items: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Construct symmetric normalized adjacency matrix D^{-1/2} A D^{-1/2} for the user-item bipartite graph.
    Mathematically equivalent to torch_geometric.nn.LGConv without requiring torch_geometric.
    """
    num_nodes = num_users + num_items
    u_nodes = users.astype(np.int64)
    i_nodes = items.astype(np.int64) + num_users

    row = np.concatenate([u_nodes, i_nodes])
    col = np.concatenate([i_nodes, u_nodes])

    deg = np.bincount(row, minlength=num_nodes).astype(np.float32)
    inv_sqrt_deg = np.zeros_like(deg)
    nonzero = deg > 0
    inv_sqrt_deg[nonzero] = np.power(deg[nonzero], -0.5)
    vals = inv_sqrt_deg[row] * inv_sqrt_deg[col]

    indices = torch.from_numpy(np.vstack([row, col])).long()
    values = torch.from_numpy(vals).float()
    adj = torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_nodes), device=device).coalesce()
    return adj


class LightGCN(nn.Module):
    def __init__(self, num_users: int, num_items: int, num_layers: int = 3, emb_dim: int = 64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers
        self.emb_dim = emb_dim

        self.embedding = nn.Embedding(num_users + num_items, emb_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)

    def forward(self, norm_adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embedding.weight
        embs = [x]
        for _ in range(self.num_layers):
            x = torch.sparse.mm(norm_adj, x)
            embs.append(x)
        out = torch.mean(torch.stack(embs, dim=0), dim=0)
        user_embs, item_embs = torch.split(out, [self.num_users, self.num_items], dim=0)
        return user_embs, item_embs, self.embedding.weight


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


def train_lightgcn(
    train_interactions: np.ndarray,
    train_user_pos: Dict[int, set],
    test_user_pos: Dict[int, set],
    num_users: int,
    num_items: int,
    save_path: str,
    device: torch.device,
    num_layers: int = 3,
    emb_dim: int = 64,
    epochs: int = 80,
    batch_size: int = 4096,
    lr: float = 3e-3,
    reg_weight: float = 1e-4,
    eval_every: int = 10,
) -> Tuple[LightGCN, Dict[str, float]]:
    """Train LightGCN with BPR loss and save propagated user/item embeddings alongside weights."""
    print(f"\n[LightGCN] Training on {device} (layers={num_layers}, dim={emb_dim}, epochs={epochs})")

    train_u = train_interactions[:, 0].astype(np.int64)
    train_i = train_interactions[:, 1].astype(np.int64)
    norm_adj = build_normalized_bipartite_adj(train_u, train_i, num_users, num_items, device)

    model = LightGCN(num_users, num_items, num_layers=num_layers, emb_dim=emb_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(42)

    n_edges = len(train_u)
    best_ndcg = -1.0
    best_state = None
    best_user_embs = None
    best_item_embs = None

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
            user_embs, item_embs, emb_0 = model(norm_adj)

            u_e = user_embs[bu]
            pos_e = item_embs[bi]
            neg_e = item_embs[bj]

            pos_scores = (u_e * pos_e).sum(dim=1)
            neg_scores = (u_e * neg_e).sum(dim=1)

            bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
            u0 = emb_0[bu]
            i0 = emb_0[bi + num_users]
            j0 = emb_0[bj + num_users]
            reg_loss = 0.5 * (u0.norm(2).pow(2) + i0.norm(2).pow(2) + j0.norm(2).pow(2)) / float(len(bu))
            loss = bpr_loss + reg_weight * reg_loss

            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                u_embs, i_embs, _ = model(norm_adj)
                u_np = u_embs.cpu().numpy()
                i_np = i_embs.cpu().numpy()

            metrics = compute_ranking_metrics(
                lambda bu_idx: u_np[list(bu_idx)] @ i_np.T,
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
                best_user_embs = u_np.copy()
                best_item_embs = i_np.copy()

    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics = compute_ranking_metrics(
        lambda bu_idx: best_user_embs[list(bu_idx)] @ best_item_embs.T,
        test_user_pos,
        train_user_pos,
        ks=(10, 20),
        batch_size=512,
    )
    print(
        f"[LightGCN] Best Test Results -> NDCG@20: {final_metrics['NDCG@20']:.4f} | "
        f"Recall@20: {final_metrics['RECALL@20']:.4f} | MRR@20: {final_metrics['MRR@20']:.4f}"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "user_embs": torch.from_numpy(best_user_embs),
            "item_embs": torch.from_numpy(best_item_embs),
            "config": {
                "num_users": num_users,
                "num_items": num_items,
                "num_layers": num_layers,
                "emb_dim": emb_dim,
            },
            "metrics": final_metrics,
        },
        save_path,
    )
    return model, final_metrics
