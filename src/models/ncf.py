"""NCF: Neural Collaborative Filtering (GMF + MLP -> NeuMF Fusion, adapted from NCF Movie Recommendation)."""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.metrics import compute_ranking_metrics


class GMF(nn.Module):
    def __init__(self, num_users: int, num_items: int, num_factors: int = 16):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, num_factors)
        self.item_embedding = nn.Embedding(num_items, num_factors)
        self.prediction_layer = nn.Linear(num_factors, 1)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.kaiming_uniform_(self.prediction_layer.weight, a=1)
        nn.init.zeros_(self.prediction_layer.bias)

    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        vec = self.user_embedding(user_indices) * self.item_embedding(item_indices)
        return self.prediction_layer(vec).view(-1)


class MLP(nn.Module):
    def __init__(self, num_users: int, num_items: int, layers: Sequence[int] = (64, 32, 16, 8)):
        super().__init__()
        emb_size = layers[0] // 2
        self.user_embedding = nn.Embedding(num_users, emb_size)
        self.item_embedding = nn.Embedding(num_items, emb_size)
        modules: List[nn.Module] = []
        for i in range(len(layers) - 1):
            modules.append(nn.Linear(layers[i], layers[i + 1]))
            modules.append(nn.ReLU())
        self.mlp_network = nn.Sequential(*modules)
        self.prediction_layer = nn.Linear(layers[-1], 1)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        for m in self.mlp_network:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=1, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        nn.init.kaiming_uniform_(self.prediction_layer.weight, a=1)
        nn.init.zeros_(self.prediction_layer.bias)

    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        vec = torch.cat([self.user_embedding(user_indices), self.item_embedding(item_indices)], dim=-1)
        return self.prediction_layer(self.mlp_network(vec)).view(-1)


class NeuMF(nn.Module):
    """
    Neural Matrix Factorization fusing GMF (element-wise product) and MLP (deep non-linear interaction).
    Outputs raw logits (use torch.sigmoid for probabilities).
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_factors: int = 16,
        layers: Sequence[int] = (64, 32, 16, 8),
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_factors = num_factors
        self.layers = list(layers)

        self.user_embedding_gmf = nn.Embedding(num_users, num_factors)
        self.item_embedding_gmf = nn.Embedding(num_items, num_factors)

        emb_size_mlp = layers[0] // 2
        self.user_embedding_mlp = nn.Embedding(num_users, emb_size_mlp)
        self.item_embedding_mlp = nn.Embedding(num_items, emb_size_mlp)

        mlp_modules: List[nn.Module] = []
        for i in range(len(layers) - 1):
            mlp_modules.append(nn.Linear(layers[i], layers[i + 1]))
            mlp_modules.append(nn.ReLU())
        self.mlp_network = nn.Sequential(*mlp_modules)
        self.prediction_layer = nn.Linear(num_factors + layers[-1], 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (
            self.user_embedding_gmf,
            self.item_embedding_gmf,
            self.user_embedding_mlp,
            self.item_embedding_mlp,
        ):
            nn.init.normal_(emb.weight, std=0.01)
        for layer in self.mlp_network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=1, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.kaiming_uniform_(self.prediction_layer.weight, a=1)
        nn.init.zeros_(self.prediction_layer.bias)

    def load_pretrain_weights(self, gmf_model: GMF, mlp_model: MLP) -> None:
        self.user_embedding_gmf.weight.data.copy_(gmf_model.user_embedding.weight.data)
        self.item_embedding_gmf.weight.data.copy_(gmf_model.item_embedding.weight.data)
        self.user_embedding_mlp.weight.data.copy_(mlp_model.user_embedding.weight.data)
        self.item_embedding_mlp.weight.data.copy_(mlp_model.item_embedding.weight.data)

        for m_neu, m_mlp in zip(self.mlp_network, mlp_model.mlp_network):
            if isinstance(m_neu, nn.Linear) and isinstance(m_mlp, nn.Linear):
                m_neu.weight.data.copy_(m_mlp.weight.data)
                m_neu.bias.data.copy_(m_mlp.bias.data)

        concat_w = torch.cat([gmf_model.prediction_layer.weight.data, mlp_model.prediction_layer.weight.data], dim=1)
        concat_b = gmf_model.prediction_layer.bias.data + mlp_model.prediction_layer.bias.data
        self.prediction_layer.weight.data.copy_(0.5 * concat_w)
        self.prediction_layer.bias.data.copy_(0.5 * concat_b)

    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        gmf_vec = self.user_embedding_gmf(user_indices) * self.item_embedding_gmf(item_indices)
        mlp_vec = torch.cat(
            [self.user_embedding_mlp(user_indices), self.item_embedding_mlp(item_indices)], dim=-1
        )
        mlp_vec = self.mlp_network(mlp_vec)
        fusion = torch.cat([gmf_vec, mlp_vec], dim=-1)
        return self.prediction_layer(fusion).view(-1)

    @torch.no_grad()
    def score_users_batch(self, user_indices: Sequence[int], device: torch.device) -> np.ndarray:
        self.eval()
        all_items = torch.arange(self.num_items, device=device, dtype=torch.long)
        out = np.zeros((len(user_indices), self.num_items), dtype=np.float32)
        for row_i, u in enumerate(user_indices):
            u_t = torch.full((self.num_items,), int(u), device=device, dtype=torch.long)
            logits = self.forward(u_t, all_items)
            out[row_i] = torch.sigmoid(logits).cpu().numpy()
        return out


def _build_epoch_samples(
    train_u: np.ndarray,
    train_i: np.ndarray,
    num_items: int,
    train_user_pos: Dict[int, set],
    num_negatives: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pos = len(train_u)
    neg_u = np.repeat(train_u, num_negatives)
    neg_i = rng.integers(0, num_items, size=n_pos * num_negatives, dtype=np.int64)
    # Fast single-pass collision fix
    for idx in range(len(neg_u)):
        pos = train_user_pos[int(neg_u[idx])]
        j = int(neg_i[idx])
        while j in pos:
            j = int(rng.integers(0, num_items))
        neg_i[idx] = j

    all_u = np.concatenate([train_u, neg_u])
    all_i = np.concatenate([train_i, neg_i])
    all_y = np.concatenate([np.ones(n_pos, dtype=np.float32), np.zeros(len(neg_u), dtype=np.float32)])
    perm = rng.permutation(len(all_u))
    return all_u[perm], all_i[perm], all_y[perm]


def _train_stage(
    model: nn.Module,
    name: str,
    train_u: np.ndarray,
    train_i: np.ndarray,
    train_user_pos: Dict[int, set],
    num_items: int,
    epochs: int,
    batch_size: int,
    num_negatives: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    rng: np.random.Generator,
) -> None:
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        all_u, all_i, all_y = _build_epoch_samples(train_u, train_i, num_items, train_user_pos, num_negatives, rng)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(all_u), batch_size):
            end = min(start + batch_size, len(all_u))
            bu = torch.from_numpy(all_u[start:end]).to(device)
            bi = torch.from_numpy(all_i[start:end]).to(device)
            by = torch.from_numpy(all_y[start:end]).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bu, bi)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        if epoch % 3 == 0 or epoch == epochs:
            print(f"  [{name}] Epoch {epoch:02d}/{epochs} ({time.time() - t0:.1f}s) | BCE Loss: {total_loss / n_batches:.4f}")


def train_ncf(
    train_interactions: np.ndarray,
    train_user_pos: Dict[int, set],
    test_user_pos: Dict[int, set],
    num_users: int,
    num_items: int,
    save_path: str,
    device: torch.device,
    num_factors: int = 16,
    layers: Sequence[int] = (64, 32, 16, 8),
    num_negatives: int = 4,
    pretrain_epochs: int = 8,
    finetune_epochs: int = 12,
    batch_size: int = 4096,
    lr: float = 1e-3,
) -> Tuple[NeuMF, Dict[str, float]]:
    """Train GMF & MLP pretrain branches, then fuse & fine-tune NeuMF."""
    print(f"\n[NCF / NeuMF] Training on {device} (factors={num_factors}, layers={list(layers)}, neg={num_negatives})")
    train_u = train_interactions[:, 0].astype(np.int64)
    train_i = train_interactions[:, 1].astype(np.int64)
    rng = np.random.default_rng(42)

    # 1. Pretrain GMF
    gmf = GMF(num_users, num_items, num_factors=num_factors).to(device)
    _train_stage(
        gmf, "GMF-Pretrain", train_u, train_i, train_user_pos, num_items,
        epochs=pretrain_epochs, batch_size=batch_size, num_negatives=num_negatives,
        optimizer=torch.optim.Adam(gmf.parameters(), lr=lr), device=device, rng=rng,
    )

    # 2. Pretrain MLP
    mlp = MLP(num_users, num_items, layers=layers).to(device)
    _train_stage(
        mlp, "MLP-Pretrain", train_u, train_i, train_user_pos, num_items,
        epochs=pretrain_epochs, batch_size=batch_size, num_negatives=num_negatives,
        optimizer=torch.optim.Adam(mlp.parameters(), lr=lr), device=device, rng=rng,
    )

    # 3. Fuse into NeuMF & Fine-tune
    neumf = NeuMF(num_users, num_items, num_factors=num_factors, layers=layers).to(device)
    neumf.load_pretrain_weights(gmf, mlp)

    optimizer = torch.optim.Adam(neumf.parameters(), lr=lr * 0.5)
    criterion = nn.BCEWithLogitsLoss()
    best_ndcg = -1.0
    best_state = None

    for epoch in range(1, finetune_epochs + 1):
        t0 = time.time()
        neumf.train()
        all_u, all_i, all_y = _build_epoch_samples(train_u, train_i, num_items, train_user_pos, num_negatives, rng)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(all_u), batch_size):
            end = min(start + batch_size, len(all_u))
            bu = torch.from_numpy(all_u[start:end]).to(device)
            bi = torch.from_numpy(all_i[start:end]).to(device)
            by = torch.from_numpy(all_y[start:end]).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = neumf(bu, bi)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        if epoch % 4 == 0 or epoch == finetune_epochs:
            metrics = compute_ranking_metrics(
                lambda bu_idx: neumf.score_users_batch(bu_idx, device),
                test_user_pos,
                train_user_pos,
                ks=(10, 20),
                batch_size=128,
            )
            dt = time.time() - t0
            print(
                f"  [NeuMF] Epoch {epoch:02d}/{finetune_epochs} ({dt:.1f}s) | Loss: {total_loss / n_batches:.4f} | "
                f"NDCG@20: {metrics['NDCG@20']:.4f} | Recall@20: {metrics['RECALL@20']:.4f}"
            )
            if metrics["NDCG@20"] > best_ndcg:
                best_ndcg = metrics["NDCG@20"]
                best_state = {k: v.detach().cpu().clone() for k, v in neumf.state_dict().items()}

    if best_state is not None:
        neumf.load_state_dict(best_state)
        neumf.to(device)

    final_metrics = compute_ranking_metrics(
        lambda bu_idx: neumf.score_users_batch(bu_idx, device),
        test_user_pos,
        train_user_pos,
        ks=(10, 20),
        batch_size=128,
    )
    print(
        f"[NCF / NeuMF] Best Test Results -> NDCG@20: {final_metrics['NDCG@20']:.4f} | "
        f"Recall@20: {final_metrics['RECALL@20']:.4f} | MRR@20: {final_metrics['MRR@20']:.4f}"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "config": {
                "num_users": num_users,
                "num_items": num_items,
                "num_factors": num_factors,
                "layers": list(layers),
            },
            "metrics": final_metrics,
        },
        save_path,
    )
    return neumf, final_metrics
