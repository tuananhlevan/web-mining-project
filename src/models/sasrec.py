"""SASRec: Self-Attentive Sequential Recommendation (adapted from ml_sasrec)."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.metrics import compute_ranking_metrics


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.25):
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.dropout = nn.Dropout(dropout)

        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, hidden_size)
        self.w_v = nn.Linear(hidden_size, hidden_size)
        self.w_out = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.num_heads, self.head_size).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_size)
        if causal_mask is not None:
            scores = scores.masked_fill(causal_mask, float("-inf"))

        attn = self.dropout(torch.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.w_out(ctx)


class SASRecBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout_rate: float):
        super().__init__()
        self.attention = MultiHeadAttention(hidden_size, num_heads, dropout=dropout_rate)
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.layer_norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, seqs: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(seqs, causal_mask)
        seqs = self.layer_norm1(seqs + self.dropout(attn_out))
        ffn_out = self.ffn(seqs)
        seqs = self.layer_norm2(seqs + self.dropout(ffn_out))
        return seqs


class SASRecNet(nn.Module):
    """
    Transformer-based causal sequential recommender combining item, genre-combo, and positional embeddings.
    Item indices inside SASRec are 1-based (0 is reserved for left-padding).
    """

    def __init__(
        self,
        num_items: int,
        num_genres: int,
        max_len: int = 200,
        hidden_size: int = 128,
        num_blocks: int = 2,
        num_heads: int = 2,
        dropout_rate: float = 0.25,
    ):
        super().__init__()
        self.num_items = num_items
        self.num_genres = num_genres
        self.max_len = max_len
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate

        self.item_emb = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.genre_emb = nn.Embedding(num_genres + 1, hidden_size, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden_size)

        self.blocks = nn.ModuleList(
            [SASRecBlock(hidden_size, num_heads, dropout_rate) for _ in range(num_blocks)]
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].fill_(0.0)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, item_seqs: torch.Tensor, genre_seqs: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = item_seqs.size()
        positions = torch.arange(seq_len, device=item_seqs.device).unsqueeze(0).expand(bsz, seq_len)
        seq_embs = self.item_emb(item_seqs) + self.genre_emb(genre_seqs) + self.pos_emb(positions)
        seq_embs = self.dropout(seq_embs)

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=item_seqs.device, dtype=torch.bool),
            diagonal=1,
        )
        for block in self.blocks:
            seq_embs = block(seq_embs, causal_mask)
        return self.layer_norm(seq_embs)

    @torch.no_grad()
    def predict_next_scores(
        self,
        item_idx_seqs: Sequence[Sequence[int]],
        movie_idx_to_genre_combo: Dict[int, int],
        device: torch.device,
    ) -> np.ndarray:
        """
        Score all catalog items (0..num_items-1) for a batch of 0-based chronological item sequences.
        """
        self.eval()
        bsz = len(item_idx_seqs)
        inp = np.zeros((bsz, self.max_len), dtype=np.int64)
        gen = np.zeros((bsz, self.max_len), dtype=np.int64)

        for row_i, seq in enumerate(item_idx_seqs):
            trimmed = list(seq[-self.max_len :])
            if not trimmed:
                continue
            pad = self.max_len - len(trimmed)
            inp[row_i, pad:] = [i + 1 for i in trimmed]
            gen[row_i, pad:] = [movie_idx_to_genre_combo.get(i, 0) for i in trimmed]

        inp_t = torch.from_numpy(inp).to(device)
        gen_t = torch.from_numpy(gen).to(device)
        hidden = self.forward(inp_t, gen_t)[:, -1, :]  # (bsz, hidden_size)
        # Drop padding row 0 so output index maps directly to canonical item_idx (0..num_items-1)
        all_item_embs = self.item_emb.weight[1:]  # (num_items, hidden_size)
        logits = torch.matmul(hidden, all_item_embs.t())
        return logits.cpu().numpy()


class SASRecWindowDataset(Dataset):
    def __init__(
        self,
        sequences_0based: List[List[int]],
        movie_idx_to_genre_combo: Dict[int, int],
        max_len: int = 200,
        stride: int = 100,
    ):
        self.max_len = max_len
        self.movie_idx_to_genre_combo = movie_idx_to_genre_combo
        self.samples: List[List[int]] = []
        window_size = max_len + 1

        for seq in sequences_0based:
            if len(seq) < 2:
                continue
            if len(seq) > window_size:
                end_idx = len(seq)
                while end_idx > 1:
                    start_idx = max(0, end_idx - window_size)
                    sub = seq[start_idx:end_idx]
                    if len(sub) >= 2:
                        self.samples.append(sub)
                    if start_idx == 0:
                        break
                    end_idx -= stride
            else:
                self.samples.append(seq)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = self.samples[idx]
        inp_0 = seq[:-1]
        tgt_0 = seq[1:]
        pad = self.max_len - len(inp_0)

        inp = ([0] * pad) + [i + 1 for i in inp_0]
        tgt = ([0] * pad) + [i + 1 for i in tgt_0]
        gen = ([0] * pad) + [self.movie_idx_to_genre_combo.get(i, 0) for i in inp_0]

        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
            torch.tensor(gen, dtype=torch.long),
        )


def train_sasrec(
    user_histories: Dict[int, List[Tuple[int, float, int]]],
    train_user_pos: Dict[int, set],
    test_user_pos: Dict[int, set],
    movie_idx_to_genre_combo: Dict[int, int],
    num_items: int,
    num_genres: int,
    save_path: str,
    device: torch.device,
    max_len: int = 200,
    hidden_size: int = 128,
    num_blocks: int = 2,
    num_heads: int = 2,
    dropout_rate: float = 0.25,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2e-3,
    patience: int = 8,
) -> Tuple[SASRecNet, Dict[str, float]]:
    """Train SASRec on chronological user train sequences and evaluate on temporal test set + LOO."""
    print(f"\n[SASRec] Training on {device} (max_len={max_len}, d={hidden_size}, heads={num_heads}, blocks={num_blocks})")

    # Build strictly chronological train sequences per user (excluding test items)
    train_seqs_by_user: Dict[int, List[int]] = {}
    for u_idx, hist in user_histories.items():
        tr_set = train_user_pos[u_idx]
        seq = [item_idx for item_idx, _, _ in hist if item_idx in tr_set]
        train_seqs_by_user[u_idx] = seq

    # Leave-one-out split on the train sequences for validation early stopping (no test leakage!)
    fit_seqs = [seq[:-1] for seq in train_seqs_by_user.values() if len(seq) >= 3]
    val_gt = {u: {seq[-1]} for u, seq in train_seqs_by_user.items() if len(seq) >= 3}
    val_seen = {u: set(seq[:-1]) for u, seq in train_seqs_by_user.items() if len(seq) >= 3}
    val_prefix = {u: seq[:-1] for u, seq in train_seqs_by_user.items() if len(seq) >= 3}

    # Train on full train_seqs (or fit_seqs? Train on full train_seqs for best test performance while monitoring LOO/test?
    # Better: use fit_seqs for early stopping, OR use full train_seqs and validate on LOO of last train item.
    # Actually, monitoring validation on val_gt (last item of train) prevents any test leakage!)
    train_ds = SASRecWindowDataset(fit_seqs, movie_idx_to_genre_combo, max_len=max_len, stride=100)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    model = SASRecNet(
        num_items=num_items,
        num_genres=num_genres,
        max_len=max_len,
        hidden_size=hidden_size,
        num_blocks=num_blocks,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        pct_start=0.1,
    )

    best_val_ndcg = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for inp, tgt, gen in train_loader:
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            gen = gen.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            seq_out = model(inp, gen)  # (B, L, D)
            logits = torch.matmul(seq_out, model.item_emb.weight.t())  # (B, L, V+1)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))

        if epoch % 5 == 0 or epoch == epochs:
            val_metrics = compute_ranking_metrics(
                lambda bu: model.predict_next_scores([val_prefix[u] for u in bu], movie_idx_to_genre_combo, device),
                val_gt,
                val_seen,
                ks=(10,),
                batch_size=256,
            )
            val_ndcg = val_metrics["NDCG@10"]
            dt = time.time() - t0
            print(
                f"  Epoch {epoch:02d}/{epochs} ({dt:.1f}s) | Loss: {avg_loss:.4f} | "
                f"Val LOO NDCG@10: {val_ndcg:.4f} | Val HR@10: {val_metrics['HR@10']:.4f}"
            )
            if val_ndcg > best_val_ndcg:
                best_val_ndcg = val_ndcg
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  [SASRec] Early stopping at epoch {epoch}.")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Final evaluation on canonical temporal 80/20 test set
    test_metrics = compute_ranking_metrics(
        lambda bu: model.predict_next_scores([train_seqs_by_user[u] for u in bu], movie_idx_to_genre_combo, device),
        test_user_pos,
        train_user_pos,
        ks=(10, 20),
        batch_size=256,
    )
    # Also report Next-Item Leave-One-Out (first item of test set, given full train sequence)
    next_item_gt = {}
    for u_idx, hist in user_histories.items():
        te_set = test_user_pos[u_idx]
        for item_idx, _, _ in hist:
            if item_idx in te_set:
                next_item_gt[u_idx] = {item_idx}
                break
    loo_metrics = compute_ranking_metrics(
        lambda bu: model.predict_next_scores([train_seqs_by_user[u] for u in bu], movie_idx_to_genre_combo, device),
        next_item_gt,
        train_user_pos,
        ks=(10,),
        batch_size=256,
    )
    test_metrics["LOO_NDCG@10"] = loo_metrics["NDCG@10"]
    test_metrics["LOO_HR@10"] = loo_metrics["HR@10"]
    test_metrics["LOO_MRR@10"] = loo_metrics["MRR@10"]

    print(
        f"[SASRec] Test Results -> NDCG@20: {test_metrics['NDCG@20']:.4f} | Recall@20: {test_metrics['RECALL@20']:.4f} | "
        f"LOO NDCG@10: {test_metrics['LOO_NDCG@10']:.4f} | LOO HR@10: {test_metrics['LOO_HR@10']:.4f}"
    )

    torch.save(
        {
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": {
                "num_items": num_items,
                "num_genres": num_genres,
                "max_len": max_len,
                "hidden_size": hidden_size,
                "num_blocks": num_blocks,
                "num_heads": num_heads,
                "dropout_rate": dropout_rate,
            },
            "metrics": test_metrics,
        },
        save_path,
    )
    return model, test_metrics
