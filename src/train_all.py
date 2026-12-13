"""Train and evaluate all 6 MovieLens 1M recommendation models and save complete checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

# Allow running directly as `python src/train_all.py`
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch

from src.data_loader import load_ml1m_dataset, save_canonical_metadata
from src.models import (
    train_bpr_mf,
    train_content_based,
    train_lightgcn,
    train_memory_cf,
    train_ncf,
    train_sasrec,
)

ALL_MODELS = ["content_based", "memory_cf", "bpr_mf", "lightgcn", "ncf", "sasrec"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all 6 MovieLens 1M recommender models.")
    parser.add_argument("--data_root", type=str, default=os.path.join(PROJECT_ROOT, "data"))
    parser.add_argument("--save_dir", type=str, default=os.path.join(PROJECT_ROOT, "saved_models"))
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("  MOVIELENS 1M MULTI-ALGORITHM RECOMMENDER TRAINING PIPELINE")
    print(f"  Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  Models: {', '.join(args.models)}")
    print("=" * 72)

    t_data = time.time()
    ds = load_ml1m_dataset(args.data_root, test_ratio=0.2)
    save_canonical_metadata(ds, args.save_dir)
    movies_ordered = [ds.movies[mid] for mid in ds.idx2movie]
    print(
        f"Loaded ML-1M in {time.time() - t_data:.1f}s | Users: {ds.num_users:,} | Movies: {ds.num_items:,} | "
        f"Train: {len(ds.train_interactions):,} | Test: {len(ds.test_interactions):,}"
    )

    benchmark_path = os.path.join(args.save_dir, "benchmark_results.json")
    if os.path.exists(benchmark_path):
        with open(benchmark_path, encoding="utf-8") as f:
            benchmark = json.load(f)
    else:
        benchmark = {
            "dataset": "MovieLens 1M",
            "split": "Temporal Per-User 80/20 (chronological)",
            "num_users": ds.num_users,
            "num_items": ds.num_items,
            "num_train": int(len(ds.train_interactions)),
            "num_test": int(len(ds.test_interactions)),
            "models": {},
        }

    # 1. Content-Based Filtering
    if "content_based" in args.models:
        t0 = time.time()
        _, metrics = train_content_based(
            movies_ordered=movies_ordered,
            train_interactions=ds.train_interactions,
            train_user_pos=ds.train_user_pos,
            test_user_pos=ds.test_user_pos,
            num_users=ds.num_users,
            num_items=ds.num_items,
            save_path=os.path.join(args.save_dir, "content_based.npz"),
            alpha=1.0,
        )
        benchmark["models"]["content_based"] = {
            "name": "Content-Based Filtering",
            "category": "Classic ML",
            "description": "TF-IDF genres + release decade + overview keywords with per-user Ridge Regression.",
            "checkpoint": "content_based.npz",
            "train_seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }

    # 2. Memory-Based CF
    if "memory_cf" in args.models:
        t0 = time.time()
        _, metrics = train_memory_cf(
            train_interactions=ds.train_interactions,
            train_user_pos=ds.train_user_pos,
            test_user_pos=ds.test_user_pos,
            num_users=ds.num_users,
            num_items=ds.num_items,
            save_path=os.path.join(args.save_dir, "memory_cf.npz"),
            n_neighbors=30,
        )
        benchmark["models"]["memory_cf"] = {
            "name": "Memory-Based CF",
            "category": "Classic ML",
            "description": "Item-Item adjusted cosine similarity with co-rating shrinkage and top-30 neighbor scoring.",
            "checkpoint": "memory_cf.npz",
            "train_seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }

    # 3. Matrix Factorization (BPR)
    if "bpr_mf" in args.models:
        t0 = time.time()
        _, metrics = train_bpr_mf(
            train_interactions=ds.train_interactions,
            train_user_pos=ds.train_user_pos,
            test_user_pos=ds.test_user_pos,
            num_users=ds.num_users,
            num_items=ds.num_items,
            save_path=os.path.join(args.save_dir, "bpr_mf.pt"),
            device=device,
            emb_dim=64,
            epochs=60,
            batch_size=4096,
            lr=3e-3,
            reg_weight=1e-3,
            eval_every=10,
        )
        benchmark["models"]["bpr_mf"] = {
            "name": "Matrix Factorization (BPR)",
            "category": "Latent Factor",
            "description": "Low-rank Matrix Factorization optimized with Bayesian Personalized Ranking (BPR) loss instead of SGD MSE.",
            "checkpoint": "bpr_mf.pt",
            "train_seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }

    # 4. LightGCN
    if "lightgcn" in args.models:
        t0 = time.time()
        _, metrics = train_lightgcn(
            train_interactions=ds.train_interactions,
            train_user_pos=ds.train_user_pos,
            test_user_pos=ds.test_user_pos,
            num_users=ds.num_users,
            num_items=ds.num_items,
            save_path=os.path.join(args.save_dir, "lightgcn.pt"),
            device=device,
            num_layers=3,
            emb_dim=64,
            epochs=80,
            batch_size=4096,
            lr=3e-3,
            reg_weight=1e-4,
            eval_every=10,
        )
        benchmark["models"]["lightgcn"] = {
            "name": "LightGCN",
            "category": "Graph Neural Net",
            "description": "3-layer Light Graph Convolutional Network over the user-item bipartite graph trained with BPR loss.",
            "checkpoint": "lightgcn.pt",
            "train_seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }

    # 5. NCF (NeuMF)
    if "ncf" in args.models:
        t0 = time.time()
        _, metrics = train_ncf(
            train_interactions=ds.train_interactions,
            train_user_pos=ds.train_user_pos,
            test_user_pos=ds.test_user_pos,
            num_users=ds.num_users,
            num_items=ds.num_items,
            save_path=os.path.join(args.save_dir, "ncf_neumf.pt"),
            device=device,
            num_factors=16,
            layers=(64, 32, 16, 8),
            num_negatives=4,
            pretrain_epochs=8,
            finetune_epochs=12,
            batch_size=4096,
            lr=1e-3,
        )
        benchmark["models"]["ncf"] = {
            "name": "NCF (NeuMF)",
            "category": "Deep Learning",
            "description": "Neural Matrix Factorization fusing pretrained GMF (linear) and deep MLP (non-linear) branches.",
            "checkpoint": "ncf_neumf.pt",
            "train_seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }

    # 6. SASRec
    if "sasrec" in args.models:
        t0 = time.time()
        _, metrics = train_sasrec(
            user_histories=ds.user_histories,
            train_user_pos=ds.train_user_pos,
            test_user_pos=ds.test_user_pos,
            movie_idx_to_genre_combo=ds.movie_idx_to_genre_combo,
            num_items=ds.num_items,
            num_genres=ds.num_genre_combos,
            save_path=os.path.join(args.save_dir, "sasrec.pt"),
            device=device,
            max_len=200,
            hidden_size=128,
            num_blocks=2,
            num_heads=2,
            dropout_rate=0.25,
            epochs=35,
            batch_size=256,
            lr=2e-3,
            patience=5,
        )
        benchmark["models"]["sasrec"] = {
            "name": "SASRec",
            "category": "Sequential Transformer",
            "description": "Self-Attentive Sequential Recommendation with causal multi-head attention & genre embeddings.",
            "checkpoint": "sasrec.pt",
            "train_seconds": round(time.time() - t0, 1),
            "metrics": metrics,
        }

    with open(benchmark_path, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    print("\n" + "=" * 86)
    print(f"{'Model':<28} | {'NDCG@10':>8} | {'NDCG@20':>8} | {'Recall@20':>9} | {'MRR@20':>8} | {'Time':>7}")
    print("-" * 86)
    for key in ALL_MODELS:
        if key in benchmark["models"]:
            info = benchmark["models"][key]
            m = info["metrics"]
            print(
                f"{info['name']:<28} | {m['NDCG@10']:>8.4f} | {m['NDCG@20']:>8.4f} | "
                f"{m['RECALL@20']:>9.4f} | {m['MRR@20']:>8.4f} | {info['train_seconds']:>6.1f}s"
            )
    print("=" * 86)
    print(f"Saved all models and benchmark summary to {args.save_dir}")


if __name__ == "__main__":
    main()
