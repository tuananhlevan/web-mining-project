"""Train and evaluate all 6 MovieLens 1M recommendation models across temporal, random 80/20, or leave-one-out splits."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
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
SPLIT_LABELS = {
    "temporal": "Temporal Per-User 80/20 (chronological)",
    "random": "Random Per-User 80/20",
    "loo": "Leave-One-Out (Temporal Next-Item)",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_split(
    split_type: str,
    data_root: str,
    save_dir: str,
    models_to_run: list[str],
    seed: int,
    device: torch.device,
    keep_checkpoints: bool = True,
    promote_to_root: bool = False,
) -> dict:
    set_seed(seed)
    print("\n" + "=" * 76)
    print(f"  MOVIELENS 1M BENCHMARK | Split: {SPLIT_LABELS[split_type]}")
    print(f"  Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"  Models: {', '.join(models_to_run)}")
    print("=" * 76)

    t_data = time.time()
    ds = load_ml1m_dataset(data_root, test_ratio=0.2, split_type=split_type, seed=seed)
    if keep_checkpoints and (split_type == "temporal" or promote_to_root):
        save_canonical_metadata(ds, save_dir)
    movies_ordered = [ds.movies[mid] for mid in ds.idx2movie]
    print(
        f"Loaded ML-1M ({split_type}) in {time.time() - t_data:.1f}s | Users: {ds.num_users:,} | "
        f"Movies: {ds.num_items:,} | Train: {len(ds.train_interactions):,} | Test: {len(ds.test_interactions):,}"
    )

    tmp_ctx = None
    if keep_checkpoints:
        ckpt_dir = save_dir if (split_type == "temporal" or promote_to_root) else os.path.join(save_dir, f"split_{split_type}")
        os.makedirs(ckpt_dir, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"ml1m_{split_type}_")
        ckpt_dir = tmp_ctx.name

    split_report = {
        "split": SPLIT_LABELS[split_type],
        "split_type": split_type,
        "num_users": ds.num_users,
        "num_items": ds.num_items,
        "num_train": int(len(ds.train_interactions)),
        "num_test": int(len(ds.test_interactions)),
        "models": {},
    }

    try:
        # 1. Content-Based Filtering
        if "content_based" in models_to_run:
            t0 = time.time()
            _, metrics = train_content_based(
                movies_ordered=movies_ordered,
                train_interactions=ds.train_interactions,
                train_user_pos=ds.train_user_pos,
                test_user_pos=ds.test_user_pos,
                num_users=ds.num_users,
                num_items=ds.num_items,
                save_path=os.path.join(ckpt_dir, "content_based.npz"),
                alpha=1.0,
            )
            split_report["models"]["content_based"] = {
                "name": "Content-Based Filtering",
                "category": "Classic ML",
                "description": "TF-IDF genres + release decade + overview keywords with per-user Ridge Regression.",
                "checkpoint": "content_based.npz",
                "train_seconds": round(time.time() - t0, 1),
                "metrics": metrics,
            }

        # 2. Memory-Based CF
        if "memory_cf" in models_to_run:
            t0 = time.time()
            _, metrics = train_memory_cf(
                train_interactions=ds.train_interactions,
                train_user_pos=ds.train_user_pos,
                test_user_pos=ds.test_user_pos,
                num_users=ds.num_users,
                num_items=ds.num_items,
                save_path=os.path.join(ckpt_dir, "memory_cf.npz"),
                n_neighbors=30,
            )
            split_report["models"]["memory_cf"] = {
                "name": "Memory-Based CF",
                "category": "Classic ML",
                "description": "Item-Item adjusted cosine similarity with co-rating shrinkage and top-30 neighbor scoring.",
                "checkpoint": "memory_cf.npz",
                "train_seconds": round(time.time() - t0, 1),
                "metrics": metrics,
            }

        # 3. Matrix Factorization (BPR)
        if "bpr_mf" in models_to_run:
            t0 = time.time()
            _, metrics = train_bpr_mf(
                train_interactions=ds.train_interactions,
                train_user_pos=ds.train_user_pos,
                test_user_pos=ds.test_user_pos,
                num_users=ds.num_users,
                num_items=ds.num_items,
                save_path=os.path.join(ckpt_dir, "bpr_mf.pt"),
                device=device,
                emb_dim=64,
                epochs=60,
                batch_size=4096,
                lr=3e-3,
                reg_weight=1e-3,
                eval_every=10,
            )
            split_report["models"]["bpr_mf"] = {
                "name": "Matrix Factorization (BPR)",
                "category": "Latent Factor",
                "description": "Low-rank Matrix Factorization optimized with Bayesian Personalized Ranking (BPR) loss instead of SGD MSE.",
                "checkpoint": "bpr_mf.pt",
                "train_seconds": round(time.time() - t0, 1),
                "metrics": metrics,
            }

        # 4. LightGCN
        if "lightgcn" in models_to_run:
            t0 = time.time()
            _, metrics = train_lightgcn(
                train_interactions=ds.train_interactions,
                train_user_pos=ds.train_user_pos,
                test_user_pos=ds.test_user_pos,
                num_users=ds.num_users,
                num_items=ds.num_items,
                save_path=os.path.join(ckpt_dir, "lightgcn.pt"),
                device=device,
                num_layers=3,
                emb_dim=64,
                epochs=80,
                batch_size=8192,
                lr=4e-3,
                reg_weight=1e-4,
                eval_every=10,
            )
            split_report["models"]["lightgcn"] = {
                "name": "LightGCN",
                "category": "Graph Neural Net",
                "description": "3-layer Light Graph Convolutional Network over the user-item bipartite graph trained with BPR loss.",
                "checkpoint": "lightgcn.pt",
                "train_seconds": round(time.time() - t0, 1),
                "metrics": metrics,
            }

        # 5. NCF (NeuMF)
        if "ncf" in models_to_run:
            t0 = time.time()
            _, metrics = train_ncf(
                train_interactions=ds.train_interactions,
                train_user_pos=ds.train_user_pos,
                test_user_pos=ds.test_user_pos,
                num_users=ds.num_users,
                num_items=ds.num_items,
                save_path=os.path.join(ckpt_dir, "ncf_neumf.pt"),
                device=device,
                num_factors=16,
                layers=(64, 32, 16, 8),
                num_negatives=4,
                pretrain_epochs=8,
                finetune_epochs=12,
                batch_size=4096,
                lr=1e-3,
            )
            split_report["models"]["ncf"] = {
                "name": "NCF (NeuMF)",
                "category": "Deep Learning",
                "description": "Neural Matrix Factorization fusing pretrained GMF (linear) and deep MLP (non-linear) branches.",
                "checkpoint": "ncf_neumf.pt",
                "train_seconds": round(time.time() - t0, 1),
                "metrics": metrics,
            }

        # 6. SASRec
        if "sasrec" in models_to_run:
            t0 = time.time()
            _, metrics = train_sasrec(
                user_histories=ds.user_histories,
                train_user_pos=ds.train_user_pos,
                test_user_pos=ds.test_user_pos,
                movie_idx_to_genre_combo=ds.movie_idx_to_genre_combo,
                num_items=ds.num_items,
                num_genres=ds.num_genre_combos,
                save_path=os.path.join(ckpt_dir, "sasrec.pt"),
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
            split_report["models"]["sasrec"] = {
                "name": "SASRec",
                "category": "Sequential Transformer",
                "description": "Self-Attentive Sequential Recommendation with causal multi-head attention & genre embeddings.",
                "checkpoint": "sasrec.pt",
                "train_seconds": round(time.time() - t0, 1),
                "metrics": metrics,
            }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    # Print formatted table for this split
    print("\n" + "=" * 96)
    if split_type == "loo":
        print(f"  {SPLIT_LABELS[split_type]}")
        print(f"{'Model':<28} | {'NDCG@10':>8} | {'HR@10':>8} | {'MRR@10':>8} | {'NDCG@20':>8} | {'HR@20':>8} | {'Time':>7}")
        print("-" * 96)
        for key in ALL_MODELS:
            if key in split_report["models"]:
                info = split_report["models"][key]
                m = info["metrics"]
                print(
                    f"{info['name']:<28} | {m['NDCG@10']:>8.4f} | {m['HR@10']:>8.4f} | "
                    f"{m['MRR@10']:>8.4f} | {m['NDCG@20']:>8.4f} | {m['HR@20']:>8.4f} | {info['train_seconds']:>6.1f}s"
                )
    else:
        print(f"  {SPLIT_LABELS[split_type]}")
        print(f"{'Model':<28} | {'NDCG@20':>8} | {'Recall@20':>9} | {'MRR@20':>8} | {'Prec@20':>8} | {'NDCG@10':>8} | {'Time':>7}")
        print("-" * 96)
        for key in ALL_MODELS:
            if key in split_report["models"]:
                info = split_report["models"][key]
                m = info["metrics"]
                print(
                    f"{info['name']:<28} | {m['NDCG@20']:>8.4f} | {m['RECALL@20']:>9.4f} | "
                    f"{m['MRR@20']:>8.4f} | {m['PRECISION@20']:>8.4f} | {m['NDCG@10']:>8.4f} | {info['train_seconds']:>6.1f}s"
                )
    print("=" * 96)
    return split_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark all 6 MovieLens 1M recommender models.")
    parser.add_argument("--data_root", type=str, default=os.path.join(PROJECT_ROOT, "data"))
    parser.add_argument("--save_dir", type=str, default=os.path.join(PROJECT_ROOT, "saved_models"))
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["temporal"],
        choices=["temporal", "random", "loo"],
        help="One or more evaluation splits to run (e.g. --splits random loo).",
    )
    parser.add_argument(
        "--benchmark_only",
        action="store_true",
        help="Evaluate splits and record metrics in benchmark_results.json without saving duplicate non-temporal checkpoints.",
    )
    parser.add_argument(
        "--promote_to_root",
        action="store_true",
        help="Save the trained checkpoints directly into save_dir root as the active production web-demo models.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    benchmark_path = os.path.join(args.save_dir, "benchmark_results.json")
    if os.path.exists(benchmark_path):
        with open(benchmark_path, encoding="utf-8") as f:
            benchmark = json.load(f)
    else:
        benchmark = {"dataset": "MovieLens 1M", "models": {}, "splits": {}}

    benchmark.setdefault("splits", {})
    # Preserve existing top-level temporal results inside splits["temporal"] if not yet nested
    if "temporal" not in benchmark["splits"] and benchmark.get("models"):
        benchmark["splits"]["temporal"] = {
            "split": benchmark.get("split", SPLIT_LABELS["temporal"]),
            "split_type": "temporal",
            "num_users": benchmark.get("num_users", 6040),
            "num_items": benchmark.get("num_items", 3883),
            "num_train": benchmark.get("num_train", 800193),
            "num_test": benchmark.get("num_test", 200016),
            "models": benchmark["models"],
        }

    for sp in args.splits:
        keep_ckpt = (sp == "temporal") or args.promote_to_root or (not args.benchmark_only)
        report = run_split(
            split_type=sp,
            data_root=args.data_root,
            save_dir=args.save_dir,
            models_to_run=args.models,
            seed=args.seed,
            device=device,
            keep_checkpoints=keep_ckpt,
            promote_to_root=args.promote_to_root,
        )
        # Merge per-model entries so partial runs preserve prior models
        existing_models = benchmark["splits"].get(sp, {}).get("models", {})
        existing_models.update(report["models"])
        report["models"] = existing_models
        benchmark["splits"][sp] = report

        # Keep top-level keys pointing to canonical temporal split (and track active checkpoint split)
        if sp == "temporal":
            benchmark["split"] = report["split"]
            benchmark["num_users"] = report["num_users"]
            benchmark["num_items"] = report["num_items"]
            benchmark["num_train"] = report["num_train"]
            benchmark["num_test"] = report["num_test"]
            benchmark["models"] = report["models"]
        if args.promote_to_root:
            benchmark["production_checkpoint_split"] = sp

        with open(benchmark_path, "w", encoding="utf-8") as f:
            json.dump(benchmark, f, indent=2)

    print(f"\nSaved updated multi-split benchmark summary to {benchmark_path}")


if __name__ == "__main__":
    main()
