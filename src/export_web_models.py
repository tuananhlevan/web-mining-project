"""Export all 6 trained MovieLens 1M models + metadata + 1M histories into compact browser-ready binary files."""

from __future__ import annotations

import json
import os
import struct
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch

from src.inference import MODEL_ORDER, RecSysEngine


def _write_f16_pack(path: str, header_dict: dict, arrays: list[tuple[str, np.ndarray]]) -> None:
    """
    Simple self-describing binary container:
      [4B uint32 meta_json_len][meta_json UTF-8][4-byte aligned raw array payloads]
    """
    meta = dict(header_dict)
    meta["tensors"] = []
    blobs = []
    offset = 0
    for name, arr in arrays:
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        # Pad each tensor start to 4-byte boundary for direct TypedArray views
        pad = (4 - (offset % 4)) % 4
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
        meta["tensors"].append(
            {
                "name": name,
                "dtype": str(arr_c.dtype),
                "shape": list(arr_c.shape),
                "offset": offset,
                "bytes": len(raw),
            }
        )
        blobs.append(raw)
        offset += len(raw)

    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    # Pad header so payload section starts at a 4-byte aligned byte offset
    head_pad = (4 - ((4 + len(meta_bytes)) % 4)) % 4
    meta_bytes += b" " * head_pad

    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        for b in blobs:
            f.write(b)


def export_all() -> None:
    data_root = os.path.join(PROJECT_ROOT, "data")
    save_dir = os.path.join(PROJECT_ROOT, "saved_models")
    out_dir = os.path.join(PROJECT_ROOT, "web_demo", "frontend", "public", "models")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading trained RecSysEngine...")
    eng = RecSysEngine(data_root, save_dir, device=torch.device("cpu"))

    # 1. meta.json (compact metadata, benchmarks, featured users, onboarding IDs, mappings)
    bench_models = eng.benchmark.get("models", {})
    models_info = []
    for key in MODEL_ORDER:
        info = bench_models.get(key, {})
        models_info.append(
            {
                "id": key,
                "name": info.get("name", key.upper()),
                "category": info.get("category", "Recommender"),
                "description": info.get("description", ""),
                "train_seconds": info.get("train_seconds"),
                "metrics": info.get("metrics", {}),
                "supports_live_new_user": True,
            }
        )

    genre_combo_arr = [eng.movie_idx_to_genre_combo.get(i, 0) for i in range(eng.num_items)]
    meta_payload = {
        "dataset": {
            "name": "MovieLens 1M",
            "num_users": eng.num_users,
            "num_movies": eng.num_items,
            "num_train": eng.benchmark.get("num_train", 800193),
            "num_test": eng.benchmark.get("num_test", 200016),
            "split": eng.benchmark.get("split", "Temporal Per-User 80/20"),
        },
        "genres": eng.all_genres,
        "models": models_info,
        "featured_users": eng.get_featured_users(),
        "onboarding_movie_ids": [m["movie_id"] for m in eng.get_onboarding_movies()],
        "genre_combos": genre_combo_arr,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, separators=(",", ":"))

    # 2. movies.json (compact keys for fast download)
    compact_movies = []
    for m in eng.movies_list:
        ov = m.get("overview") or ""
        if len(ov) > 420:
            ov = ov[:417].rsplit(" ", 1)[0] + "..."
        compact_movies.append(
            {
                "id": m["movie_id"],
                "t": m["title"],
                "y": m.get("year"),
                "g": m["genres"],
                "ar": m["avg_rating"],
                "rc": m["rating_count"],
                "bs": m["bayesian_score"],
                "pu": m.get("poster_url", ""),
                "pf": m.get("poster_fallback_url", ""),
                "ii": m.get("imdb_id", ""),
                "ti": m.get("tmdb_id"),
                "tr": m.get("tmdb_rating"),
                "ov": ov,
                "dr": m.get("directors", ""),
                "ac": m.get("actors", ""),
            }
        )
    with open(os.path.join(out_dir, "movies.json"), "w", encoding="utf-8") as f:
        json.dump(compact_movies, f, separators=(",", ":"))

    # 3. users.json (compact keys)
    compact_users = [
        {
            "id": u["user_id"],
            "g": u["gender"],
            "a": u["age_group"],
            "o": u["occupation"],
            "n": u["num_ratings"],
            "ar": u["avg_rating"],
            "tg": u["top_genres"],
        }
        for u in eng.users_list
    ]
    with open(os.path.join(out_dir, "users.json"), "w", encoding="utf-8") as f:
        json.dump(compact_users, f, separators=(",", ":"))

    # 4. histories.bin (all 1,000,209 chronological ratings packed into ~5 MB!)
    offsets = np.zeros(eng.num_users + 1, dtype=np.uint32)
    all_items = []
    all_ratings = []
    all_days = []
    EPOCH_2000 = 946684800  # 2000-01-01 UTC
    for u_idx in range(eng.num_users):
        hist = eng.user_histories[u_idx]
        offsets[u_idx + 1] = offsets[u_idx] + len(hist)
        for item_idx, rating, ts in hist:
            all_items.append(item_idx)
            all_ratings.append(int(round(rating)))
            day_off = max(0, min(65535, (ts - EPOCH_2000) // 86400))
            all_days.append(day_off)

    _write_f16_pack(
        os.path.join(out_dir, "histories.bin"),
        {"num_users": eng.num_users, "total_interactions": len(all_items), "epoch_base": EPOCH_2000},
        [
            ("offsets", offsets),
            ("items", np.array(all_items, dtype=np.uint16)),
            ("ratings", np.array(all_ratings, dtype=np.uint8)),
            ("days", np.array(all_days, dtype=np.uint16)),
        ],
    )

    # 5. bpr_mf.bin
    _write_f16_pack(
        os.path.join(out_dir, "bpr_mf.bin"),
        {"num_users": eng.num_users, "num_items": eng.num_items, "emb_dim": eng.bpr_u.shape[1]},
        [
            ("user_emb", eng.bpr_u.astype(np.float16)),
            ("item_emb", eng.bpr_i.astype(np.float16)),
            ("item_bias", eng.bpr_b.astype(np.float16)),
        ],
    )

    # 6. lightgcn.bin
    _write_f16_pack(
        os.path.join(out_dir, "lightgcn.bin"),
        {"num_users": eng.num_users, "num_items": eng.num_items, "emb_dim": eng.lgcn_u.shape[1]},
        [
            ("user_emb", eng.lgcn_u.astype(np.float16)),
            ("item_emb", eng.lgcn_i.astype(np.float16)),
        ],
    )

    # 7. memory_cf.bin (top-64 neighbors per item -> ~1 MB, exact top-K CF & Similar Movies!)
    sim = eng.memory_model.similarity_matrix
    top_n = 64
    nbr_idx = np.zeros((eng.num_items, top_n), dtype=np.uint16)
    nbr_sim = np.zeros((eng.num_items, top_n), dtype=np.float16)
    for i in range(eng.num_items):
        row = sim[i].copy()
        row[i] = -1.0
        top_i = np.argpartition(-row, top_n)[:top_n]
        top_i = top_i[np.argsort(-row[top_i])]
        nbr_idx[i] = top_i.astype(np.uint16)
        nbr_sim[i] = np.maximum(row[top_i], 0.0).astype(np.float16)

    _write_f16_pack(
        os.path.join(out_dir, "memory_cf.bin"),
        {"num_items": eng.num_items, "top_n": top_n, "n_neighbors": eng.memory_model.n_neighbors},
        [
            ("nbr_idx", nbr_idx),
            ("nbr_sim", nbr_sim),
            ("item_means", eng.memory_model.item_means.astype(np.float16)),
        ],
    )

    # 8. content_based.bin (item_features + W transposed to [num_users, d] + b)
    _write_f16_pack(
        os.path.join(out_dir, "content_based.bin"),
        {
            "num_users": eng.num_users,
            "num_items": eng.num_items,
            "d_features": eng.content_model.d_features,
            "alpha": float(eng.content_model.alpha),
            "global_mean": float(eng.content_model.global_mean),
        },
        [
            ("item_features", eng.content_model.item_features.astype(np.float16)),
            ("W_T", eng.content_model.W.T.astype(np.float16)),
            ("b", eng.content_model.b.reshape(-1).astype(np.float16)),
        ],
    )

    # 9. ncf.bin (GMF + MLP embeddings in f16 + MLP linear layers in f32)
    ncf = eng.ncf_model.cpu()
    mlp_linears = [m for m in ncf.mlp_network if isinstance(m, torch.nn.Linear)]
    ncf_tensors = [
        ("u_gmf", ncf.user_embedding_gmf.weight.detach().numpy().astype(np.float16)),
        ("i_gmf", ncf.item_embedding_gmf.weight.detach().numpy().astype(np.float16)),
        ("u_mlp", ncf.user_embedding_mlp.weight.detach().numpy().astype(np.float16)),
        ("i_mlp", ncf.item_embedding_mlp.weight.detach().numpy().astype(np.float16)),
        ("pred_w", ncf.prediction_layer.weight.detach().numpy().astype(np.float32)),
        ("pred_b", ncf.prediction_layer.bias.detach().numpy().astype(np.float32)),
    ]
    for idx, lin in enumerate(mlp_linears):
        ncf_tensors.append((f"mlp_w{idx}", lin.weight.detach().numpy().astype(np.float32)))
        ncf_tensors.append((f"mlp_b{idx}", lin.bias.detach().numpy().astype(np.float32)))

    _write_f16_pack(
        os.path.join(out_dir, "ncf.bin"),
        {
            "num_users": eng.num_users,
            "num_items": eng.num_items,
            "num_factors": ncf.num_factors,
            "layers": ncf.layers,
            "num_mlp_layers": len(mlp_linears),
        },
        ncf_tensors,
    )

    # 10. sasrec.bin (embeddings in f16 + Transformer blocks in f32)
    sas = eng.sasrec_model.cpu()
    sas_tensors = [
        ("item_emb", sas.item_emb.weight.detach().numpy().astype(np.float16)),
        ("genre_emb", sas.genre_emb.weight.detach().numpy().astype(np.float16)),
        ("pos_emb", sas.pos_emb.weight.detach().numpy().astype(np.float16)),
        ("final_ln_w", sas.layer_norm.weight.detach().numpy().astype(np.float32)),
        ("final_ln_b", sas.layer_norm.bias.detach().numpy().astype(np.float32)),
    ]
    for b_idx, blk in enumerate(sas.blocks):
        prefix = f"b{b_idx}_"
        sas_tensors.extend(
            [
                (prefix + "wq_w", blk.attention.w_q.weight.detach().numpy().astype(np.float32)),
                (prefix + "wq_b", blk.attention.w_q.bias.detach().numpy().astype(np.float32)),
                (prefix + "wk_w", blk.attention.w_k.weight.detach().numpy().astype(np.float32)),
                (prefix + "wk_b", blk.attention.w_k.bias.detach().numpy().astype(np.float32)),
                (prefix + "wv_w", blk.attention.w_v.weight.detach().numpy().astype(np.float32)),
                (prefix + "wv_b", blk.attention.w_v.bias.detach().numpy().astype(np.float32)),
                (prefix + "wo_w", blk.attention.w_out.weight.detach().numpy().astype(np.float32)),
                (prefix + "wo_b", blk.attention.w_out.bias.detach().numpy().astype(np.float32)),
                (prefix + "ln1_w", blk.layer_norm1.weight.detach().numpy().astype(np.float32)),
                (prefix + "ln1_b", blk.layer_norm1.bias.detach().numpy().astype(np.float32)),
                (prefix + "ff1_w", blk.ffn[0].weight.detach().numpy().astype(np.float32)),
                (prefix + "ff1_b", blk.ffn[0].bias.detach().numpy().astype(np.float32)),
                (prefix + "ff2_w", blk.ffn[3].weight.detach().numpy().astype(np.float32)),
                (prefix + "ff2_b", blk.ffn[3].bias.detach().numpy().astype(np.float32)),
                (prefix + "ln2_w", blk.layer_norm2.weight.detach().numpy().astype(np.float32)),
                (prefix + "ln2_b", blk.layer_norm2.bias.detach().numpy().astype(np.float32)),
            ]
        )

    _write_f16_pack(
        os.path.join(out_dir, "sasrec.bin"),
        {
            "num_items": sas.num_items,
            "num_genres": sas.num_genres,
            "max_len": sas.max_len,
            "hidden_size": sas.hidden_size,
            "num_blocks": sas.num_blocks,
            "num_heads": sas.num_heads,
        },
        sas_tensors,
    )

    print("\nExported Cloudflare Static Assets to:", out_dir)
    total_bytes = 0
    for fname in sorted(os.listdir(out_dir)):
        sz = os.path.getsize(os.path.join(out_dir, fname))
        total_bytes += sz
        print(f"  {fname:<20s} {sz / (1024 * 1024):6.2f} MB")
    print(f"  TOTAL:               {total_bytes / (1024 * 1024):6.2f} MB")


if __name__ == "__main__":
    export_all()
