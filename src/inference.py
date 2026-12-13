"""Unified inference engine serving all 6 trained MovieLens 1M models + Cold-Start strategies."""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.cold_start import ColdStartRecommender
from src.data_loader import load_ml1m_dataset
from src.models.bpr_mf import BPRMatrixFactorization
from src.models.content_based import ContentBasedRecommender
from src.models.memory_cf import MemoryBasedCF
from src.models.ncf import NeuMF
from src.models.sasrec import SASRecNet


MODEL_ORDER = ["sasrec", "lightgcn", "bpr_mf", "ncf", "memory_cf", "content_based"]


class RecSysEngine:
    """Loads all 6 trained checkpoints and serves sub-50ms recommendations for old & new users."""

    def __init__(self, data_root: str, save_dir: str, device: Optional[torch.device] = None):
        self.data_root = data_root
        self.save_dir = save_dir
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load canonical mappings & enriched movies/users + histories
        with open(os.path.join(save_dir, "id_mappings.json"), encoding="utf-8") as f:
            mappings = json.load(f)
        self.num_users = int(mappings["num_users"])
        self.num_items = int(mappings["num_items"])
        self.idx2user: List[int] = mappings["idx2user"]
        self.user2idx: Dict[int, int] = {uid: i for i, uid in enumerate(self.idx2user)}
        self.idx2movie: List[int] = mappings["idx2movie"]
        self.movie2idx: Dict[int, int] = {mid: i for i, mid in enumerate(self.idx2movie)}
        self.movie_idx_to_genre_combo: Dict[int, int] = {
            int(k): int(v) for k, v in mappings["movie_idx_to_genre_combo"].items()
        }
        self.all_genres: List[str] = mappings["all_genres"]

        with open(os.path.join(save_dir, "movies_enriched.json"), encoding="utf-8") as f:
            self.movies_list: List[dict] = json.load(f)
        self.movies_by_id: Dict[int, dict] = {m["movie_id"]: m for m in self.movies_list}

        with open(os.path.join(save_dir, "users_enriched.json"), encoding="utf-8") as f:
            self.users_list: List[dict] = json.load(f)
        self.users_by_id: Dict[int, dict] = {u["user_id"]: u for u in self.users_list}

        # Load chronological user histories directly from ratings.dat (fast ~0.6s)
        self.user_histories: Dict[int, List[Tuple[int, float, int]]] = {u: [] for u in range(self.num_users)}
        ratings_path = os.path.join(data_root, "ml-1m", "ratings.dat")
        with open(ratings_path, encoding="latin-1") as f:
            for line in f:
                parts = line.rstrip("\n").split("::")
                if len(parts) < 4:
                    continue
                u_idx = self.user2idx[int(parts[0])]
                i_idx = self.movie2idx[int(parts[1])]
                self.user_histories[u_idx].append((i_idx, float(parts[2]), int(parts[3])))
        for u_idx in range(self.num_users):
            self.user_histories[u_idx].sort(key=lambda x: (x[2], x[0]))

        # Load benchmark summary
        bench_path = os.path.join(save_dir, "benchmark_results.json")
        self.benchmark = {}
        if os.path.exists(bench_path):
            with open(bench_path, encoding="utf-8") as f:
                self.benchmark = json.load(f)

        # Cold-start engine
        self.cold_start = ColdStartRecommender(self.movies_list)

        # 2. Load all 6 trained models
        # (a) Content-Based
        self.content_model = ContentBasedRecommender.load(os.path.join(save_dir, "content_based.npz"))

        # (b) Memory-Based CF
        self.memory_model = MemoryBasedCF.load(os.path.join(save_dir, "memory_cf.npz"))

        # (c) BPR-MF
        bpr_ckpt = torch.load(os.path.join(save_dir, "bpr_mf.pt"), map_location="cpu", weights_only=False)
        bpr_cfg = bpr_ckpt["config"]
        bpr_net = BPRMatrixFactorization(bpr_cfg["num_users"], bpr_cfg["num_items"], bpr_cfg["emb_dim"])
        bpr_net.load_state_dict(bpr_ckpt["model_state_dict"])
        self.bpr_u, self.bpr_i, self.bpr_b = bpr_net.get_numpy_factors()

        # (d) LightGCN (pre-propagated embeddings saved in checkpoint!)
        lgcn_ckpt = torch.load(os.path.join(save_dir, "lightgcn.pt"), map_location="cpu", weights_only=False)
        self.lgcn_u = lgcn_ckpt["user_embs"].numpy()
        self.lgcn_i = lgcn_ckpt["item_embs"].numpy()

        # (e) NCF (NeuMF)
        ncf_ckpt = torch.load(os.path.join(save_dir, "ncf_neumf.pt"), map_location=self.device, weights_only=False)
        ncf_cfg = ncf_ckpt["config"]
        self.ncf_model = NeuMF(
            ncf_cfg["num_users"], ncf_cfg["num_items"], ncf_cfg["num_factors"], ncf_cfg["layers"]
        ).to(self.device)
        self.ncf_model.load_state_dict(ncf_ckpt["model_state_dict"])
        self.ncf_model.eval()

        # (f) SASRec
        sas_ckpt = torch.load(os.path.join(save_dir, "sasrec.pt"), map_location=self.device, weights_only=False)
        sas_cfg = sas_ckpt["config"]
        self.sasrec_model = SASRecNet(**sas_cfg).to(self.device)
        self.sasrec_model.load_state_dict(sas_ckpt["model_state_dict"])
        self.sasrec_model.eval()

        # Precompute mean NeuMF user embeddings for cold/warm-start online optimization
        with torch.no_grad():
            self._ncf_mean_u_gmf = self.ncf_model.user_embedding_gmf.weight.mean(dim=0, keepdim=True).detach().clone()
            self._ncf_mean_u_mlp = self.ncf_model.user_embedding_mlp.weight.mean(dim=0, keepdim=True).detach().clone()
            self._ncf_all_items = torch.arange(self.num_items, device=self.device, dtype=torch.long)

        # Thread-safety lock for GPU models & bounded LRU cache for unmodified existing users
        self._gpu_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._rec_cache: OrderedDict[Tuple[int, str, int], dict] = OrderedDict()
        self._rec_cache_max = 512

    def _online_optimize_bpr_user(
        self,
        item_embs_np: np.ndarray,
        item_bias_np: Optional[np.ndarray],
        init_u_np: np.ndarray,
        rated_pairs: List[Tuple[int, float]],
        seen_set: set,
        is_existing: bool,
        steps: int = 25,
        lr: float = 0.08,
    ) -> np.ndarray:
        """
        Online BPR optimization of a detached user latent vector (~3-5ms) without mutating shared model weights.
        Shifts the user embedding toward liked session items (>=3.5★) and away from disliked items (<=2.5★) & negatives.
        """
        pos_items = [(i, r) for i, r in rated_pairs if r >= 3.5]
        neg_explicit = [i for i, r in rated_pairs if r <= 2.5]
        if not pos_items:
            # If user only gave low ratings, push away from them while anchoring near init_u
            pos_items = []

        # Deterministic negative sample pool (64 unobserved items)
        seed = (sum(i * 31 + int(r * 10) for i, r in rated_pairs) + 17) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        neg_pool: List[int] = list(neg_explicit)
        while len(neg_pool) < 64:
            cand = int(rng.integers(0, self.num_items))
            if cand not in seen_set:
                neg_pool.append(cand)

        u0 = torch.from_numpy(init_u_np.astype(np.float32))
        u = u0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)

        neg_idx = np.asarray(neg_pool, dtype=np.int64)
        neg_q = torch.from_numpy(np.atleast_2d(item_embs_np[neg_idx]).astype(np.float32))
        neg_b = (
            torch.from_numpy(np.atleast_1d(item_bias_np[neg_idx]).astype(np.float32))
            if item_bias_np is not None
            else None
        )

        if pos_items:
            pos_idx = np.asarray([i for i, _ in pos_items], dtype=np.int64)
            pos_w = torch.tensor([max(0.5, r - 2.5) for _, r in pos_items], dtype=torch.float32)
            pos_w = pos_w / pos_w.mean()
            pos_q = torch.from_numpy(np.atleast_2d(item_embs_np[pos_idx]).astype(np.float32))
            pos_b = (
                torch.from_numpy(np.atleast_1d(item_bias_np[pos_idx]).astype(np.float32))
                if item_bias_np is not None
                else None
            )
        else:
            pos_q = None
            pos_b = None
            pos_w = None

        anchor_reg = 0.08 if is_existing else 0.005

        for _ in range(steps):
            opt.zero_grad()
            neg_scores = neg_q @ u
            if neg_b is not None:
                neg_scores = neg_scores + neg_b

            if pos_q is not None:
                pos_scores = pos_q @ u
                if pos_b is not None:
                    pos_scores = pos_scores + pos_b
                # Pairwise BPR loss across all (pos, neg) combinations
                diff = pos_scores[:, None] - neg_scores[None, :]
                bpr = (-F.logsigmoid(diff).mean(dim=1) * pos_w).mean()
            else:
                # Only disliked items: push scores down
                bpr = F.softplus(neg_scores[: max(1, len(neg_explicit))]).mean()

            reg = anchor_reg * (u - u0).pow(2).sum()
            loss = bpr + reg
            loss.backward()
            opt.step()

        return u.detach().numpy()

    def _online_optimize_ncf_user(
        self,
        init_u_idx: Optional[int],
        rated_pairs: List[Tuple[int, float]],
        seen_set: set,
        steps: int = 25,
        lr: float = 0.08,
    ) -> np.ndarray:
        """
        Online BCE optimization of detached (u_gmf, u_mlp) user vectors inside frozen NeuMF (~12ms on GPU).
        Works for BOTH existing users updating their ratings AND brand-new Warm-Start users!
        """
        with self._gpu_lock:
            with torch.no_grad():
                if init_u_idx is not None:
                    u_idx_t = torch.tensor([init_u_idx], device=self.device, dtype=torch.long)
                    u0_gmf = self.ncf_model.user_embedding_gmf(u_idx_t).detach().clone()
                    u0_mlp = self.ncf_model.user_embedding_mlp(u_idx_t).detach().clone()
                else:
                    u0_gmf = self._ncf_mean_u_gmf.clone()
                    u0_mlp = self._ncf_mean_u_mlp.clone()

            u_gmf = u0_gmf.clone().detach().requires_grad_(True)
            u_mlp = u0_mlp.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([u_gmf, u_mlp], lr=lr)

            pos_items = [i for i, r in rated_pairs if r >= 3.5]
            neg_items = [i for i, r in rated_pairs if r <= 2.5]
            seed = (sum(i * 31 + int(r * 10) for i, r in rated_pairs) + 99) & 0xFFFFFFFF
            rng = np.random.default_rng(seed)
            n_neg_target = max(32, len(pos_items) * 6)
            while len(neg_items) < n_neg_target:
                cand = int(rng.integers(0, self.num_items))
                if cand not in seen_set:
                    neg_items.append(cand)

            sample_items = pos_items + neg_items
            sample_labels = [1.0] * len(pos_items) + [0.0] * len(neg_items)
            item_t = torch.tensor(sample_items, device=self.device, dtype=torch.long)
            label_t = torch.tensor(sample_labels, device=self.device, dtype=torch.float32)

            with torch.no_grad():
                i_gmf = self.ncf_model.item_embedding_gmf(item_t)
                i_mlp = self.ncf_model.item_embedding_mlp(item_t)

            anchor_reg = 0.05 if init_u_idx is not None else 0.002
            n_s = len(sample_items)
            self.ncf_model.eval()

            for _ in range(steps):
                opt.zero_grad()
                ug_exp = u_gmf.expand(n_s, -1)
                um_exp = u_mlp.expand(n_s, -1)
                gmf_vec = ug_exp * i_gmf
                mlp_vec = self.ncf_model.mlp_network(torch.cat([um_exp, i_mlp], dim=-1))
                logits = self.ncf_model.prediction_layer(torch.cat([gmf_vec, mlp_vec], dim=-1)).view(-1)
                bce = F.binary_cross_entropy_with_logits(logits, label_t)
                reg = anchor_reg * ((u_gmf - u0_gmf).pow(2).sum() + (u_mlp - u0_mlp).pow(2).sum())
                (bce + reg).backward()
                opt.step()

            # Score full catalog with optimized detached user embeddings
            with torch.no_grad():
                all_i_gmf = self.ncf_model.item_embedding_gmf(self._ncf_all_items)
                all_i_mlp = self.ncf_model.item_embedding_mlp(self._ncf_all_items)
                gmf_all = u_gmf.expand(self.num_items, -1) * all_i_gmf
                mlp_all = self.ncf_model.mlp_network(
                    torch.cat([u_mlp.expand(self.num_items, -1), all_i_mlp], dim=-1)
                )
                all_logits = self.ncf_model.prediction_layer(torch.cat([gmf_all, mlp_all], dim=-1)).view(-1)
                return torch.sigmoid(all_logits).cpu().numpy()

    def get_onboarding_movies(self) -> List[dict]:
        """Curated iconic, diverse MovieLens 1M films for quick 3-click New User onboarding."""
        iconic_ids = [
            2571,  # The Matrix
            1,     # Toy Story
            260,   # Star Wars: Episode IV
            318,   # The Shawshank Redemption
            296,   # Pulp Fiction
            480,   # Jurassic Park
            1721,  # Titanic
            593,   # The Silence of the Lambs
            356,   # Forrest Gump
            2959,  # Fight Club
            588,   # Aladdin
            527,   # Schindler's List
        ]
        return [self.movies_by_id[mid] for mid in iconic_ids if mid in self.movies_by_id]

    def get_featured_users(self) -> List[dict]:
        """Curate 6 diverse existing MovieLens 1M users for 1-click demo login."""
        archetypes = [
            ("Sci-Fi & Action Buff", {"Sci-Fi", "Action"}, 80, 260),
            ("Animation & Family Fan", {"Animation", "Children's"}, 40, 200),
            ("Classic Drama Cinephile", {"Drama", "Romance"}, 60, 220),
            ("Horror & Thriller Seeker", {"Horror", "Thriller"}, 50, 220),
            ("Comedy Lover", {"Comedy"}, 50, 180),
            ("Power Critic (500+ Films)", set(), 450, 900),
        ]
        selected = []
        used_ids = set()
        for label, target_genres, min_r, max_r in archetypes:
            best_u = None
            best_score = -1.0
            for u in self.users_list:
                uid = u["user_id"]
                if uid in used_ids:
                    continue
                cnt = u["num_ratings"]
                if not (min_r <= cnt <= max_r):
                    continue
                if not target_genres:
                    sc = cnt
                else:
                    top_g = set(u["top_genres"][:2])
                    overlap = len(top_g & target_genres)
                    if overlap < len(target_genres):
                        continue
                    sc = overlap * 100 + u["avg_rating"] * 10
                if sc > best_score:
                    best_score = sc
                    best_u = u
            if best_u is not None:
                used_ids.add(best_u["user_id"])
                selected.append({**best_u, "persona_label": label})
        return selected

    def _explain_movie(
        self,
        item_idx: int,
        model_name: str,
        history_items: List[Tuple[int, float]],
    ) -> str:
        """Produce a concise, truthful explanation cue for why this movie was suggested."""
        if not history_items:
            return "Cold-start popularity pick"

        liked = [i for i, r in history_items if r >= 4.0]
        if not liked:
            liked = [i for i, _ in history_items[-10:]]

        # Find most similar liked movie via item-item similarity or genre overlap
        sims = self.memory_model.similarity_matrix[item_idx, liked]
        best_pos = int(np.argmax(sims))
        anchor_idx = liked[best_pos]
        anchor_title = self.movies_list[anchor_idx]["title"]
        best_sim = float(sims[best_pos])

        if model_name == "sasrec":
            recent_title = self.movies_list[history_items[-1][0]]["title"]
            return f"Next-watch pattern after \"{recent_title}\""
        if model_name == "content_based":
            g_str = " & ".join(self.movies_list[item_idx]["genres"][:2])
            return f"Matches your {g_str} taste profile"
        if model_name == "memory_cf" and best_sim > 0.05:
            return f"Because you liked \"{anchor_title}\""
        if model_name == "lightgcn":
            if best_sim > 0.05:
                return f"Graph-neighbor to \"{anchor_title}\""
            return "High-order collaborative graph match"
        if model_name == "bpr_mf":
            if best_sim > 0.05:
                return f"BPR latent-factor match via \"{anchor_title}\""
            return "Personalized BPR ranking match"
        if model_name == "ncf":
            if best_sim > 0.05:
                return f"NeuMF affinity with \"{anchor_title}\""
            return "Deep non-linear GMF+MLP match"
        return f"Similar to \"{anchor_title}\""

    def _format_top_k(
        self,
        scores: np.ndarray,
        exclude_set: set,
        top_k: int,
        model_name: str,
        history_items: List[Tuple[int, float]],
    ) -> List[dict]:
        masked = scores.astype(np.float64).copy()
        if exclude_set:
            masked[list(exclude_set)] = -np.inf

        k = min(top_k, self.num_items - len(exclude_set))
        if k <= 0:
            return []
        top_idx = np.argsort(-masked)[:k]
        valid_scores = masked[top_idx]
        s_max = float(valid_scores[0])
        s_min = float(valid_scores[-1])
        denom = max(s_max - s_min, 1e-6)

        recs = []
        for idx in top_idx:
            i = int(idx)
            s = float(masked[i])
            if not np.isfinite(s):
                continue
            # Relative match percentage within top-K (74%..99%)
            match_pct = int(round(74 + 25 * ((s - s_min) / denom)))
            recs.append(
                {
                    "movie": self.movies_list[i],
                    "score": round(s, 4),
                    "match_pct": min(99, max(65, match_pct)),
                    "reason": self._explain_movie(i, model_name, history_items),
                }
            )
        return recs

    def get_user_history_enriched(
        self,
        user_id: Optional[int] = None,
        extra_ratings: Optional[List[Tuple[int, float, int]]] = None,
    ) -> List[dict]:
        """Return chronological history (newest first) with enriched movie objects."""
        combined: Dict[int, Tuple[int, float, int, bool]] = {}  # item_idx -> (item_idx, rating, ts, is_session)
        if user_id is not None and user_id in self.user2idx:
            u_idx = self.user2idx[user_id]
            for item_idx, rating, ts in self.user_histories[u_idx]:
                combined[item_idx] = (item_idx, rating, ts, False)
        for mid, rating, ts in extra_ratings or []:
            if mid in self.movie2idx:
                i_idx = self.movie2idx[mid]
                combined[i_idx] = (i_idx, float(rating), int(ts), True)

        ordered = sorted(combined.values(), key=lambda x: (-x[2], -x[1]))
        return [
            {
                "movie": self.movies_list[item_idx],
                "rating": rating,
                "timestamp": ts,
                "is_session_added": is_sess,
            }
            for item_idx, rating, ts, is_sess in ordered
        ]

    def recommend(
        self,
        model_name: str = "sasrec",
        user_id: Optional[int] = None,
        extra_ratings: Optional[List[Tuple[int, float, int]]] = None,
        cold_strategy: str = "popular",
        favorite_genres: Optional[List[str]] = None,
        top_k: int = 24,
    ) -> dict:
        """
        Unified recommendation endpoint:
          - Existing ML-1M user -> runs selected trained model (using their real ML-1M history + any session ratings).
          - New user with 0 ratings -> Cold-start strategy (Popular / Top-Rated / Hidden Gems / Genre Pick).
          - New user with >=1 session rating -> Supports live SASRec, Memory-Based CF, Content-Based, OR Cold-Start!
        """
        extra_ratings = extra_ratings or []
        is_existing = user_id is not None and user_id in self.user2idx

        # Fast-path LRU cache for unmodified existing users (sub-2ms response!)
        cache_key = None
        if is_existing and not extra_ratings and model_name in MODEL_ORDER:
            cache_key = (int(user_id), model_name, int(top_k))
            with self._cache_lock:
                cached = self._rec_cache.get(cache_key)
                if cached is not None:
                    self._rec_cache.move_to_end(cache_key)
                    return cached

        # Build unified chronological history: list of (item_idx, rating, ts)
        hist_tuples: List[Tuple[int, float, int]] = []
        if is_existing:
            u_idx = self.user2idx[user_id]
            hist_tuples.extend(self.user_histories[u_idx])
        else:
            u_idx = None

        extra_by_item: Dict[int, Tuple[float, int]] = {}
        for mid, rating, ts in extra_ratings:
            if mid in self.movie2idx:
                extra_by_item[self.movie2idx[mid]] = (float(rating), int(ts))

        if extra_by_item:
            # Replace or append session ratings chronologically
            merged = {i: (r, ts) for i, r, ts in hist_tuples}
            merged.update(extra_by_item)
            hist_tuples = sorted([(i, r, ts) for i, (r, ts) in merged.items()], key=lambda x: (x[2], x[0]))

        seen_set = {i for i, _, _ in hist_tuples}
        hist_pairs = [(i, r) for i, r, _ in hist_tuples]
        seq_items = [i for i, _, _ in hist_tuples]
        seq_ratings = [r for _, r, _ in hist_tuples]

        # Cold-start branch for new user with no ratings or explicitly requesting cold_start
        if (not is_existing and len(hist_tuples) == 0) or model_name == "cold_start":
            cold_recs = self.cold_start.recommend(
                strategy=cold_strategy,
                top_k=top_k,
                exclude_indices=list(seen_set),
                favorite_genres=favorite_genres,
            )
            items = [
                {
                    "movie": self.movies_list[r["item_idx"]],
                    "score": r["score"],
                    "match_pct": r["match_pct"],
                    "reason": r["reason"],
                }
                for r in cold_recs
            ]
            return {
                "mode": "cold_start",
                "active_model": "cold_start",
                "cold_strategy": cold_strategy,
                "used_history_count": len(hist_tuples),
                "recommendations": items,
            }

        # New user who has rated >=1 movie (warm-start):
        # SASRec, Memory-Based CF, and Content-Based run natively on live history!
        # For embedding-only models (LightGCN, BPR-MF, NCF) on a brand-new user without a fixed user_id embedding,
        # fold-in their liked item embeddings directly (LightGCN/BPR-MF) or fallback to SASRec for NCF.
        effective_model = model_name
        note = None

        if effective_model == "sasrec":
            with self._gpu_lock:
                scores = self.sasrec_model.predict_next_scores(
                    [seq_items], self.movie_idx_to_genre_combo, self.device
                )[0]
        elif effective_model == "memory_cf":
            scores = self.memory_model.score_from_history(seq_items, seq_ratings)
        elif effective_model == "content_based":
            if is_existing and not extra_by_item:
                scores = self.content_model.score_batch([u_idx])[0]
            else:
                scores = self.content_model.score_from_history(seq_items, seq_ratings)
        elif effective_model == "lightgcn":
            if is_existing and not extra_by_item:
                scores = self.lgcn_u[u_idx] @ self.lgcn_i.T
            else:
                if is_existing:
                    init_u = self.lgcn_u[u_idx]
                    opt_pairs = [(i, r) for i, (r, _) in extra_by_item.items()]
                else:
                    w = np.clip(np.array(seq_ratings, dtype=np.float32) - 2.0, 0.2, 3.0)
                    init_u = (self.lgcn_i[seq_items] * w[:, None]).sum(axis=0) / (w.sum() + 1e-8)
                    opt_pairs = hist_pairs
                u_opt = self._online_optimize_bpr_user(
                    self.lgcn_i, None, init_u, opt_pairs, seen_set, is_existing=is_existing
                )
                scores = u_opt @ self.lgcn_i.T
                note = "Online BPR optimization (25 steps) adapted your LightGCN user vector to your live ratings."
        elif effective_model == "bpr_mf":
            if is_existing and not extra_by_item:
                scores = self.bpr_u[u_idx] @ self.bpr_i.T + self.bpr_b
            else:
                if is_existing:
                    init_u = self.bpr_u[u_idx]
                    opt_pairs = [(i, r) for i, (r, _) in extra_by_item.items()]
                else:
                    w = np.clip(np.array(seq_ratings, dtype=np.float32) - 2.0, 0.2, 3.0)
                    init_u = (self.bpr_i[seq_items] * w[:, None]).sum(axis=0) / (w.sum() + 1e-8)
                    opt_pairs = hist_pairs
                u_opt = self._online_optimize_bpr_user(
                    self.bpr_i, self.bpr_b, init_u, opt_pairs, seen_set, is_existing=is_existing
                )
                scores = u_opt @ self.bpr_i.T + self.bpr_b
                note = "Online BPR optimization (25 steps) adapted your BPR-MF latent vector to your live ratings."
        elif effective_model == "ncf":
            if is_existing and not extra_by_item:
                with self._gpu_lock:
                    scores = self.ncf_model.score_users_batch([u_idx], self.device)[0]
            else:
                opt_pairs = [(i, r) for i, (r, _) in extra_by_item.items()] if is_existing else hist_pairs
                scores = self._online_optimize_ncf_user(
                    init_u_idx=u_idx if is_existing else None,
                    rated_pairs=opt_pairs,
                    seen_set=seen_set,
                )
                note = "Online BCE optimization (25 steps) tuned detached NeuMF (GMF+MLP) user embeddings live."
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        recs = self._format_top_k(scores, seen_set, top_k, effective_model, hist_pairs)
        result = {
            "mode": "personalized" if is_existing else "warm_start",
            "active_model": effective_model,
            "requested_model": model_name,
            "used_history_count": len(hist_tuples),
            "note": note,
            "recommendations": recs,
        }
        if cache_key is not None:
            with self._cache_lock:
                self._rec_cache[cache_key] = result
                if len(self._rec_cache) > self._rec_cache_max:
                    self._rec_cache.popitem(last=False)
        return result

    def recommend_compare(
        self,
        user_id: Optional[int] = None,
        extra_ratings: Optional[List[Tuple[int, float, int]]] = None,
        top_k: int = 6,
    ) -> dict:
        """Run all 6 models for the same user side-by-side for direct visual comparison."""
        results = {}
        for m_id in MODEL_ORDER:
            results[m_id] = self.recommend(
                model_name=m_id,
                user_id=user_id,
                extra_ratings=extra_ratings,
                top_k=top_k,
            )
        return {
            "models_order": MODEL_ORDER,
            "top_k": top_k,
            "results": results,
        }
