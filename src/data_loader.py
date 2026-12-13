"""Unified MovieLens 1M data loader, splits, and enriched metadata builder."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple
from urllib.parse import quote

import numpy as np
from scipy.sparse import csr_matrix

AGE_MAP = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+",
}

OCCUPATION_MAP = {
    0: "Other / Not specified",
    1: "Academic / Educator",
    2: "Artist",
    3: "Clerical / Admin",
    4: "College / Grad Student",
    5: "Customer Service",
    6: "Doctor / Health Care",
    7: "Executive / Managerial",
    8: "Farmer",
    9: "Homemaker",
    10: "K-12 Student",
    11: "Lawyer",
    12: "Programmer",
    13: "Retired",
    14: "Sales / Marketing",
    15: "Scientist",
    16: "Self-Employed",
    17: "Technician / Engineer",
    18: "Tradesman / Craftsman",
    19: "Unemployed",
    20: "Writer",
}

MM_POSTER_BASE = "https://raw.githubusercontent.com/wlzhang2020/MM-ML-1M/main/posters/"


@dataclass
class ML1MDataset:
    num_users: int
    num_items: int
    user2idx: Dict[int, int]
    idx2user: List[int]
    movie2idx: Dict[int, int]
    idx2movie: List[int]
    movies: Dict[int, dict]  # keyed by raw movie_id
    users: Dict[int, dict]   # keyed by raw user_id
    # Chronological interactions per user_idx: list of (item_idx, rating, timestamp)
    user_histories: Dict[int, List[Tuple[int, float, int]]]
    train_interactions: np.ndarray  # shape (N_train, 4): [u_idx, i_idx, rating, timestamp]
    test_interactions: np.ndarray   # shape (N_test, 4): [u_idx, i_idx, rating, timestamp]
    train_user_pos: Dict[int, set]
    test_user_pos: Dict[int, set]
    # All unique genre combo IDs (1-based for SASRec)
    movie_idx_to_genre_combo: Dict[int, int]
    num_genre_combos: int
    all_genres: List[str]


def _extract_year(title: str) -> int | None:
    match = re.search(r"\((\d{4})\)\s*$", title.strip())
    return int(match.group(1)) if match else None


def _clean_title(title: str) -> str:
    clean = re.sub(r"\s*\(\d{4}\)\s*$", "", title.strip())
    # Move trailing ", The" / ", A" / ", An" back to front for natural display & search
    for article in (", The", ", A", ", An"):
        if clean.endswith(article):
            prefix = article[2:]
            clean = f"{prefix} {clean[:-len(article)]}"
            break
    return clean


def _normalize_amazon_poster(url: str) -> str:
    url = url.strip()
    if not url:
        return ""
    # Replace "..jpg" with clean sized variant for fast loading
    if url.endswith("..jpg"):
        return url[:-5] + "._V1_SX360.jpg"
    return url


def load_ml1m_dataset(
    data_root: str,
    test_ratio: float = 0.2,
    split_type: str = "temporal",
    seed: int = 42,
) -> ML1MDataset:
    """
    Load MovieLens 1M raw files + enriched posters/links and split per-user using:
      - 'temporal': chronological per-user 80/20 (earliest 80% train, latest 20% test)
      - 'random': per-user random 80/20 split (matching classic RecSys benchmarks)
      - 'loo': temporal leave-one-out (hist[:-1] train, hist[-1] test)
    """
    if split_type not in ("temporal", "random", "loo"):
        raise ValueError(f"Unsupported split_type: {split_type}. Choose from 'temporal', 'random', 'loo'.")
    ml1m_dir = os.path.join(data_root, "ml-1m")
    meta_dir = os.path.join(data_root, "metadata")

    # 1. Load raw movies.dat
    movies_raw: Dict[int, dict] = {}
    all_genres_set = set()
    with open(os.path.join(ml1m_dir, "movies.dat"), encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\n").split("::")
            if len(parts) < 3:
                continue
            mid = int(parts[0])
            raw_title = parts[1].strip()
            genres = [g.strip() for g in parts[2].split("|") if g.strip()]
            all_genres_set.update(genres)
            movies_raw[mid] = {
                "movie_id": mid,
                "raw_title": raw_title,
                "title": _clean_title(raw_title),
                "year": _extract_year(raw_title),
                "genres": genres,
                "genres_str": parts[2].strip(),
            }

    idx2movie = sorted(movies_raw.keys())
    movie2idx = {mid: i for i, mid in enumerate(idx2movie)}
    num_items = len(idx2movie)

    # 2. Load external metadata (IMDb/TMDb links, posters, MM-ML-1M rich details)
    links_path = os.path.join(meta_dir, "links_artificial.csv")
    if os.path.exists(links_path):
        with open(links_path, encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                mid = int(row["movie_id"])
                if mid in movies_raw:
                    imdb_raw = str(row.get("imdbId", "")).strip()
                    tmdb_raw = str(row.get("tmdbId", "")).strip()
                    imdb_id = f"tt{imdb_raw.zfill(7)}" if imdb_raw.isdigit() else ""
                    tmdb_id = int(float(tmdb_raw)) if tmdb_raw.replace(".", "", 1).isdigit() else None
                    movies_raw[mid]["imdb_id"] = imdb_id
                    movies_raw[mid]["tmdb_id"] = tmdb_id
                    movies_raw[mid]["imdb_url"] = f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else ""
                    movies_raw[mid]["tmdb_url"] = f"https://www.themoviedb.org/movie/{tmdb_id}" if tmdb_id else ""

    posters_path = os.path.join(meta_dir, "movie_posters.csv")
    amazon_posters: Dict[int, str] = {}
    if os.path.exists(posters_path):
        with open(posters_path, encoding="utf-8", errors="replace") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0].strip().isdigit():
                    amazon_posters[int(row[0].strip())] = _normalize_amazon_poster(row[1])

    details_path = os.path.join(meta_dir, "movies_details_clean.csv")
    if os.path.exists(details_path):
        with open(details_path, encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                id_str = (row.get("Id") or "").strip()
                if not id_str.isdigit():
                    continue
                mid = int(id_str)
                if mid not in movies_raw:
                    continue
                poster_file = (row.get("Poster Path") or "").strip()
                mm_poster_url = f"{MM_POSTER_BASE}{quote(poster_file)}" if poster_file else ""
                movies_raw[mid]["overview"] = (row.get("Overview") or "").strip()
                movies_raw[mid]["directors"] = (row.get("Directors") or "").strip()
                actors_raw = (row.get("Actors") or "").strip()
                # Keep top 6 billed actors for clean display
                movies_raw[mid]["actors"] = ", ".join(a.strip() for a in actors_raw.split(",")[:6] if a.strip())
                movies_raw[mid]["release_date"] = (row.get("Release Date") or "").strip()
                try:
                    movies_raw[mid]["tmdb_rating"] = round(float(row.get("Rating") or 0), 2)
                except ValueError:
                    movies_raw[mid]["tmdb_rating"] = None
                movies_raw[mid]["mm_poster_url"] = mm_poster_url

    # Finalize poster URLs + real external watch/movie links
    # Prefer IMDb/Amazon CDN (exact imdbId match, fast global CDN), fallback to MM-ML-1M GitHub poster
    for mid, m in movies_raw.items():
        mm_url = m.pop("mm_poster_url", "")
        amz_url = amazon_posters.get(mid, "")
        m["poster_url"] = amz_url or mm_url or ""
        m["poster_fallback_url"] = mm_url if (amz_url and mm_url and amz_url != mm_url) else ""
        query_title = quote(f"{m['title']} {m['year'] or ''}".strip())
        m.setdefault("imdb_id", "")
        m.setdefault("tmdb_id", None)
        m.setdefault("imdb_url", f"https://www.imdb.com/find/?q={query_title}")
        m.setdefault("tmdb_url", f"https://www.themoviedb.org/search?query={query_title}")
        m["justwatch_url"] = f"https://www.justwatch.com/us/search?q={quote(m['title'])}"
        m["trailer_url"] = f"https://www.youtube.com/results?search_query={quote(m['title'] + ' ' + str(m['year'] or '') + ' official trailer')}"
        # Primary redirect URL when clicking "Watch / Open Real Movie": TMDb or IMDb or JustWatch
        m["watch_url"] = m["imdb_url"] if m["imdb_id"] else m["justwatch_url"]
        m.setdefault("overview", "")
        m.setdefault("directors", "")
        m.setdefault("actors", "")
        m.setdefault("release_date", str(m["year"] or ""))
        m.setdefault("tmdb_rating", None)

    # 3. Load users.dat
    users_raw: Dict[int, dict] = {}
    with open(os.path.join(ml1m_dir, "users.dat"), encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\n").split("::")
            if len(parts) < 5:
                continue
            uid = int(parts[0])
            gender = parts[1].strip()
            age_code = int(parts[2])
            occ_code = int(parts[3])
            users_raw[uid] = {
                "user_id": uid,
                "gender": "Female" if gender == "F" else "Male",
                "gender_code": gender,
                "age_group": AGE_MAP.get(age_code, str(age_code)),
                "occupation": OCCUPATION_MAP.get(occ_code, "Other"),
                "zip_code": parts[4].strip(),
            }

    idx2user = sorted(users_raw.keys())
    user2idx = {uid: i for i, uid in enumerate(idx2user)}
    num_users = len(idx2user)

    # 4. Load ratings.dat and compute per-movie aggregate statistics
    user_histories: Dict[int, List[Tuple[int, float, int]]] = defaultdict(list)
    movie_rating_sum = np.zeros(num_items, dtype=np.float64)
    movie_rating_cnt = np.zeros(num_items, dtype=np.int64)

    with open(os.path.join(ml1m_dir, "ratings.dat"), encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\n").split("::")
            if len(parts) < 4:
                continue
            uid = int(parts[0])
            mid = int(parts[1])
            rating = float(parts[2])
            ts = int(parts[3])
            u_idx = user2idx[uid]
            i_idx = movie2idx[mid]
            user_histories[u_idx].append((i_idx, rating, ts))
            movie_rating_sum[i_idx] += rating
            movie_rating_cnt[i_idx] += 1

    global_mean = float(movie_rating_sum.sum() / max(1, movie_rating_cnt.sum()))
    # Bayesian average rating with prior strength m=50
    bayesian_m = 50.0
    for i_idx, mid in enumerate(idx2movie):
        cnt = int(movie_rating_cnt[i_idx])
        avg = float(movie_rating_sum[i_idx] / cnt) if cnt > 0 else 0.0
        bayes = float((movie_rating_sum[i_idx] + bayesian_m * global_mean) / (cnt + bayesian_m))
        movies_raw[mid]["item_idx"] = i_idx
        movies_raw[mid]["avg_rating"] = round(avg, 2)
        movies_raw[mid]["rating_count"] = cnt
        movies_raw[mid]["bayesian_score"] = round(bayes, 4)

    # Sort each user's history chronologically (by timestamp, then item_idx for determinism)
    train_rows = []
    test_rows = []
    train_user_pos: Dict[int, set] = {}
    test_user_pos: Dict[int, set] = {}
    rng = np.random.default_rng(seed)

    for u_idx in range(num_users):
        hist = user_histories[u_idx]
        hist.sort(key=lambda x: (x[2], x[0]))
        user_histories[u_idx] = hist

        n_total = len(hist)
        if split_type == "loo":
            tr_slice = hist[:-1]
            te_slice = hist[-1:]
        elif split_type == "random":
            n_test = max(1, int(round(n_total * test_ratio)))
            perm = rng.permutation(n_total)
            test_idx_set = set(int(p) for p in perm[:n_test])
            tr_slice = [hist[k] for k in range(n_total) if k not in test_idx_set]
            te_slice = [hist[k] for k in range(n_total) if k in test_idx_set]
        else:  # temporal
            n_test = max(1, int(round(n_total * test_ratio)))
            split_at = n_total - n_test
            tr_slice = hist[:split_at]
            te_slice = hist[split_at:]

        train_user_pos[u_idx] = {item_idx for item_idx, _, _ in tr_slice}
        test_user_pos[u_idx] = {item_idx for item_idx, _, _ in te_slice}

        for item_idx, rating, ts in tr_slice:
            train_rows.append((u_idx, item_idx, rating, ts))
        for item_idx, rating, ts in te_slice:
            test_rows.append((u_idx, item_idx, rating, ts))

        uid = idx2user[u_idx]
        users_raw[uid]["user_idx"] = u_idx
        users_raw[uid]["num_ratings"] = n_total
        users_raw[uid]["avg_rating"] = round(float(np.mean([r for _, r, _ in hist])), 2) if hist else 0.0
        # Top 3 favorite genres for user profile card
        genre_counts: Dict[str, int] = defaultdict(int)
        for item_idx, rating, _ in hist:
            if rating >= 4.0:
                for g in movies_raw[idx2movie[item_idx]]["genres"]:
                    genre_counts[g] += 1
        if not genre_counts:
            for item_idx, _, _ in hist:
                for g in movies_raw[idx2movie[item_idx]]["genres"]:
                    genre_counts[g] += 1
        top_genres = [g for g, _ in sorted(genre_counts.items(), key=lambda x: -x[1])[:3]]
        users_raw[uid]["top_genres"] = top_genres

    train_interactions = np.array(train_rows, dtype=np.float64)
    test_interactions = np.array(test_rows, dtype=np.float64)

    # Genre combination mapping for SASRec (1-based; 0 = padding)
    unique_combos = sorted({m["genres_str"] for m in movies_raw.values()})
    combo2id = {c: idx + 1 for idx, c in enumerate(unique_combos)}
    movie_idx_to_genre_combo = {
        movie2idx[mid]: combo2id[m["genres_str"]] for mid, m in movies_raw.items()
    }

    return ML1MDataset(
        num_users=num_users,
        num_items=num_items,
        user2idx=user2idx,
        idx2user=idx2user,
        movie2idx=movie2idx,
        idx2movie=idx2movie,
        movies=movies_raw,
        users=users_raw,
        user_histories=dict(user_histories),
        train_interactions=train_interactions,
        test_interactions=test_interactions,
        train_user_pos=train_user_pos,
        test_user_pos=test_user_pos,
        movie_idx_to_genre_combo=movie_idx_to_genre_combo,
        num_genre_combos=len(unique_combos),
        all_genres=sorted(all_genres_set),
    )


def build_rating_csr(interactions: np.ndarray, num_users: int, num_items: int) -> csr_matrix:
    rows = interactions[:, 0].astype(np.int32)
    cols = interactions[:, 1].astype(np.int32)
    vals = interactions[:, 2].astype(np.float32)
    return csr_matrix((vals, (rows, cols)), shape=(num_users, num_items), dtype=np.float32)


def save_canonical_metadata(dataset: ML1MDataset, out_dir: str) -> None:
    """Persist canonical ID mappings and enriched movie/user metadata for fast backend startup."""
    os.makedirs(out_dir, exist_ok=True)
    mappings = {
        "num_users": dataset.num_users,
        "num_items": dataset.num_items,
        "idx2user": dataset.idx2user,
        "idx2movie": dataset.idx2movie,
        "movie_idx_to_genre_combo": {str(k): v for k, v in dataset.movie_idx_to_genre_combo.items()},
        "num_genre_combos": dataset.num_genre_combos,
        "all_genres": dataset.all_genres,
    }
    with open(os.path.join(out_dir, "id_mappings.json"), "w", encoding="utf-8") as f:
        json.dump(mappings, f)

    enriched_movies = [dataset.movies[mid] for mid in dataset.idx2movie]
    with open(os.path.join(out_dir, "movies_enriched.json"), "w", encoding="utf-8") as f:
        json.dump(enriched_movies, f)

    enriched_users = [dataset.users[uid] for uid in dataset.idx2user]
    with open(os.path.join(out_dir, "users_enriched.json"), "w", encoding="utf-8") as f:
        json.dump(enriched_users, f)
