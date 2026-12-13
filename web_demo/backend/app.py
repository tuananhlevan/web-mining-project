"""FastAPI backend for CineLens AI — MovieLens 1M Multi-Model Recommender Web Demo."""

from __future__ import annotations

import os
import random
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import List, Optional

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BACKEND_DIR))
for p in (PROJECT_ROOT, BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from db import SessionStore
from src.inference import MODEL_ORDER, RecSysEngine

DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
SAVE_DIR = os.path.join(PROJECT_ROOT, "saved_models")
FRONTEND_DIST = os.path.join(PROJECT_ROOT, "web_demo", "frontend", "dist")
DB_PATH = os.path.join(BACKEND_DIR, "user_sessions.db")

engine: Optional[RecSysEngine] = None
session_store = SessionStore(DB_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    t0 = time.time()
    print(f"[Backend] Loading all 6 trained MovieLens 1M models from {SAVE_DIR}...")
    engine = RecSysEngine(DATA_ROOT, SAVE_DIR)
    print(f"[Backend] Ready in {time.time() - t0:.2f}s on device={engine.device}! SQLite DB: {DB_PATH}")
    yield


app = FastAPI(title="CineLens AI — MovieLens 1M Recommender Demo", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SessionRating(BaseModel):
    movie_id: int
    rating: float = Field(ge=0.5, le=5.0)
    timestamp: int = Field(default_factory=lambda: int(time.time()))


class ProfilePrefsRequest(BaseModel):
    display_name: Optional[str] = None
    favorite_genres: List[str] = Field(default_factory=list)


class RecommendationRequest(BaseModel):
    user_id: Optional[int] = None
    profile_key: Optional[str] = None
    model: str = "sasrec"
    cold_strategy: str = "popular"
    favorite_genres: List[str] = Field(default_factory=list)
    extra_ratings: List[SessionRating] = Field(default_factory=list)
    top_k: int = Field(default=24, ge=4, le=60)


class CompareRequest(BaseModel):
    user_id: Optional[int] = None
    profile_key: Optional[str] = None
    extra_ratings: List[SessionRating] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=3, le=12)


class HistoryRequest(BaseModel):
    user_id: Optional[int] = None
    profile_key: Optional[str] = None
    extra_ratings: List[SessionRating] = Field(default_factory=list)
    limit: int = Field(default=120, ge=1, le=500)


def _get_engine() -> RecSysEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine is still loading.")
    return engine


def _resolve_extra_ratings(profile_key: Optional[str], extra_ratings: List[SessionRating]):
    """Merge SQLite-persisted ratings (if profile_key provided) with any inline request ratings."""
    merged = {}
    if profile_key:
        for r in session_store.get_ratings(profile_key):
            merged[r["movie_id"]] = (r["movie_id"], r["rating"], r["timestamp"])
    for r in extra_ratings:
        merged[r.movie_id] = (r.movie_id, r.rating, r.timestamp)
    return list(merged.values())


@app.get("/api/health")
def health():
    eng = _get_engine()
    return {
        "status": "ok",
        "device": str(eng.device),
        "num_users": eng.num_users,
        "num_movies": eng.num_items,
        "models_loaded": MODEL_ORDER,
    }


@app.get("/api/meta")
def get_meta():
    eng = _get_engine()
    splits_raw = eng.benchmark.get("splits", {})
    prod_split = eng.benchmark.get("production_checkpoint_split", "temporal")
    bench_models = eng.benchmark.get("models", {})

    # Build normalized per-split benchmark map for UI switcher & Benchmark Modal
    benchmark_splits = {}
    split_order = [
        ("random", "Random 80/20", "Random Per-User 80/20 split (800k train / 200k test, full-catalog)"),
        ("loo", "Leave-One-Out", "Temporal Next-Item Leave-One-Out (994k train / 6,040 test, full-catalog)"),
        ("temporal", "Temporal 80/20", "Chronological Per-User 80/20 split (earliest 80% train / latest 20% test)"),
    ]
    for sp_key, short_label, sp_desc in split_order:
        sp_obj = splits_raw.get(sp_key)
        if not sp_obj and sp_key == "temporal" and bench_models:
            sp_obj = {
                "split": eng.benchmark.get("split", "Temporal Per-User 80/20"),
                "num_train": eng.benchmark.get("num_train", 800193),
                "num_test": eng.benchmark.get("num_test", 200016),
                "models": bench_models,
            }
        if sp_obj:
            sp_models = {}
            for m_key in MODEL_ORDER:
                m_info = sp_obj.get("models", {}).get(m_key, {})
                if m_info:
                    sp_models[m_key] = {
                        "metrics": m_info.get("metrics", {}),
                        "train_seconds": m_info.get("train_seconds"),
                    }
            benchmark_splits[sp_key] = {
                "id": sp_key,
                "label": short_label,
                "full_label": sp_obj.get("split", short_label),
                "description": sp_desc,
                "num_train": sp_obj.get("num_train"),
                "num_test": sp_obj.get("num_test"),
                "models": sp_models,
            }

    models_info = []
    for key in MODEL_ORDER:
        info = bench_models.get(key) or splits_raw.get(prod_split, {}).get("models", {}).get(key, {})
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

    return {
        "dataset": {
            "name": "MovieLens 1M",
            "num_users": eng.num_users,
            "num_movies": eng.num_items,
            "num_train": splits_raw.get(prod_split, {}).get("num_train", eng.benchmark.get("num_train", 800193)),
            "num_test": splits_raw.get(prod_split, {}).get("num_test", eng.benchmark.get("num_test", 200016)),
            "split": splits_raw.get(prod_split, {}).get("split", eng.benchmark.get("split", "Temporal Per-User 80/20")),
            "production_checkpoint_split": prod_split,
        },
        "genres": eng.all_genres,
        "models": models_info,
        "benchmark_splits": benchmark_splits,
        "featured_users": eng.get_featured_users(),
        "onboarding_movies": eng.get_onboarding_movies(),
    }


@app.get("/api/users/random")
def get_random_user():
    eng = _get_engine()
    candidates = [u for u in eng.users_list if 35 <= u["num_ratings"] <= 400]
    chosen = random.choice(candidates or eng.users_list)
    return chosen


@app.get("/api/users/{user_id}")
def get_user(user_id: int):
    eng = _get_engine()
    user = eng.users_by_id.get(user_id)
    if not user:
        raise HTTPException(status_code=404, detail=f"User ID {user_id} not found (valid range: 1..6040).")
    return user


# --- Persistent SQLite Profile Endpoints ---

@app.get("/api/profiles/{profile_key}")
def get_profile_state(profile_key: str):
    return {
        "profile_key": profile_key,
        "ratings": session_store.get_ratings(profile_key),
        "prefs": session_store.get_prefs(profile_key),
    }


@app.post("/api/profiles/{profile_key}/ratings")
def upsert_profile_rating(profile_key: str, item: SessionRating):
    eng = _get_engine()
    if item.movie_id not in eng.movies_by_id:
        raise HTTPException(status_code=404, detail=f"Movie ID {item.movie_id} not found.")
    ratings = session_store.upsert_rating(profile_key, item.movie_id, item.rating, item.timestamp)
    return {"profile_key": profile_key, "ratings": ratings}


@app.delete("/api/profiles/{profile_key}/ratings/{movie_id}")
def delete_profile_rating(profile_key: str, movie_id: int):
    ratings = session_store.delete_rating(profile_key, movie_id)
    return {"profile_key": profile_key, "ratings": ratings}


@app.delete("/api/profiles/{profile_key}/ratings")
def clear_profile_ratings(profile_key: str):
    session_store.clear_ratings(profile_key)
    return {"profile_key": profile_key, "ratings": []}


@app.put("/api/profiles/{profile_key}/prefs")
def save_profile_prefs(profile_key: str, req: ProfilePrefsRequest):
    prefs = session_store.save_prefs(profile_key, req.display_name, req.favorite_genres)
    return {"profile_key": profile_key, "prefs": prefs}


# --- Recommendations & Compare ---

@app.post("/api/recommendations")
def post_recommendations(req: RecommendationRequest):
    eng = _get_engine()
    if req.user_id is not None and req.user_id not in eng.user2idx:
        raise HTTPException(status_code=404, detail=f"User ID {req.user_id} not found.")
    extra = _resolve_extra_ratings(req.profile_key, req.extra_ratings)
    try:
        result = eng.recommend(
            model_name=req.model,
            user_id=req.user_id,
            extra_ratings=extra,
            cold_strategy=req.cold_strategy,
            favorite_genres=req.favorite_genres,
            top_k=req.top_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


@app.post("/api/recommendations/compare")
def post_recommendations_compare(req: CompareRequest):
    eng = _get_engine()
    if req.user_id is not None and req.user_id not in eng.user2idx:
        raise HTTPException(status_code=404, detail=f"User ID {req.user_id} not found.")
    extra = _resolve_extra_ratings(req.profile_key, req.extra_ratings)
    if req.user_id is None and len(extra) == 0:
        raise HTTPException(
            status_code=400,
            detail="Rate at least 1 movie to unlock side-by-side comparison across all 6 AI models.",
        )
    return eng.recommend_compare(user_id=req.user_id, extra_ratings=extra, top_k=req.top_k)


@app.post("/api/history")
def post_history(req: HistoryRequest):
    eng = _get_engine()
    if req.user_id is not None and req.user_id not in eng.user2idx:
        raise HTTPException(status_code=404, detail=f"User ID {req.user_id} not found.")
    extra = _resolve_extra_ratings(req.profile_key, req.extra_ratings)
    full_hist = eng.get_user_history_enriched(user_id=req.user_id, extra_ratings=extra)

    genre_counter: Counter = Counter()
    rating_dist = {str(k): 0 for k in range(1, 6)}
    total_rating = 0.0
    session_count = 0
    for entry in full_hist:
        r = entry["rating"]
        total_rating += r
        if entry["is_session_added"]:
            session_count += 1
        bucket = str(int(min(5, max(1, round(r)))))
        rating_dist[bucket] += 1
        for g in entry["movie"]["genres"]:
            genre_counter[g] += 1

    top_genres = [{"genre": g, "count": c} for g, c in genre_counter.most_common(8)]
    return {
        "total_count": len(full_hist),
        "session_added_count": session_count,
        "avg_rating": round(total_rating / len(full_hist), 2) if full_hist else 0.0,
        "rating_distribution": rating_dist,
        "top_genres": top_genres,
        "items": full_hist[: req.limit],
    }


@app.get("/api/movies")
def list_movies(
    q: str = Query(default="", max_length=120),
    genre: str = Query(default=""),
    sort: str = Query(default="popular"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=30, ge=6, le=60),
):
    eng = _get_engine()
    items = eng.movies_list

    if genre and genre.lower() != "all":
        items = [m for m in items if genre in m["genres"]]

    query = q.strip().lower()
    if query:
        items = [
            m
            for m in items
            if query in m["title"].lower()
            or query in m.get("directors", "").lower()
            or query in m.get("actors", "").lower()
            or (m.get("year") and query in str(m["year"]))
        ]

    if sort == "top_rated":
        items = sorted(items, key=lambda m: (m["rating_count"] >= 50, m["bayesian_score"], m["rating_count"]), reverse=True)
    elif sort == "year_desc":
        items = sorted(items, key=lambda m: (m.get("year") or 0, m["rating_count"]), reverse=True)
    elif sort == "year_asc":
        items = sorted(items, key=lambda m: (m.get("year") or 9999, -m["rating_count"]))
    elif sort == "title":
        items = sorted(items, key=lambda m: m["title"].lower())
    else:
        items = sorted(items, key=lambda m: (m["rating_count"], m["bayesian_score"]), reverse=True)

    total = len(items)
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items[start:end],
    }


@app.get("/api/movies/{movie_id}")
def get_movie_detail(movie_id: int):
    eng = _get_engine()
    movie = eng.movies_by_id.get(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie ID {movie_id} not found.")

    i_idx = movie["item_idx"]
    sims = eng.memory_model.similarity_matrix[i_idx].copy()
    sims[i_idx] = -1.0
    top_sim_idx = sims.argsort()[::-1][:6]
    similar_movies = [
        {"movie": eng.movies_list[int(j)], "similarity": round(float(sims[int(j)]), 3)}
        for j in top_sim_idx
        if sims[int(j)] > 0
    ]
    return {"movie": movie, "similar_movies": similar_movies}


# Mount built React frontend if present
if os.path.isdir(os.path.join(FRONTEND_DIST, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    index_file = os.path.join(FRONTEND_DIST, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {
        "message": "CineLens AI API is running. Build frontend with `cd web_demo/frontend && npm run build` to serve UI."
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False, app_dir=BACKEND_DIR)
