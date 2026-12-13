"""Lightweight SQLite store for persistent user session ratings & genre preferences."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Dict, List, Tuple


class SessionStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_ratings (
                    profile_key TEXT NOT NULL,
                    movie_id INTEGER NOT NULL,
                    rating REAL NOT NULL,
                    timestamp INTEGER NOT NULL,
                    PRIMARY KEY (profile_key, movie_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_prefs (
                    profile_key TEXT PRIMARY KEY,
                    display_name TEXT,
                    favorite_genres TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    def get_ratings(self, profile_key: str) -> List[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT movie_id, rating, timestamp FROM session_ratings WHERE profile_key = ? ORDER BY timestamp DESC",
                (profile_key,),
            ).fetchall()
        return [
            {"movie_id": int(r["movie_id"]), "rating": float(r["rating"]), "timestamp": int(r["timestamp"])}
            for r in rows
        ]

    def upsert_rating(self, profile_key: str, movie_id: int, rating: float, timestamp: int | None = None) -> List[dict]:
        ts = int(timestamp or time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_ratings (profile_key, movie_id, rating, timestamp)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(profile_key, movie_id) DO UPDATE SET
                    rating = excluded.rating,
                    timestamp = excluded.timestamp
                """,
                (profile_key, int(movie_id), float(rating), ts),
            )
            conn.commit()
        return self.get_ratings(profile_key)

    def delete_rating(self, profile_key: str, movie_id: int) -> List[dict]:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM session_ratings WHERE profile_key = ? AND movie_id = ?",
                (profile_key, int(movie_id)),
            )
            conn.commit()
        return self.get_ratings(profile_key)

    def clear_ratings(self, profile_key: str) -> List[dict]:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM session_ratings WHERE profile_key = ?", (profile_key,))
            conn.commit()
        return []

    def get_prefs(self, profile_key: str) -> Dict:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT display_name, favorite_genres FROM profile_prefs WHERE profile_key = ?",
                (profile_key,),
            ).fetchone()
        if not row:
            return {"display_name": None, "favorite_genres": []}
        genres = [g for g in (row["favorite_genres"] or "").split("|") if g]
        return {"display_name": row["display_name"], "favorite_genres": genres}

    def save_prefs(self, profile_key: str, display_name: str | None = None, favorite_genres: List[str] | None = None) -> Dict:
        existing = self.get_prefs(profile_key)
        name = display_name if display_name is not None else existing["display_name"]
        genres = favorite_genres if favorite_genres is not None else existing["favorite_genres"]
        genres_str = "|".join(genres)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO profile_prefs (profile_key, display_name, favorite_genres)
                VALUES (?, ?, ?)
                ON CONFLICT(profile_key) DO UPDATE SET
                    display_name = excluded.display_name,
                    favorite_genres = excluded.favorite_genres
                """,
                (profile_key, name, genres_str),
            )
            conn.commit()
        return {"display_name": name, "favorite_genres": genres}
