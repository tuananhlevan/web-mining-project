/**
 * Dual-mode API adapter:
 *  - Static / Cloudflare Workers mode (`VITE_STATIC_MODE=true`): 100% client-side 6-model browser engine + localStorage persistence!
 *  - Server mode (default): talks to FastAPI backend (`/api/...`) backed by RTX 5060 Ti CUDA + SQLite!
 */

import { browserEngine } from './engine/browserEngine'

export const IS_STATIC_MODE = import.meta.env.VITE_STATIC_MODE === 'true'

const PROFILE_STORE_PREFIX = 'cinelens_profile_store_v1:'

function readLocalProfile(profileKey) {
  try {
    const raw = localStorage.getItem(PROFILE_STORE_PREFIX + profileKey)
    if (raw) return JSON.parse(raw)
  } catch {}
  return { ratings: [], prefs: { display_name: null, favorite_genres: [] } }
}

function writeLocalProfile(profileKey, state) {
  try {
    localStorage.setItem(PROFILE_STORE_PREFIX + profileKey, JSON.stringify(state))
  } catch {}
}

export const api = {
  async getMeta() {
    if (IS_STATIC_MODE) {
      await browserEngine.ensureInit()
      return browserEngine.getMeta()
    }
    const r = await fetch('/api/meta')
    return r.json()
  },

  async getUser(userId) {
    if (IS_STATIC_MODE) {
      await browserEngine.ensureInit()
      const u = browserEngine.getUser(userId)
      if (!u) throw new Error(`User ID ${userId} not found (valid range: 1..6040).`)
      return u
    }
    const r = await fetch(`/api/users/${userId}`)
    if (!r.ok) {
      const err = await r.json().catch(() => ({}))
      throw new Error(err.detail || 'User ID not found.')
    }
    return r.json()
  },

  async getRandomUser() {
    if (IS_STATIC_MODE) {
      await browserEngine.ensureInit()
      return browserEngine.getRandomUser()
    }
    const r = await fetch('/api/users/random')
    if (!r.ok) throw new Error('Failed to load random user.')
    return r.json()
  },

  async getProfile(profileKey) {
    if (IS_STATIC_MODE) {
      const st = readLocalProfile(profileKey)
      return { profile_key: profileKey, ratings: st.ratings || [], prefs: st.prefs || {} }
    }
    const r = await fetch(`/api/profiles/${profileKey}`)
    return r.ok ? r.json() : { profile_key: profileKey, ratings: [], prefs: {} }
  },

  async saveProfilePrefs(profileKey, { displayName, favoriteGenres }) {
    if (IS_STATIC_MODE) {
      const st = readLocalProfile(profileKey)
      st.prefs = { display_name: displayName ?? st.prefs?.display_name ?? null, favorite_genres: favoriteGenres || [] }
      writeLocalProfile(profileKey, st)
      return { profile_key: profileKey, prefs: st.prefs }
    }
    const r = await fetch(`/api/profiles/${profileKey}/prefs`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ display_name: displayName, favorite_genres: favoriteGenres }),
    })
    return r.json()
  },

  async upsertProfileRating(profileKey, { movieId, rating, timestamp }) {
    if (IS_STATIC_MODE) {
      const st = readLocalProfile(profileKey)
      const filtered = (st.ratings || []).filter((x) => x.movie_id !== movieId)
      st.ratings = [{ movie_id: movieId, rating, timestamp }, ...filtered]
      writeLocalProfile(profileKey, st)
      return { profile_key: profileKey, ratings: st.ratings }
    }
    const r = await fetch(`/api/profiles/${profileKey}/ratings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ movie_id: movieId, rating, timestamp }),
    })
    return r.json()
  },

  async deleteProfileRating(profileKey, movieId) {
    if (IS_STATIC_MODE) {
      const st = readLocalProfile(profileKey)
      st.ratings = (st.ratings || []).filter((x) => x.movie_id !== movieId)
      writeLocalProfile(profileKey, st)
      return { profile_key: profileKey, ratings: st.ratings }
    }
    const r = await fetch(`/api/profiles/${profileKey}/ratings/${movieId}`, { method: 'DELETE' })
    return r.json()
  },

  async clearProfileRatings(profileKey) {
    if (IS_STATIC_MODE) {
      const st = readLocalProfile(profileKey)
      st.ratings = []
      writeLocalProfile(profileKey, st)
      return { profile_key: profileKey, ratings: [] }
    }
    const r = await fetch(`/api/profiles/${profileKey}/ratings`, { method: 'DELETE' })
    return r.json()
  },

  async getRecommendations({ userId, profileKey, model, coldStrategy, favoriteGenres, extraRatings, topK = 24 }) {
    if (IS_STATIC_MODE) {
      return browserEngine.recommend({
        userId,
        model,
        coldStrategy,
        favoriteGenres,
        extraRatings,
        topK,
      })
    }
    const r = await fetch('/api/recommendations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: userId,
        profile_key: profileKey,
        model,
        cold_strategy: coldStrategy,
        favorite_genres: favoriteGenres || [],
        extra_ratings: extraRatings || [],
        top_k: topK,
      }),
    })
    return r.json()
  },

  async getCompare({ userId, profileKey, extraRatings, topK = 6 }) {
    if (IS_STATIC_MODE) {
      return browserEngine.recommendCompare({ userId, extraRatings, topK })
    }
    const r = await fetch('/api/recommendations/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: userId,
        profile_key: profileKey,
        extra_ratings: extraRatings || [],
        top_k: topK,
      }),
    })
    return r.ok ? r.json() : null
  },

  async getHistory({ userId, profileKey, extraRatings, limit = 120 }) {
    if (IS_STATIC_MODE) {
      await browserEngine.ensureInit()
      return browserEngine.getHistory(userId, extraRatings, limit)
    }
    const r = await fetch('/api/history', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: userId,
        profile_key: profileKey,
        extra_ratings: extraRatings || [],
        limit,
      }),
    })
    return r.json()
  },

  async listMovies({ q = '', genre = '', sort = 'popular', page = 1, pageSize = 30 }) {
    if (IS_STATIC_MODE) {
      await browserEngine.ensureInit()
      return browserEngine.listMovies({ q, genre, sort, page, pageSize })
    }
    const params = new URLSearchParams({
      q,
      genre,
      sort,
      page: String(page),
      page_size: String(pageSize),
    })
    const r = await fetch(`/api/movies?${params.toString()}`)
    return r.json()
  },

  async getMovieDetail(movieId) {
    if (IS_STATIC_MODE) {
      await browserEngine.ensureInit()
      return browserEngine.getMovieDetail(movieId)
    }
    const r = await fetch(`/api/movies/${movieId}`)
    return r.json()
  },
}
