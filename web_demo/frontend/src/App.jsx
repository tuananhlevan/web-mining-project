import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Award,
  BarChart3,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Columns3,
  Compass,
  Dices,
  Film,
  Flame,
  Gem,
  Info,
  LayoutGrid,
  LogOut,
  RotateCcw,
  Search,
  Shuffle,
  Sparkles,
  Star,
} from 'lucide-react'
import { api, IS_STATIC_MODE } from './api'
import BenchmarkModal from './components/BenchmarkModal'
import CompareView from './components/CompareView'
import MovieCard from './components/MovieCard'
import MovieModal from './components/MovieModal'
import MoviePoster from './components/MoviePoster'
import SignInView from './components/SignInView'
import SkeletonGrid from './components/SkeletonGrid'
import ToastStack from './components/ToastStack'

const STORAGE_KEY = 'cinelens_session_v2'

function makeProfileKey(session) {
  if (!session) return null
  if (session.type === 'existing') return `existing_${session.user.user_id}`
  const slug = (session.name || 'guest')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_|_$/g, '') || 'guest'
  return `new_${slug}`
}

export default function App() {
  const [meta, setMeta] = useState(null)
  const [session, setSession] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY)
      return saved ? JSON.parse(saved) : null
    } catch {
      return null
    }
  })

  const [activeTab, setActiveTab] = useState('suggestions') // suggestions | history | all
  const [viewMode, setViewMode] = useState('single') // single | compare
  const [selectedModel, setSelectedModel] = useState('sasrec')
  const [benchmarkSplit, setBenchmarkSplit] = useState('random') // random | loo | temporal
  const [showBenchmarks, setShowBenchmarks] = useState(false)
  const [coldStrategy, setColdStrategy] = useState('popular')
  const [selectedMovie, setSelectedMovie] = useState(null)

  // Recommendations & Compare state
  const [recsData, setRecsData] = useState(null)
  const [recsLoading, setRecsLoading] = useState(false)
  const [compareData, setCompareData] = useState(null)
  const [compareLoading, setCompareLoading] = useState(false)

  // History state
  const [historyData, setHistoryData] = useState(null)
  const [historyLoading, setHistoryLoading] = useState(false)

  // All Movies catalog state
  const [catalogData, setCatalogData] = useState(null)
  const [catalogLoading, setCatalogLoading] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [debouncedQuery, setDebouncedQuery] = useState('')
  const [genreFilter, setGenreFilter] = useState('All')
  const [sortBy, setSortBy] = useState('popular')
  const [page, setPage] = useState(1)

  // Toast notifications
  const [toasts, setToasts] = useState([])
  const toastIdRef = useRef(1)
  const searchInputRef = useRef(null)

  const pushToast = useCallback((message, tone = 'info', duration = 3400) => {
    const id = toastIdRef.current++
    setToasts((prev) => [...prev.slice(-3), { id, message, tone, duration }])
  }, [])

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  const profileKey = useMemo(() => makeProfileKey(session), [session])

  // Keyboard shortcut: `/` focuses search in All Movies tab
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === '/' && !selectedMovie && document.activeElement?.tagName !== 'INPUT') {
        e.preventDefault()
        setActiveTab('all')
        setTimeout(() => searchInputRef.current?.focus(), 60)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selectedMovie])

  // Persist session to localStorage
  useEffect(() => {
    try {
      if (session) localStorage.setItem(STORAGE_KEY, JSON.stringify(session))
      else localStorage.removeItem(STORAGE_KEY)
    } catch {}
  }, [session])

  // Load metadata once
  useEffect(() => {
    api
      .getMeta()
      .then((d) => setMeta(d))
      .catch(() => {})
  }, [])

  // Debounce catalog search
  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedQuery(searchQuery)
      setPage(1)
    }, 240)
    return () => clearTimeout(t)
  }, [searchQuery])

  const extraRatings = session?.extraRatings || []
  const isExistingUser = session?.type === 'existing'
  const hasAnyHistory = isExistingUser || extraRatings.length > 0
  const totalLiveHistoryCount = (isExistingUser ? session.user.num_ratings : 0) + extraRatings.length

  // Fetch Single-Model Recommendations
  const fetchRecommendations = useCallback(async () => {
    if (!session || viewMode !== 'single') return
    setRecsLoading(true)
    try {
      const modelToUse = hasAnyHistory ? selectedModel : 'cold_start'
      const data = await api.getRecommendations({
        userId: isExistingUser ? session.user.user_id : null,
        profileKey,
        model: modelToUse,
        coldStrategy,
        favoriteGenres: session.favoriteGenres || [],
        extraRatings,
        topK: 24,
      })
      setRecsData(data)
    } catch {
      setRecsData(null)
    } finally {
      setRecsLoading(false)
    }
  }, [session, viewMode, hasAnyHistory, isExistingUser, profileKey, extraRatings, selectedModel, coldStrategy])

  useEffect(() => {
    fetchRecommendations()
  }, [fetchRecommendations])

  // Fetch Compare All 6 Models
  const fetchCompare = useCallback(async () => {
    if (!session || viewMode !== 'compare' || !hasAnyHistory) return
    setCompareLoading(true)
    try {
      const data = await api.getCompare({
        userId: isExistingUser ? session.user.user_id : null,
        profileKey,
        extraRatings,
        topK: 6,
      })
      if (data) setCompareData(data)
    } catch {
      setCompareData(null)
    } finally {
      setCompareLoading(false)
    }
  }, [session, viewMode, hasAnyHistory, isExistingUser, profileKey, extraRatings])

  useEffect(() => {
    fetchCompare()
  }, [fetchCompare])

  // Fetch History
  const fetchHistory = useCallback(async () => {
    if (!session) return
    setHistoryLoading(true)
    try {
      const data = await api.getHistory({
        userId: isExistingUser ? session.user.user_id : null,
        profileKey,
        extraRatings,
        limit: 120,
      })
      setHistoryData(data)
    } catch {
      setHistoryData(null)
    } finally {
      setHistoryLoading(false)
    }
  }, [session, isExistingUser, profileKey, extraRatings])

  useEffect(() => {
    fetchHistory()
  }, [fetchHistory])

  // Fetch All Movies catalog
  useEffect(() => {
    if (!session || activeTab !== 'all') return
    setCatalogLoading(true)
    api
      .listMovies({
        q: debouncedQuery,
        genre: genreFilter === 'All' ? '' : genreFilter,
        sort: sortBy,
        page,
        pageSize: 30,
      })
      .then((d) => setCatalogData(d))
      .catch(() => {})
      .finally(() => setCatalogLoading(false))
  }, [session, activeTab, debouncedQuery, genreFilter, sortBy, page])

  // Lookup maps for badges & undo buttons
  const { userRatingMap, sessionAddedIds } = useMemo(() => {
    const map = {}
    const sessIds = new Set()
    for (const item of historyData?.items || []) {
      map[item.movie.movie_id] = item.rating
      if (item.is_session_added) sessIds.add(item.movie.movie_id)
    }
    for (const r of extraRatings) {
      map[r.movie_id] = r.rating
      sessIds.add(r.movie_id)
    }
    return { userRatingMap: map, sessionAddedIds: sessIds }
  }, [historyData, extraRatings])

  const handleSignInExisting = async (user) => {
    const pKey = `existing_${user.user_id}`
    let savedRatings = []
    try {
      const data = await api.getProfile(pKey)
      savedRatings = data.ratings || []
    } catch {}
    setSession({
      type: 'existing',
      user,
      favoriteGenres: user.top_genres || [],
      extraRatings: savedRatings,
    })
    setSelectedModel('sasrec')
    setViewMode('single')
    setActiveTab('suggestions')
    pushToast(
      savedRatings.length > 0
        ? `Welcome back, User #${user.user_id} (${savedRatings.length} saved session ratings restored)`
        : `Signed in as User #${user.user_id} (${user.num_ratings} ML-1M films)`,
      'success'
    )
  }

  const handleSignInNew = async ({ name, favoriteGenres, initialLikedMovieIds = [] }) => {
    const slug = (name || 'guest')
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_|_$/g, '') || 'guest'
    const pKey = `new_${slug}`

    let savedRatings = []
    let savedGenres = favoriteGenres || []
    try {
      const data = await api.getProfile(pKey)
      savedRatings = data.ratings || []
      if (!savedGenres.length && data.prefs?.favorite_genres?.length) {
        savedGenres = data.prefs.favorite_genres
      }
      await api.saveProfilePrefs(pKey, { displayName: name, favoriteGenres: savedGenres })
      const baseTs = Math.floor(Date.now() / 1000)
      for (let i = 0; i < initialLikedMovieIds.length; i++) {
        const mid = initialLikedMovieIds[i]
        const d = await api.upsertProfileRating(pKey, { movieId: mid, rating: 5, timestamp: baseTs + i })
        savedRatings = d.ratings || savedRatings
      }
    } catch {}

    setSession({
      type: 'new',
      name,
      favoriteGenres: savedGenres,
      extraRatings: savedRatings,
    })
    setSelectedModel(savedRatings.length > 0 ? 'sasrec' : 'cold_start')
    setColdStrategy('popular')
    setViewMode('single')
    setActiveTab('suggestions')
    pushToast(
      savedRatings.length > 0
        ? `Welcome ${name}! Warm-Start AI unlocked with ${savedRatings.length} rated film${savedRatings.length > 1 ? 's' : ''}.`
        : `Welcome ${name}! Exploring Cold-Start mode.`,
      'success'
    )
  }

  const handleRandomUser = async () => {
    try {
      const user = await api.getRandomUser()
      handleSignInExisting(user)
    } catch {
      pushToast('Failed to load random user.', 'error')
    }
  }

  const handleRateMovie = async (movie, rating) => {
    const movieId = movie.movie_id
    const ts = Math.floor(Date.now() / 1000)
    const wasEmptyNew = session?.type === 'new' && (session?.extraRatings || []).length === 0

    // Optimistic UI update
    setSession((prev) => {
      if (!prev) return prev
      const filtered = (prev.extraRatings || []).filter((r) => r.movie_id !== movieId)
      return {
        ...prev,
        extraRatings: [{ movie_id: movieId, rating, timestamp: ts }, ...filtered],
      }
    })
    if (wasEmptyNew && selectedModel === 'cold_start') {
      setSelectedModel('sasrec')
    }

    pushToast(
      wasEmptyNew
        ? `Rated "${movie.title}" ${rating}★ — Warm-Start AI unlocked!`
        : `Rated "${movie.title}" ${rating}★ — Updating recommendations...`,
      'success'
    )

    if (profileKey) {
      try {
        await api.upsertProfileRating(profileKey, { movieId, rating, timestamp: ts })
      } catch {}
    }
  }

  const handleRemoveRating = async (movie) => {
    const movieId = movie.movie_id
    setSession((prev) => {
      if (!prev) return prev
      const nextRatings = (prev.extraRatings || []).filter((r) => r.movie_id !== movieId)
      if (prev.type === 'new' && nextRatings.length === 0) {
        setSelectedModel('cold_start')
        setViewMode('single')
      }
      return { ...prev, extraRatings: nextRatings }
    })
    pushToast(`Removed "${movie.title}" from your session history`, 'info')
    if (profileKey) {
      try {
        await api.deleteProfileRating(profileKey, movieId)
      } catch {}
    }
  }

  const handleResetSessionRatings = async () => {
    if (!session) return
    setSession((prev) => {
      if (!prev) return prev
      if (prev.type === 'new') {
        setSelectedModel('cold_start')
        setViewMode('single')
      }
      return { ...prev, extraRatings: [] }
    })
    pushToast('Cleared all session ratings for this profile', 'info')
    if (profileKey) {
      try {
        await api.clearProfileRatings(profileKey)
      } catch {}
    }
  }

  const toggleNewUserGenre = (g) => {
    setSession((prev) => {
      if (!prev) return prev
      const cur = prev.favoriteGenres || []
      const next = cur.includes(g) ? cur.filter((x) => x !== g) : [...cur, g]
      if (profileKey) {
        api.saveProfilePrefs(profileKey, { displayName: prev.name, favoriteGenres: next }).catch(() => {})
      }
      return { ...prev, favoriteGenres: next }
    })
  }

  const handleSurpriseMe = () => {
    const pool = recsData?.recommendations || []
    if (pool.length === 0) return
    const pick = pool[Math.floor(Math.random() * Math.min(pool.length, 15))]
    if (pick?.movie) {
      setSelectedMovie(pick.movie)
      pushToast(`Surprise pick: "${pick.movie.title}" (${pick.match_pct}% Match)`, 'info')
    }
  }

  if (!session) {
    return (
      <>
        <SignInView
          meta={meta}
          onSignInExisting={handleSignInExisting}
          onSignInNew={handleSignInNew}
          onRandomUser={handleRandomUser}
        />
        <ToastStack toasts={toasts} onDismiss={dismissToast} />
      </>
    )
  }

  const modelsMeta = meta?.models || []
  const benchmarkSplits = meta?.benchmark_splits || {}
  const activeBenchSplitObj = benchmarkSplits[benchmarkSplit] || benchmarkSplits.random || benchmarkSplits.temporal || null
  const activeModelMeta = modelsMeta.find((m) => m.id === (recsData?.active_model || selectedModel))
  const activeModelBenchMetrics =
    activeBenchSplitObj?.models?.[activeModelMeta?.id]?.metrics || activeModelMeta?.metrics || {}
  const isColdMode = (!isExistingUser && extraRatings.length === 0) || selectedModel === 'cold_start'
  const onboardingMovies = meta?.onboarding_movies || []

  return (
    <div>
      {/* Sticky Top Navbar */}
      <header className="navbar">
        <div className="navbar-inner">
          <div className="brand" onClick={() => setActiveTab('suggestions')}>
            <div className="brand-mark">
              <Film size={19} color="#fff" />
            </div>
            <div>
              <span className="brand-title">CineLens AI</span>
              <span className="brand-sub">MovieLens 1M · 6 RecSys Models</span>
            </div>
          </div>

          <nav className="nav-tabs">
            <button
              className={`nav-tab ${activeTab === 'suggestions' ? 'active' : ''}`}
              onClick={() => setActiveTab('suggestions')}
            >
              <Sparkles size={15} /> Suggestions
            </button>
            <button
              className={`nav-tab ${activeTab === 'history' ? 'active' : ''}`}
              onClick={() => setActiveTab('history')}
            >
              <Clock size={15} /> History
              <span className="tab-count">{historyData?.total_count ?? totalLiveHistoryCount}</span>
            </button>
            <button
              className={`nav-tab ${activeTab === 'all' ? 'active' : ''}`}
              onClick={() => setActiveTab('all')}
            >
              <Compass size={15} /> All Movies
              <span className="tab-count">{meta?.dataset?.num_movies?.toLocaleString() ?? '3,883'}</span>
            </button>
          </nav>

          <div className="user-pill-area">
            <button
              className="btn btn-sm"
              onClick={() => setShowBenchmarks(true)}
              title="View full 3-split benchmark tables (Random 80/20, Leave-One-Out, Temporal 80/20)"
            >
              <BarChart3 size={14} color="#f59e0b" /> Benchmarks
            </button>

            <button
              className="btn btn-sm"
              onClick={handleRandomUser}
              title="Jump to a random MovieLens 1M user"
            >
              <Dices size={14} /> Random User
            </button>

            <div className="user-badge">
              <div className={`user-avatar ${!isExistingUser ? 'new-user' : ''}`}>
                {isExistingUser ? `#${session.user.user_id}` : (session.name || 'G').slice(0, 2).toUpperCase()}
              </div>
              <div className="user-badge-text">
                <span className="user-badge-name">
                  {isExistingUser ? `User #${session.user.user_id}` : session.name}
                </span>
                <span className="user-badge-meta">
                  {isExistingUser
                    ? `${session.user.occupation} · Old User`
                    : extraRatings.length > 0
                    ? `Warm-Start (${extraRatings.length} rated)`
                    : 'New User · Cold-Start'}
                </span>
              </div>
            </div>

            <button
              className="btn btn-sm"
              onClick={() => {
                setSession(null)
                setRecsData(null)
                setCompareData(null)
                setHistoryData(null)
              }}
              title="Switch User / Sign Out"
            >
              <LogOut size={14} /> Switch
            </button>
          </div>
        </div>
      </header>

      <main className="container">
        {/* ================= TAB 1: SUGGESTIONS ================= */}
        {activeTab === 'suggestions' && (
          <div>
            <section className="section-hero">
              <div className="hero-top">
                <div>
                  <h1 className="hero-title">
                    {isExistingUser
                      ? `Recommended for User #${session.user.user_id}`
                      : `Picks for ${session.name}`}
                    {isExistingUser ? (
                      <span className="mode-badge old">History-Powered AI</span>
                    ) : extraRatings.length > 0 ? (
                      <span className="mode-badge warm">Live Warm-Start</span>
                    ) : (
                      <span className="mode-badge cold">Cold-Start Mode</span>
                    )}
                  </h1>
                  <p style={{ color: '#98a2b3', fontSize: '0.9rem', marginTop: 6 }}>
                    {isExistingUser
                      ? `Trained on MovieLens 1M · Hover any card to quick-rate, or switch to Compare All 6 Models side-by-side.`
                      : extraRatings.length > 0
                      ? `Personalized live from your ${extraRatings.length} rated film${extraRatings.length > 1 ? 's' : ''}! Compare all 6 models or rate more films to refine.`
                      : 'Cold-Start mode active. Tap a classic movie below or hover-rate any card to unlock live SASRec, LightGCN, BPR-MF, Memory-CF & Content-Based!'}
                  </p>
                </div>

                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                  {hasAnyHistory && (
                    <div className="view-toggle">
                      <button
                        className={`view-toggle-btn ${viewMode === 'single' ? 'active' : ''}`}
                        onClick={() => setViewMode('single')}
                      >
                        <LayoutGrid size={14} /> Single Model
                      </button>
                      <button
                        className={`view-toggle-btn ${viewMode === 'compare' ? 'active' : ''}`}
                        onClick={() => {
                          if (selectedModel === 'cold_start') setSelectedModel('sasrec')
                          setViewMode('compare')
                        }}
                      >
                        <Columns3 size={14} /> Compare All 6
                      </button>
                    </div>
                  )}

                  {viewMode === 'single' && (recsData?.recommendations?.length || 0) > 0 && (
                    <button className="btn btn-sm btn-gold" onClick={handleSurpriseMe}>
                      <Shuffle size={14} /> Surprise Me
                    </button>
                  )}

                  {!isExistingUser && extraRatings.length > 0 && viewMode === 'single' && (
                    <button
                      className={`btn btn-sm ${selectedModel === 'cold_start' ? 'btn-primary' : ''}`}
                      onClick={() =>
                        setSelectedModel(selectedModel === 'cold_start' ? 'sasrec' : 'cold_start')
                      }
                    >
                      {selectedModel === 'cold_start' ? 'Use AI Models' : 'Cold-Start'}
                    </button>
                  )}
                </div>
              </div>

              {/* Single Model Selector vs Cold-Start Controls */}
              {viewMode === 'single' && !isColdMode && (
                <>
                  <div className="model-grid">
                    {modelsMeta.map((m) => {
                      const mMetrics = activeBenchSplitObj?.models?.[m.id]?.metrics || m.metrics || {}
                      const badgeKey = benchmarkSplit === 'loo' ? 'NDCG@10' : 'NDCG@20'
                      return (
                        <button
                          key={m.id}
                          className={`model-btn ${selectedModel === m.id ? 'active' : ''}`}
                          onClick={() => setSelectedModel(m.id)}
                        >
                          <span className="model-btn-cat">{m.category}</span>
                          <span className="model-btn-name">{m.name}</span>
                          <span className="model-btn-metric">
                            {badgeKey}: {mMetrics[badgeKey]?.toFixed(4) ?? '—'}
                          </span>
                        </button>
                      )
                    })}
                  </div>

                  {activeModelMeta && (
                    <div className="benchmark-strip">
                      <div className="benchmark-desc">
                        <strong style={{ color: '#f4f6fb' }}>{activeModelMeta.name}:</strong>{' '}
                        {activeModelMeta.description}
                        <div className="split-tabs-inline">
                          {['random', 'loo', 'temporal']
                            .filter((k) => benchmarkSplits[k])
                            .map((k) => (
                              <button
                                key={k}
                                className={`split-chip ${benchmarkSplit === k ? 'active' : ''}`}
                                onClick={() => setBenchmarkSplit(k)}
                              >
                                {benchmarkSplits[k].label}
                              </button>
                            ))}
                          <button
                            className="split-chip link"
                            onClick={() => setShowBenchmarks(true)}
                          >
                            Full Table →
                          </button>
                        </div>
                      </div>
                      <div className="metric-pills">
                        {benchmarkSplit === 'loo' ? (
                          <>
                            <div className="metric-pill">
                              <span>NDCG@10</span>
                              <strong>{activeModelBenchMetrics['NDCG@10']?.toFixed(4) ?? '—'}</strong>
                            </div>
                            <div className="metric-pill">
                              <span>HITRATE@10</span>
                              <strong>{activeModelBenchMetrics['HR@10']?.toFixed(4) ?? '—'}</strong>
                            </div>
                            <div className="metric-pill">
                              <span>MRR@10</span>
                              <strong>{activeModelBenchMetrics['MRR@10']?.toFixed(4) ?? '—'}</strong>
                            </div>
                            <div className="metric-pill">
                              <span>HITRATE@20</span>
                              <strong>{activeModelBenchMetrics['HR@20']?.toFixed(4) ?? '—'}</strong>
                            </div>
                          </>
                        ) : (
                          <>
                            <div className="metric-pill">
                              <span>NDCG@20</span>
                              <strong>{activeModelBenchMetrics['NDCG@20']?.toFixed(4) ?? '—'}</strong>
                            </div>
                            <div className="metric-pill">
                              <span>RECALL@20</span>
                              <strong>{activeModelBenchMetrics['RECALL@20']?.toFixed(4) ?? '—'}</strong>
                            </div>
                            <div className="metric-pill">
                              <span>MRR@20</span>
                              <strong>{activeModelBenchMetrics['MRR@20']?.toFixed(4) ?? '—'}</strong>
                            </div>
                            <div className="metric-pill">
                              <span>PREC@20</span>
                              <strong>{activeModelBenchMetrics['PRECISION@20']?.toFixed(4) ?? '—'}</strong>
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  )}

                  {recsData?.note && (
                    <div className="info-banner">
                      <Info size={16} /> {recsData.note}
                    </div>
                  )}
                </>
              )}

              {viewMode === 'single' && isColdMode && (
                <div className="cold-controls">
                  <div className="strategy-row">
                    <button
                      className={`strategy-btn ${coldStrategy === 'popular' ? 'active' : ''}`}
                      onClick={() => setColdStrategy('popular')}
                    >
                      <Flame size={15} /> Popular &amp; Trending
                    </button>
                    <button
                      className={`strategy-btn ${coldStrategy === 'top_rated' ? 'active' : ''}`}
                      onClick={() => setColdStrategy('top_rated')}
                    >
                      <Award size={15} /> Critically Acclaimed
                    </button>
                    <button
                      className={`strategy-btn ${coldStrategy === 'hidden_gems' ? 'active' : ''}`}
                      onClick={() => setColdStrategy('hidden_gems')}
                    >
                      <Gem size={15} /> Hidden Gems
                    </button>
                  </div>

                  <div>
                    <div style={{ fontSize: '0.76rem', color: '#98a2b3', marginBottom: 8, fontWeight: 600 }}>
                      FILTER / BOOST COLD-START BY FAVORITE GENRES:
                    </div>
                    <div className="chip-row" style={{ gap: 7 }}>
                      {(meta?.genres || []).map((g) => (
                        <button
                          key={g}
                          className={`genre-toggle ${(session.favoriteGenres || []).includes(g) ? 'selected' : ''}`}
                          onClick={() => toggleNewUserGenre(g)}
                        >
                          {g}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Quick 1-click Onboarding Classics for zero-history New Users */}
                  {extraRatings.length === 0 && onboardingMovies.length > 0 && (
                    <div className="onboarding-banner">
                      <div style={{ fontSize: '0.82rem', fontWeight: 700, marginBottom: 10, color: '#fcd34d' }}>
                        ⚡ Instant Warm-Start: Tap any classic movie you like (rates 5★ &amp; unlocks all 6 AI models)
                      </div>
                      <div className="onboarding-strip">
                        {onboardingMovies.slice(0, 8).map((m) => (
                          <button
                            key={m.movie_id}
                            className="onboarding-pill-card"
                            onClick={() => handleRateMovie(m, 5)}
                          >
                            <div className="onboarding-pill-thumb">
                              <MoviePoster movie={m} />
                            </div>
                            <div style={{ textAlign: 'left', overflow: 'hidden' }}>
                              <div className="onboarding-pill-title">{m.title}</div>
                              <div style={{ fontSize: '0.7rem', color: '#98a2b3' }}>+ Rate 5★</div>
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {viewMode === 'compare' && (
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
                  <div style={{ fontSize: '0.86rem', color: '#cbd5e1', display: 'flex', alignItems: 'center', gap: 8 }}>
                    <Columns3 size={16} color="#f59e0b" />
                    Comparing Top-6 recommendations across all 6 trained models simultaneously.
                  </div>
                  <div className="split-tabs-inline" style={{ marginTop: 0 }}>
                    {['random', 'loo', 'temporal']
                      .filter((k) => benchmarkSplits[k])
                      .map((k) => (
                        <button
                          key={k}
                          className={`split-chip ${benchmarkSplit === k ? 'active' : ''}`}
                          onClick={() => setBenchmarkSplit(k)}
                        >
                          {benchmarkSplits[k].label}
                        </button>
                      ))}
                  </div>
                </div>
              )}
            </section>

            {/* Suggestions Body: Compare Mode OR Single Model Grid */}
            {viewMode === 'compare' ? (
              <CompareView
                compareData={compareData}
                modelsMeta={modelsMeta}
                benchmarkSplitObj={activeBenchSplitObj}
                activeBenchmarkSplit={benchmarkSplit}
                loading={compareLoading}
                onSelectMovie={setSelectedMovie}
                onChooseModel={(mId) => {
                  setSelectedModel(mId)
                  setViewMode('single')
                }}
              />
            ) : recsLoading ? (
              <SkeletonGrid count={12} />
            ) : (
              <div className="movie-grid">
                {(recsData?.recommendations || []).map((rec) => (
                  <MovieCard
                    key={rec.movie.movie_id}
                    movie={rec.movie}
                    matchPct={rec.match_pct}
                    reason={rec.reason}
                    onSelect={setSelectedMovie}
                    onQuickRate={handleRateMovie}
                  />
                ))}
              </div>
            )}
          </div>
        )}

        {/* ================= TAB 2: HISTORY ================= */}
        {activeTab === 'history' && (
          <div>
            <div className="stats-grid">
              <div className="stat-card">
                <div className="stat-label">Watched &amp; Rated Movies</div>
                <div className="stat-value">
                  {historyData?.total_count ?? 0}
                  {(historyData?.session_added_count || 0) > 0 && (
                    <span style={{ fontSize: '0.82rem', color: '#6ee7b7', marginLeft: 10, fontWeight: 600 }}>
                      +{historyData.session_added_count} in session
                    </span>
                  )}
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Average Rating Given</div>
                <div className="stat-value" style={{ color: '#fbbf24', display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Star size={22} fill="currentColor" />{' '}
                  {historyData?.avg_rating ? historyData.avg_rating.toFixed(2) : '—'}
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Top Genres in History</div>
                <div className="chip-row" style={{ marginTop: 4 }}>
                  {(historyData?.top_genres || []).slice(0, 4).map((g) => (
                    <span className="chip" key={g.genre} style={{ color: '#f4f6fb' }}>
                      {g.genre} ({g.count})
                    </span>
                  ))}
                  {(historyData?.top_genres || []).length === 0 && (
                    <span style={{ color: '#667085', fontSize: '0.86rem' }}>No ratings yet</span>
                  )}
                </div>
              </div>
            </div>

            {historyLoading ? (
              <SkeletonGrid count={12} />
            ) : (historyData?.items || []).length === 0 ? (
              <div className="empty-state">
                <h3>Your watch history is empty</h3>
                <p>
                  Hover any movie in <strong>Suggestions</strong> or <strong>All Movies</strong> to
                  quick-rate, or open a movie to rate it and unlock live AI recommendations!
                </p>
                <button className="btn btn-primary" onClick={() => setActiveTab('all')}>
                  <Compass size={15} /> Browse All Movies
                </button>
              </div>
            ) : (
              <>
                <div
                  style={{
                    marginBottom: 16,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 12,
                    flexWrap: 'wrap',
                  }}
                >
                  <span style={{ color: '#98a2b3', fontSize: '0.88rem' }}>
                    Showing latest {historyData.items.length} of {historyData.total_count} watched films
                    (newest first). Session-added ratings are saved{' '}
                    {IS_STATIC_MODE ? 'in your browser' : 'in SQLite'} and can be undone anytime.
                  </span>

                  {(historyData?.session_added_count || 0) > 0 && (
                    <button
                      className="btn btn-sm"
                      style={{ borderColor: 'rgba(239,68,68,0.45)', color: '#fca5a5' }}
                      onClick={handleResetSessionRatings}
                    >
                      <RotateCcw size={13} /> Reset Session Ratings ({historyData.session_added_count})
                    </button>
                  )}
                </div>

                <div className="movie-grid">
                  {historyData.items.map((entry) => (
                    <MovieCard
                      key={entry.movie.movie_id}
                      movie={entry.movie}
                      userRating={entry.rating}
                      canRemove={entry.is_session_added}
                      reason={
                        entry.is_session_added
                          ? 'Saved in session · Click trash icon to undo'
                          : `Watched ${new Date(entry.timestamp * 1000).toLocaleDateString()}`
                      }
                      onSelect={setSelectedMovie}
                      onQuickRate={handleRateMovie}
                      onRemoveRating={handleRemoveRating}
                    />
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        {/* ================= TAB 3: ALL MOVIES ================= */}
        {activeTab === 'all' && (
          <div>
            <div className="toolbar">
              <div className="search-wrap">
                <Search size={16} className="search-icon" />
                <input
                  ref={searchInputRef}
                  type="text"
                  className="search-input"
                  placeholder="Search 3,883 movies by title, director, actor, or year... (Press /)"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                />
              </div>

              <select
                className="select-input"
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value)
                  setPage(1)
                }}
              >
                <option value="popular">Sort: Most Popular</option>
                <option value="top_rated">Sort: Highest Rated</option>
                <option value="year_desc">Sort: Newest First</option>
                <option value="year_asc">Sort: Oldest First</option>
                <option value="title">Sort: Title A–Z</option>
              </select>
            </div>

            <div className="genre-bar">
              {['All', ...(meta?.genres || [])].map((g) => (
                <button
                  key={g}
                  className={`genre-pill ${genreFilter === g ? 'active' : ''}`}
                  onClick={() => {
                    setGenreFilter(g)
                    setPage(1)
                  }}
                >
                  {g}
                </button>
              ))}
            </div>

            {catalogLoading ? (
              <SkeletonGrid count={12} />
            ) : (
              <>
                <div style={{ marginBottom: 14, color: '#98a2b3', fontSize: '0.86rem' }}>
                  Showing {catalogData?.items?.length ?? 0} of{' '}
                  {(catalogData?.total ?? 0).toLocaleString()} movies (Page {page} /{' '}
                  {catalogData?.total_pages ?? 1})
                </div>

                <div className="movie-grid">
                  {(catalogData?.items || []).map((m) => (
                    <MovieCard
                      key={m.movie_id}
                      movie={m}
                      userRating={userRatingMap[m.movie_id] ?? null}
                      canRemove={sessionAddedIds.has(m.movie_id)}
                      reason={`${(m.rating_count || 0).toLocaleString()} ML-1M ratings`}
                      onSelect={setSelectedMovie}
                      onQuickRate={handleRateMovie}
                      onRemoveRating={handleRemoveRating}
                    />
                  ))}
                </div>

                {(catalogData?.total_pages || 1) > 1 && (
                  <div className="pagination">
                    <button
                      className="btn btn-sm"
                      disabled={page <= 1}
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                    >
                      <ChevronLeft size={15} /> Previous
                    </button>
                    <span style={{ fontSize: '0.88rem', color: '#98a2b3' }}>
                      Page <strong>{page}</strong> of {catalogData.total_pages}
                    </span>
                    <button
                      className="btn btn-sm"
                      disabled={page >= catalogData.total_pages}
                      onClick={() => setPage((p) => Math.min(catalogData.total_pages, p + 1))}
                    >
                      Next <ChevronRight size={15} />
                    </button>
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </main>

      {selectedMovie && (
        <MovieModal
          movie={selectedMovie}
          currentRating={userRatingMap[selectedMovie.movie_id] ?? null}
          isSessionAdded={sessionAddedIds.has(selectedMovie.movie_id)}
          onRate={handleRateMovie}
          onRemoveRating={handleRemoveRating}
          onClose={() => setSelectedMovie(null)}
          onSelectMovie={(m) => setSelectedMovie(m)}
        />
      )}

      {showBenchmarks && (
        <BenchmarkModal
          meta={meta}
          activeSplit={benchmarkSplit}
          onChangeSplit={setBenchmarkSplit}
          onClose={() => setShowBenchmarks(false)}
        />
      )}

      {/* Interactive Floating Toast Notifications (click, swipe, or × to dismiss) */}
      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  )
}
