import React, { useState } from 'react'
import { ArrowRight, Check, Dices, Film, Sparkles, User, UserPlus } from 'lucide-react'
import { api } from '../api'
import MoviePoster from './MoviePoster'

const ONBOARDING_GENRES = [
  'Action',
  'Sci-Fi',
  'Comedy',
  'Drama',
  'Animation',
  'Thriller',
  'Romance',
  'Horror',
  'Adventure',
  'Crime',
  'Fantasy',
  'Mystery',
]

export default function SignInView({ meta, onSignInExisting, onSignInNew, onRandomUser }) {
  const [userIdInput, setUserIdInput] = useState('')
  const [lookupError, setLookupError] = useState('')
  const [loadingId, setLoadingId] = useState(false)

  const [newName, setNewName] = useState('')
  const [selectedGenres, setSelectedGenres] = useState(['Sci-Fi', 'Action'])
  const [pickedMovieIds, setPickedMovieIds] = useState([])

  const handleExistingSubmit = async (e) => {
    e.preventDefault()
    const parsed = parseInt(userIdInput.trim(), 10)
    if (!parsed || parsed < 1 || parsed > 6040) {
      setLookupError('Please enter a valid MovieLens 1M User ID between 1 and 6040.')
      return
    }
    setLookupError('')
    setLoadingId(true)
    try {
      const user = await api.getUser(parsed)
      onSignInExisting(user)
    } catch (err) {
      setLookupError(err?.message || 'User ID not found.')
    } finally {
      setLoadingId(false)
    }
  }

  const toggleGenre = (g) => {
    setSelectedGenres((prev) =>
      prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]
    )
  }

  const toggleMoviePick = (mid) => {
    setPickedMovieIds((prev) =>
      prev.includes(mid) ? prev.filter((x) => x !== mid) : [...prev, mid]
    )
  }

  const handleNewSubmit = (e) => {
    e.preventDefault()
    onSignInNew({
      name: newName.trim() || 'Guest Explorer',
      favoriteGenres: selectedGenres,
      initialLikedMovieIds: pickedMovieIds,
    })
  }

  const featured = meta?.featured_users || []
  const onboardingMovies = (meta?.onboarding_movies || []).slice(0, 6)

  return (
    <div className="signin-shell">
      <div className="signin-header">
        <div className="signin-pill">
          <Sparkles size={14} /> 6 Trained Models on MovieLens 1M (1,000,209 Ratings)
        </div>
        <h1>CineLens AI Recommender Studio</h1>
        <p>
          Sign in as any existing MovieLens 1M user to compare live recommendations from{' '}
          <strong>SASRec</strong>, <strong>LightGCN</strong>, <strong>BPR-MF</strong>,{' '}
          <strong>NCF (NeuMF)</strong>, <strong>Memory-Based CF</strong>, and{' '}
          <strong>Content-Based</strong> — or enter as a <strong>New User</strong> to experience
          cold-start &amp; live warm-start personalization.
        </p>
      </div>

      <div className="signin-grid">
        {/* Existing MovieLens 1M User */}
        <div className="panel">
          <div className="panel-title">
            <User size={20} color="#e50914" /> Sign In as Existing User (Old User)
          </div>
          <p className="panel-desc">
            Uses the user&apos;s real MovieLens 1M watch history (+ your saved session ratings) across
            all 6 trained models.
          </p>

          <form onSubmit={handleExistingSubmit}>
            <div className="input-row">
              <input
                type="number"
                min={1}
                max={6040}
                className="text-input"
                placeholder="Enter User ID (1 – 6040), e.g. 1 or 42..."
                value={userIdInput}
                onChange={(e) => setUserIdInput(e.target.value)}
              />
              <button type="submit" className="btn btn-primary" disabled={loadingId}>
                {loadingId ? 'Loading...' : 'Sign In'} <ArrowRight size={15} />
              </button>
              <button
                type="button"
                className="btn"
                onClick={onRandomUser}
                title="Sign in as a random MovieLens 1M user"
              >
                <Dices size={16} /> Random
              </button>
            </div>
          </form>

          {lookupError && <div className="error-box">{lookupError}</div>}

          <div style={{ fontSize: '0.78rem', fontWeight: 700, color: '#98a2b3', textTransform: 'uppercase', letterSpacing: '0.05em', marginTop: 18 }}>
            Or Quick-Launch a Featured User Profile
          </div>

          <div className="persona-grid">
            {featured.map((u) => (
              <button
                key={u.user_id}
                type="button"
                className="persona-card"
                onClick={() => onSignInExisting(u)}
              >
                <div className="persona-top">
                  <span className="persona-label">{u.persona_label}</span>
                  <span className="persona-id">User #{u.user_id}</span>
                </div>
                <div className="persona-meta">
                  {u.gender}, {u.age_group} · {u.occupation} · {u.num_ratings} films
                </div>
                <div className="chip-row">
                  {(u.top_genres || []).map((g) => (
                    <span key={g} className="chip">
                      {g}
                    </span>
                  ))}
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* New User Cold-Start / Instant Warm-Start */}
        <div className="panel">
          <div className="panel-title">
            <UserPlus size={20} color="#10b981" /> Sign In as New User (Cold-Start)
          </div>
          <p className="panel-desc">
            Start with Cold-Start popularity &amp; genres — or tap any classic movies below to jump
            straight into live AI Warm-Start!
          </p>

          <form onSubmit={handleNewSubmit}>
            <div style={{ marginBottom: 14 }}>
              <label style={{ display: 'block', fontSize: '0.8rem', color: '#98a2b3', marginBottom: 6 }}>
                Display Name (profile is saved automatically)
              </label>
              <input
                type="text"
                className="text-input"
                style={{ width: '100%' }}
                placeholder="e.g. Tuan Anh, Guest..."
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
              />
            </div>

            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', fontSize: '0.8rem', color: '#98a2b3', marginBottom: 8 }}>
                Favorite Genres for Cold-Start (optional)
              </label>
              <div className="chip-row" style={{ gap: 7 }}>
                {ONBOARDING_GENRES.map((g) => (
                  <button
                    key={g}
                    type="button"
                    className={`genre-toggle ${selectedGenres.includes(g) ? 'selected' : ''}`}
                    onClick={() => toggleGenre(g)}
                  >
                    {g}
                  </button>
                ))}
              </div>
            </div>

            {onboardingMovies.length > 0 && (
              <div style={{ marginBottom: 18 }}>
                <label style={{ display: 'block', fontSize: '0.8rem', color: '#98a2b3', marginBottom: 8 }}>
                  Optional: Tap movies you already love ({pickedMovieIds.length} selected → unlocks AI immediately)
                </label>
                <div className="onboarding-mini-grid">
                  {onboardingMovies.map((m) => {
                    const picked = pickedMovieIds.includes(m.movie_id)
                    return (
                      <button
                        key={m.movie_id}
                        type="button"
                        className={`onboarding-mini-card ${picked ? 'picked' : ''}`}
                        onClick={() => toggleMoviePick(m.movie_id)}
                        title={m.title}
                      >
                        <div className="onboarding-mini-poster">
                          <MoviePoster movie={m} />
                          {picked && (
                            <div className="onboarding-check">
                              <Check size={14} />
                            </div>
                          )}
                        </div>
                        <span>{m.title}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: '100%', padding: '12px 16px', background: '#10b981', borderColor: '#10b981', color: '#032219' }}
            >
              <Film size={16} />{' '}
              {pickedMovieIds.length > 0
                ? `Start with ${pickedMovieIds.length} Liked Movie${pickedMovieIds.length > 1 ? 's' : ''} (Warm-Start AI)`
                : 'Continue as New User (Cold-Start)'}
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
