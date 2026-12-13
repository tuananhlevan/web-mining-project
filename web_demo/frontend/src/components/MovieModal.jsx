import React, { useEffect, useState } from 'react'
import { ExternalLink, Film, Play, Star, Trash2, Tv, X } from 'lucide-react'
import { api, IS_STATIC_MODE } from '../api'
import MoviePoster from './MoviePoster'

export default function MovieModal({
  movie,
  currentRating,
  isSessionAdded = false,
  onRate,
  onRemoveRating,
  onClose,
  onSelectMovie,
}) {
  const [detail, setDetail] = useState(null)
  const [hoverStar, setHoverStar] = useState(0)

  // Esc key to close modal cleanly
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  useEffect(() => {
    let active = true
    setDetail(null)
    api
      .getMovieDetail(movie.movie_id)
      .then((d) => {
        if (active) setDetail(d)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [movie.movie_id])

  const m = detail?.movie || movie
  const similar = detail?.similar_movies || []

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-box" onClick={(e) => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose} aria-label="Close">
          <X size={18} />
        </button>

        <div className="modal-content">
          <div className="modal-hero">
            <div className="modal-poster">
              <MoviePoster movie={m} />
            </div>

            <div>
              <h2 className="modal-title">{m.title}</h2>
              <div className="modal-meta">
                {m.year && <span>{m.year}</span>}
                <span>·</span>
                <span style={{ color: '#fbbf24', display: 'inline-flex', alignItems: 'center', gap: 4, fontWeight: 700 }}>
                  <Star size={14} fill="currentColor" /> {m.avg_rating ? m.avg_rating.toFixed(2) : 'N/A'} / 5
                  <span style={{ color: '#98a2b3', fontWeight: 400 }}>
                    ({(m.rating_count || 0).toLocaleString()} ML-1M ratings)
                  </span>
                </span>
                {m.tmdb_rating ? (
                  <>
                    <span>·</span>
                    <span>TMDb {m.tmdb_rating}/10</span>
                  </>
                ) : null}
              </div>

              <div className="chip-row" style={{ marginBottom: 14 }}>
                {(m.genres || []).map((g) => (
                  <span className="chip" key={g}>
                    {g}
                  </span>
                ))}
              </div>

              <p className="modal-overview">
                {m.overview || 'Explore this classic MovieLens 1M title on IMDb, TMDb, or JustWatch.'}
              </p>

              {(m.directors || m.actors) && (
                <div className="modal-credits">
                  {m.directors && (
                    <div>
                      <strong>Director:</strong> {m.directors}
                    </div>
                  )}
                  {m.actors && (
                    <div>
                      <strong>Cast:</strong> {m.actors}
                    </div>
                  )}
                </div>
              )}

              {/* Interactive Rating -> persists to SQLite & updates AI suggestions live */}
              <div className="rate-box">
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.88rem' }}>
                    {currentRating ? `Your Rating: ${currentRating} / 5 ★` : 'Rate to Add to Your Watch History'}
                  </div>
                  <div style={{ fontSize: '0.76rem', color: '#98a2b3' }}>
                    {IS_STATIC_MODE ? 'Saved locally' : 'Saved to server'} · Updates all 6 AI models (SASRec, LightGCN, BPR-MF, NCF, Memory-CF &amp; Content-Based) live
                  </div>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <div className="star-row" onMouseLeave={() => setHoverStar(0)}>
                    {[1, 2, 3, 4, 5].map((s) => {
                      const active = (hoverStar || currentRating || 0) >= s
                      return (
                        <button
                          key={s}
                          className={`star-btn ${active ? 'filled' : ''}`}
                          onMouseEnter={() => setHoverStar(s)}
                          onClick={() => onRate(m, s)}
                          title={`Rate ${s} star${s > 1 ? 's' : ''}`}
                        >
                          <Star size={22} fill={active ? 'currentColor' : 'none'} />
                        </button>
                      )
                    })}
                  </div>
                  {isSessionAdded && onRemoveRating && (
                    <button
                      className="btn btn-sm"
                      style={{ borderColor: 'rgba(239,68,68,0.45)', color: '#fca5a5' }}
                      onClick={() => onRemoveRating(m)}
                      title="Remove your session rating"
                    >
                      <Trash2 size={13} /> Undo
                    </button>
                  )}
                </div>
              </div>

              {/* Direct Redirects to Real Movie Sites */}
              <div className="watch-links">
                <a
                  href={m.imdb_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-primary"
                >
                  <ExternalLink size={15} /> Open on IMDb
                </a>
                <a
                  href={m.justwatch_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-gold"
                >
                  <Tv size={15} /> Where to Watch (JustWatch)
                </a>
                <a
                  href={m.tmdb_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn"
                >
                  <Film size={15} /> TMDb Page
                </a>
                <a
                  href={m.trailer_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn"
                >
                  <Play size={15} /> Watch Trailer
                </a>
              </div>
            </div>
          </div>

          {similar.length > 0 && (
            <div className="similar-section">
              <div style={{ fontWeight: 700, fontSize: '0.96rem' }}>
                Similar Movies (Item-Based Memory CF)
              </div>
              <div className="similar-grid">
                {similar.map(({ movie: sm }) => (
                  <div
                    key={sm.movie_id}
                    className="similar-tile"
                    onClick={() => onSelectMovie(sm)}
                  >
                    <div className="similar-tile-poster">
                      <MoviePoster movie={sm} />
                    </div>
                    <div className="similar-tile-title">{sm.title}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
