import React, { useState } from 'react'
import { ExternalLink, Star, Trash2 } from 'lucide-react'
import MoviePoster from './MoviePoster'

export default function MovieCard({
  movie,
  matchPct = null,
  userRating = null,
  reason = null,
  canRemove = false,
  onSelect,
  onQuickRate = null,
  onRemoveRating = null,
}) {
  const [hoverStar, setHoverStar] = useState(0)

  return (
    <div className="movie-card" onClick={() => onSelect(movie)}>
      <div className="poster-wrap">
        <MoviePoster movie={movie} />

        {matchPct !== null && (
          <div className="poster-badge-tl badge-match">{matchPct}% Match</div>
        )}
        {userRating !== null && (
          <div className="poster-badge-tl badge-user-rating">
            <Star size={11} fill="currentColor" /> {userRating.toFixed(1)}
          </div>
        )}

        <div className="poster-top-right">
          {canRemove && onRemoveRating && (
            <button
              type="button"
              className="poster-remove-btn"
              title="Remove from session history"
              onClick={(e) => {
                e.stopPropagation()
                onRemoveRating(movie)
              }}
            >
              <Trash2 size={13} />
            </button>
          )}
          <a
            href={movie.watch_url || movie.imdb_url}
            target="_blank"
            rel="noopener noreferrer"
            className="poster-ext-link-inline"
            title={`Open ${movie.title} on IMDb / Watch`}
            onClick={(e) => e.stopPropagation()}
          >
            <ExternalLink size={14} />
          </a>
        </div>

        {/* Hover Quick-Rate Bar */}
        {onQuickRate && (
          <div
            className="quick-rate-bar"
            onClick={(e) => e.stopPropagation()}
            onMouseLeave={() => setHoverStar(0)}
          >
            <span className="quick-rate-label">Quick rate</span>
            <div className="quick-stars">
              {[1, 2, 3, 4, 5].map((s) => {
                const active = (hoverStar || userRating || 0) >= s
                return (
                  <button
                    key={s}
                    type="button"
                    className={`quick-star-btn ${active ? 'active' : ''}`}
                    onMouseEnter={() => setHoverStar(s)}
                    onClick={() => onQuickRate(movie, s)}
                    title={`Rate ${movie.title} ${s}★`}
                  >
                    <Star size={14} fill={active ? 'currentColor' : 'none'} />
                  </button>
                )
              })}
            </div>
          </div>
        )}

        <div className="poster-bottom-grad" />
        {movie.year && <span className="poster-year-bl">{movie.year}</span>}
        {movie.avg_rating > 0 && (
          <span className="poster-rating-br">
            <Star size={12} fill="currentColor" /> {movie.avg_rating.toFixed(1)}
          </span>
        )}
      </div>

      <div className="card-body">
        <div className="card-title" title={movie.title}>
          {movie.title}
        </div>
        <div className="card-genres">{(movie.genres || []).join(' · ')}</div>
        {reason && <div className="card-reason">{reason}</div>}
      </div>
    </div>
  )
}
