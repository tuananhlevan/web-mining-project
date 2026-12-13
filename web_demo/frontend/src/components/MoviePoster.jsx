import React, { useEffect, useState } from 'react'
import { Film } from 'lucide-react'

export default function MoviePoster({ movie, className = 'poster-img' }) {
  const [srcIdx, setSrcIdx] = useState(0)
  const urls = [movie.poster_url, movie.poster_fallback_url].filter(Boolean)

  useEffect(() => {
    setSrcIdx(0)
  }, [movie.movie_id])

  if (srcIdx < urls.length) {
    return (
      <img
        src={urls[srcIdx]}
        alt={`${movie.title} poster`}
        className={className}
        loading="lazy"
        referrerPolicy="no-referrer"
        onError={() => setSrcIdx((i) => i + 1)}
      />
    )
  }

  return (
    <div className="poster-fallback">
      <Film size={24} color="#f59e0b" />
      <div>
        <div className="poster-fallback-title">{movie.title}</div>
        <div style={{ fontSize: '0.75rem', color: '#98a2b3', marginTop: 6 }}>
          {movie.year || 'Classic'} · {(movie.genres || []).slice(0, 2).join(', ')}
        </div>
      </div>
    </div>
  )
}
