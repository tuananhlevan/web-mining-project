import React from 'react'

export default function SkeletonGrid({ count = 12 }) {
  return (
    <div className="movie-grid">
      {Array.from({ length: count }).map((_, idx) => (
        <div className="skeleton-card" key={idx}>
          <div className="skeleton-poster shimmer" />
          <div className="card-body">
            <div className="skeleton-line shimmer" style={{ width: '82%', height: 14 }} />
            <div className="skeleton-line shimmer" style={{ width: '58%', height: 11, marginTop: 4 }} />
            <div className="skeleton-line shimmer" style={{ width: '90%', height: 11, marginTop: 10 }} />
          </div>
        </div>
      ))}
    </div>
  )
}
