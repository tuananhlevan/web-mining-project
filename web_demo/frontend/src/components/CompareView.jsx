import React from 'react'
import { ExternalLink, Star } from 'lucide-react'
import MoviePoster from './MoviePoster'

export default function CompareView({
  compareData,
  modelsMeta,
  benchmarkSplitObj = null,
  activeBenchmarkSplit = 'random',
  loading,
  onSelectMovie,
  onChooseModel,
}) {
  if (loading) {
    return (
      <div className="compare-stack">
        {Array.from({ length: 3 }).map((_, i) => (
          <div className="compare-row" key={i}>
            <div className="skeleton-line shimmer" style={{ width: 220, height: 18, marginBottom: 14 }} />
            <div className="compare-strip">
              {Array.from({ length: 6 }).map((__, j) => (
                <div className="skeleton-poster shimmer" style={{ borderRadius: 10 }} key={j} />
              ))}
            </div>
          </div>
        ))}
      </div>
    )
  }

  if (!compareData?.results) return null

  const metaById = {}
  for (const m of modelsMeta || []) metaById[m.id] = m

  return (
    <div className="compare-stack">
      {(compareData.models_order || []).map((mId) => {
        const res = compareData.results[mId]
        const info = metaById[mId] || { name: mId.toUpperCase(), category: 'Model', metrics: {} }
        if (!res) return null
        const metrics = benchmarkSplitObj?.models?.[mId]?.metrics || info.metrics || {}
        const isLoo = activeBenchmarkSplit === 'loo'
        const p1Key = isLoo ? 'NDCG@10' : 'NDCG@20'
        const p2Key = isLoo ? 'HR@10' : 'RECALL@20'
        const p2Label = isLoo ? 'HR@10' : 'Recall@20'

        return (
          <div className="compare-row" key={mId}>
            <div className="compare-row-header">
              <div>
                <div className="compare-row-title">
                  <span>{info.name}</span>
                  <span className="compare-cat-badge">{info.category}</span>
                  {metrics[p1Key] !== undefined && (
                    <span className="compare-metric-badge">
                      {p1Key}: {metrics[p1Key].toFixed(4)}
                    </span>
                  )}
                  {metrics[p2Key] !== undefined && (
                    <span className="compare-metric-badge dim">
                      {p2Label}: {metrics[p2Key].toFixed(4)}
                    </span>
                  )}
                </div>
                {res.note && (
                  <div style={{ fontSize: '0.76rem', color: '#a5b4fc', marginTop: 4 }}>{res.note}</div>
                )}
              </div>

              <button
                className="btn btn-sm"
                onClick={() => onChooseModel(mId)}
                title={`View full Top-24 for ${info.name}`}
              >
                Expand Top 24
              </button>
            </div>

            <div className="compare-strip">
              {(res.recommendations || []).map((rec, rank) => (
                <div
                  key={rec.movie.movie_id}
                  className="compare-card"
                  onClick={() => onSelectMovie(rec.movie)}
                >
                  <div className="compare-poster-wrap">
                    <MoviePoster movie={rec.movie} />
                    <span className="compare-rank">#{rank + 1}</span>
                    <span className="compare-match">{rec.match_pct}%</span>
                    <a
                      href={rec.movie.watch_url || rec.movie.imdb_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="poster-ext-link"
                      style={{ width: 25, height: 25, top: 6, right: 6 }}
                      onClick={(e) => e.stopPropagation()}
                      title={`Open ${rec.movie.title} on IMDb`}
                    >
                      <ExternalLink size={12} />
                    </a>
                  </div>
                  <div className="compare-card-title" title={rec.movie.title}>
                    {rec.movie.title}
                  </div>
                  <div className="compare-card-sub">
                    <span>{rec.movie.year || ''}</span>
                    {rec.movie.avg_rating > 0 && (
                      <span style={{ color: '#fbbf24', display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                        <Star size={10} fill="currentColor" /> {rec.movie.avg_rating.toFixed(1)}
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )
      })}
    </div>
  )
}
