import React, { useEffect } from 'react'
import { BarChart3, Trophy, X } from 'lucide-react'

const SPLIT_KEYS = ['random', 'loo', 'temporal']

const COLUMNS_BY_SPLIT = {
  random: [
    { key: 'NDCG@20', label: 'NDCG@20' },
    { key: 'RECALL@20', label: 'Recall@20' },
    { key: 'MRR@20', label: 'MRR@20' },
    { key: 'PRECISION@20', label: 'Prec@20' },
    { key: 'NDCG@10', label: 'NDCG@10' },
  ],
  loo: [
    { key: 'NDCG@10', label: 'NDCG@10' },
    { key: 'HR@10', label: 'HitRate@10' },
    { key: 'MRR@10', label: 'MRR@10' },
    { key: 'NDCG@20', label: 'NDCG@20' },
    { key: 'HR@20', label: 'HitRate@20' },
  ],
  temporal: [
    { key: 'NDCG@10', label: 'NDCG@10' },
    { key: 'NDCG@20', label: 'NDCG@20' },
    { key: 'RECALL@20', label: 'Recall@20' },
    { key: 'MRR@20', label: 'MRR@20' },
    { key: 'PRECISION@20', label: 'Prec@20' },
  ],
}

export default function BenchmarkModal({ meta, activeSplit, onChangeSplit, onClose }) {
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const splits = meta?.benchmark_splits || {}
  const modelsMeta = meta?.models || []
  const currentSplitObj = splits[activeSplit] || splits.random || splits.temporal
  const cols = COLUMNS_BY_SPLIT[activeSplit] || COLUMNS_BY_SPLIT.random
  const prodSplit = meta?.dataset?.production_checkpoint_split || 'loo'

  // Determine best value per metric column for highlighting
  const bestByCol = {}
  for (const c of cols) {
    let best = -1
    for (const m of modelsMeta) {
      const val = currentSplitObj?.models?.[m.id]?.metrics?.[c.key]
      if (typeof val === 'number' && val > best) best = val
    }
    bestByCol[c.key] = best
  }

  // Sort rows descending by the first (primary) metric column
  const primaryKey = cols[0].key
  const sortedModels = [...modelsMeta].sort((a, b) => {
    const va = currentSplitObj?.models?.[a.id]?.metrics?.[primaryKey] ?? -1
    const vb = currentSplitObj?.models?.[b.id]?.metrics?.[primaryKey] ?? -1
    return vb - va
  })

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-box" style={{ maxWidth: 960 }} onClick={(e) => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose} aria-label="Close">
          <X size={18} />
        </button>

        <div className="modal-content">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6 }}>
            <BarChart3 size={22} color="#f59e0b" />
            <h2 style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: '1.45rem' }}>
              MovieLens 1M Full-Catalog Benchmarks
            </h2>
          </div>
          <p style={{ color: '#98a2b3', fontSize: '0.88rem', marginBottom: 18 }}>
            All 6 models evaluated across 3,883 catalog items (6,040 users) under 3 standard evaluation splits.
            Active live demo checkpoints: <strong style={{ color: '#6ee7b7' }}>{prodSplit === 'loo' ? 'Leave-One-Out (99.4% data / 994,169 ratings)' : 'Temporal 80/20'}</strong>.
          </p>

          {/* Split Tabs */}
          <div className="split-tabs" style={{ marginBottom: 18 }}>
            {SPLIT_KEYS.filter((k) => splits[k]).map((k) => (
              <button
                key={k}
                className={`split-tab ${activeSplit === k ? 'active' : ''}`}
                onClick={() => onChangeSplit(k)}
              >
                <span>{splits[k].label}</span>
                {k === prodSplit && <span className="split-live-dot">LIVE</span>}
              </button>
            ))}
          </div>

          {currentSplitObj && (
            <>
              <div style={{ fontSize: '0.82rem', color: '#cbd5e1', marginBottom: 14 }}>
                <strong>{currentSplitObj.full_label}:</strong> {currentSplitObj.description}
                {currentSplitObj.num_train && (
                  <span style={{ color: '#98a2b3' }}>
                    {' '}· Train: {currentSplitObj.num_train.toLocaleString()} | Test: {currentSplitObj.num_test.toLocaleString()}
                  </span>
                )}
              </div>

              <div className="bench-table-wrap">
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Category</th>
                      {cols.map((c) => (
                        <th key={c.key} style={{ textAlign: 'right' }}>{c.label}</th>
                      ))}
                      <th style={{ textAlign: 'right' }}>Train Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedModels.map((m, idx) => {
                      const entry = currentSplitObj.models?.[m.id] || {}
                      const metrics = entry.metrics || {}
                      return (
                        <tr key={m.id} className={idx === 0 ? 'bench-row-top' : ''}>
                          <td style={{ fontWeight: 700, display: 'flex', alignItems: 'center', gap: 7 }}>
                            {idx === 0 && <Trophy size={14} color="#f59e0b" />}
                            {m.name}
                          </td>
                          <td>
                            <span className="chip">{m.category}</span>
                          </td>
                          {cols.map((c) => {
                            const val = metrics[c.key]
                            const isBest = typeof val === 'number' && val === bestByCol[c.key]
                            return (
                              <td
                                key={c.key}
                                style={{
                                  textAlign: 'right',
                                  fontVariantNumeric: 'tabular-nums',
                                  fontWeight: isBest ? 700 : 500,
                                  color: isBest ? '#fbbf24' : '#e2e8f0',
                                }}
                              >
                                {typeof val === 'number' ? val.toFixed(4) : '—'}
                              </td>
                            )
                          })}
                          <td style={{ textAlign: 'right', color: '#98a2b3', fontVariantNumeric: 'tabular-nums' }}>
                            {entry.train_seconds != null ? `${entry.train_seconds.toFixed(1)}s` : '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
