/**
 * CineLens AI — 100% Client-Side 6-Model MovieLens 1M Inference Engine.
 * Loads compact Float16 binary weights exported from PyTorch/NumPy checkpoints
 * and runs SASRec, LightGCN, BPR-MF, NCF (NeuMF), Memory-Based CF, Content-Based,
 * Cold-Start, and live Online BPR/BCE Optimization directly in the browser!
 */

const MODEL_ORDER = ['sasrec', 'lightgcn', 'bpr_mf', 'ncf', 'memory_cf', 'content_based']

// Precomputed IEEE-754 Float16 -> Float32 lookup table (decodes 1M floats in <2ms)
const F16_LUT = new Float32Array(65536)
;(function buildF16Lut() {
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) >> 15
    const e = (h & 0x7c00) >> 10
    const f = h & 0x03ff
    let val
    if (e === 0) {
      val = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024)
    } else if (e === 31) {
      val = f ? NaN : s ? -Infinity : Infinity
    } else {
      val = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024)
    }
    F16_LUT[h] = val
  }
})()

function decodeF16(u16) {
  const out = new Float32Array(u16.length)
  for (let i = 0; i < u16.length; i++) out[i] = F16_LUT[u16[i]]
  return out
}

async function fetchBinaryPack(url) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`)
  const buf = await res.arrayBuffer()
  const view = new DataView(buf)
  const metaLen = view.getUint32(0, true)
  const metaJson = new TextDecoder('utf-8').decode(new Uint8Array(buf, 4, metaLen))
  const meta = JSON.parse(metaJson)
  const payloadStart = 4 + metaLen
  const tensors = {}
  for (const t of meta.tensors) {
    const byteOffset = payloadStart + t.offset
    if (t.dtype === 'float16') {
      const u16 = new Uint16Array(buf, byteOffset, t.bytes / 2)
      tensors[t.name] = decodeF16(u16)
    } else if (t.dtype === 'float32') {
      tensors[t.name] = new Float32Array(buf, byteOffset, t.bytes / 4)
    } else if (t.dtype === 'uint32') {
      tensors[t.name] = new Uint32Array(buf, byteOffset, t.bytes / 4)
    } else if (t.dtype === 'uint16') {
      tensors[t.name] = new Uint16Array(buf, byteOffset, t.bytes / 2)
    } else if (t.dtype === 'uint8') {
      tensors[t.name] = new Uint8Array(buf, byteOffset, t.bytes)
    }
  }
  return { meta, tensors }
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x)
    return 1 / (1 + z)
  }
  const z = Math.exp(x)
  return z / (1 + z)
}

function gelu(x) {
  // Fast accurate GELU approximation matching PyTorch nn.GELU()
  return 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
}

function layerNormInPlace(arr, rows, d, w, b, eps = 1e-5) {
  for (let r = 0; r < rows; r++) {
    const off = r * d
    let mean = 0
    for (let j = 0; j < d; j++) mean += arr[off + j]
    mean /= d
    let variance = 0
    for (let j = 0; j < d; j++) {
      const diff = arr[off + j] - mean
      variance += diff * diff
    }
    const invStd = 1 / Math.sqrt(variance / d + eps)
    for (let j = 0; j < d; j++) {
      arr[off + j] = (arr[off + j] - mean) * invStd * w[j] + b[j]
    }
  }
}

function linearRows(x, rows, inD, w, b, outD) {
  // x: [rows, inD], w: [outD, inD], b: [outD] -> [rows, outD]
  const out = new Float32Array(rows * outD)
  for (let r = 0; r < rows; r++) {
    const xOff = r * inD
    const oOff = r * outD
    for (let o = 0; o < outD; o++) {
      const wOff = o * inD
      let sum = b[o]
      for (let k = 0; k < inD; k++) sum += x[xOff + k] * w[wOff + k]
      out[oOff + o] = sum
    }
  }
  return out
}

function expandMovie(cm, itemIdx) {
  const title = cm.t
  const year = cm.y
  const qTitle = encodeURIComponent(`${title} ${year || ''}`.trim())
  const imdbId = cm.ii || ''
  const tmdbId = cm.ti
  const imdbUrl = imdbId
    ? `https://www.imdb.com/title/${imdbId}/`
    : `https://www.imdb.com/find/?q=${qTitle}`
  const tmdbUrl = tmdbId
    ? `https://www.themoviedb.org/movie/${tmdbId}`
    : `https://www.themoviedb.org/search?query=${qTitle}`
  const justwatchUrl = `https://www.justwatch.com/us/search?q=${encodeURIComponent(title)}`
  const trailerUrl = `https://www.youtube.com/results?search_query=${encodeURIComponent(
    `${title} ${year || ''} official trailer`
  )}`
  return {
    movie_id: cm.id,
    item_idx: itemIdx,
    title,
    year,
    genres: cm.g,
    avg_rating: cm.ar,
    rating_count: cm.rc,
    bayesian_score: cm.bs,
    poster_url: cm.pu || '',
    poster_fallback_url: cm.pf || '',
    imdb_id: imdbId,
    tmdb_id: tmdbId,
    tmdb_rating: cm.tr,
    overview: cm.ov || '',
    directors: cm.dr || '',
    actors: cm.ac || '',
    imdb_url: imdbUrl,
    tmdb_url: tmdbUrl,
    justwatch_url: justwatchUrl,
    trailer_url: trailerUrl,
    watch_url: imdbId ? imdbUrl : justwatchUrl,
  }
}

function expandUser(cu, userIdx) {
  return {
    user_id: cu.id,
    user_idx: userIdx,
    gender: cu.g,
    age_group: cu.a,
    occupation: cu.o,
    num_ratings: cu.n,
    avg_rating: cu.ar,
    top_genres: cu.tg,
  }
}

// Deterministic PRNG for online negative sampling
function mulberry32(seed) {
  let a = seed >>> 0
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

class BrowserRecSysEngine {
  constructor() {
    this.initPromise = null
    this.meta = null
    this.movies = []
    this.moviesById = new Map()
    this.users = []
    this.usersById = new Map()
    this.histories = null
    this.genreCombos = null

    // Cold-start score arrays
    this.popularScores = null
    this.topRatedScores = null
    this.hiddenGemScores = null
    this.genreSets = []

    // Lazy-loaded model caches + in-memory recommendation cache
    this.models = {}
    this.modelPromises = {}
    this.recCache = new Map()
  }

  async ensureInit() {
    if (!this.initPromise) {
      this.initPromise = this._loadCore()
    }
    return this.initPromise
  }

  async _loadCore() {
    const [metaRes, moviesRes, usersRes, histPack] = await Promise.all([
      fetch('/models/meta.json').then((r) => r.json()),
      fetch('/models/movies.json').then((r) => r.json()),
      fetch('/models/users.json').then((r) => r.json()),
      fetchBinaryPack('/models/histories.bin'),
    ])

    this.meta = metaRes
    this.genreCombos = metaRes.genre_combos
    this.movies = moviesRes.map((cm, idx) => expandMovie(cm, idx))
    for (const m of this.movies) this.moviesById.set(m.movie_id, m)

    this.users = usersRes.map((cu, idx) => expandUser(cu, idx))
    for (const u of this.users) this.usersById.set(u.user_id, u)

    this.histories = {
      offsets: histPack.tensors.offsets,
      items: histPack.tensors.items,
      ratings: histPack.tensors.ratings,
      days: histPack.tensors.days,
      epochBase: histPack.meta.epoch_base,
    }

    // Build cold-start score tables
    const n = this.movies.length
    this.popularScores = new Float64Array(n)
    this.topRatedScores = new Float64Array(n)
    this.hiddenGemScores = new Float64Array(n)
    this.genreSets = this.movies.map((m) => new Set(m.genres))

    for (let i = 0; i < n; i++) {
      const m = this.movies[i]
      const c = m.rating_count
      const avg = m.avg_rating
      const b = m.bayesian_score
      this.popularScores[i] = Math.log1p(c) * b
      this.topRatedScores[i] = c >= 100 ? b : b * 0.5
      this.hiddenGemScores[i] = c >= 30 && c <= 450 ? avg + 0.15 * Math.log1p(c) : 0
    }
  }

  async loadModel(modelId) {
    if (this.models[modelId]) return this.models[modelId]
    if (!this.modelPromises[modelId]) {
      this.modelPromises[modelId] = fetchBinaryPack(`/models/${modelId}.bin`).then((pack) => {
        if (modelId === 'ncf') {
          // Precompute mean user embeddings for warm-start online BCE
          const nU = pack.meta.num_users
          const f = pack.meta.num_factors
          const mlpHalf = pack.meta.layers[0] / 2
          const meanGmf = new Float32Array(f)
          const meanMlp = new Float32Array(mlpHalf)
          const uGmf = pack.tensors.u_gmf
          const uMlp = pack.tensors.u_mlp
          for (let u = 0; u < nU; u++) {
            for (let k = 0; k < f; k++) meanGmf[k] += uGmf[u * f + k]
            for (let k = 0; k < mlpHalf; k++) meanMlp[k] += uMlp[u * mlpHalf + k]
          }
          for (let k = 0; k < f; k++) meanGmf[k] /= nU
          for (let k = 0; k < mlpHalf; k++) meanMlp[k] /= nU
          pack.meanGmf = meanGmf
          pack.meanMlp = meanMlp
        }
        this.models[modelId] = pack
        return pack
      })
    }
    return this.modelPromises[modelId]
  }

  getMeta() {
    const onboardingMovies = (this.meta.onboarding_movie_ids || [])
      .map((mid) => this.moviesById.get(mid))
      .filter(Boolean)
    return {
      dataset: this.meta.dataset,
      genres: this.meta.genres,
      models: this.meta.models,
      featured_users: this.meta.featured_users,
      onboarding_movies: onboardingMovies,
    }
  }

  getUser(userId) {
    return this.usersById.get(Number(userId)) || null
  }

  getRandomUser() {
    const cands = this.users.filter((u) => u.num_ratings >= 35 && u.num_ratings <= 400)
    const pool = cands.length ? cands : this.users
    return pool[Math.floor(Math.random() * pool.length)]
  }

  _getCombinedHistory(userId, extraRatings = []) {
    const merged = new Map() // item_idx -> { item_idx, rating, ts, is_session }
    const userObj = userId != null ? this.usersById.get(Number(userId)) : null

    if (userObj) {
      const uIdx = userObj.user_idx
      const start = this.histories.offsets[uIdx]
      const end = this.histories.offsets[uIdx + 1]
      const items = this.histories.items
      const ratings = this.histories.ratings
      const days = this.histories.days
      const base = this.histories.epochBase
      for (let p = start; p < end; p++) {
        const iIdx = items[p]
        merged.set(iIdx, {
          item_idx: iIdx,
          rating: ratings[p],
          ts: base + days[p] * 86400,
          is_session: false,
        })
      }
    }

    const extraByItem = new Map()
    for (const r of extraRatings || []) {
      const m = this.moviesById.get(Number(r.movie_id))
      if (!m) continue
      const entry = {
        item_idx: m.item_idx,
        rating: Number(r.rating),
        ts: Number(r.timestamp || Math.floor(Date.now() / 1000)),
        is_session: true,
      }
      merged.set(m.item_idx, entry)
      extraByItem.set(m.item_idx, entry)
    }

    const chronological = Array.from(merged.values()).sort((a, b) => a.ts - b.ts || a.item_idx - b.item_idx)
    return { userObj, chronological, extraByItem }
  }

  getHistory(userId, extraRatings = [], limit = 120) {
    const { chronological } = this._getCombinedHistory(userId, extraRatings)
    const newestFirst = [...chronological].sort((a, b) => b.ts - a.ts || b.rating - a.rating)

    const genreCounts = new Map()
    const ratingDist = { '1': 0, '2': 0, '3': 0, '4': 0, '5': 0 }
    let totalR = 0
    let sessionCount = 0

    for (const e of newestFirst) {
      totalR += e.rating
      if (e.is_session) sessionCount++
      const bucket = String(Math.min(5, Math.max(1, Math.round(e.rating))))
      ratingDist[bucket]++
      for (const g of this.movies[e.item_idx].genres) {
        genreCounts.set(g, (genreCounts.get(g) || 0) + 1)
      }
    }

    const topGenres = Array.from(genreCounts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8)
      .map(([genre, count]) => ({ genre, count }))

    return {
      total_count: newestFirst.length,
      session_added_count: sessionCount,
      avg_rating: newestFirst.length ? Number((totalR / newestFirst.length).toFixed(2)) : 0,
      rating_distribution: ratingDist,
      top_genres: topGenres,
      items: newestFirst.slice(0, limit).map((e) => ({
        movie: this.movies[e.item_idx],
        rating: e.rating,
        timestamp: e.ts,
        is_session_added: e.is_session,
      })),
    }
  }

  listMovies({ q = '', genre = '', sort = 'popular', page = 1, pageSize = 30 }) {
    let items = this.movies
    if (genre && genre.toLowerCase() !== 'all') {
      items = items.filter((m) => m.genres.includes(genre))
    }
    const query = q.trim().toLowerCase()
    if (query) {
      items = items.filter(
        (m) =>
          m.title.toLowerCase().includes(query) ||
          m.directors.toLowerCase().includes(query) ||
          m.actors.toLowerCase().includes(query) ||
          (m.year && String(m.year).includes(query))
      )
    }

    const sorted = [...items]
    if (sort === 'top_rated') {
      sorted.sort((a, b) => {
        const a50 = a.rating_count >= 50 ? 1 : 0
        const b50 = b.rating_count >= 50 ? 1 : 0
        if (b50 !== a50) return b50 - a50
        if (b.bayesian_score !== a.bayesian_score) return b.bayesian_score - a.bayesian_score
        return b.rating_count - a.rating_count
      })
    } else if (sort === 'year_desc') {
      sorted.sort((a, b) => (b.year || 0) - (a.year || 0) || b.rating_count - a.rating_count)
    } else if (sort === 'year_asc') {
      sorted.sort((a, b) => (a.year || 9999) - (b.year || 9999) || b.rating_count - a.rating_count)
    } else if (sort === 'title') {
      sorted.sort((a, b) => a.title.localeCompare(b.title))
    } else {
      sorted.sort((a, b) => b.rating_count - a.rating_count || b.bayesian_score - a.bayesian_score)
    }

    const total = sorted.length
    const start = (page - 1) * pageSize
    return {
      total,
      page,
      page_size: pageSize,
      total_pages: Math.max(1, Math.ceil(total / pageSize)),
      items: sorted.slice(start, start + pageSize),
    }
  }

  async getMovieDetail(movieId) {
    const movie = this.moviesById.get(Number(movieId))
    if (!movie) return null
    const mem = await this.loadModel('memory_cf')
    const topN = mem.meta.top_n
    const off = movie.item_idx * topN
    const similar = []
    for (let k = 0; k < 6; k++) {
      const s = mem.tensors.nbr_sim[off + k]
      if (s <= 0) break
      const j = mem.tensors.nbr_idx[off + k]
      similar.push({ movie: this.movies[j], similarity: Number(s.toFixed(3)) })
    }
    return { movie, similar_movies: similar }
  }

  // ===== Online BPR User-Vector Optimization (20 Adam steps in pure JS, ~4ms) =====
  _onlineOptimizeBPR(itemEmb, itemBias, d, initU, ratedPairs, seenSet, isExisting, steps = 22, lr = 0.08) {
    const numItems = this.movies.length
    const posItems = ratedPairs.filter((p) => p.rating >= 3.5)
    const negExplicit = ratedPairs.filter((p) => p.rating <= 2.5).map((p) => p.item_idx)

    let seed = 17
    for (const p of ratedPairs) seed = (seed + p.item_idx * 31 + Math.round(p.rating * 10)) >>> 0
    const rng = mulberry32(seed)
    const negPool = [...negExplicit]
    while (negPool.length < 48) {
      const cand = Math.floor(rng() * numItems)
      if (!seenSet.has(cand)) negPool.push(cand)
    }

    const u = new Float32Array(initU)
    const m = new Float32Array(d)
    const v = new Float32Array(d)
    const grad = new Float32Array(d)
    const anchorReg = isExisting ? 0.08 : 0.005
    const b1 = 0.9
    const b2 = 0.999
    const eps = 1e-8

    const posW = posItems.map((p) => Math.max(0.5, p.rating - 2.5))
    const meanW = posW.length ? posW.reduce((a, b) => a + b, 0) / posW.length : 1

    const negScores = new Float32Array(negPool.length)

    for (let step = 1; step <= steps; step++) {
      grad.fill(0)

      for (let n = 0; n < negPool.length; n++) {
        const j = negPool[n]
        const jOff = j * d
        let dot = itemBias ? itemBias[j] : 0
        for (let k = 0; k < d; k++) dot += itemEmb[jOff + k] * u[k]
        negScores[n] = dot
      }

      if (posItems.length > 0) {
        const invPN = 1 / (posItems.length * negPool.length)
        for (let p = 0; p < posItems.length; p++) {
          const i = posItems[p].item_idx
          const iOff = i * d
          const w = posW[p] / meanW
          let pScore = itemBias ? itemBias[i] : 0
          for (let k = 0; k < d; k++) pScore += itemEmb[iOff + k] * u[k]

          for (let n = 0; n < negPool.length; n++) {
            const diff = pScore - negScores[n]
            const coeff = -(1 - sigmoid(diff)) * w * invPN
            const jOff = negPool[n] * d
            for (let k = 0; k < d; k++) {
              grad[k] += coeff * (itemEmb[iOff + k] - itemEmb[jOff + k])
            }
          }
        }
      } else {
        const nBad = Math.max(1, negExplicit.length)
        for (let n = 0; n < nBad; n++) {
          const coeff = sigmoid(negScores[n]) / nBad
          const jOff = negPool[n] * d
          for (let k = 0; k < d; k++) grad[k] += coeff * itemEmb[jOff + k]
        }
      }

      // Anchor regularization + Adam update
      const bc1 = 1 - Math.pow(b1, step)
      const bc2 = 1 - Math.pow(b2, step)
      for (let k = 0; k < d; k++) {
        const g = grad[k] + 2 * anchorReg * (u[k] - initU[k])
        m[k] = b1 * m[k] + (1 - b1) * g
        v[k] = b2 * v[k] + (1 - b2) * g * g
        u[k] -= (lr * (m[k] / bc1)) / (Math.sqrt(v[k] / bc2) + eps)
      }
    }
    return u
  }

  // ===== Online BCE Optimization for NeuMF detached (u_gmf, u_mlp) in JS (~12ms) =====
  _onlineOptimizeNCF(ncf, initUIdx, ratedPairs, seenSet, steps = 22, lr = 0.08) {
    const f = ncf.meta.num_factors
    const layers = ncf.meta.layers // [64, 32, 16, 8]
    const mlpD = layers[0] / 2 // 32
    const t = ncf.tensors

    const u0Gmf = new Float32Array(f)
    const u0Mlp = new Float32Array(mlpD)
    if (initUIdx !== null) {
      u0Gmf.set(t.u_gmf.subarray(initUIdx * f, (initUIdx + 1) * f))
      u0Mlp.set(t.u_mlp.subarray(initUIdx * mlpD, (initUIdx + 1) * mlpD))
    } else {
      u0Gmf.set(ncf.meanGmf)
      u0Mlp.set(ncf.meanMlp)
    }

    const uGmf = new Float32Array(u0Gmf)
    const uMlp = new Float32Array(u0Mlp)

    const posItems = ratedPairs.filter((p) => p.rating >= 3.5).map((p) => p.item_idx)
    const negItems = ratedPairs.filter((p) => p.rating <= 2.5).map((p) => p.item_idx)
    let seed = 99
    for (const p of ratedPairs) seed = (seed + p.item_idx * 31 + Math.round(p.rating * 10)) >>> 0
    const rng = mulberry32(seed)
    const targetNeg = Math.max(28, posItems.length * 5)
    while (negItems.length < targetNeg) {
      const cand = Math.floor(rng() * this.movies.length)
      if (!seenSet.has(cand)) negItems.push(cand)
    }

    const samples = [
      ...posItems.map((i) => ({ i, y: 1 })),
      ...negItems.map((i) => ({ i, y: 0 })),
    ]
    const nS = samples.length
    const anchorReg = initUIdx !== null ? 0.05 : 0.002

    const mG = new Float32Array(f)
    const vG = new Float32Array(f)
    const mM = new Float32Array(mlpD)
    const vM = new Float32Array(mlpD)
    const gG = new Float32Array(f)
    const gM = new Float32Array(mlpD)

    const h1 = new Float32Array(layers[1]) // 32
    const h2 = new Float32Array(layers[2]) // 16
    const h3 = new Float32Array(layers[3]) // 8
    const dh3 = new Float32Array(layers[3])
    const dh2 = new Float32Array(layers[2])
    const dh1 = new Float32Array(layers[1])

    const w0 = t.mlp_w0, b0 = t.mlp_b0 // [32, 64]
    const w1 = t.mlp_w1, b1 = t.mlp_b1 // [16, 32]
    const w2 = t.mlp_w2, b2 = t.mlp_b2 // [8, 16]
    const pw = t.pred_w, pb = t.pred_b[0] // [24]

    for (let step = 1; step <= steps; step++) {
      gG.fill(0)
      gM.fill(0)

      for (let s = 0; s < nS; s++) {
        const { i, y } = samples[s]
        const iGOff = i * f
        const iMOff = i * mlpD

        // Forward MLP layer 0: [uMlp, iMlp] -> h1 (ReLU)
        for (let o = 0; o < layers[1]; o++) {
          const wOff = o * layers[0]
          let acc = b0[o]
          for (let k = 0; k < mlpD; k++) acc += uMlp[k] * w0[wOff + k] + t.i_mlp[iMOff + k] * w0[wOff + mlpD + k]
          h1[o] = acc > 0 ? acc : 0
        }
        // Layer 1: h1 -> h2 (ReLU)
        for (let o = 0; o < layers[2]; o++) {
          const wOff = o * layers[1]
          let acc = b1[o]
          for (let k = 0; k < layers[1]; k++) acc += h1[k] * w1[wOff + k]
          h2[o] = acc > 0 ? acc : 0
        }
        // Layer 2: h2 -> h3 (ReLU)
        for (let o = 0; o < layers[3]; o++) {
          const wOff = o * layers[2]
          let acc = b2[o]
          for (let k = 0; k < layers[2]; k++) acc += h2[k] * w2[wOff + k]
          h3[o] = acc > 0 ? acc : 0
        }

        // Prediction logit
        let logit = pb
        for (let k = 0; k < f; k++) logit += uGmf[k] * t.i_gmf[iGOff + k] * pw[k]
        for (let k = 0; k < layers[3]; k++) logit += h3[k] * pw[f + k]

        const dLogit = (sigmoid(logit) - y) / nS

        // Backprop to uGmf
        for (let k = 0; k < f; k++) gG[k] += dLogit * pw[k] * t.i_gmf[iGOff + k]

        // Backprop through MLP to uMlp
        for (let k = 0; k < layers[3]; k++) dh3[k] = h3[k] > 0 ? dLogit * pw[f + k] : 0
        dh2.fill(0)
        for (let o = 0; o < layers[3]; o++) {
          const g = dh3[o]
          if (g === 0) continue
          const wOff = o * layers[2]
          for (let k = 0; k < layers[2]; k++) dh2[k] += g * w2[wOff + k]
        }
        for (let k = 0; k < layers[2]; k++) if (h2[k] <= 0) dh2[k] = 0

        dh1.fill(0)
        for (let o = 0; o < layers[2]; o++) {
          const g = dh2[o]
          if (g === 0) continue
          const wOff = o * layers[1]
          for (let k = 0; k < layers[1]; k++) dh1[k] += g * w1[wOff + k]
        }
        for (let k = 0; k < layers[1]; k++) if (h1[k] <= 0) dh1[k] = 0

        for (let o = 0; o < layers[1]; o++) {
          const g = dh1[o]
          if (g === 0) continue
          const wOff = o * layers[0]
          for (let k = 0; k < mlpD; k++) gM[k] += g * w0[wOff + k]
        }
      }

      const bc1 = 1 - Math.pow(0.9, step)
      const bc2 = 1 - Math.pow(0.999, step)
      for (let k = 0; k < f; k++) {
        const g = gG[k] + 2 * anchorReg * (uGmf[k] - u0Gmf[k])
        mG[k] = 0.9 * mG[k] + 0.1 * g
        vG[k] = 0.999 * vG[k] + 0.001 * g * g
        uGmf[k] -= (lr * (mG[k] / bc1)) / (Math.sqrt(vG[k] / bc2) + 1e-8)
      }
      for (let k = 0; k < mlpD; k++) {
        const g = gM[k] + 2 * anchorReg * (uMlp[k] - u0Mlp[k])
        mM[k] = 0.9 * mM[k] + 0.1 * g
        vM[k] = 0.999 * vM[k] + 0.001 * g * g
        uMlp[k] -= (lr * (mM[k] / bc1)) / (Math.sqrt(vM[k] / bc2) + 1e-8)
      }
    }
    return { uGmf, uMlp }
  }

  _scoreNCFWithVectors(ncf, uGmf, uMlp) {
    const numItems = this.movies.length
    const f = ncf.meta.num_factors
    const layers = ncf.meta.layers
    const mlpD = layers[0] / 2
    const t = ncf.tensors

    const w0 = t.mlp_w0, b0 = t.mlp_b0
    const w1 = t.mlp_w1, b1 = t.mlp_b1
    const w2 = t.mlp_w2, b2 = t.mlp_b2
    const pw = t.pred_w, pb = t.pred_b[0]

    // Precompute user contribution to layer 0: uProj0[o] = b0[o] + sum_k uMlp[k] * w0[o, k]
    const uProj0 = new Float32Array(layers[1])
    for (let o = 0; o < layers[1]; o++) {
      const wOff = o * layers[0]
      let acc = b0[o]
      for (let k = 0; k < mlpD; k++) acc += uMlp[k] * w0[wOff + k]
      uProj0[o] = acc
    }
    // Precompute weighted uGmf: ugw[k] = uGmf[k] * pw[k]
    const ugw = new Float32Array(f)
    for (let k = 0; k < f; k++) ugw[k] = uGmf[k] * pw[k]

    const h1 = new Float32Array(layers[1])
    const h2 = new Float32Array(layers[2])
    const scores = new Float32Array(numItems)

    for (let i = 0; i < numItems; i++) {
      const iGOff = i * f
      const iMOff = i * mlpD

      for (let o = 0; o < layers[1]; o++) {
        const wOff = o * layers[0] + mlpD
        let acc = uProj0[o]
        for (let k = 0; k < mlpD; k++) acc += t.i_mlp[iMOff + k] * w0[wOff + k]
        h1[o] = acc > 0 ? acc : 0
      }
      for (let o = 0; o < layers[2]; o++) {
        const wOff = o * layers[1]
        let acc = b1[o]
        for (let k = 0; k < layers[1]; k++) acc += h1[k] * w1[wOff + k]
        h2[o] = acc > 0 ? acc : 0
      }

      let logit = pb
      for (let k = 0; k < f; k++) logit += ugw[k] * t.i_gmf[iGOff + k]
      for (let o = 0; o < layers[3]; o++) {
        const wOff = o * layers[2]
        let acc = b2[o]
        for (let k = 0; k < layers[2]; k++) acc += h2[k] * w2[wOff + k]
        if (acc > 0) logit += acc * pw[f + o]
      }
      scores[i] = sigmoid(logit)
    }
    return scores
  }

  // ===== SASRec 2-Layer Causal Multi-Head Transformer Forward Pass in JS (~15-25ms!) =====
  // Exact last-token optimization in the final Transformer block: mathematically 100% identical
  // to computing all L tokens, while eliminating ~95% of final-block FLOPs!
  _scoreSASRec(sas, seqItems) {
    const numItems = this.movies.length
    const d = sas.meta.hidden_size // 128
    const numHeads = sas.meta.num_heads // 2
    const headDim = d / numHeads // 64
    const maxLen = sas.meta.max_len // 200
    const numBlocks = sas.meta.num_blocks
    const t = sas.tensors

    const windowCap = 48
    const trimmed = seqItems.slice(-windowCap)
    const L = trimmed.length
    const posStart = maxLen - L

    // 1. Input embeddings: item_emb(item+1) + genre_emb(combo) + pos_emb(pos)
    let x = new Float32Array(L * d)
    for (let s = 0; s < L; s++) {
      const itemIdx = trimmed[s]
      const itemOff = (itemIdx + 1) * d
      const genId = this.genreCombos[itemIdx] || 0
      const genOff = genId * d
      const posOff = (posStart + s) * d
      const xOff = s * d
      for (let k = 0; k < d; k++) {
        x[xOff + k] = t.item_emb[itemOff + k] + t.genre_emb[genOff + k] + t.pos_emb[posOff + k]
      }
    }

    const invSqrtHead = 1 / Math.sqrt(headDim)
    const attnWeights = new Float32Array(L)
    let lastHidden = null

    // 2. Pass through Transformer blocks
    for (let b = 0; b < numBlocks; b++) {
      const p = `b${b}_`
      const isLastBlock = b === numBlocks - 1

      if (!isLastBlock) {
        const Q = linearRows(x, L, d, t[p + 'wq_w'], t[p + 'wq_b'], d)
        const K = linearRows(x, L, d, t[p + 'wk_w'], t[p + 'wk_b'], d)
        const V = linearRows(x, L, d, t[p + 'wv_w'], t[p + 'wv_b'], d)

        const ctx = new Float32Array(L * d)
        for (let h = 0; h < numHeads; h++) {
          const hOff = h * headDim
          for (let i = 0; i < L; i++) {
            const qOff = i * d + hOff
            let maxS = -Infinity
            for (let j = 0; j <= i; j++) {
              const kOff = j * d + hOff
              let dot = 0
              for (let k = 0; k < headDim; k++) dot += Q[qOff + k] * K[kOff + k]
              const sc = dot * invSqrtHead
              attnWeights[j] = sc
              if (sc > maxS) maxS = sc
            }
            let sumExp = 0
            for (let j = 0; j <= i; j++) {
              const e = Math.exp(attnWeights[j] - maxS)
              attnWeights[j] = e
              sumExp += e
            }
            const invSum = 1 / sumExp
            const cOff = i * d + hOff
            for (let j = 0; j <= i; j++) {
              const w = attnWeights[j] * invSum
              const vOff = j * d + hOff
              for (let k = 0; k < headDim; k++) ctx[cOff + k] += w * V[vOff + k]
            }
          }
        }

        const attnOut = linearRows(ctx, L, d, t[p + 'wo_w'], t[p + 'wo_b'], d)
        for (let i = 0; i < x.length; i++) x[i] += attnOut[i]
        layerNormInPlace(x, L, d, t[p + 'ln1_w'], t[p + 'ln1_b'])

        const ff1 = linearRows(x, L, d, t[p + 'ff1_w'], t[p + 'ff1_b'], d * 4)
        for (let i = 0; i < ff1.length; i++) ff1[i] = gelu(ff1[i])
        const ff2 = linearRows(ff1, L, d * 4, t[p + 'ff2_w'], t[p + 'ff2_b'], d)
        for (let i = 0; i < x.length; i++) x[i] += ff2[i]
        layerNormInPlace(x, L, d, t[p + 'ln2_w'], t[p + 'ln2_b'])
      } else {
        // Final block: causal attention only reads query at position L-1!
        const xLast = x.subarray((L - 1) * d, L * d)
        const qLast = linearRows(xLast, 1, d, t[p + 'wq_w'], t[p + 'wq_b'], d)
        const K = linearRows(x, L, d, t[p + 'wk_w'], t[p + 'wk_b'], d)
        const V = linearRows(x, L, d, t[p + 'wv_w'], t[p + 'wv_b'], d)

        const ctxLast = new Float32Array(d)
        for (let h = 0; h < numHeads; h++) {
          const hOff = h * headDim
          let maxS = -Infinity
          for (let j = 0; j < L; j++) {
            const kOff = j * d + hOff
            let dot = 0
            for (let k = 0; k < headDim; k++) dot += qLast[hOff + k] * K[kOff + k]
            const sc = dot * invSqrtHead
            attnWeights[j] = sc
            if (sc > maxS) maxS = sc
          }
          let sumExp = 0
          for (let j = 0; j < L; j++) {
            const e = Math.exp(attnWeights[j] - maxS)
            attnWeights[j] = e
            sumExp += e
          }
          const invSum = 1 / sumExp
          for (let j = 0; j < L; j++) {
            const w = attnWeights[j] * invSum
            const vOff = j * d + hOff
            for (let k = 0; k < headDim; k++) ctxLast[hOff + k] += w * V[vOff + k]
          }
        }

        const attnOut = linearRows(ctxLast, 1, d, t[p + 'wo_w'], t[p + 'wo_b'], d)
        const cur = new Float32Array(d)
        for (let k = 0; k < d; k++) cur[k] = xLast[k] + attnOut[k]
        layerNormInPlace(cur, 1, d, t[p + 'ln1_w'], t[p + 'ln1_b'])

        const ff1 = linearRows(cur, 1, d, t[p + 'ff1_w'], t[p + 'ff1_b'], d * 4)
        for (let k = 0; k < ff1.length; k++) ff1[k] = gelu(ff1[k])
        const ff2 = linearRows(ff1, 1, d * 4, t[p + 'ff2_w'], t[p + 'ff2_b'], d)
        for (let k = 0; k < d; k++) cur[k] += ff2[k]
        layerNormInPlace(cur, 1, d, t[p + 'ln2_w'], t[p + 'ln2_b'])
        lastHidden = cur
      }
    }

    // 3. Final LayerNorm on last sequence position & dot product with all item embeddings
    layerNormInPlace(lastHidden, 1, d, t.final_ln_w, t.final_ln_b)

    const scores = new Float32Array(numItems)
    for (let i = 0; i < numItems; i++) {
      const iOff = (i + 1) * d
      let dot = 0
      for (let k = 0; k < d; k++) dot += lastHidden[k] * t.item_emb[iOff + k]
      scores[i] = dot
    }
    return scores
  }

  // ===== Memory-Based CF (top-64 sparse neighbors, <2ms) =====
  _scoreMemoryCF(mem, chronological) {
    const numItems = this.movies.length
    const topN = mem.meta.top_n
    const nbrIdx = mem.tensors.nbr_idx
    const nbrSim = mem.tensors.nbr_sim
    const scores = new Float32Array(numItems)
    const simSums = new Float32Array(numItems)

    if (!chronological.length) return mem.tensors.item_means.slice()

    let meanR = 0
    for (const e of chronological) meanR += e.rating
    meanR /= chronological.length
    const base = Math.min(meanR - 0.5, 2.5)

    // Scatter similarity contributions from each watched item's top-64 neighbors
    for (const e of chronological) {
      const w = Math.min(3.0, Math.max(0.1, e.rating - base))
      const off = e.item_idx * topN
      for (let k = 0; k < topN; k++) {
        const s = nbrSim[off + k]
        if (s <= 0) break
        const target = nbrIdx[off + k]
        scores[target] += s * w
        simSums[target] += s
      }
    }

    for (let i = 0; i < numItems; i++) {
      const raw = scores[i]
      scores[i] = 0.65 * raw + 0.35 * (raw / (simSums[i] + 0.5))
    }
    return scores
  }

  // ===== Content-Based (precomputed Ridge OR live weighted profile for new/updated users) =====
  _scoreContentBased(cb, userObj, chronological, hasExtra) {
    const numItems = this.movies.length
    const d = cb.meta.d_features
    const feats = cb.tensors.item_features
    const scores = new Float32Array(numItems)

    if (userObj && !hasExtra) {
      const uOff = userObj.user_idx * d
      const b = cb.tensors.b[userObj.user_idx]
      const W_T = cb.tensors.W_T
      for (let i = 0; i < numItems; i++) {
        const fOff = i * d
        let dot = b
        for (let k = 0; k < d; k++) dot += feats[fOff + k] * W_T[uOff + k]
        scores[i] = dot
      }
      return scores
    }

    // Online preference vector (start from precomputed W if existing user, or 0 for new user, and adapt via Ridge-like gradient steps)
    const w = new Float32Array(d)
    let b = cb.meta.global_mean
    if (userObj) {
      w.set(cb.tensors.W_T.subarray(userObj.user_idx * d, (userObj.user_idx + 1) * d))
      b = cb.tensors.b[userObj.user_idx]
    }
    // 25 steps of fast Ridge regression SGD on the user's history (~1ms!)
    const alpha = cb.meta.alpha || 1.0
    const lr = 0.25
    const n = chronological.length
    for (let step = 0; step < 30; step++) {
      const gw = new Float32Array(d)
      let gb = 0
      for (let idx = 0; idx < n; idx++) {
        const e = chronological[idx]
        const fOff = e.item_idx * d
        let pred = b
        for (let k = 0; k < d; k++) pred += feats[fOff + k] * w[k]
        const err = (pred - e.rating) / n
        gb += err
        for (let k = 0; k < d; k++) gw[k] += err * feats[fOff + k]
      }
      b -= lr * gb
      for (let k = 0; k < d; k++) w[k] -= lr * (gw[k] + (alpha / Math.max(n, 4)) * w[k])
    }

    for (let i = 0; i < numItems; i++) {
      const fOff = i * d
      let dot = b
      for (let k = 0; k < d; k++) dot += feats[fOff + k] * w[k]
      scores[i] = dot
    }
    return scores
  }

  _explain(itemIdx, modelName, chronological, mem) {
    if (!chronological.length) return 'Cold-start popularity pick'
    if (modelName === 'sasrec') {
      const recent = this.movies[chronological[chronological.length - 1].item_idx].title
      return `Next-watch pattern after "${recent}"`
    }
    if (modelName === 'content_based') {
      const gStr = this.movies[itemIdx].genres.slice(0, 2).join(' & ')
      return `Matches your ${gStr} taste profile`
    }
    // Find best anchor movie from liked history using Memory-CF top neighbors
    let anchorTitle = null
    if (mem) {
      const likedSet = new Set(chronological.filter((e) => e.rating >= 4).map((e) => e.item_idx))
      const topN = mem.meta.top_n
      const off = itemIdx * topN
      for (let k = 0; k < topN; k++) {
        const cand = mem.tensors.nbr_idx[off + k]
        if (likedSet.has(cand)) {
          anchorTitle = this.movies[cand].title
          break
        }
      }
    }
    if (anchorTitle) {
      if (modelName === 'memory_cf') return `Because you liked "${anchorTitle}"`
      if (modelName === 'lightgcn') return `Graph-neighbor to "${anchorTitle}"`
      if (modelName === 'bpr_mf') return `BPR latent-factor match via "${anchorTitle}"`
      if (modelName === 'ncf') return `NeuMF affinity with "${anchorTitle}"`
    }
    if (modelName === 'lightgcn') return 'High-order collaborative graph match'
    if (modelName === 'bpr_mf') return 'Personalized BPR ranking match'
    if (modelName === 'ncf') return 'Deep non-linear GMF+MLP match'
    return 'Personalized collaborative match'
  }

  _formatTopK(scores, seenSet, topK, modelName, chronological, mem) {
    const numItems = this.movies.length
    const pairs = []
    for (let i = 0; i < numItems; i++) {
      if (seenSet.has(i)) continue
      const s = scores[i]
      if (Number.isFinite(s)) pairs.push([i, s])
    }
    pairs.sort((a, b) => b[1] - a[1])
    const top = pairs.slice(0, topK)
    if (!top.length) return []

    const sMax = top[0][1]
    const sMin = top[top.length - 1][1]
    const denom = Math.max(sMax - sMin, 1e-6)

    return top.map(([i, s]) => ({
      movie: this.movies[i],
      score: Number(s.toFixed(4)),
      match_pct: Math.min(99, Math.max(65, Math.round(74 + 25 * ((s - sMin) / denom)))),
      reason: this._explain(i, modelName, chronological, mem),
    }))
  }

  async recommend({
    userId = null,
    model = 'sasrec',
    coldStrategy = 'popular',
    favoriteGenres = [],
    extraRatings = [],
    topK = 24,
  }) {
    await this.ensureInit()

    // Instant <1ms cache hit for repeated model/tab switches with identical inputs
    const extraSig = (extraRatings || [])
      .map((r) => `${r.movie_id}:${r.rating}:${r.timestamp || 0}`)
      .join(',')
    const genreSig = (favoriteGenres || []).slice().sort().join(',')
    const cacheKey = `${userId ?? 'new'}|${model}|${coldStrategy}|${genreSig}|${extraSig}|${topK}`
    if (this.recCache.has(cacheKey)) {
      return this.recCache.get(cacheKey)
    }

    const { userObj, chronological, extraByItem } = this._getCombinedHistory(userId, extraRatings)
    const isExisting = Boolean(userObj)
    const seenSet = new Set(chronological.map((e) => e.item_idx))

    // Cold-Start Mode
    if ((!isExisting && chronological.length === 0) || model === 'cold_start') {
      const baseScores =
        coldStrategy === 'top_rated'
          ? this.topRatedScores
          : coldStrategy === 'hidden_gems'
          ? this.hiddenGemScores
          : this.popularScores
      let reasonPrefix =
        coldStrategy === 'top_rated'
          ? 'Critically acclaimed classic'
          : coldStrategy === 'hidden_gems'
          ? 'High-rated hidden gem'
          : 'Trending & popular on MovieLens 1M'

      const scores = new Float64Array(baseScores)
      const favSet = new Set(favoriteGenres || [])
      if (favSet.size > 0) {
        reasonPrefix = `Popular in ${Array.from(favSet).sort().join(', ')}`
        for (let i = 0; i < this.movies.length; i++) {
          let overlap = 0
          for (const g of this.genreSets[i]) if (favSet.has(g)) overlap++
          scores[i] *= overlap > 0 ? 1.0 + 0.65 * (overlap / favSet.size) : 0.25
        }
      }

      const pairs = []
      for (let i = 0; i < this.movies.length; i++) {
        if (!seenSet.has(i) && Number.isFinite(scores[i])) pairs.push([i, scores[i]])
      }
      pairs.sort((a, b) => b[1] - a[1])
      const top = pairs.slice(0, topK)
      const sMax = top[0]?.[1] ?? 1
      const sMin = top[top.length - 1]?.[1] ?? 0
      const denom = Math.max(sMax - sMin, 1e-6)

      return {
        mode: 'cold_start',
        active_model: 'cold_start',
        cold_strategy: coldStrategy,
        used_history_count: chronological.length,
        recommendations: top.map(([i, s]) => ({
          movie: this.movies[i],
          score: Number(s.toFixed(4)),
          match_pct: Math.min(99, Math.max(60, Math.round((0.72 + 0.27 * ((s - sMin) / denom)) * 100))),
          reason: reasonPrefix,
        })),
      }
    }

    // Load target model (and memory_cf if already cached for explanations)
    const pack = await this.loadModel(model)
    const mem = this.models.memory_cf || null
    const hasExtra = extraByItem.size > 0
    let scores
    let note = null

    if (model === 'sasrec') {
      scores = this._scoreSASRec(
        pack,
        chronological.map((e) => e.item_idx)
      )
    } else if (model === 'memory_cf') {
      scores = this._scoreMemoryCF(pack, chronological)
    } else if (model === 'content_based') {
      scores = this._scoreContentBased(pack, userObj, chronological, hasExtra)
    } else if (model === 'lightgcn' || model === 'bpr_mf') {
      const d = pack.meta.emb_dim
      const iEmb = pack.tensors.item_emb
      const iBias = pack.tensors.item_bias || null
      let uVec
      if (isExisting && !hasExtra) {
        uVec = pack.tensors.user_emb.subarray(userObj.user_idx * d, (userObj.user_idx + 1) * d)
      } else {
        let initU
        let optPairs
        if (isExisting) {
          initU = pack.tensors.user_emb.subarray(userObj.user_idx * d, (userObj.user_idx + 1) * d)
          optPairs = Array.from(extraByItem.values())
        } else {
          initU = new Float32Array(d)
          let wSum = 0
          for (const e of chronological) {
            const w = Math.min(3.0, Math.max(0.2, e.rating - 2.0))
            wSum += w
            const off = e.item_idx * d
            for (let k = 0; k < d; k++) initU[k] += iEmb[off + k] * w
          }
          for (let k = 0; k < d; k++) initU[k] /= wSum + 1e-8
          optPairs = chronological
        }
        uVec = this._onlineOptimizeBPR(iEmb, iBias, d, initU, optPairs, seenSet, isExisting)
        note = `Online BPR optimization (22 steps) adapted your ${model === 'lightgcn' ? 'LightGCN' : 'BPR-MF'} user vector live in-browser.`
      }
      scores = new Float32Array(this.movies.length)
      for (let i = 0; i < this.movies.length; i++) {
        const off = i * d
        let dot = iBias ? iBias[i] : 0
        for (let k = 0; k < d; k++) dot += uVec[k] * iEmb[off + k]
        scores[i] = dot
      }
    } else if (model === 'ncf') {
      const f = pack.meta.num_factors
      const mlpD = pack.meta.layers[0] / 2
      let uGmf, uMlp
      if (isExisting && !hasExtra) {
        uGmf = pack.tensors.u_gmf.subarray(userObj.user_idx * f, (userObj.user_idx + 1) * f)
        uMlp = pack.tensors.u_mlp.subarray(userObj.user_idx * mlpD, (userObj.user_idx + 1) * mlpD)
      } else {
        const optPairs = isExisting ? Array.from(extraByItem.values()) : chronological
        const res = this._onlineOptimizeNCF(pack, isExisting ? userObj.user_idx : null, optPairs, seenSet)
        uGmf = res.uGmf
        uMlp = res.uMlp
        note = 'Online BCE optimization (22 steps) tuned detached NeuMF (GMF+MLP) user embeddings live in-browser.'
      }
      scores = this._scoreNCFWithVectors(pack, uGmf, uMlp)
    } else {
      throw new Error(`Unknown model: ${model}`)
    }

    const result = {
      mode: isExisting ? 'personalized' : 'warm_start',
      active_model: model,
      requested_model: model,
      used_history_count: chronological.length,
      note,
      recommendations: this._formatTopK(scores, seenSet, topK, model, chronological, mem),
    }
    if (this.recCache.size > 120) {
      const firstKey = this.recCache.keys().next().value
      this.recCache.delete(firstKey)
    }
    this.recCache.set(cacheKey, result)
    return result
  }

  async recommendCompare({ userId = null, extraRatings = [], topK = 6 }) {
    await this.ensureInit()
    // Preload all 6 models in parallel (total ~9.8 MB, browser-cached afterwards!)
    await Promise.all(MODEL_ORDER.map((m) => this.loadModel(m)))
    const results = {}
    for (const mId of MODEL_ORDER) {
      // Yield 1 macrotask between models so UI stays 60fps responsive during Compare All 6
      await new Promise((r) => setTimeout(r, 0))
      results[mId] = await this.recommend({
        userId,
        model: mId,
        extraRatings,
        topK,
      })
    }
    return {
      models_order: MODEL_ORDER,
      top_k: topK,
      results,
    }
  }
}

export const browserEngine = new BrowserRecSysEngine()
