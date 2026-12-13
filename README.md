# CineLens AI — MovieLens 1M Multi-Algorithm Recommender Suite & Web Demo

A unified, end-to-end movie recommendation codebase and interactive web demo extracted and upgraded from [`tuananhlevan/ml-rec-sys`](https://github.com/tuananhlevan/ml-rec-sys), trained and evaluated on the full **MovieLens 1M** dataset (6,040 users, 3,883 movies, 1,000,209 ratings).

## Included Algorithms (6 Complete Models)

| Model | Category | Implementation Highlights | Checkpoint |
| :--- | :--- | :--- | :--- |
| **SASRec** | Sequential Transformer | Causal Multi-Head Self-Attention + Item, Genre-Combo & Positional Embeddings, Cross-Entropy + OneCycleLR | `saved_models/sasrec.pt` |
| **LightGCN** | Graph Neural Net | 3-layer symmetric normalized bipartite Graph Convolution ($D^{-1/2} A D^{-1/2}$) trained with BPR loss | `saved_models/lightgcn.pt` |
| **Matrix Factorization (BPR)** | Latent Factor | Upgraded from explicit SGD MSE to **Bayesian Personalized Ranking (BPR)** pairwise optimization with item bias | `saved_models/bpr_mf.pt` |
| **NCF (NeuMF)** | Deep Learning | Pretrained GMF + MLP branches fused into Neural Matrix Factorization with dynamic negative sampling | `saved_models/ncf_neumf.pt` |
| **Memory-Based CF** | Classic ML | Item-Item adjusted cosine similarity with co-rating shrinkage & top-30 neighbor weighting (supports live history) | `saved_models/memory_cf.npz` |
| **Content-Based Filtering** | Classic ML | TF-IDF genres + release decade + director/overview keywords with per-user Ridge Regression (supports live history) | `saved_models/content_based.npz` |

## Verified Benchmark Results (MovieLens 1M — Full-Catalog Ranking across 3,883 Movies)

All 6 models are trained and evaluated under **three standard evaluation protocols** (full results stored in `saved_models/benchmark_results.json`):

### 1. Random Per-User 80/20 Split
*(Matches classic collaborative filtering benchmarks; 800,193 train / 200,016 test)*

| Model | NDCG@20 | Recall@20 | MRR@20 | Precision@20 | NDCG@10 | Train Time (RTX 5060 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGCN** | **0.3752** | **0.2449** | **0.6299** | **0.2889** | **0.3899** | 182.7s |
| **Matrix Factorization (BPR)** *(upgraded from SGD)* | 0.3389 | 0.2127 | 0.5876 | 0.2646 | 0.3543 | 30.7s |
| **NCF (NeuMF)** | 0.3306 | 0.2093 | 0.5703 | 0.2610 | 0.3437 | 49.4s |
| **Memory-Based CF** | 0.2262 | 0.1397 | 0.4523 | 0.1768 | 0.2376 | 43.0s |
| **SASRec** *(sequential model evaluated on random split)* | 0.1045 | 0.0864 | 0.2377 | 0.0769 | 0.0987 | 93.5s |
| **Content-Based Filtering** | 0.0183 | 0.0119 | 0.0535 | 0.0148 | 0.0180 | 3.5s |

### 2. Leave-One-Out (Temporal Next-Item) Split *(Web Demo Production Checkpoints — 99.4% Data)*
*(Latest item per user held out for test: 994,169 train / 6,040 test — used as active checkpoints in `saved_models/`)*

| Model | NDCG@10 | HitRate@10 | MRR@10 | NDCG@20 | HitRate@20 | Train Time (RTX 5060 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SASRec** | **0.1980** | **0.3353** | **0.1561** | **0.2241** | **0.4387** | 108.4s |
| **Matrix Factorization (BPR)** | 0.0417 | 0.0808 | 0.0301 | 0.0558 | 0.1369 | 40.5s |
| **LightGCN** | 0.0409 | 0.0818 | 0.0287 | 0.0552 | 0.1384 | 292.8s |
| **NCF (NeuMF)** | 0.0351 | 0.0707 | 0.0244 | 0.0479 | 0.1220 | 65.3s |
| **Memory-Based CF** | 0.0252 | 0.0531 | 0.0168 | 0.0346 | 0.0909 | 50.9s |
| **Content-Based Filtering** | 0.0033 | 0.0073 | 0.0021 | 0.0047 | 0.0129 | 4.9s |

### 3. Temporal Per-User 80/20 Split
*(Chronological earliest 80% train / latest 20% test — zero future leakage for all 6 models)*

| Model | NDCG@10 | NDCG@20 | Recall@20 | MRR@20 | Train Time (RTX 5060 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SASRec** *(Next-item LOO NDCG@10: 0.2221, HR@10: 0.3868)* | **0.2703** | **0.2751** | **0.2223** | **0.4850** | 88.6s |
| **LightGCN** | 0.1400 | 0.1486 | 0.1197 | 0.2858 | 323.7s |
| **Matrix Factorization (BPR)** | 0.1390 | 0.1443 | 0.1077 | 0.2892 | 30.6s |
| **NCF (NeuMF)** | 0.1304 | 0.1373 | 0.1043 | 0.2717 | 47.5s |
| **Memory-Based CF** | 0.1303 | 0.1337 | 0.0936 | 0.2716 | 41.3s |
| **Content-Based Filtering** | 0.0200 | 0.0206 | 0.0141 | 0.0533 | 2.8s |

## Folder Structure

```
movielens-1m-recsys/
├── data/
│   ├── ml-1m/                 # Original MovieLens 1M (movies.dat, ratings.dat, users.dat)
│   └── metadata/              # Enriched IMDb/TMDb links, poster URLs, synopses & credits
├── src/
│   ├── data_loader.py         # Unified ML-1M loader, temporal 80/20 split, enriched metadata
│   ├── metrics.py             # Full-catalog Top-K metrics (NDCG, Recall, Precision, MRR, HR)
│   ├── cold_start.py          # Cold-start strategies (Bayesian Popularity, Top-Rated, Hidden Gems, Genre boost)
│   ├── train_all.py           # Reproducible training & evaluation pipeline for all 6 models
│   ├── inference.py           # Unified multi-model inference engine (old users + cold/warm-start new users)
│   └── models/                # sasrec.py, lightgcn.py, bpr_mf.py, ncf.py, memory_cf.py, content_based.py
├── saved_models/              # All 6 trained model checkpoints + id_mappings.json + benchmark_results.json
├── web_demo/
│   ├── backend/app.py         # FastAPI server hosting inference API + compiled React frontend
│   └── frontend/              # React + Vite cinematic UI
└── run_demo.sh                # 1-command launcher
```

## Quick Start

### 1. Run the Web Demo (uses pre-trained checkpoints in `saved_models/`)

```bash
chmod +x run_demo.sh
./run_demo.sh
```

Then open **http://localhost:8000** in your browser!

### 2. Re-train / Benchmark All 6 Models from Scratch (optional)

```bash
# Default: Temporal 80/20 (saves production checkpoints to saved_models/)
python src/train_all.py

# Run all 3 evaluation protocols (Temporal 80/20, Random 80/20, Leave-One-Out)
python src/train_all.py --splits temporal random loo --benchmark_only
```

Or train a subset of models on a specific split:

```bash
python src/train_all.py --splits random --models bpr_mf lightgcn sasrec
```

## Web Demo Features

- **Sign In as Existing User (Old User)**: Enter any MovieLens 1M User ID (`1`–`6040`), jump to a **Random User**, or pick from 6 curated personas. Switch seamlessly between all 6 trained models or view them side-by-side in **Compare All 6 Models** mode.
- **Sign In as New User (Cold-Start → Warm-Start)**: Explore Bayesian Popularity, Critically Acclaimed, Hidden Gems, favorite-genre boosts, and 1-click classic movie onboarding. Rate any movie to immediately unlock live Warm-Start personalization across all 6 models!
- **Dynamic History & Online Optimization**: Quick-rate on hover or inside movie modals (persisted in SQLite with Undo & Reset support). Updates SASRec, Memory-CF, and Content-Based live, plus runs **25-step Online BPR/BCE Optimization** on detached user vectors for LightGCN, BPR-MF, and NCF (NeuMF).
- **Three Views**: **Suggestions** (Single Model + Compare All 6 + Surprise Me), **History** (genre stats, chronological ratings, Undo/Reset), and **All Movies** (searchable, filterable catalog of all 3,883 MovieLens 1M titles).
- **Interactive 3-Protocol Benchmark Explorer**: Switch between **Random 80/20**, **Leave-One-Out**, and **Temporal 80/20** metrics live on the model cards, Compare All 6 view, or open the full **Benchmarks** comparison modal from the navbar.
- **Real Movie Posters & External Redirects**: Real IMDb/Amazon CDN movie posters with automatic MM-ML-1M fallback, plus direct links on every movie to **IMDb**, **JustWatch (Where to Watch)**, **TMDb**, and **YouTube Trailers**.
