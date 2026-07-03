# Pipeline & Methodology

This document describes the two-stage retrieve-and-rerank system, the version-by-version
progression, and the ablations, mirroring the CLEF 2026 Working Notes paper.

## 1. Task

JOKER 2026 Task 1 is **humor-aware information retrieval** (English). Given a short query `q`
(usually a single word), return a ranked list (up to 1,000) of documents from a fixed corpus.
A document is relevant only if it is **both** (a) topically related to `q` **and** (b) itself an
instance of wordplay. Evaluation follows TREC conventions; the primary metric is **MAP**,
with NDCG@{5,10,100}, MRR, and P@10 reported alongside.

**Dataset (English):**

| | |
|---|---|
| Corpus documents | 96,603 |
| Median doc length | 16 words / 94 chars |
| Training queries / positives | 10 queries, 25 positive qrels (mean 2.5/query) |
| Test queries | 972 (no released qrels; 4,572 relevant per Codabench) |
| Train/test query overlap | 0 |

A defining property: the query word appears literally in **94%** of relevant 2026 documents, so
the binding difficulty is *distinguishing jokes from encyclopedic/definitional distractors* that
share the same vocabulary — which is exactly what the joke-format and pun-morphology features target.

## 2. Stage 1 — Candidate generation

Eight first-stage retrievers, top-300 each, unioned into ≈290 docs/query.

**BM25 variants (over different token streams; stopwords removed):**
1. lemma-tokenised, `k1=1.5, b=0.75`
2. lemma-tokenised, `k1=1.2, b=0.50`
3. Porter-stemmed, `k1=1.5, b=0.75`

**Dense bi-encoders (no task-specific fine-tuning; L2-normalised, cosine similarity):**
`E5-base-v2`, `E5-large-v2`, `BGE-base-en-v1.5`, `BGE-large-en-v1.5`, `GTE-base`.
E5 models use the `"query: "` / `"passage: "` prefixes.

## 3. Stage 2 — Reranking

Each `(query, document)` pair → **75 features** (see [`FEATURES.md`](FEATURES.md)), fed to seven
tree models whose per-query ranks are averaged:

- LightGBM LambdaRank (listwise)
- LightGBM binary classifier ← **best single model**
- XGBoost `rank:ndcg`
- 3× `HistGradientBoostingClassifier` variants
- Random Forest

The best *submitted* run is the **single LightGBM classifier** on the expanded pool, which
outperforms every rank-averaged ensemble.

### Hyperparameters
- **LightGBM LambdaRank / classifier:** 500 trees, lr 0.03, 15 leaves, `min_child_samples=10`,
  `reg_alpha=reg_lambda=0.5`, subsample 0.85, `colsample_bytree=0.8`.
- **XGBoost:** `rank:ndcg`, 500 trees, lr 0.03, max_depth 5.
- **HGB variants:** 400–600 iterations, lr 0.03–0.08.
- **Random Forest:** 500 trees, max_depth 10.
- Seeds fixed (`random_state=42`) where applicable.

## 4. Version progression

| Version | What changed | Features | MAP |
|---|---|---|---|
| BM25+Anserini | public baseline | — | 0.1087 |
| **v3** | LTR over BM25 + 5 dense retrievers | 52 | 0.2485 |
| **v5** | cross-year augmentation with JOKER 2025 (660 positives) | 52 | 0.2270 / 0.5124–0.5267* |
| **v7** | **+ joke-format (`jfmt_*`) features** | 75 | 0.5940 |
| **v8** | **+ pun-morphology (`adv_*`) features** | 100** | 0.5987 |
| **v9** | expand candidate pool top-120 → top-300 | 100** | **0.6140** |

\* v5 has multiple reported configurations; all regress relative to the 2026-only baseline (see §5.1).
\** v7 froze the count reported in the paper at 75 "active" features; v8/v9 add advanced columns, some
of which are near-constant. The paper reports the effective 75-feature description; the notebook
materialises up to ~100 columns. See [`FEATURES.md`](FEATURES.md) for the exact mapping.

The single biggest jump is **v3 → v7 (+0.33 MAP)** from adding joke-format features — the central
empirical result of the paper.

## 5. Ablations

### 5.1 Cross-year augmentation *hurts* (negative result)
Adding JOKER 2025 English (660 positives across 12 queries) *decreased* MAP by 0.08–0.10:

| Configuration | Positives | MAP |
|---|---|---|
| 2026 only, expanded pool | 25 | 0.6097 |
| + 2025, 2026 rows weighted 3× | 685 | 0.5267 |
| + 2025, uniform weights | 685 | 0.5124 |

**Why:** distribution shift. 2025 queries are *conceptual* (`"colors"` → relevant docs use `"blue"`,
`"red"`, `"hue"`), whereas 2026 queries are *lexical* (the query word appears in 94% of relevant docs).
Training on the union shifts feature importance toward dense cosines and away from the lexical/positional
signals the 2026 task rewards. Feature-importance rank shifts confirm this (`jfmt_*`, `adv_*`, lexical
features drop; `*_bge`/`*_gte` dense features rise).

### 5.2 Feature-group ablation
| Configuration | MAP | Δ |
|---|---|---|
| Public BM25 (Anserini) | 0.1087 | — |
| Basic IR features (v3) | 0.2485 | +0.140 |
| + Joke-format (v7) | 0.5940 | +0.485 |
| + Pun-morphology (v8) | 0.5987 | +0.490 |
| + Pool expansion K=300 (v9 ens) | 0.6061 | +0.497 |
| + LGB classifier (v9 best) | **0.6140** | **+0.505** |

### 5.3 Pool size & recall ceiling
- K=120 pool retrieves 3,586 / 4,572 relevant (**78.4% recall**).
- K=300 pool retrieves ~3,912 / 4,572 relevant (**85.6% recall**).
- At MAP 0.6140 against an 85.6% ceiling, the reranker achieves ≈72% ranking efficiency relative to
  the retrievable relevant set.

## 6. Known limitations
1. Heuristic features are **English-specific** and tied to English joke conventions.
2. Only 10 training queries → very limited statistical power for hyperparameter selection.
3. An **LLM-as-a-feature** (0-shot pun-relevance scoring, e.g. Qwen3 via NVIDIA NIM) was designed but
   not deployed in the submission window; it is the most promising near-term extension.

## References (see paper for full list)
- Ermakova et al., *Overview of the JOKER track* (CLEF 2024 / 2025 / 2026).
- Miller et al., *SemEval-2017 Task 7: Detection and Interpretation of English Puns*.
- Ke et al., *LightGBM*; Chen & Guestrin, *XGBoost*; Burges, *From RankNet to LambdaMART*.
- Wang et al., *E5*; Xiao et al., *BGE*; Li et al., *GTE*; Reimers & Gurevych, *Sentence-BERT*.
