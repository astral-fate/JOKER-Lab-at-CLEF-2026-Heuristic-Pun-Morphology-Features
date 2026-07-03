# JOKER Lab @ CLEF 2026 — Heuristic Pun-Morphology Features and Tree Ensembles for Humor-Aware IR

Cairo University's system for **JOKER 2026 Task 1: Humor-aware Information Retrieval** (English).

> **Retrieve short humorous documents (puns / wordplay) that are both topically relevant to a query *and* instances of wordplay.**
> A two-stage *retrieve-and-rerank* pipeline: 8 first-stage retrievers (BM25 + dense bi-encoders) feed a 75-feature tree-based learning-to-rank reranker whose **joke-format** and **pun-morphology** features carry most of the gain.

**Best submitted run: `MAP = 0.6140` — 2nd place** on the official Codabench leaderboard, vs. a BM25+Anserini baseline of `0.1087`.

---

## Headline result

| System | MAP | NDCG@10 | MRR | P@10 | Notes |
|---|---|---|---|---|---|
| **v9 LGB classifier (single, K=300)** | **0.6140** | **0.6894** | **0.8478** | 0.2781 | best submission, 2nd on leaderboard |
| v9 ensemble (best-5, rank-avg) | 0.6061 | 0.6808 | 0.8433 | 0.2749 | |
| v8 (+ pun-morphology, K=120) | 0.5987 | 0.6760 | 0.8330 | 0.2754 | |
| v7 (+ joke-format features) | 0.5940 | 0.6709 | 0.8310 | 0.2718 | the single biggest jump |
| v3 (basic IR features) | 0.2485 | 0.3140 | 0.4430 | 0.1440 | LTR over BM25 + dense |
| BM25 + Anserini (public baseline) | 0.1087 | — | — | — | |

Full export: [`results/codabench_leaderboard_export.csv`](results/codabench_leaderboard_export.csv).

<p align="center">
  <img src="figures/fig_map_progression.png" width="70%" alt="MAP across submission rounds"><br>
  <img src="figures/fig_feature_importance.png" width="70%" alt="Top-20 v9 feature importance">
</p>

---

## Key findings

1. **Joke-format features dominate.** With only 25 positive training labels, shallow heuristics that detect *joke morphology* (template openers, punctuation patterns, hyphenated wordplay, length) add **+0.33 MAP** over a generic IR feature baseline — far more than dense semantic features.
2. **Cross-year augmentation hurts.** Adding JOKER 2025's 660 positives *degrades* test MAP by 0.02–0.10, because 2025 uses *conceptual* queries while 2026 uses *lexical* queries (the query word appears in 94% of relevant docs). This is a documented negative result — see [`docs/PIPELINE.md`](docs/PIPELINE.md).
3. **Pool expansion gives a final boost.** Growing the candidate pool from top-120 to top-300 raises the recall ceiling and adds ~+0.015 MAP, with diminishing returns.

---

## Pipeline at a glance

```
              ┌──────────────── Stage 1: candidate generation ────────────────┐
  query  ─▶   │  3× BM25 (lemma k1=1.5/b=.75, lemma k1=1.2/b=.5, Porter stem) │
              │  5× dense bi-encoders (E5-base/large, BGE-base/large, GTE-base)│
              │  → top-300 per retriever → union ≈ 290 docs / query           │
              └───────────────────────────────┬───────────────────────────────┘
                                               ▼
              ┌──────────────── Stage 2: reranking (75 features) ─────────────┐
              │  retrieval scores · dense cosines · lexical overlap ·         │
              │  phonetic · char/morphology · statistical ·                   │
              │  JOKE-FORMAT (jfmt_*) · PUN-MORPHOLOGY (adv_*)                 │
              │  → 7 tree models (LightGBM/XGBoost/HGB/RF) + rank-averaging    │
              └───────────────────────────────┬───────────────────────────────┘
                                               ▼
                              ranked list (Codabench prediction.json)
```

Detailed methodology: [`docs/PIPELINE.md`](docs/PIPELINE.md) · Full feature catalogue: [`docs/FEATURES.md`](docs/FEATURES.md).

---

## Repository layout

```
.
├── README.md
├── LICENSE                     # MIT (code)
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── notebooks/                  # the actual, runnable pipeline (Google Colab / Jupyter)
│   ├── 01_pipeline_v1.ipynb            # early end-to-end prototype
│   ├── 02_pipeline_v2.ipynb            # retriever + caching refactor
│   ├── 03_pipeline_v3_basic_ir.ipynb   # v3: 52 basic IR features (MAP 0.2485)
│   ├── 04_pipeline_v5_to_v9_main.ipynb # MAIN: v5 cross-year, v7 joke-format,
│   │                                   #       v8 pun-morphology, v9 pool=300 (best)
│   └── 05_opensearch_experiments.ipynb # auxiliary OpenSearch retrieval experiments
├── figures/
│   ├── make_figures.py                 # regenerates both paper figures from reported numbers
│   ├── fig_map_progression.png
│   └── fig_feature_importance.png
├── results/
│   └── codabench_leaderboard_export.csv
└── docs/
    ├── PIPELINE.md             # stage-by-stage methodology + ablations
    ├── FEATURES.md             # all 75 features, grouped and defined
    └── REPRODUCE.md            # step-by-step reproduction guide
```

> **Which notebook do I run?** `notebooks/04_pipeline_v5_to_v9_main.ipynb` is the primary artifact — it contains the v5→v9 progression, the cross-year ablation, and the code that produced the best `MAP=0.6140` run. The others are earlier iterations kept for provenance.

---

## Quick start

### 1. Get the data
The corpus and qrels are distributed by the JOKER organisers (not redistributed here):

- Task page: <https://www.codabench.org/competitions/10550/>
- JOKER Lab: <https://joker-project.com/>

Download the **English Task 1 — Retrieval** release and note its path (e.g. a `JOKER 2026 - participants/Task 1 - Retrieval/English Task 1/` folder on Google Drive).

### 2. Environment

**Google Colab (recommended — this is how the runs were produced):**
Open a notebook, select a **GPU runtime (A100 / any CUDA GPU)**, mount Drive, and set `BASE` in the first cell to your data path.

**Local:**
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

### 3. Run
Open `notebooks/04_pipeline_v5_to_v9_main.ipynb`, set the `BASE` path in the setup cell, and run top-to-bottom. It caches BM25 indexes and dense embeddings on first run, extracts features, trains the 7 rerankers, and writes Codabench-format submission ZIPs (`prediction.json` at archive root).

End-to-end runtime ≈ **25–40 min** per configuration on an A100; reruns reuse cached embeddings.

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the exact steps and expected outputs.

---

## Reproducing the paper figures

```bash
cd figures
python make_figures.py      # writes fig_map_progression.png and fig_feature_importance.png
```

The numbers are taken directly from the official Codabench results and the `v9_feature_importance.csv` produced by the main notebook.

---

## Citation

If you use this work, please cite the CLEF 2026 Working Notes paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@inproceedings{emadeldin2026joker,
  title     = {Cairo University at the CLEF 2026 JOKER Track:
               Heuristic Pun-Morphology Features and Tree Ensembles for Humor-Aware Information Retrieval},
  author    = {Emad Eldin, Fatimah},
  booktitle = {Working Notes of CLEF 2026 -- Conference and Labs of the Evaluation Forum},
  series    = {CEUR Workshop Proceedings},
  year      = {2026},
  address   = {Jena, Germany}
}
```

Please also cite the JOKER track overview papers (see [`docs/PIPELINE.md`](docs/PIPELINE.md) for references).

---

## License

- **Code** (notebooks, scripts): [MIT](LICENSE).
- **Paper / figures**: CC BY 4.0, consistent with CEUR-WS.
- **JOKER data**: governed by the organisers' terms; not redistributed in this repository.

## Contact

Fatimah Emad Eldin — Cairo University — `12422024441586@pg.cu.edu.eg`
