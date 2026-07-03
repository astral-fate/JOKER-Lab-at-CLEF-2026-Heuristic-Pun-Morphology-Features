# Reproduction Guide

Step-by-step instructions to reproduce the best `MAP = 0.6140` run and the ablations.

## 0. Prerequisites
- A **CUDA GPU** for dense encoding (runs were done on an NVIDIA A100 40 GB in Google Colab Pro).
  CPU-only works but dense-embedding computation will be slow.
- Python 3.10–3.12 with the packages in [`../requirements.txt`](../requirements.txt).
- The JOKER 2026 **English Task 1 — Retrieval** data (corpus JSON, train queries, qrels).
  Obtain it from the organisers — it is **not** redistributed here:
  - Codabench: <https://www.codabench.org/competitions/10550/>
  - JOKER project: <https://joker-project.com/>

## 1. Get the data & set the path
Place the release somewhere accessible and note the folder that contains the corpus and query files,
e.g. on Google Drive:

```
/content/drive/MyDrive/.../JOKER 2026 - participants/Task 1 - Retrieval/English Task 1/
```

Every notebook's **setup cell** defines:

```python
BASE = Path('<path to English Task 1>')
OUT  = BASE / 'outputs'          # all caches, models, submissions land here
```

Edit `BASE` to your path. All other paths derive from it.

## 2. Environment

### Google Colab (recommended)
1. Upload `notebooks/04_pipeline_v5_to_v9_main.ipynb` (or open it from the repo).
2. Runtime → Change runtime type → **GPU**.
3. Run the mount + setup cells; dependencies install inline.

### Local
```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','punkt','punkt_tab']]"
jupyter lab
```

## 3. Run order

| Notebook | Produces |
|---|---|
| `03_pipeline_v3_basic_ir.ipynb` | v3 features + submission (MAP 0.2485) — the basic-IR baseline |
| `04_pipeline_v5_to_v9_main.ipynb` | **v5, v7, v8, v9** submissions + `v9_feature_importance.csv` + the cross-year ablation |

Running `04_...main.ipynb` top-to-bottom will, per stage:
1. Load corpus + queries from the official JSON.
2. Build/reuse cached **BM25 indexes** and **dense embeddings** (first run computes; later runs reuse `OUT/cache*`).
3. Build the candidate pool (`POOL_K = 120` for v7/v8, `300` for v9).
4. Extract the feature matrices (`X_train.parquet`, `X_test.parquet`).
5. Train the 7 rerankers and save them under `OUT/models*`.
6. Write Codabench submission ZIPs.

**Runtime:** ≈25–40 min end-to-end per configuration on an A100; reruns are much faster thanks to
disk-cached embeddings.

## 4. Expected key outputs
- Submission archives named like `TeamX_Task1_v9_lgb_cls__test.zip` (each a ZIP with a single
  `prediction.json` at the root — fields: `run_id`, `manual`, `qid`, `docid`, `rank`, `score`).
- `OUT/v9_feature_importance.csv` — LightGBM split-frequency importances (feeds the paper figure).
- The best single model is `lgb_cls` on the `POOL_K=300` pool → **MAP 0.6140**.

## 5. Submitting to Codabench
Upload the produced ZIP at <https://www.codabench.org/competitions/10550/>. The leaderboard returns
MAP, NDCG@{5,10,100}, MRR, P@10, and `num_rel_ret` — matching
[`../results/codabench_leaderboard_export.csv`](../results/codabench_leaderboard_export.csv).

## 6. Regenerating the paper figures
```bash
cd figures
python make_figures.py
```
`fig_map_progression.png` uses the reported leaderboard MAPs; `fig_feature_importance.png` uses the
v9 top-20 importances. To rebuild the figure from **your** freshly trained model instead of the
recorded numbers, load `OUT/models*/lgb_cls.pkl` (or `v9_feature_importance.csv`) and plot
`.feature_importances_` — see the snippet in the notebook's feature-importance cell.

## 7. Reproducibility notes
- Seeds are fixed (`random_state=42`) where the estimator supports it. Dense encoders and some
  LightGBM/XGBoost internals may still introduce tiny run-to-run variation; MAP should be stable to
  ~±0.001.
- With only 10 training queries, in-sample metrics are near-perfect (MAP≈1.0) and are **not**
  indicative of test performance — always evaluate on Codabench.
