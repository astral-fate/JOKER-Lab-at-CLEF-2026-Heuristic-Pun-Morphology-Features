#!/usr/bin/env python3
"""
Generate the two figures for the JOKER 2026 Task 1 working-notes paper:

  1. fig_map_progression.png  -- test-set MAP across the 7 major submission rounds
  2. fig_feature_importance.png -- top-20 feature importances of the v9 LightGBM model

All numbers are taken directly from the author's own results:
  * MAP progression  -> values reported in the paper / Codabench leaderboard.
  * Feature importance -> "Top ... features (v9 LGB ...)" output in
    `eda data n combined data.ipynb`, i.e. the `v9_feature_importance.csv`
    produced by that notebook (LightGBM `.feature_importances_`, split frequency).

Run:
    python make_figures.py
It writes both PNGs into this folder (and next to the .tex when copied there),
so LaTeX includegraphics finds them.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")                      # headless, no display needed
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent      # same folder as the .tex

# ---------------------------------------------------------------------------
# Consistent, print-friendly styling
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",                # matches the LaTeX body font
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

# ===========================================================================
# FIGURE 1 -- MAP progression across submission rounds
# ===========================================================================
rounds = ["BM25\nbaseline", "v3", "v5", "v7", "v8", "v9\nENS", "v9\nLGB cls"]
map_vals = [0.1087, 0.2485, 0.2270, 0.5940, 0.5987, 0.6061, 0.6140]

# grey by default; v5 (regression) red; the two breakthroughs (v7, v9 LGB cls) green
colors = ["#9aa0a6"] * len(rounds)
colors[rounds.index("v5")]         = "#c0392b"   # regression
colors[rounds.index("v7")]         = "#2e7d32"   # first big jump
colors[rounds.index("v9\nLGB cls")]= "#2e7d32"   # best submission

fig, ax = plt.subplots(figsize=(7.0, 4.0))
bars = ax.bar(rounds, map_vals, color=colors, edgecolor="black", linewidth=0.6, width=0.68)
for b, v in zip(bars, map_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}",
            ha="center", va="bottom", fontsize=9)

ax.set_ylabel("MAP (official Codabench test set)")
ax.set_ylim(0, 0.70)
ax.set_title("Test-set MAP across major submission rounds")
ax.axhline(0.1087, ls="--", lw=0.8, color="#9aa0a6")
ax.text(len(rounds) - 0.5, 0.1087 + 0.006, "BM25 baseline", ha="right",
        va="bottom", fontsize=8, color="#5f6368")

legend = [Patch(facecolor="#2e7d32", edgecolor="black", label="Breakthrough (v7, v9 LGB cls)"),
          Patch(facecolor="#c0392b", edgecolor="black", label="Regression (v5 cross-year)")]
ax.legend(handles=legend, frameon=False, fontsize=8, loc="upper left")

fig.savefig(OUT / "fig_map_progression.png")
plt.close(fig)
print("wrote", OUT / "fig_map_progression.png")

# ===========================================================================
# FIGURE 2 -- Top-20 feature importance, v9 LightGBM model (split frequency)
# ===========================================================================
# (feature, importance) exactly as printed by the v9 cell in
# `eda data n combined data.ipynb`. Top 20 of the reported top 30.
v9_importance = [
    ("cos_e5-large",         199),
    ("adv_wordplay_score",   174),
    ("jfmt_n_excl",          106),
    ("min_edit_dist",        102),
    ("adv_q_count_after_qm",  90),
    ("doc_len_words",         83),
    ("jfmt_score",            79),
    ("jfmt_qm_pos_norm",      69),
    ("cos_bge-large",         66),
    ("norm_edit_dist",        60),
    ("cos_e5-base",           60),
    ("adv_q_in_quote",        59),
    ("rrk_bm25_stem",         56),
    ("tri_jacc",              52),
    ("sc_bm25_lem_k",         50),
    ("jfmt_n_words",          50),
    ("doc_len_chars",         50),
    ("cos_bge-base",          49),
    ("phon_soundex",          41),
    ("qi_in_punchline",       41),
]

# Map each feature to its group (matches the feature-group table in the paper)
GROUP_COLORS = {
    "retrieval":  "#4C72B0",   # sc_/rk_/rrk_ raw retriever scores & ranks
    "dense":      "#55A868",   # cos_ dense cosines
    "lexical":    "#8172B3",   # ov_/q_in_doc/q_token_count
    "phonetic":   "#CCB974",   # phon_
    "char/morph": "#64B5CD",   # tri_/edit distance
    "statistical":"#937860",   # doc_len_/q_len/idf/first_occur/len_ratio
    "jfmt":       "#DD8452",   # joke-format features
    "adv/qi":     "#C44E52",   # pun-morphology + query-in-punchline features
}

def group_of(name: str) -> str:
    if name.startswith("cos_"):                                   return "dense"
    if name.startswith(("sc_", "rk_", "rrk_")):                   return "retrieval"
    if name.startswith("phon_"):                                  return "phonetic"
    if name.startswith("jfmt_"):                                  return "jfmt"
    if name.startswith(("adv_", "qi_")):                          return "adv/qi"
    if name.startswith("ov_") or name in ("q_in_doc", "q_token_count"): return "lexical"
    if name in ("tri_jacc", "tri_recall", "min_edit_dist", "norm_edit_dist"): return "char/morph"
    return "statistical"   # doc_len_*, q_len_words, len_ratio, q_*_idf, first_occur_*

feats  = [f for f, _ in v9_importance][::-1]      # reverse -> largest on top
vals   = [v for _, v in v9_importance][::-1]
groups = [group_of(f) for f in feats]
bar_c  = [GROUP_COLORS[g] for g in groups]

fig, ax = plt.subplots(figsize=(7.2, 6.4))
ax.barh(feats, vals, color=bar_c, edgecolor="black", linewidth=0.5)
for i, v in enumerate(vals):
    ax.text(v + 2, i, str(v), va="center", fontsize=8)

ax.set_xlabel("LightGBM importance (split frequency)")
ax.set_title("Top-20 feature importance (v9 LightGBM, POOL = 300)")
ax.set_xlim(0, max(vals) * 1.12)

# legend only for groups that actually appear
present = [g for g in GROUP_COLORS if g in groups]
handles = [Patch(facecolor=GROUP_COLORS[g], edgecolor="black", label=g) for g in present]
ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right",
          title="feature group", title_fontsize=8)

fig.savefig(OUT / "fig_feature_importance.png")
plt.close(fig)
print("wrote", OUT / "fig_feature_importance.png")
