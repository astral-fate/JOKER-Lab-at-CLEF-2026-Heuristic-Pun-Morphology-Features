# Results

## `codabench_leaderboard_export.csv`
The full Codabench export for the JOKER English 2026 Task 1 leaderboard, covering every submitted
run (v3 → v9 and the cross-year ablations). Columns: method/run id, `MAP`, `NDCG@5`, `NDCG@10`,
`NDCG@100`, `recip_rank` (MRR), `P@10`, `num_q`, `num_rel_ret`, `num_rel`.

## Headline numbers

| System | MAP | NDCG@10 | MRR | P@10 | num_rel_ret |
|---|---|---|---|---|---|
| **v9 LGB classifier (single, K=300)** | **0.6140** | 0.6894 | 0.8478 | 0.2781 | 3913 |
| v9 ENS best-5 (K=300) | 0.6061 | 0.6808 | 0.8433 | 0.2749 | 3913 |
| v8 ENS all-7 (K=120) | 0.5987 | 0.6760 | 0.8330 | 0.2754 | 3586 |
| v7 ENS (+ joke format) | 0.5940 | 0.6709 | 0.8310 | 0.2718 | 3586 |
| v3 (basic IR features) | 0.2485 | 0.3140 | 0.4430 | 0.1440 | 3586 |
| Cross-year 3× weight | 0.5267 | 0.6026 | 0.7858 | 0.2368 | 3914 |
| Cross-year uniform | 0.5124 | 0.5890 | 0.7834 | 0.2312 | 3913 |
| BM25 + Anserini baseline | 0.1087 | — | — | — | — |

Evaluated on the official held-out test set: **971 queries, 4,572 total relevant judgments.**
