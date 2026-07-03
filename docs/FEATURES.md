# Feature Catalogue

Each `(query, document)` pair is described by a feature vector fed to the Stage-2 rerankers.
The paper reports a **75-feature** description grouped as below. The main notebook
(`04_pipeline_v5_to_v9_main.ipynb`) materialises up to ~100 columns; the extra `adv_*` columns
beyond the paper's summary are near-constant or highly correlated and contribute little
importance. Feature names below are exactly as they appear in the notebooks.

## Summary (paper grouping, 75 features)

| Group | Count | Prefix | Purpose |
|---|---|---|---|
| Retrieval scores | 24 | `sc_` `rk_` `rrk_` | raw score, rank, reciprocal-rank for each of the 8 retrievers |
| Dense cosines | 5 | `cos_` | explicit cosine similarity per dense model |
| Lexical overlap | 6 | `ov_` `q_in_doc` `q_token_count` | query-term recall/Jaccard, substring match |
| Phonetic | 4 | `phon_` | Soundex / Metaphone / NYSIIS matches |
| Character / morphology | 4 | `tri_` `*_edit_dist` | trigram Jaccard/recall, Levenshtein distance |
| Statistical | 7 | `doc_len_` `q_len_` `q_*_idf` `first_occur_` `len_ratio` | lengths, IDF, query-word position |
| **Joke format (`jfmt_`)** | 15 | `jfmt_` `qi_` | template openers, punctuation, structure |
| **Pun morphology (`adv_`)** | 10 | `adv_` | hyphenation, single-letter-dash, caps play, quotes |

The two bold groups are the empirical contribution of this work.

---

## 1. Retrieval scores (`sc_` / `rk_` / `rrk_`, ×8 retrievers)
For each of the 8 first-stage retrievers `{bm25_lem, bm25_lem_k, bm25_stem, e5-base, bge-base,
gte-base, e5-large, bge-large}`:
- `sc_<ret>` — raw retriever score (0 if not retrieved)
- `rk_<ret>` — rank (9999 if not retrieved)
- `rrk_<ret>` — reciprocal rank `1/(1+rank)`

## 2. Dense cosines (`cos_`, ×5)
`cos_e5-base`, `cos_bge-base`, `cos_gte-base`, `cos_e5-large`, `cos_bge-large` —
cosine similarity recomputed from cached embeddings (more precise than first-stage ranks alone).

## 3. Lexical overlap
`ov_lemma_jacc`, `ov_stem_jacc`, `ov_lemma_recall`, `ov_stem_recall`,
`q_in_doc` (query string appears verbatim), `q_token_count` (# query tokens present).

## 4. Phonetic
`phon_soundex`, `phon_metaphone`, `phon_nysiis` (any query/doc token phonetic-code match),
`phon_count_metaphone` (count of Metaphone matches). Approximates homophony — a core pun signal.

## 5. Character / morphology
`tri_jacc`, `tri_recall` (character-3-gram Jaccard/recall),
`min_edit_dist`, `norm_edit_dist` (min / normalised Levenshtein of query vs any doc token).

## 6. Statistical
`doc_len_words`, `doc_len_chars`, `q_len_words`, `len_ratio`,
`q_avg_idf`, `q_max_idf`,
`first_occur_pos`, `first_occur_norm` (position of the query word; `first_occur_norm` was the
strongest v3 feature, r≈0.14), `occur_in_last_half`.

## 7. Joke-format features (`jfmt_` / `qi_`) — introduced in v7
Fire on the **surface signatures of jokes**, independent of query identity.

| Feature | Meaning |
|---|---|
| `jfmt_template_match` | matches an opener template (*Why did / What do you call / Knock knock / I used to / …*) |
| `jfmt_starts_qword` | starts with a question word |
| `jfmt_has_q`, `jfmt_n_q`, `jfmt_qm_pos_norm` | has `?`, count, normalised position |
| `jfmt_has_q_then_text` | `?` followed by punchline text |
| `jfmt_ends_q`, `jfmt_ends_excl`, `jfmt_ends_punct_punchy` | ends with `?` / `!` / punchy punctuation |
| `jfmt_n_excl` | count of `!` |
| `jfmt_punchline_struct` | classic setup-then-punchline (two-sentence) structure |
| `jfmt_is_short`, `jfmt_is_very_short`, `jfmt_n_words` | length indicators (≤30 / ≤15 words) |
| `jfmt_caps_words` | intra-word capitalisation / all-caps token counts |
| `jfmt_score` | composite: `0.35·T + 0.20·O + 0.15·E + 0.15·Q + 0.10·S + 0.05·min(1,N)` |
| `qi_in_punchline`, `qi_in_setup`, `qi_in_both` | where the query word occurs |
| `qi_is_last_word`, `qi_q_in_first_third`, `qi_q_in_last_third`, `qi_count` | query-word position/count |

`jfmt_score` composite terms: `T`=template match, `O`=starts with question word, `E`=ends with `!`,
`Q`=has `?` then punchline, `S`=short (≤30 words), `N`=count of `?`.

**Lift on the 25 positive qrels** (positive-rate ÷ corpus-rate): `jfmt_ends_excl` 24.2×,
`jfmt_has_q_then_text` 19.6×, `jfmt_punchline_struct` 19.6×, `jfmt_template_match` 14.7×.

## 8. Pun-morphology features (`adv_`) — introduced in v8
Encode the **mechanics of wordplay** rather than the joke template. Inspired by observed relevant
docs: `"rest-ability!"`, `"hue-mor with his colors"`, `"he just said 'a-' and left!"`, `"A-mobile!"`, `"AHHHHH!"`.

| Feature | Meaning |
|---|---|
| `adv_n_hyphenated`, `adv_has_hyphenated`, `adv_hyphen_per_word` | hyphenated-token counts/ratio |
| `adv_has_sl_dash`, `adv_n_single_letter_dash` | single-letter-plus-dash pattern (`"a-rupt"`, `"A-mobile"`) |
| `adv_q_as_prefix_hyphen`, `adv_q_as_suffix_hyphen`, `adv_q_in_hyphen_word` | query word inside hyphenated tokens |
| `adv_q_morph_play`, `adv_q_in_first_letter_dash` | `"q[0]-X"` morphological play |
| `adv_n_q_variants` | doc tokens containing the query as substring (`"hue"` → `"hue-mor"`) |
| `adv_n_quotes`, `adv_has_quote`, `adv_q_in_quote` | quoted-speech spans (puns often quote a speaker) |
| `adv_n_repeated_chars` | repeated characters (`"AHHHHH"`) |
| `adv_n_intra_caps`, `adv_has_caps_play`, `adv_n_all_caps_words` | capitalisation play |
| `adv_is_two_sentence`, `adv_n_sentences`, `adv_avg_sent_len` | sentence structure |
| `adv_q_count_total`, `adv_q_count_after_qm` | query occurrences (total / after a `?`) |
| `adv_wordplay_score` | composite wordplay score |

**Lift on the 25 positive qrels:** `adv_has_sl_dash` 38.9×, `adv_is_two_sentence` 7.0×,
`adv_wordplay_score` 3.5×, `adv_has_quote` 3.2×.

---

## Empirical importance (v9 LightGBM, split frequency)
Top features in the final v9 model (see `figures/fig_feature_importance.png`):
`cos_e5-large`, **`adv_wordplay_score`**, **`jfmt_n_excl`**, `min_edit_dist`,
**`adv_q_count_after_qm`**, `doc_len_words`, **`jfmt_score`**, **`jfmt_qm_pos_norm`**,
`cos_bge-large`, `norm_edit_dist`, … — i.e. dense cosines rank highly, but joke-format and
pun-morphology features occupy many of the top slots, which is the direct counterpart of the
+0.33 MAP gain they provide.
