# Contribution types from temporal semantic neighbourhoods

Code and data for **“Who Started the Wave? Mapping Scientific Contribution Roles Beyond Citations to
Find Candidate Wave-Forming Papers.”**

Among the papers everyone cites, some are the ones a research wave formed around and some are the
tools, benchmarks and variants the wave used. Citation counts cannot tell the two apart, because
both are heavily cited. This repository holds the evidence that a single untrained number can:
**later-neighbourhood density**, the mean similarity between a paper and the 20 nearest papers
published *after* it, read as a percentile within the paper's own field and year.

On the paper's main contrast — 140 nominated papers, all in the top decile of citations for their
field and year — that one number separates originators from derivatives at **AUC 0.758**, where
their citation counts give 0.635 and a trained nine-feature model gives 0.664. Against an
independent standard built from how citing authors describe a paper, over 2,989,195 citing links,
it reaches 0.576 where citations reach 0.459.

The paper is the reference: section, table and figure numbers here and in the scripts follow the
manuscript as submitted in October 2026. Where a computation differs from the short description
the paper gives of it, the difference is listed under
[Reading the results against the paper](#reading-the-results-against-the-paper).

---

## Quick start

```bash
pip install -r requirements.txt

python verify_numbers.py                  # 130 published numbers, re-read from results/
python code/corpus.py                     # loads the corpus and the nomination lists
python code/fourclass_by_construction.py  # Table 7, left column
python code/cells_frames.py               # Table 7, right column
python code/paper_stats.py                # results/paper_stats.json            (~2 min)
python code/paper_stats2.py               # results/paper_stats2.json           (~2 min)
python code/citation_frames_eval.py       # Table 9, Table S2                   (~6 min)
python code/disruption_index.py           # the disruption index of Section 4.6
python code/examples.py                   # the worked examples of Section 4.1
python code/shap_ranking.py               # the attribution ranking of Section 4.2 (needs lightgbm, shap)
python code/figures_map.py                # figures/fig1_method.png, figures/fig2_map.png
python code/figures_robustness.py         # figures/fig7_robustness.png
```

Everything above runs from the files in this repository, and the scripts under `code/` write back
the result files and figures that are already here. The other scripts need one of three inputs that are too large to redistribute (the
corpus metadata table, the full texts, the embedding matrices), an API key or the network; the
[Code](#code) table says which, and [Inputs not redistributed](#inputs-not-redistributed) says how
to supply them.

`verify_numbers.py` pins 130 numbers of the paper and its Online Resource to the file and JSON path
each was read from, at least one for every table of the paper and for Tables S1 and S2, so a re-run
that no longer reproduces a published value shows up at once. Table S3 is not pinned: its values
are `data/labels/anticipations.json` itself.

---

## The measurement in one paragraph

Each paper is embedded from its title and abstract and compared with a fixed **anchor set** of
15,000 papers drawn at random from its own field — 15,000 cosines per paper instead of 442,506, and
a fixed yardstick, since two papers scored against the same references are comparable. Split the
anchors at the focal paper's date. The mean cosine to the *m* = 20 nearest anchors published
*after* it is **later-neighbourhood density**: high when the work that followed clustered tightly
around the paper, the way a family of follow-ups clusters around a template. The same statistic
computed backwards, over the anchors published *before*, is the control; it carries no signal
(AUC 0.550), which is what distinguishes “a wave formed here” from “this subfield was crowded”.
No value is used raw: the anchor features and the citation count are percentiles within field and
year, and the exceptions are listed [below](#reading-the-results-against-the-paper).

---

## What is here

| Path | What it is |
| --- | --- |
| `code/` | 28 scripts and one pattern file: feature construction, the analyses, the figures |
| `data/features/` | per-paper features for 442,507 arXiv papers in cs.CL, cs.CV, cs.LG, cs.AI |
| `data/labels/` | reference standard A (the nomination lists), the hand-checked anticipations, and three small lists the scripts read |
| `data/frames/` | reference standard B: the citation-frame tables and the hand-coded audit |
| `data/` | three auxiliary tables: semantic-clique features, lead years, disruption index |
| `results/` | one JSON per analysis |
| `figures/` | the three figures of the paper: `fig1_method.png`, `fig2_map.png` and `fig7_robustness.png` are Figs. 1, 2 and 3 |
| `verify_numbers.py` | checks `results/` against the numbers as printed in the paper |

### Data

**`data/features/features_<field>.parquet`** — one row per paper, 442,507 rows over the four fields.

| Column | Meaning |
| --- | --- |
| `arxiv_id`, `published`, `yr` | identifier and date (`aid` repeats `arxiv_id` as a string) |
| `citation_count` | Semantic Scholar count at collection time; 0 where no record was found |
| `after_density` | **later-neighbourhood density**: mean cosine to the 20 nearest anchors published after the paper. Its percentile is the originator axis of the paper |
| `frac_after` | share of the 40 nearest anchors that are later than the paper |
| `prior_nov` | 1 − mean cosine to the 5 nearest anchors published before it |
| `n_before` | number of anchors published before the paper |
| `nbr_mean`, `nbr_p90`, `nbr_max` | mean, 90th percentile and maximum of log(1 + citations) over the 40 nearest anchors |
| `after_cit` | mean log(1 + citations) of the 20 nearest later anchors |

Raw values only. The percentile-within-field-year twins (`r_after_density` and the rest, and `cit`
for the citation count) are computed on load by `code/corpus.py`. `after_density` and `after_cit`
are empty for 826 papers of 2026 that have fewer than 20 later anchors, and `prior_nov` for 126
papers that have fewer than 5 earlier ones.

| File | Contents |
| --- | --- |
| `data/features/meta_<field>.parquet` | identifier, date and citation count in embedding-row order |
| `data/clique.parquet` | the semantic clique of Section 3.3, 50 neighbours from anywhere in the corpus: `year`, `fm` (first-mover share) and `wl` (wake lag, in years), with `r_fm` and `r_wl`, their percentiles within publication year over the whole corpus. Built by `code/build_clique.py` |
| `data/lead_years.parquet` | `lead_years`, a paper's position along the drift of its topic cluster, in years, and `lead_pct`, its percentile within publication year over the whole corpus. Missing for 2016–2019 and for 24% of the corpus. Built by `code/build_lead_years.py` |
| `data/cd_index.parquet` | OpenAlex reference and citer counts for the 169 matched nominations. 154 resolve to an OpenAlex work (`ok`), 125 of those are in the main contrast, and 79 of the 125 have at least one indexed reference. Columns: `oa_id`, `title`, `year` (the OpenAlex record), `n_refs` (indexed references), `cited_by` (OpenAlex citation count), `n_citers_seen` (citers fetched) and `truncated`, `n_i` (citers that cite none of the paper's references), `n_j1` and `n_j5` (citers sharing at least one, at least five of them), `DI1_nok` and `DI5_nok` (the two index variants) |
| `data/labels/nominations.json` | reference standard A: per-list nominations in three classes — `originator`, `popular_derivative`, `underrated`. Section 3.6 of the paper describes how the lists were assembled and curated; `_notes` in the file gives the counts at each step and what a reader needs to square the lists with the paper |
| `data/labels/anticipations.json` | thirteen hand-checked papers whose idea reappeared later and more visibly (Section 5.3; seven are listed in Table S3 of the Online Resource), with both axes and the predicted cell. `table7_row` marks the four that form the forgotten-pioneer row of Table 7 |
| `data/labels/nominated_titles.csv` | titles of the 169 matched nominations, which is all `paper_stats2.py` needs of the corpus table |
| `data/labels/ordinary_sample.json` | the 200 papers that stand for the “ordinary” class in the left column of Table 7 |
| `data/labels/also_scored.json` | identifiers of a further sample scored in the run of the backward-density control; needed to reproduce its percentiles and its count of scored papers |
| `data/frames/frames_papers_open.csv` | reference standard B, one row per cited paper: 13,314 papers of 2016–2021 from the top citation decile with at least one resolved citing link. See the column table below |
| `data/frames/frames_papers.csv` | the separate extraction over the nominated papers that Table 9 uses: 131 papers, 128 with a framed mention, 529,323 links. It locates titles differently from the open-corpus run, so its counts are not a subset of the table above. Its columns are those of the table below, except that citing papers are `n_citers`, `mentions` counts all located mentions, `orig_per_citer` is origin-framing citers over all citers, and the corpus columns are absent |
| `data/frames/audit_sample_coded.tsv` | the 64 framed mentions coded by hand: `frame` is the classifier's label, `hand` is 1 where the cue attaches to the scored reference; `aidn` is the cited paper, `marker` the citation key that was resolved, `file` the citing full text, `sentence` the sentence. 32 of 40 origin frames and 23 of 24 instrument frames are correct, the 0.80 and 0.96 of Section 4.8 |

**Columns of `data/frames/frames_papers_open.csv`.** A *framed mention* is an in-text citation
whose sentence carries a cue of either frame within 120 characters of the marker.

| Column | Meaning |
| --- | --- |
| `aidn`, `yr`, `topic` | arXiv identifier, year, field |
| `citers` | citing papers with a resolved link to this paper; the column sums to 2,989,195 |
| `origin`, `use`, `both`, `none` | mentions framed as origin, as instrument, carrying both cues, or unframed. A mention with both cues counts as framed and as an origin frame (3% of framed mentions) |
| `framed` | framed mentions: `origin + use + both` |
| `citers_framed` | citing papers with at least one framed mention |
| `citers_origin` | citing papers with at least one origin frame |
| `citer_orig_rate` | the **framing rate**: `citers_origin / citers_framed`. Empty where no mention is framed |
| `orig_share` | share of framed mentions that are origin frames |
| `cit`, `citation_count` | impact percentile and raw count |
| `r_after_density`, `r_prior_nov`, `r_frac_after` | feature percentiles, as `corpus.py` computes them |

The evaluated contrast of the paper is built from this table in three steps, which
`code/cells_frames.py` and `code/citation_frames_eval.py` carry out: drop the 106 nominated papers
(13,208 remain); keep papers with at least 10 framed citing papers **and** at least 12 framed
mentions (6,905); take the top and bottom terciles of the framing rate as the origin-framed and
instrument-framed classes (2,305 + 2,302 = **4,607**).

### Where each table and figure comes from

| In the paper | File and key |
| --- | --- |
| Section 3.6 | counts of nominated, matched and contrast papers: `paper_stats.json` `gold`, `contrast`; contested nominations: `paper_stats2.json` `contested` |
| Table 1 | `paper_stats.json` `corpus/by_year`, `corpus/median_citations`; 90th-percentile column: `paper_stats2.json` `impact_threshold_citations_by_year` |
| Section 4.1 | `paper_stats.json` `gold_axis_medians`; `examples.json` |
| Table 2 | `paper_stats.json` `singles_hi_impact`; coverage column: `paper_stats2.json` `coverage_hi_impact` |
| Table 3 | AUC and interval: `paper_stats.json` `singles_hi_impact` for the untrained rows and `models_hi_impact` for the trained ones. Δ, its interval and *p*: `paper_stats2.json` `delta_auc`, stored as the axis minus the row for the citation count and the two trained models, and as O2 minus the axis for the O2 row. Per-fold column: `paper_stats2.json` `pooled_vs_perfold` |
| Section 4.2, Online Resource S6 | leave-one-feature-out: `paper_stats.json` `ablation_full9`; greedy selection: `greedy_ladder`; nested selection, maximum statistic, contested nominations: `paper_stats2.json`; attribution ranking: `nominated_set_summary.json` |
| Table 4 | `paper_stats.json` `per_field` |
| Table 5 | `control_before_after.json` `auc`; the correlation of 0.78 over 17,789 papers: `corr_AD_BD`, `n_corr`; genre block: `paper_stats2.json` `genre_split` |
| Table 6, Online Resource S7 | `centrality_controls.json`: `q1_control_aucs` (the AUC rows), `q1_head_to_head` (differences from the axis; *p* is `p_delta_le_0`), `q3_residual_key_test` (the residual rows; *p* is `p_auc_le_0.5`), `robustness_full_future_window_yr<=2021` and `q4_logistic_lofo` (S7) |
| Table 7 | left column: `fourclass_by_construction.json` `base`; right column: `cells_frames.json` `cells` |
| Table 8 | `baselines_text.json` `auc`, `baselines_delta.json`; its citation row repeats Table 3 (`paper_stats2.json`); disruption index: `disruption_index.json` |
| Section 4.7, Online Resource S2 | grid and forward windows: `robustness_grid.json` `task_a`, `task_b`; exact search: `full_index_probe.json` `full_index/m=200` |
| Fig. 3 | `code/figures_robustness.py`, from the two encoder files (panel a), `robustness_grid.json` (panels b, c) and `centrality_controls.json` (panel d) |
| Table S1 | `ablation_encoders_local.json`, `ablation_encoders_api.json` `models`; its first row is `paper_stats.json` `singles_hi_impact/after_density` |
| Section 4.8 | extraction counts: `citation_frames.json`, `citation_frames_open.json`; the working contrast: `citation_frames_eval.json` `D_attenuation/1` |
| Table 9 | `citation_frames_eval.json` `E_gold_agreement` |
| Table S2, Online Resource S3 | `citation_frames_eval.json` `D_attenuation` (rows ≥ 5 to ≥ 80), `A_within_field_year`, `B_quintiles`, `C_subgroups` |
| Table S3, Online Resource S4 | `data/labels/anticipations.json` |
| Online Resource S5 | `robustness_grid.json` `verification/<field>/pearson_vs_stored` |
| Section 5.3 | `paper_stats2.json` `underrated_placement` |
| Section 5.4 | `paper_stats.json` `normalisation_trap`; backward density raw and normalised (0.697 and 0.550): `control_before_after.json` `auc/before-density (raw)`, `auc/before-density (within-year pct)` |
| Fig. 1, Fig. 2 | `code/figures_map.py` (Fig. 1 is a schematic) |

Other result files: `frames_meta.json` holds arXiv titles and author surnames for 79 of the
nominated papers. It is an input and not a result: `citation_frames.py` builds its title patterns
from these titles (seven of the 79 papers are not in the corpus table) and does not read the surnames;
`influential_citations.json` is an additional check against Semantic Scholar's highly-influential
citations that the paper does not report. Its outcome is negative: the share of a paper's
citations that are highly influential does not separate the two nominated classes (0.532
[0.429, 0.636]), and on a contrast of high against low share among top-decile papers, matched on
citations, the axis is slightly below chance (0.474 [0.463, 0.485]; O2 0.517).

### Code

| Script | What it does | Needs |
| --- | --- | --- |
| `paths.py`, `corpus.py` | every path in one place; the loader of features and nominations, where the percentile normalisation lives | `data/` |
| `embed_corpus.py` | embeds titles and abstracts, one matrix per field | corpus table, API key, `openai` |
| `build_features.py` | the anchor draw and the anchor features | embeddings |
| `build_clique.py` | wake lag and first-mover share from the whole-corpus clique | embeddings (about an hour on 80 cores) |
| `build_lead_years.py` | the `lead_years` feature | embeddings |
| `paper_stats.py` | Tables 2 to 4, thresholds, Section 5.4 | `data/`, `results/fourclass_by_construction.json` |
| `paper_stats2.py` | paired differences, nested selection, the genre split, Table 1 thresholds, Section 5.3 | `data/` |
| `shap_ranking.py` | the attribution ranking of Section 4.2 | `data/`, `lightgbm`, `shap` |
| `control_before_after.py` | backward density on one fresh anchor draw | embeddings |
| `centrality_controls.py` | vocabulary centrality and the residual tests | embeddings |
| `robustness_grid.py` | anchor sizes × neighbourhood sizes × seeds, and forward windows | embeddings, `torch` |
| `ablation_encoders_local.py` | the axis under three open encoders | corpus table, `torch`, `sentence-transformers`, model downloads |
| `ablation_encoders_api.py` | the axis re-embedded with two hosted encoders | corpus table, API key, `openai`, `tiktoken` |
| `baselines_text.py` | Kelly-style and Arts-style text indicators | corpus table |
| `fetch_disruption_index.py` | OpenAlex references and citers of the nominated papers; skips the papers already in `data/cd_index.parquet`, so with the shipped table it fetches nothing | network; optionally set `OPENALEX_MAILTO` to your address for OpenAlex's polite pool |
| `disruption_index.py` | the disruption index and its comparison with the axis | `data/` |
| `influential_citations.py` | the additional Semantic Scholar check | corpus table with an `influential_citation_count` column; `baselines_text.py` run first, for the text-indicator blocks |
| `frames_meta.py` | fetches titles and author surnames of the nominated papers from the arXiv API | network |
| `citation_frames.py` | the frame extractor over the nominated papers; rewrites `code/_frames_pat.txt`, its title patterns | full texts, corpus table, ripgrep |
| `citation_frames_open.py` | the frame extractor over the open pool | full texts, corpus table |
| `citation_frames_eval.py` | Table 9, Table S2 and the checks of Online Resource S3 | `data/` |
| `cells_frames.py` | Table 7, right column | `data/` |
| `fourclass_by_construction.py` | Table 7, left column | `data/` |
| `examples.py` | the worked examples | `data/` |
| `full_index_probe.py` | exact whole-field neighbourhoods against the anchor sample | embeddings |
| `figures_map.py`, `figures_robustness.py` | the three figures | `data/`, `results/` |

---

## Reading the results against the paper

The paper describes each analysis in a sentence or two. These are the places where the code does
something that sentence leaves out or says differently. In every case the published number is the
one the code produces.

**Percentiles.** `corpus.py` ranks the eight anchor features and the citation count within field
and year. Section 3.4 of the paper names two exceptions, ranked within publication year over the
four fields together: `r_wl` and `r_fm`, over the whole corpus, and the backward-density control,
over its reference pool of 400 papers per year per field plus the scored papers. Two more are not
named there: `lead_pct`, ranked like the clique features, and the exact-search check (next item).
Sections 3.5 and 5.4 and the caption of Table 2 speak of within-field-year percentiles throughout;
for the clique features the data follow Section 3.4. Ranked within field and year instead, wake
lag would give 0.664 where Table 2 has 0.681, first-mover share 0.641 where it has 0.651, and O2
0.759 where Table 3 has 0.778.

**Exact search (Section 4.7).** The 0.750 of the paper, with its difference of −0.009
[−0.060, +0.042], ranks the exact-search statistic within year over the pooled fields
(`full_index`). `full_index_probe.json` also holds the same check ranked within field and year
(`full_index_field_year`): 0.765 at the 200 nearest later papers, a difference of +0.007
[−0.019, +0.033]. Either way the anchor sample is not what produces the result.

**Thresholds (Table 7).** The left column uses the cut on the originator axis rounded to 0.77, the
value printed in the caption of Fig. 1; the right column and every other script use 0.772. Two
papers lie between the two cuts: a derivative nomination, Sentence-BERT at 0.771, and one paper of
the ordinary sample (arXiv 2207.04494). At 0.772 the left column would read 0.84 / 0.75 / 0.79 for
conceptual earthquake, 0.57 / 0.67 / 0.61 for popular derivative, 0.09 / 1.00 / 0.17 for forgotten
pioneer and 1.00 / 0.81 / 0.90 for ordinary. The 200 papers of the ordinary row are in
`data/labels/ordinary_sample.json`, drawn among papers up to 2022 whose primary arXiv category is
the field the corpus holds them under.

**The forgotten-pioneer row (Table 7).** Its four papers are flagged in
`data/labels/anticipations.json`: the still-little-cited anticipations with an impact percentile
below one half and an originator percentile above the cut. The caption's “below the impact
threshold” is wider than that. Six of the still-little-cited anticipations are below 0.90, and a
fifth of them is above the cut (arXiv 1711.02604, impact percentile 0.72). With that paper the row
would read 0.11 / 1.00 / 0.20 on five papers, and with all six 0.11 / 0.83 / 0.19. The recall of
this row is a consequence of how the papers were chosen and not a measurement, as the paper says.

**Running at another cut.** `cells_frames.py` reads an optional environment variable `TH_O`; with a
value other than 0.772 it writes `results/cells_frames_th<value>.json` and leaves the published
file alone.

**Evidence thresholds of the citation-frame standard (Section 4.8, Table S2).** Each threshold is
a pair. “At least 5, 10, 20, 30, 50, 80 framed citers” also requires at least 6, 12, 25, 40, 70,
120 framed mentions. With the first condition alone the working contrast would hold 4,721 papers
and not 4,607, and the axis would score 0.577 against 0.576.

**The framing rate.** Its denominator is the citing papers with at least one framed mention, not
all citing papers; the median paper has a framed mention from 11% of its citers. Of the 13,208
scored papers, 12,403 have a framing rate and 805 have no framed mention at all.

**Counts of Section 4.8.** 442,208 of the 442,507 papers have a full text
(`citation_frames_open.json` `n_fulltexts`). Of the 199 nominated identifiers, 159 yield a title
pattern (`code/_frames_pat.txt`): 23 have no title in the corpus table or in `frames_meta.json`,
and 17 have a title of fewer than four usable words. The shipped `frames_meta.json` is the input
of the published run; `frames_meta.py` now asks for all 199 identifiers and would overwrite it,
which would add patterns. For the nominated-set extraction, 210,994 is the
number of full texts in which a title pattern was found (`n_candidate_files`); 197,643 of them
yield a resolved link (`n_citing_files`), and those are the citing papers behind the 529,323
links. The 4,938 vision papers of Online Resource S3 are counted before the nominated papers are
removed; 4,914 remain after. The per-field values of S3 (`C_subgroups`) come from the
within-field-year variant of the contrast (4,592 papers), which is why 113 papers qualify in cs.AI.

**The two extractions.** The nominated papers are located in reference lists by a pattern on up to
seven title words, the open pool by title shingles of five words; marker parsing and frame
classification are shared. Neither run removes a paper's own full text explicitly.

**Publication years.** The nominated-set analyses apply no cut-off on the year. One paper of the
main contrast is from 2024 (arXiv 2408.00714); without it the contrast has 139 papers and the axis
scores 0.764. The same paper has no future centrality and takes the median of the contrast in
Table 6 (`n_missing_rC2_median_filled`).

**A paper among its own neighbours.** `frac_after`, `nbr_mean`, `nbr_p90` and `nbr_max` are taken
over the 40 nearest anchors without removing the paper itself, so a paper that is one of the
15,000 anchors of its field is among its own neighbours: it counts as not later, so its
`frac_after` is at most 39/40, and its own citation count enters the three citedness features.
This touches 22 of the 140 papers of the main contrast (for 18 of them the paper is also the
most-cited neighbour, so `nbr_max` is its own count), four rows of Table 2 and the two trained
models of Table 3. Later-neighbourhood density, `prior_nov`, `after_cit` and `n_before` use
strictly earlier or later anchors and are not affected.

**The semantic clique.** `build_clique.py` takes the 52 most similar papers with a partial sort,
drops the paper itself and keeps the first 50 of the remaining 51 in the order the partial sort
left them, so a clique is 50 of the paper's 51 nearest neighbours and not always the nearest 50.

**The genre split (Table 5).** Resource against method variant is a rule on title fragments
(`paper_stats2.py`), not a hand classification; `negative_genre_listing` gives the membership it
produced.

**Text baselines (Table 8).** The Kelly-style scores are computed for the nominated papers and a
reference sample of 400 papers per field and year and ranked within that sample; the Arts-style
scores are ranked over the whole corpus. The five-reference variant of the disruption index is
defined for 78 of the 79 papers.

**Bootstrap intervals.** Every script draws its own bootstrap, so the same point estimate carries
slightly different intervals in different files: the axis at 0.758 has [0.668, 0.838] in
`paper_stats.json` `singles_hi_impact` (Tables 2, 3 and S1) and [0.672, 0.841] in
`baselines_text.json` and `centrality_controls.json` (Tables 6 and 8). Where two files hold the
same statistic, the table above names the one the paper prints: `paper_stats2.json` `delta_auc`
and not `paper_stats.json` `paired_tests` for Table 3, and `citation_frames_eval.json`
`D_attenuation` and not `citation_frames_open.json` for Table S2. Within `paper_stats.py`,
`centrality_controls.py` and the paired differences of `baselines_text.py`, one generator serves
all statistics in sequence.

**Smaller points.** The 90th-percentile citation counts of Table 1 are truncated to integers
(308.9 prints as 308). The *R*² of 0.349 in Section 4.4 is fitted on the 245,440 papers that carry
no nomination. `coverage/future_window_years_by_year` in `centrality_controls.json` holds,
despite its name, the number of papers in the future window of cs.CL. In `robustness_grid.json`, `seed_sd_at_m20` is a population standard deviation
and `auc_sd_over_seeds` a sample one; the 0.009 of Online Resource S2 is the median of the latter.

**Nomination lists.** `_notes` in `data/labels/nominations.json` gives the counts at each step.
Three things there bear on the paper's numbers. Three identifiers denote a different paper from
the one the entry names; the analysis matches by identifier, so the paper the identifier denotes
is the one analysed. One of the three, arXiv 2010.16061, is a derivative nomination in the main
contrast; without it the contrast has 139 papers and the axis scores 0.752. The two matched
nominations outside the top decile, arXiv 2003.08934 and 2003.10555, have no citation count in the
corpus table (recorded as 0); on all 142 the axis scores 0.759. And per-field results use the field
under which the corpus holds a paper, which is none of the nominating lists for 30 of the 140.

**The attribution ranking (Section 4.2).** `shap_ranking.py` fits a gradient-boosted tree model to
the nine features on the 142 nominations matched before the top-decile restriction, not on the 140
of the main contrast, with missing values set to the median, and explains it on the same papers.
The paper takes one fact from it: `lead_years` ranks third.

**Not in this release.** The collectors that assembled the corpus
table and the full texts (arXiv listings and abstracts through the arXiv API, citation counts from
the Semantic Scholar Academic Graph, full texts converted to plain text from the HTML, PDF or
LaTeX source that arXiv serves); the retrieval index timed in Section 5.5; the pool from which the
64 audited mentions were drawn, which `citation_frames.py` samples with a hash that changes
between runs.

---

## Glossary: names in the files and names in the paper

**Label classes (Section 3.6).** `originator`, `earth`, `earth_quaker`, `n_earth` are the
originator nominations; `popular_derivative`, `popular`, `popd`, `n_popular` the derivative
nominations; `underrated` the third class. `gold` is a working name for the nominated set.
`contested` is a paper nominated in both classes, which goes to originator. `hi_impact` and
`contrast` mark the main contrast: originator against derivative nominations in the top citation
decile, 140 papers, 96 against 44.

**The four types (Section 3.5).** `EARTH-QUAKER` is conceptual earthquake, `POPULAR-DERIV` popular
derivative, `FORGOTTEN-PION` forgotten pioneer, `ORDINARY` ordinary. In `paper_stats.json`,
`earth_quaker` names the label class and not the cell.

**The two axes.** `after_density` is later-neighbourhood density, raw. `r_after_density`, `axis`,
`v1` and `originator` are the originator axis O1, its percentile within field and year;
`thresholds/originator_v1` is θ_O = 0.772. `v2`, “originator axis v2” and `O2` are O2, the mean of
`r_after_density` and `r_wl`. `cit`, `impact`, “own citations”, `own_citations` and `citations` as
a score are the impact axis, the percentile of the citation count within field and year, with
θ_I = 0.90. `topic` is the field, `yr` the year, `aidn` the arXiv identifier without its version. In
`examples.json`, `citations` is the raw count. `earth_nominated` and `popular_nominated` count the
distinct nominated papers of the two classes before matching to the corpus.

**Features (Section 3.3).** `r_<name>` is the percentile of `<name>`. `wl` and `wake_lag` are wake
lag, `fm` and `first_mover` first-mover share. `PURE-4` is the four-feature logistic model
(`frac_after`, `prior_nov`, `after_density`, `n_before`), `FULL-9` the nine-feature one (those
plus `nbr_mean`, `nbr_p90`, `nbr_max`, `after_cit`, `lead_years`); `LOFO` is leave-one-field-out
and `OOF` out-of-fold. In `control_before_after.json`, “after-density”, “before-density” and “after
minus before” (`AD`, `BD` and `DD` in the script and in `corr_AD_BD`) are forward density,
backward density and their difference on the fresh anchor draw. `median_orig_neg` in
`paper_stats2.json` is the median originator-axis percentile of the derivative class, and
`max_statistic/null_free_max_ci` the bootstrap interval of the largest AUC over the eleven
candidate features, with the maximum retaken in every replicate.

**Centrality controls (Section 4.4, Table 6).** `C1` and `rC1` are contemporaneous centrality,
`C2` and `rC2` future centrality (years *y*+3 to *y*+5), `C3` centrality drift.
`auc_residual_nonparametric_grid` is the axis with both centralities removed by rank within the
cells of a 10 × 10 grid; `auc_residual_grid_on_C2_only` and `..._C1_only` remove one of them;
`auc_residual_on_C1_C2` and its `_only` variants are the least-squares version. `q4_logistic_lofo`
and `robustness_full_future_window_yr<=2021` belong to Online Resource S7. The prefixes `q1_` to
`q4_` number the blocks of the script. `C2all` and `rC2all` are centrality to the centroid of all
later years, a supplementary variant. `p_auc_le_0.5` is the share of bootstrap replicates with an
AUC at or below 0.5, `p_delta_le_0` and `p_delta_ge_0` the shares with a paired difference at or
below, at or above zero. `shap_mean_abs` in `nominated_set_summary.json` is the mean absolute
attribution per feature.

**Citation frames (Section 4.8).** `origin` is the origin frame and `use` the instrument frame;
the other columns are in the table above. `origin_framed` and `use_framed` are the two classes of
the contrast, `cut_high` and `cut_low` the tercile cuts, `min_citers` and `min_framed` the evidence
pair. `by_kind` separates author-year (`ay`) from numeric (`num`) citation keys. `n_eligible` is
the number of papers that pass an evidence pair, before the terciles are taken. In
`citation_frames_open.json`, `indexable` counts the pool papers whose title yields at least one
usable five-word shingle and `shingles` the distinct shingles of the index.

**Disruption (Section 4.6).** `DI1_nok` and `DI5_nok` are the index without its *n_k* term, with
*n_j* counting citers that share at least one or at least five references with the paper; `ok`
marks a paper resolved in OpenAlex, `with_references` the 79 with an indexed reference, `truncated`
a citer list cut at 1,000.

**Elsewhere.** In the encoder files, `openai_same_subset` is the reported axis on the same papers
and `spearman_with_openai` its rank correlation with the encoder's axis. In `robustness_grid.json`,
`task_a` is the 45-cell grid and `task_b` the forward-window truncation; `requested_cells` and
`requested_grid` are nine of the 45 cells, which vary one setting at a time around the reported one
(15,000 anchors, *m* = 20, seed 0); `neighbourhood_fraction_pct`
is 100 · *m* / anchors. `r_kelly_forward`, `r_kelly_backward`, `r_kelly_ratio`, `r_arts_new_terms`,
`r_arts_reuse` and `r_arts_reuse_per_term` are the six text indicators of Table 8.

---

## Inputs not redistributed

Three inputs are too large for a repository, and one of them is derived from a commercial API. Set
these environment variables to point the scripts at your own copies:

| Variable | What it is | Default |
| --- | --- | --- |
| `CT_CORPUS` | the metadata table: `arxiv_id`, `title`, `abstract`, `published`, `source_category`, `categories`, `citation_count` for all 442,507 papers (`influential_citations.py` also reads `influential_citation_count`) | `data/dataset.parquet` |
| `CT_FULLTEXT` | one `.txt` per paper, used only by the frame extractors; 442,208 papers have one | `data/fulltext/` |
| `CT_EMBEDDINGS` | one `.npy` matrix per field, named `exp011_<field>_n<rows>.npy` as `embed_corpus.py` writes it (for example `exp011_cs_CL_n72236.npy`), in the row order of `meta_<field>.parquet` | `data/embeddings/` |

All of it is rebuildable from public sources: arXiv listings, abstracts and full texts, Semantic
Scholar citation records, OpenAlex reference records. `code/embed_corpus.py` rebuilds the embedding
matrices with `text-embedding-3-small` over `title. abstract` truncated to 1200 characters, about
$2 for this corpus; `code/build_features.py`, `code/build_clique.py` and
`code/build_lead_years.py` turn those into the feature tables shipped here.

## One reproducibility note

The feature tables here were produced by a version of the feature script that created its random
generator once per batch of fields rather than once per field, so a field processed second in a
batch drew its 15,000 anchors from an advanced generator state. `code/build_features.py` seeds per
field. Re-deriving the axis from the raw embeddings with the per-field seed reproduces these values
exactly in cs.CL and cs.LG and at Pearson *r* = 0.970 and 0.982 in cs.CV and cs.AI. The difference
is one anchor resample. On the main contrast the per-field draw gives 0.744 where the shipped
tables give 0.758, and the two other seeds of the grid at the same setting give 0.766 and 0.741
(`robustness_grid.json` `task_a/requested_cells`); the standard deviation over seeds is 0.011 at
this setting and 0.009 at the median cell of the grid (Online Resource S2). The same note is
Section S5 of the paper's Online Resource 1.

## Licence

Code: MIT (`LICENSE`). Data, results and figures: CC BY 4.0 (`data/LICENSE`). The files hold
identifiers, titles, author surnames (in `results/frames_meta.json`) and derived statistics of
arXiv papers, and the audit sample quotes 64 sentences from citing papers so that the coding can
be checked. Titles, names and quoted sentences remain the work of their authors; the licence
covers the compilation and the derived statistics.

## Citing this work

See `CITATION.cff`. The paper is under review; until it appears, please cite it by title and link this
repository.
