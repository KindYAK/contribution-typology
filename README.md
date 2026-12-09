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
independent standard built from how citing authors describe a paper, over 2,989,195 citing links
and with no model in the loop, it reaches 0.576 where citations reach 0.459.

Everything below runs from the files in this repository. The three inputs that are too large to
redistribute — the corpus metadata table, the full texts and the embedding matrices — are only
needed to rebuild the features from scratch; see [Inputs not redistributed](#inputs-not-redistributed).

---

## Quick start

```bash
pip install -r requirements.txt

python verify_numbers.py           # 63 published numbers, re-read from results/
python code/corpus.py              # loads the corpus and the nomination lists
python code/paper_stats.py         # regenerates results/paper_stats.json  (~4 min)
python code/cells_frames.py        # the four-cell table against the citation-frame standard
python code/figures_map.py         # figures/fig1_method.png, figures/fig2_map.png
python code/figures_robustness.py  # figures/fig7_robustness.png
```

`verify_numbers.py` pins every headline number of the paper and its Online Resource to the file and
JSON path it came from, so a re-run that no longer reproduces a published value is visible immediately.

Section, table and figure numbers in this file and in the scripts follow the manuscript as submitted
in October 2026.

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
Every value is used as a percentile within field and year, never raw.

---

## What is here

| Path | What it is |
| --- | --- |
| `code/` | 25 scripts: feature construction, the analyses, the figures |
| `data/features/` | per-paper features for 442,507 arXiv papers in cs.CL, cs.CV, cs.LG, cs.AI |
| `data/labels/` | reference standard A — the nomination lists, and the hand-checked anticipations |
| `data/frames/` | reference standard B — the citation-frame tables and the hand-coded audit |
| `data/` | three auxiliary tables: semantic-clique features, lead years, disruption index |
| `results/` | one JSON per analysis; every number in the paper is in here |
| `figures/` | the three figures of the paper: `fig1_method.png`, `fig2_map.png` and `fig7_robustness.png` are Figs. 1, 2 and 3 |
| `verify_numbers.py` | checks `results/` against the numbers as printed in the paper |

### Data

**`data/features/features_<field>.parquet`** — one row per paper, `442,507` rows in total across the
four fields.

| Column | Meaning |
| --- | --- |
| `arxiv_id`, `published`, `yr` | identifier and date |
| `citation_count` | Semantic Scholar count at collection time |
| `after_density` | **later-neighbourhood density**: mean cosine to the 20 nearest anchors published after the paper. The axis of the paper |
| `frac_after` | share of the 40 nearest anchors that are later than the paper |
| `prior_nov` | 1 − mean cosine to the 5 nearest anchors published before it |
| `n_before` | how many earlier anchors are nearby at all — region maturity |
| `nbr_mean`, `nbr_p90`, `nbr_max` | citedness of the neighbours, i.e. how important the region is |
| `after_cit` | mean log-citations of the 20 nearest later anchors |

Raw values only. The percentile-within-field-year twins (`r_after_density` and the rest) are
computed on load by `code/corpus.py`, which is also where the de-duplication of papers that appear
in two fields lives.

| File | Contents |
| --- | --- |
| `data/features/meta_<field>.parquet` | identifier, date and citation count in embedding-row order |
| `data/clique.parquet` | `wl` (wake lag) and `fm` (first-mover share) from the whole-corpus semantic clique, raw and normalised |
| `data/lead_years.parquet` | years between a paper and the median date of its neighbourhood |
| `data/cd_index.parquet` | the disruption index of the 169 resolvable nominated papers, from OpenAlex references |
| `data/labels/nominations.json` | reference standard A: per-field nominations in three classes — `originator`, `popular_derivative`, `underrated`. Section 3.6 of the paper describes how the lists were assembled and curated |
| `data/frames/frames_papers_open.csv` | reference standard B: 13,314 papers with the frames their citing sentences use; the 4,607 with at least 10 citing papers are the evaluated set |
| `data/frames/frames_papers.csv` | the same table restricted to the nominated papers, for the agreement check |
| `data/frames/audit_sample_coded.tsv` | 64 hand-coded citing sentences behind the precision figures (0.80 origin, 0.96 instrument) |
| `data/labels/anticipations.json` | thirteen hand-checked papers whose idea reappeared later and more visibly, with their axis and citation percentiles (Section 5.3; seven are listed in Table S3 of the Online Resource). Four of them are the forgotten-pioneer row of Table 7, and they were picked for scoring high on the axis, which is why that row's recall is a definition rather than a measurement |

### Results

| File | Section of the paper |
| --- | --- |
| `paper_stats.json` | 4.1–4.3: the single-feature table, the trained models, the paired tests, per-field stability, the operating thresholds |
| `paper_stats2.json` | 4.2, 4.4: nested selection, the maximum-statistic null, the genre split of the negative class, contested nominations |
| `control_before_after.json` | 4.4: the same statistic computed backwards |
| `centrality_controls.json` | 4.4: contemporaneous and future vocabulary centrality, and what survives them |
| `robustness_grid.json` | 4.7: the 45-cell anchor × neighbourhood grid, and the forward-window truncation |
| `ablation_encoders_local.json`, `ablation_encoders_api.json` | 4.7 and Table S1: six encoders |
| `baselines_text.json`, `baselines_delta.json` | 4.6: the Kelly-style and Arts-style text indicators |
| `disruption_index.json` | 4.6: the CD index |
| `influential_citations.json` | an additional external check against Semantic Scholar's highly-influential citations; not reported in the paper |
| `citation_frames.json`, `citation_frames_open.json`, `frames_meta.json`, `citation_frames_eval.json` | 4.8 and Table S2: the citation-frame standard and its robustness |
| `cells_frames.json` | 4.5: the four cells against the citation-frame standard (Table 7, right column) |
| `examples.json` | 4.1: worked examples |
| `full_index_probe.json` | 4.7: exact whole-field search against the 15,000-anchor sample |
| `fourclass_by_construction.json` | 4.5: the four cells evaluated on the nominated set (Table 7, left column) |
| `nominated_set_summary.json` | 4.2: the leave-one-feature-out and attribution summary on the 142 matched nominations; kept as computed, its script is not part of this release |

### Code

| Script | What it does | Needs |
| --- | --- | --- |
| `corpus.py` | loads the features and the nominations; the percentile normalisation lives here | `data/` |
| `paths.py` | every path in one place | — |
| `embed_corpus.py` | embeds titles and abstracts, one matrix per field | corpus table, API key |
| `build_features.py` | the anchor draw and the neighbourhood features | embeddings |
| `paper_stats.py` | the main tables | `data/` |
| `paper_stats2.py` | nested selection, the null, the genre split, contested nominations | `data/`, corpus table |
| `control_before_after.py` | backward density, on one fresh anchor draw | embeddings |
| `centrality_controls.py` | vocabulary centrality and the residual tests | embeddings |
| `robustness_grid.py` | anchor sizes × neighbourhood sizes × seeds, and forward windows | embeddings |
| `ablation_encoders_local.py`, `ablation_encoders_api.py` | the axis under six encoders | corpus table (and an API key for the hosted ones) |
| `baselines_text.py` | Kelly-style novelty and Arts-style reuse from abstracts | corpus table |
| `fetch_disruption_index.py`, `disruption_index.py` | OpenAlex references, then the CD index | network; optionally set `OPENALEX_MAILTO` to your address for OpenAlex's polite pool |
| `influential_citations.py` | the additional Semantic Scholar check | network |
| `citation_frames.py`, `citation_frames_open.py` | the frame extractor over full texts | full texts |
| `frames_meta.py`, `citation_frames_eval.py` | frame-standard robustness and the agreement check | `data/frames/` |
| `cells_frames.py` | the four-cell evaluation | `data/` |
| `examples.py` | the worked examples | `data/` |
| `fourclass_by_construction.py` | the four-cell table evaluated on the nominations | `data/`, corpus table |
| `full_index_probe.py` | exact whole-field neighbourhoods, against the anchor sample | embeddings |
| `figures_map.py`, `figures_robustness.py` | the three figures | `data/`, `results/` |

---

## Inputs not redistributed

Three inputs are too large for a repository, and one of them is derived from a commercial API. Set
these environment variables to point the scripts at your own copies:

| Variable | What it is | Default |
| --- | --- | --- |
| `CT_CORPUS` | the metadata table: `arxiv_id`, `title`, `abstract`, `published`, `source_category`, `citation_count` for all 442,507 papers | `data/dataset.parquet` |
| `CT_FULLTEXT` | one `.txt` per paper, used only by the frame extractor | `data/fulltext/` |
| `CT_EMBEDDINGS` | one `.npy` matrix per field, named `exp011_<field>_n<rows>.npy` as `embed_corpus.py` writes it (for example `exp011_cs_CL_n72236.npy`), in the row order of `meta_<field>.parquet` | `data/embeddings/` |

All of it is rebuildable from public sources: arXiv listings and abstracts, Semantic Scholar
citation records, OpenAlex reference records. `code/embed_corpus.py` rebuilds the embedding
matrices with `text-embedding-3-small` over `title. abstract` truncated to 1200 characters, about
$2 for this corpus; `code/build_features.py` turns those into the feature tables shipped here.

## One reproducibility note

The feature tables here were produced by a version of the feature script that created its random
generator once per batch of fields rather than once per field, so a field processed second in a
batch drew its 15,000 anchors from an advanced generator state. `code/build_features.py` seeds per
field. Re-deriving the axis from the raw embeddings with the per-field seed reproduces these values
exactly in cs.CL and cs.LG and at Pearson *r* = 0.970 and 0.982 in cs.CV and cs.AI. The difference
is one anchor resample, and it is bounded by the seed-to-seed variation reported in Section 4.7,
whose median across the grid is 0.009 AUC. The same note is in the paper's Online Resource 1.

## Licence

Code: MIT (`LICENSE`). Data files: CC BY 4.0. The underlying arXiv metadata belongs to the authors
of the papers and is redistributed here only as identifiers and derived statistics.

## Citing this work

See `CITATION.cff`. The paper is under review; until it appears, please cite it by title and link this
repository.
