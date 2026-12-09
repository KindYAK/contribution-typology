#!/usr/bin/env python3
"""The four-cell table evaluated by construction, on the nomination lists.

  conceptual earthquake  originator nominations
  popular derivative     derivative nominations
  forgotten pioneer      four hand-verified anticipations that are still little cited. These were
                         picked for scoring high on the axis being tested, so the recall of this
                         row is a definition and not a measurement; the manuscript says so where
                         the table appears.
  ordinary               200 papers sampled from the 10th to 50th citation percentile, among
                         papers of 2015 to 2022 whose primary arXiv category is the field the
                         corpus holds them under (this needs the `categories` column of the
                         corpus table)

Predicted cell = impact >= 0.90 crossed with originator >= 0.77. The cut on the originator axis
is the two-decimal value printed in the caption of Fig. 1. Every other script uses the unrounded
0.772; one derivative nomination (Sentence-BERT, 0.771) and one paper of the ordinary sample
(2207.04494) lie between the two. Writes the
per-class precision, recall and F1 of the left-hand column of Table 7."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from corpus import load_corpus, load_gold
from paths import (HERE, DATADIR, FEATURES, LABELS, FRAMES, FIG, EMB, CORPUS, FULLTEXT,  # noqa: E402
                   embedding_file, corpus_table, fulltext_dir)

HI, THR = 0.90, 0.77
CELLS = ["EARTH-QUAKER", "POPULAR-DERIV", "FORGOTTEN-PION", "ORDINARY"]
FORGOTTEN_GOLD = ["2009.06857", "2005.09167", "2008.00312", "1607.00279"]  # table7_row in anticipations.json


def predicted_cell(impact, orig):
    hi_i, hi_o = impact >= HI, orig >= THR
    return ("EARTH-QUAKER" if hi_i and hi_o else "POPULAR-DERIV" if hi_i
            else "FORGOTTEN-PION" if hi_o else "ORDINARY")


def evaluate(df, label_map, tag):
    sub = df[df["aidn"].isin(label_map)].copy()
    sub["y_true"] = sub["aidn"].map(label_map)
    sub["y_pred"] = [predicted_cell(i, o) for i, o in zip(sub["cit"], sub["r_after_density"].fillna(0))]
    print(f"\n===== {tag}  (n={len(sub)}) =====")
    print("  confusion (rows=gold, cols=predicted):")
    hdr = "gold \\ pred"
    print(f"    {hdr:16s}" + "".join(f"{c.split('-')[0][:6]:>8s}" for c in CELLS) + f"{'recall':>8s}")
    truth_cell = {"EARTH-QUAKER": "EARTH-QUAKER", "POPULAR-DERIV": "POPULAR-DERIV",
                  "FORGOTTEN-PION": "FORGOTTEN-PION", "ORDINARY": "ORDINARY"}
    for g in CELLS:
        r = sub[sub["y_true"] == g]
        row = [int((r["y_pred"] == c).sum()) for c in CELLS]
        rec = row[CELLS.index(g)] / max(len(r), 1)
        print(f"    {g:16s}" + "".join(f"{v:>8d}" for v in row) + f"{rec:>8.0%}")
    p, r, f, s = precision_recall_fscore_support(sub["y_true"], sub["y_pred"], labels=CELLS, zero_division=0)
    print("  per-class Precision / Recall / F1 / support:")
    for i, c in enumerate(CELLS):
        print(f"    {c:16s} P={p[i]:.2f} R={r[i]:.2f} F1={f[i]:.2f}  (n={int(s[i])})")
    pm, rm, fm, _ = precision_recall_fscore_support(sub["y_true"], sub["y_pred"], labels=CELLS, average="macro", zero_division=0)
    acc = (sub["y_true"] == sub["y_pred"]).mean()
    print(f"    {'MACRO':16s} P={pm:.2f} R={rm:.2f} F1={fm:.2f}   accuracy={acc:.2f}")
    return {c: {"P": round(p[i], 3), "R": round(r[i], 3), "F1": round(f[i], 3), "n": int(s[i])} for i, c in enumerate(CELLS)}


def main():
    df = load_corpus().drop_duplicates("aidn")
    earth, popd, under = load_gold()
    pmap = None                # stays None when the corpus table is not there
    if CORPUS.exists():
        meta = pd.read_parquet(corpus_table(), columns=["arxiv_id", "categories"])
        meta["arxiv_id"] = meta["arxiv_id"].astype(str)
        pmap = dict(zip(meta["arxiv_id"],
                        meta["categories"].map(lambda c: c[0] if len(c) else "")))
    in_corp = set(df["aidn"])

    base = {}
    for a in earth:
        if a in in_corp: base[a] = "EARTH-QUAKER"
    for a in popd:
        if a in in_corp: base[a] = "POPULAR-DERIV"
    for a in FORGOTTEN_GOLD:
        if a in in_corp: base[a] = "FORGOTTEN-PION"
    # ordinary: a random sample of little-cited papers that carry no nomination
    if pmap is None:           # the released copy of the sample the lines below draw
        ordn = json.loads((LABELS / "ordinary_sample.json").read_text())["ids"]
    else:
        df["prim"] = df["aidn"].map(pmap)
        cand = df[(df["cit"].between(0.10, 0.50)) & df["yr"].between(2015, 2022)
                  & (df["prim"] == df["topic"]) & (~df["aidn"].isin(base))]
        ordn = cand.sample(min(200, len(cand)), random_state=0)["aidn"].tolist()
    for a in ordn:
        base[a] = "ORDINARY"
    base_res = evaluate(df, base, "BY CONSTRUCTION (nominations + verified anticipations + random ordinary)")

    json.dump({"config": {"impact_threshold": HI, "originator_threshold": THR},
               "base": base_res}, open(HERE / "fourclass_by_construction.json", "w"), indent=2)
    print("\nsaved fourclass_by_construction.json")


if __name__ == "__main__":
    main()
