#!/usr/bin/env python3
"""Load the corpus and the nomination lists.

load_corpus() returns one row per paper with the raw features and their within-field-year
percentile twins (the r_ columns). load_gold() returns the three nomination classes as
{arxiv_id: field}, with the overlap rules applied: a paper nominated as originator and as
popular_derivative goes to originator (Section 3.6 of the paper), and a paper nominated as
underrated and in one of the other two classes is dropped from underrated.
"""
import json
import re

import pandas as pd

from paths import FEATURES, LABELS

CATS = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
PURE = ["frac_after", "prior_nov", "after_density", "n_before"]
STRUCT = ["frac_after", "nbr_mean", "nbr_p90", "nbr_max", "prior_nov", "after_density",
          "after_cit", "n_before"]


def norm(a):
    """arXiv identifier without its version suffix."""
    return re.sub(r"v\d+$", "", str(a).strip())


def load_corpus():
    frames = []
    for topic, cat in CATS.items():
        f = FEATURES / f"features_{cat}.parquet"
        if not f.exists():
            print("MISSING", f)
            continue
        d = pd.read_parquet(f).dropna(subset=["frac_after"]).copy()
        d["topic"] = topic
        d["citation_count"] = pd.to_numeric(d["citation_count"], errors="coerce").fillna(0)
        d["cit"] = d.groupby("yr")["citation_count"].rank(pct=True)
        for c in STRUCT:
            if c in d:
                d[f"r_{c}"] = d.groupby("yr")[c].rank(pct=True)
        d["aidn"] = d["arxiv_id"].map(norm)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # a paper can sit in two fields; keep the more-cited copy
    df = df.sort_values("citation_count", ascending=False).drop_duplicates("aidn")
    return df.reset_index(drop=True)


def load_gold():
    nom = json.loads((LABELS / "nominations.json").read_text())
    orig, popd, under = {}, {}, {}
    for field, block in nom.items():
        if field.startswith("_"):
            continue
        for cls, target in (("originator", orig), ("popular_derivative", popd),
                            ("underrated", under)):
            for aid, *_ in block.get(cls, []):
                if aid != "?":
                    target.setdefault(norm(aid), field)
    contested = set(popd) & set(orig)                     # nominated as both -> originator
    for a in contested:
        popd.pop(a, None)
    under_contested = (set(under) & set(orig)) | (set(under) & set(popd))
    for a in under_contested:                             # nominated as both -> dropped
        under.pop(a, None)
    print(f"nominations: originator {len(orig)}, popular-derivative {len(popd)} "
          f"(dropped {len(contested)} contested), underrated {len(under)} "
          f"(dropped {len(under_contested)})")
    return orig, popd, under


if __name__ == "__main__":
    df = load_corpus()
    orig, popd, under = load_gold()
    inc = set(df["aidn"])
    print(f"corpus {len(df):,} papers, {df['yr'].min()}-{df['yr'].max()}")
    print(f"matched into the corpus: originator {len(set(orig) & inc)}, "
          f"popular-derivative {len(set(popd) & inc)}, underrated {len(set(under) & inc)}")
