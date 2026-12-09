#!/usr/bin/env python3
"""Main statistics of the paper: Tables 2 to 4, the thresholds, Section 5.4.

Recomputes, from the corpus and the nomination lists:
single-feature AUCs with bootstrap CIs, trained-model AUCs (leave-one-field-out), the paired
bootstrap tests, the originator axis v2 blend, per-field stability and the
normalisation control. Writes results/paper_stats.json.

Run:  python code/paper_stats.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from corpus import load_corpus, load_gold, norm  # noqa: E402
from paths import (HERE, DATADIR, FEATURES, LABELS, FRAMES, FIG, EMB, CORPUS, FULLTEXT,  # noqa: E402
                   embedding_file, corpus_table, fulltext_dir)

HI = 0.90                      # impact threshold: top-10% of own-year citations
B = 4000                       # bootstrap replicates
RNG = np.random.default_rng(0)

PURE4 = ["r_frac_after", "r_prior_nov", "r_after_density", "r_n_before"]
FULL9 = PURE4 + ["r_nbr_mean", "r_nbr_p90", "r_nbr_max", "r_after_cit", "lead_pct"]
SINGLES = ["cit", "r_after_density", "r_wl", "r_frac_after", "r_fm", "r_after_cit",
           "lead_pct", "r_nbr_mean", "r_prior_nov", "r_n_before", "r_nbr_p90", "r_nbr_max"]
PRETTY = {
    "cit": "own citations (within-year pct)", "r_after_density": "after_density",
    "r_wl": "wake_lag", "r_frac_after": "frac_after", "r_fm": "first_mover",
    "r_after_cit": "after_cit", "lead_pct": "lead_years", "r_nbr_mean": "nbr_mean",
    "r_prior_nov": "prior_nov", "r_n_before": "n_before", "r_nbr_p90": "nbr_p90",
    "r_nbr_max": "nbr_max", "v2": "originator axis v2",
}


def auc_ci(y, s, b=B):
    """AUC + percentile bootstrap CI."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    a = roc_auc_score(y, s)
    draws = []
    for _ in range(b):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        draws.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return round(float(a), 3), round(float(lo), 3), round(float(hi), 3)


def paired_p(y, s_a, s_b, b=B):
    """P(AUC(a) > AUC(b)) under a paired bootstrap over papers."""
    y, s_a, s_b = np.asarray(y), np.asarray(s_a, float), np.asarray(s_b, float)
    wins = tot = 0
    for _ in range(b):
        i = RNG.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        wins += roc_auc_score(y[i], s_a[i]) > roc_auc_score(y[i], s_b[i])
        tot += 1
    return round(wins / tot, 3)


def loyo_pred(frame, feats, y, group):
    """Leave-one-field-out logistic predictions (out-of-fold)."""
    pred = np.full(len(frame), np.nan)
    for g in pd.unique(group):
        te = group == g
        tr = ~te
        if len(np.unique(y[tr])) < 2 or te.sum() < 5:
            continue
        med = frame.loc[tr, feats].median()
        m = LogisticRegression(C=1.0, max_iter=3000).fit(frame.loc[tr, feats].fillna(med), y[tr])
        pred[te] = m.predict_proba(frame.loc[te, feats].fillna(med))[:, 1]
    return pred


def main():
    out = {}

    # ---------------------------------------------------------------- corpus
    df = load_corpus()
    cl = pd.read_parquet(DATADIR / "clique.parquet")
    cl["aidn"] = cl["arxiv_id"].map(norm)
    cl = cl.drop_duplicates("aidn").set_index("aidn")
    df["r_wl"] = df["aidn"].map(cl["r_wl"])
    df["r_fm"] = df["aidn"].map(cl["r_fm"])
    lp = pd.read_parquet(DATADIR / "lead_years.parquet")
    lp["aidn"] = lp["arxiv_id"].map(norm)
    lp = lp.drop_duplicates("aidn").set_index("aidn")
    df["lead_pct"] = df["aidn"].map(lp["lead_pct"])
    df = df.drop_duplicates("aidn").set_index("aidn")

    out["corpus"] = {
        "n": int(len(df)),
        "by_field": {k: int(v) for k, v in df["topic"].value_counts().items()},
        "years": [int(df["yr"].min()), int(df["yr"].max())],
        "by_year": {int(k): int(v) for k, v in df["yr"].value_counts().sort_index().items()},
        "median_citations": float(df["citation_count"].median()),
        "clique_coverage": round(float(df["r_wl"].notna().mean()), 3),
    }

    # ------------------------------------------------------------------ gold
    earth, popd, under = load_gold()
    inc = set(df.index)
    me = [a for a in earth if a in inc]
    mp = [a for a in popd if a in inc]
    mu = [a for a in under if a in inc]
    g = df.loc[me + mp].copy()
    g["y"] = np.r_[np.ones(len(me)), np.zeros(len(mp))].astype(int)
    out["gold"] = {"earth_quaker": len(me), "popular_derivative": len(mp), "underrated": len(mu),
                   "earth_nominated": len(earth), "popular_nominated": len(popd),
                   "underrated_nominated": len(under)}
    out["gold_axis_medians"] = {
        n: {"impact": round(float(df.loc[ids, "cit"].median()), 3),
            "originator": round(float(df.loc[ids, "r_after_density"].median()), 3), "n": len(ids)}
        for n, ids in [("earth_quaker", me), ("popular_derivative", mp), ("underrated", mu)]}

    # high-impact contrast: both classes are top-10% cited, so own citations are near-useless
    hi = g[g["cit"] >= HI].copy()
    y = hi["y"].values
    for c in SINGLES:
        hi[c] = hi[c].fillna(hi[c].median())
    hi["v2"] = (hi["r_after_density"] + hi["r_wl"]) / 2
    out["contrast"] = {"n": int(len(hi)), "n_earth": int(y.sum()), "n_popular": int((1 - y).sum())}

    out["singles_hi_impact"] = {}
    for c in SINGLES + ["v2"]:
        a, lo, up = auc_ci(y, hi[c].values)
        out["singles_hi_impact"][PRETTY[c]] = {"auc": a, "ci": [lo, up]}

    # trained models, leave-one-field-out
    grp = hi["topic"].values
    models = {}
    p_pure = loyo_pred(hi, PURE4, y, grp)
    p_full = loyo_pred(hi, FULL9, y, grp)
    for name, p in [("PURE-4 (LOFO logistic)", p_pure), ("FULL-9 (LOFO logistic)", p_full)]:
        ok = ~np.isnan(p)
        a, lo, up = auc_ci(y[ok], p[ok])
        models[name] = {"auc": a, "ci": [lo, up], "n": int(ok.sum())}
    a, lo, up = auc_ci(y, hi["r_after_density"].values)
    models["after_density (single, untrained)"] = {"auc": a, "ci": [lo, up], "n": int(len(y))}
    a, lo, up = auc_ci(y, hi["v2"].values)
    models["originator axis v2 (untrained blend)"] = {"auc": a, "ci": [lo, up], "n": int(len(y))}
    a, lo, up = auc_ci(y, hi["cit"].values)
    models["own citations"] = {"auc": a, "ci": [lo, up], "n": int(len(y))}
    out["models_hi_impact"] = models

    ok = ~np.isnan(p_full)
    out["paired_tests"] = {
        "P(after_density > FULL-9)": paired_p(y[ok], hi["r_after_density"].values[ok], p_full[ok]),
        "P(after_density > PURE-4)": paired_p(y[ok], hi["r_after_density"].values[ok], p_pure[ok]),
        "P(after_density > own citations)": paired_p(y, hi["r_after_density"].values, hi["cit"].values),
        "P(v2 > after_density)": paired_p(y, hi["v2"].values, hi["r_after_density"].values),
    }

    # importance vs usefulness: leave-one-out drop of each feature from FULL-9
    lofo = {}
    base = roc_auc_score(y[ok], p_full[ok])
    for c in FULL9:
        rest = [x for x in FULL9 if x != c]
        p = loyo_pred(hi, rest, y, grp)
        m = ~np.isnan(p)
        lofo[PRETTY[c]] = {"auc_without": round(float(roc_auc_score(y[m], p[m])), 3),
                           "delta": round(float(base - roc_auc_score(y[m], p[m])), 3),
                           "auc_alone": out["singles_hi_impact"][PRETTY[c]]["auc"]}
    out["ablation_full9"] = {"auc_full": round(float(base), 3), "per_feature": lofo}

    # greedy forward selection under the SAME protocol, so the ladder is comparable to Table 3
    pool = [c for c in FULL9 + ["r_wl", "r_fm"] if c in hi.columns]
    chosen, ladder = [], []
    for _ in range(5):
        best_c, best_a = None, -1.0
        for c in pool:
            if c in chosen:
                continue
            p = loyo_pred(hi, chosen + [c], y, grp)
            m = ~np.isnan(p)
            a = roc_auc_score(y[m], p[m])
            if a > best_a:
                best_c, best_a = c, a
        chosen.append(best_c)
        ladder.append({"added": PRETTY[best_c], "k": len(chosen), "auc": round(float(best_a), 3)})
    out["greedy_ladder"] = ladder

    # ROC curves (stored; the paper does not plot them)
    out["roc"] = {}
    for nm, s in [("after_density", hi["r_after_density"].values), ("axis v2", hi["v2"].values),
                  ("own citations", hi["cit"].values), ("FULL-9 model", np.where(np.isnan(p_full), 0.5, p_full))]:
        fpr, tpr, _ = roc_curve(y, s)
        k = np.linspace(0, len(fpr) - 1, min(len(fpr), 120)).astype(int)
        out["roc"][nm] = {"fpr": [round(float(v), 4) for v in fpr[k]],
                          "tpr": [round(float(v), 4) for v in tpr[k]]}

    # Youden thresholds
    fpr, tpr, thr = roc_curve(y, hi["r_after_density"].values)
    thr_v1 = float(thr[np.argmax(tpr - fpr)])
    fpr, tpr, thr = roc_curve(y, hi["v2"].values)
    thr_v2 = float(thr[np.argmax(tpr - fpr)])
    out["thresholds"] = {"originator_v1": round(thr_v1, 3), "originator_v2": round(thr_v2, 3),
                         "impact": HI}

    # per-field stability
    fields = []
    for f in ["cs.CL", "cs.CV", "cs.LG", "cs.AI"]:
        m = hi["topic"].values == f
        if m.sum() >= 8 and len(np.unique(y[m])) > 1:
            fields.append({"field": f, "n": int(m.sum()), "n_earth": int(y[m].sum()),
                           "v1": round(float(roc_auc_score(y[m], hi["r_after_density"].values[m])), 3),
                           "v2": round(float(roc_auc_score(y[m], hi["v2"].values[m])), 3),
                           "cit": round(float(roc_auc_score(y[m], hi["cit"].values[m])), 3)})
    out["per_field"] = fields

    # whole gold set, without the high-impact restriction
    gg = g.copy()
    for c in ["r_after_density", "r_wl", "cit"]:
        gg[c] = gg[c].fillna(gg[c].median())
    gg["v2"] = (gg["r_after_density"] + gg["r_wl"]) / 2
    out["gold_unrestricted"] = {
        "n": int(len(gg)),
        "after_density": auc_ci(gg["y"].values, gg["r_after_density"].values)[0],
        "v2": auc_ci(gg["y"].values, gg["v2"].values)[0],
        "own citations": auc_ci(gg["y"].values, gg["cit"].values)[0]}


    # normalisation trap: raw vs within-year-normalised, ALWAYS on the identical subset
    cl_raw = pd.read_parquet(DATADIR / "clique.parquet")
    cl_raw["aidn"] = cl_raw["arxiv_id"].map(norm)
    cl_raw = cl_raw.drop_duplicates("aidn").set_index("aidn")
    trap = {}
    hi_ids = list(hi.index)
    for nm, ids, yy in [("nominated set (originator vs derivative)", hi_ids, y)]:
        if len(np.unique(yy)) < 2:
            continue
        blk = {}
        for col, lbl in [("wl", "wake_lag"), ("fm", "first_mover")]:
            raw = cl_raw[col].reindex(ids)
            nrm = cl_raw[f"r_{col}"].reindex(ids)
            ok = raw.notna().values & nrm.notna().values
            if ok.sum() < 20 or len(np.unique(yy[ok])) < 2:
                continue
            blk[lbl] = {"raw": round(float(roc_auc_score(yy[ok], raw.values[ok])), 3),
                        "within_year": round(float(roc_auc_score(yy[ok], nrm.values[ok])), 3),
                        "n": int(ok.sum())}
        trap[nm] = blk
    out["normalisation_trap"] = trap
    out["gold_median_year"] = {
        "earth_quaker": int(df.loc[[a for a in me if a in hi.index], "yr"].median()),
        "popular_derivative": int(df.loc[[a for a in mp if a in hi.index], "yr"].median())}


    # by-construction table (nominations as truth), copied from the file behind Table 7
    out["four_class_by_construction"] = json.loads((HERE / "fourclass_by_construction.json").read_text())["base"]


    (HERE / "paper_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "roc"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
