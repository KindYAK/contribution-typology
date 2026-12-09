#!/usr/bin/env python3
"""The attribution ranking of Section 4.2: which features a fitted nine-feature model leans on.

A gradient-boosted tree model (LightGBM, 300 trees of 8 leaves) is fitted to the nine features on
the 142 originator and derivative nominations that match the corpus, that is, before the top-decile
restriction that leaves the 140 of the main contrast. A missing value takes the median of the 142;
lead_years is missing for 85 of them, so those papers share one value of that feature. The mean
absolute SHAP value per feature ranks the features. The paper quotes one fact from the ranking:
lead_years comes third, while on its own it is at chance.

The model is fitted once on all 142 papers and explained on the same papers. The ranking describes
the fitted model; it is not an out-of-sample estimate of anything.

Writes results/nominated_set_summary.json. Needs lightgbm and shap (see requirements.txt).
"""
import json
import warnings

import numpy as np
import pandas as pd

from corpus import load_corpus, load_gold
from paths import DATADIR, RESULTS

FCOLS = ["r_after_density", "r_frac_after", "r_prior_nov", "r_n_before", "r_nbr_mean", "r_nbr_p90",
         "r_nbr_max", "r_after_cit", "lead_pct"]
NOTE = ("Mean absolute SHAP value per feature of a gradient-boosted tree model (LightGBM, 300 "
        "trees of 8 leaves, learning rate 0.04) fitted to the nine features on the 142 "
        "originator and derivative nominations matched to the corpus, that is, before the "
        "top-decile restriction that leaves the 140 of the main contrast. Missing values take "
        "the median of the 142. It supplies one statement of Section 4.2: the feature the "
        "fitted model leans on third-hardest is lead_years (lead_pct here). Written by "
        "code/shap_ranking.py.")


def main():
    try:
        import lightgbm as lgb
        import shap
    except ImportError as e:
        raise SystemExit(f"this script needs lightgbm and shap ({e}); see requirements.txt")

    df = load_corpus().drop_duplicates("aidn").set_index("aidn")
    lead = pd.read_parquet(DATADIR / "lead_years.parquet").drop_duplicates("arxiv_id").set_index("arxiv_id")
    df["lead_pct"] = lead["lead_pct"].reindex(df.index)

    earth, popd, _ = load_gold()
    pos = [a for a in earth if a in df.index]
    neg = [a for a in popd if a in df.index]
    X = df.loc[pos + neg, FCOLS].astype(float)
    y = np.array([1] * len(pos) + [0] * len(neg))
    X = X.fillna(X.median())
    print(f"{len(y)} nominations, {int(y.sum())} originator, {len(FCOLS)} features")

    model = lgb.LGBMClassifier(n_estimators=300, num_leaves=8, learning_rate=0.04,
                               min_child_samples=8, subsample=0.8, colsample_bytree=0.8,
                               reg_lambda=1.0, random_state=0, verbose=-1).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = shap.TreeExplainer(model).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv          # contributions to the originator class
    mean_abs = np.abs(sv).mean(0)

    out = {"_what": NOTE, "target": "earth_vs_popular", "n": int(len(y)), "positives": int(y.sum()),
           "shap_mean_abs": {c: round(float(v), 4) for c, v in zip(FCOLS, mean_abs)}}
    (RESULTS / "nominated_set_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    order = sorted(out["shap_mean_abs"], key=out["shap_mean_abs"].get, reverse=True)
    print("ranking:", ", ".join(order))


if __name__ == "__main__":
    main()
