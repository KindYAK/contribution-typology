#!/usr/bin/env python3
"""Build the per-paper feature table for each field from its embedding matrix.

New per-paper features (one kNN pass vs a 15k time/citation-stamped anchor):
  frac_after        fraction of k=40 nearest neighbors published after it (pioneer)
  nbr_mean/p90/max  citedness of those neighbors (region importance)
  prior_nov         1 - mean top-5 similarity to anchors published BEFORE it
                    (did it open new ground vs derivative-but-early?)
  after_density     mean top-20 similarity to anchors published AFTER it
                    (did it spawn a TIGHT family — a template — or loose followers?)
  after_cit         mean log-cit of its 20 nearest AFTER neighbors (did its *followers* get cited)
  n_before          how many prior anchors are nearby at all (region maturity)

Intuition for an earth-quaker: early (frac_after high) + opened ground (prior_nov high) +
spawned a tight, cited family (after_density high, after_cit high). A trash-pioneer is early
in a derivative, loosely-followed, uncited region.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import HERE, DATADIR, FEATURES, LABELS, FRAMES, FIG, EMB, CORPUS, FULLTEXT  # noqa: E402

CATS = ["cs_CL", "cs_CV", "cs_LG", "cs_AI"]
K = 40
KA = 20          # for after-density / after-cit
ANCHOR = 15000


def main():
    for cat in CATS:
        # One generator PER FIELD. The first release of this script created the generator once,
        # outside the loop, so a field processed second in a batch drew its anchor sample from an
        # advanced state and the draw depended on how the fields were batched. Seeding per field
        # makes each field's anchor set reproducible on its own. See the note in the manuscript's
        # data-availability section: the released feature tables predate this fix, and the difference is
        # one anchor resample, bounded by the seed sensitivity reported in Section 6.7.
        rng = np.random.default_rng(0)
        meta = pd.read_parquet(FEATURES / f"meta_{cat}.parquet").reset_index(drop=True)
        npy = list(EMB.glob(f"exp011_{cat}_n*.npy"))
        E = np.load(npy[0]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        t = pd.to_datetime(meta["published"], errors="coerce", utc=True).dt.tz_localize(None)
        ok = t.notna().values
        E, meta, t = E[ok], meta[ok].reset_index(drop=True), t[ok].reset_index(drop=True)
        day = t.values.astype("datetime64[D]").astype(np.int64)
        logcit = np.log1p(pd.to_numeric(meta["citation_count"], errors="coerce").fillna(0).values)
        N = len(E)

        anc = rng.choice(N, min(ANCHOR, N), replace=False)
        Ea, ta, la = E[anc], day[anc], logcit[anc]
        cols = {c: np.full(N, np.nan) for c in
                ["frac_after", "nbr_mean", "nbr_p90", "nbr_max", "prior_nov",
                 "after_density", "after_cit", "n_before"]}
        for i in range(0, N, 1000):
            sims = E[i:i + 1000] @ Ea.T
            for r, ti in enumerate(range(i, min(i + 1000, N))):
                s = sims[r]
                top = np.argpartition(-s, K)[:K]
                aft_all = ta[top] > day[ti]
                cols["frac_after"][ti] = float(aft_all.mean())
                lc = la[top]
                cols["nbr_mean"][ti] = float(lc.mean())
                cols["nbr_p90"][ti] = float(np.quantile(lc, 0.9))
                cols["nbr_max"][ti] = float(lc.max())
                before = ta < day[ti]
                after = ta > day[ti]
                cols["n_before"][ti] = int(before.sum())
                if before.sum() >= 5:
                    sb = s[before]
                    cols["prior_nov"][ti] = float(1 - np.partition(sb, -5)[-5:].mean())
                if after.sum() >= KA:
                    sa = s[after]
                    ka_idx = np.argpartition(-sa, KA)[:KA]
                    cols["after_density"][ti] = float(sa[ka_idx].mean())
                    cols["after_cit"][ti] = float(la[after][ka_idx].mean())
        for c, v in cols.items():
            meta[c] = v
        meta["aid"] = meta["arxiv_id"].astype(str)
        meta["yr"] = t.dt.year
        meta.to_parquet(FEATURES / f"features_{cat}.parquet")
        print(f"{cat}: saved {N} rows with structural features", flush=True)


if __name__ == "__main__":
    main()
