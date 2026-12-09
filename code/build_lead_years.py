#!/usr/bin/env python3
"""Build the lead_years feature of Section 3.3 for every paper of the corpus.

KMeans topic clusters over the four fields together (k = 64). For each cluster and each year y, an
ordinary least-squares trajectory e(t) = a + v t is fitted to the cluster's papers published before
y, and a paper i of year y gets lead_years(i) = ((e_i - (a + v y)) . v) / ||v||^2: its signed
projection onto the drift axis of its topic, in years. A cluster-year with fewer than 50 earlier
papers, or whose earlier papers have publication years with a standard deviation below one, gives no
value, which is why the feature
is missing for the first years of the corpus. lead_pct is the percentile of lead_years within
publication year, over the whole corpus.

Writes data/lead_years.parquet (arxiv_id, lead_years, lead_pct)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from paths import (HERE, DATADIR, FEATURES, LABELS, FRAMES, FIG, EMB, CORPUS, FULLTEXT,  # noqa: E402
                   embedding_file, corpus_table, fulltext_dir)


FILES = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
KC, MIN_PRIOR = 64, 50


def main():
    E, ids, yrs = [], [], []
    for field, cat in FILES.items():
        e = np.load(embedding_file(cat)).astype(np.float32)
        e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        m = pd.read_parquet(FEATURES / f"meta_{cat}.parquet", columns=["arxiv_id", "published"])
        y = pd.to_datetime(m["published"], errors="coerce", utc=True).dt.year.values
        E.append(e); ids.append(m["arxiv_id"].astype(str).values); yrs.append(y)
    E = np.vstack(E); ids = np.concatenate(ids); years = np.concatenate(yrs).astype(float)
    ok = np.isfinite(years)
    print(f"{len(ids):,} papers; clustering k={KC} …")
    cl = MiniBatchKMeans(n_clusters=KC, random_state=0, n_init=3, batch_size=4096).fit_predict(E)

    lead = np.full(len(ids), np.nan)
    for c in range(KC):
        cm = (cl == c) & ok
        for y in sorted(set(years[cm].tolist())):
            hist = cm & (years < y)
            if hist.sum() < MIN_PRIOR:
                continue
            t = years[hist]
            if t.std() < 1.0:
                continue
            Eh = E[hist].astype(np.float64)
            tc = t - t.mean()
            v = (Eh * tc[:, None]).sum(0) / (tc ** 2).sum()        # cluster velocity / year
            a = Eh.mean(0)
            v2 = float(v @ v)
            if v2 < 1e-12:
                continue
            cur = cm & (years == y)
            d = E[cur].astype(np.float64) - (a + v * (y - t.mean()))
            lead[cur] = (d @ v) / v2                                # in YEARS
    out = pd.DataFrame({"arxiv_id": ids, "lead_years": lead, "year": years})
    out["lead_pct"] = out.groupby("year")["lead_years"].rank(pct=True)
    out[["arxiv_id", "lead_years", "lead_pct"]].to_parquet(DATADIR / "lead_years.parquet")
    fin = np.isfinite(lead)
    print(f"scored {fin.sum():,}/{len(ids):,}  lead_years p10={np.nanpercentile(lead,10):+.2f} "
          f"median={np.nanmedian(lead):+.2f} p90={np.nanpercentile(lead,90):+.2f}")
    print("saved lead_years.parquet")


if __name__ == "__main__":
    main()
