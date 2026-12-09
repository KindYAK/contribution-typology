#!/usr/bin/env python3
"""Build the semantic-clique features of Section 3.3 for every paper of the corpus.

The clique of a paper is its K = 50 nearest papers anywhere in the corpus, the four fields together,
by cosine similarity of the embeddings.

    fm          first-mover share: the share of the clique published in a later year than the paper
    wl          wake lag: the median publication year of the clique minus the paper's own year
    r_fm, r_wl  their percentiles within publication year, over the whole corpus (Section 3.4)

The search takes the K + 2 most similar papers with a partial sort, drops the paper itself and keeps
the first K of what is left, so a clique is K of the paper's K + 1 nearest neighbours. It is an exact
brute-force search: about an hour on 80 cores, and each block of 6,144 papers needs about 11 GB.

Writes data/clique.parquet (arxiv_id, year, fm, wl, r_fm, r_wl).
"""
import numpy as np
import pandas as pd

from corpus import load_corpus, norm
from paths import DATADIR, FEATURES, embedding_file

CATS = ["cs_CL", "cs_CV", "cs_LG", "cs_AI"]
K = 50
BLOCK = 6144


def load():
    """Unit-length embeddings of the whole corpus, with identifiers and publication years."""
    E, ids = [], []
    for cat in CATS:
        e = np.load(embedding_file(cat)).astype(np.float32)
        e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        m = pd.read_parquet(FEATURES / f"meta_{cat}.parquet", columns=["arxiv_id"])
        E.append(e)
        ids.append(m["arxiv_id"].astype(str).values)
    ids = np.concatenate(ids)
    year = load_corpus().drop_duplicates("aidn").set_index("aidn")["yr"]
    yr = pd.to_numeric(pd.Series(ids).map(norm).map(year), errors="coerce").values
    return np.vstack(E), ids, yr


def score_block(E, yr, s, e):
    """First-mover share and wake lag for rows s to e - 1."""
    S = E[s:e] @ E.T
    top = np.argpartition(-S, K + 2, axis=1)[:, :K + 2]
    del S
    fm = np.full(e - s, np.nan, dtype=np.float32)
    wl = np.full(e - s, np.nan, dtype=np.float32)
    for t in range(e - s):
        r = s + t
        if not np.isfinite(yr[r]):
            continue
        tt = top[t][top[t] != r][:K]
        nyr = yr[tt]
        ok = np.isfinite(nyr)
        if not ok.any():
            continue
        fm[t] = (nyr[ok] > yr[r]).mean()
        wl[t] = np.median(nyr[ok]) - yr[r]
    return fm, wl


def main():
    E, ids, yr = load()
    n = len(ids)
    fm = np.full(n, np.nan, dtype=np.float32)
    wl = np.full(n, np.nan, dtype=np.float32)
    for s in range(0, n, BLOCK):
        e = min(s + BLOCK, n)
        fm[s:e], wl[s:e] = score_block(E, yr, s, e)
        print(f"{e}/{n}", flush=True)
    D = pd.DataFrame({"arxiv_id": ids, "year": yr, "fm": fm, "wl": wl})
    for c in ["fm", "wl"]:
        D[f"r_{c}"] = D.groupby("year")[c].rank(pct=True)
    D.to_parquet(DATADIR / "clique.parquet")
    print(f"saved clique.parquet: {np.isfinite(fm).sum():,}/{n:,} scored")


if __name__ == "__main__":
    main()
