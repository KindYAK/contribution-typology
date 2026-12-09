#!/usr/bin/env python3
"""Embed every abstract in the corpus, one matrix per field.

Text is "title. abstract" truncated to 1200 characters, embedded with text-embedding-3-small in
batches of 500, and written as float32 to $CT_EMBEDDINGS/exp011_{field}_n{rows}.npy in corpus row
order, which is the file name the analysis scripts look for, next to the per-field metadata table the
feature builder reads. The key is read from OPENAI_API_KEY and is never printed. About $2 for the
442,507 papers of this corpus.
"""
import time

import numpy as np
import pandas as pd

from paths import EMB, FEATURES, corpus_table

MODEL = "text-embedding-3-small"
BATCH = 500


def embed(texts):
    from openai import OpenAI
    client = OpenAI(timeout=60.0, max_retries=2)
    out, t0 = [], time.time()
    for i in range(0, len(texts), BATCH):
        chunk = [t[:8000] for t in texts[i:i + BATCH]]
        for attempt in range(6):
            try:
                out.extend(d.embedding for d in
                           client.embeddings.create(model=MODEL, input=chunk).data)
                break
            except Exception as e:                      # noqa: BLE001 - retried, then re-raised
                if attempt == 5:
                    raise RuntimeError(f"batch {i} failed: {e}") from e
                time.sleep(1.5 * (attempt + 1))
        n = min(i + BATCH, len(texts))
        print(f"  {n}/{len(texts)}  {n / (time.time() - t0):.0f}/s", flush=True)
    return np.array(out, dtype=np.float32)


def main():
    EMB.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(corpus_table(), columns=["arxiv_id", "title", "abstract", "published",
                                         "source_category", "citation_count"])
    for cat, g in d.groupby("source_category"):
        g = g.reset_index(drop=True)
        tag = cat.replace(".", "_")
        texts = (g["title"].fillna("") + ". " + g["abstract"].fillna("")).str[:1200].tolist()
        print(f"{cat}: {len(g):,} papers", flush=True)
        np.save(EMB / f"exp011_{tag}_n{len(g)}.npy", embed(texts))
        g[["arxiv_id", "published", "citation_count"]].to_parquet(FEATURES / f"meta_{tag}.parquet")
    print("done")


if __name__ == "__main__":
    main()
