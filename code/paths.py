"""Where everything lives. Every script imports its paths from here.

Three inputs are too large to ship and are not redistributed: the 442,507-paper metadata table,
the full texts, and the embedding matrices. Point the environment variables below at them if you
want to rebuild the feature tables or the citation-frame standard from scratch; everything else
runs off the files in data/ and results/.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATADIR = ROOT / "data"
FEATURES = DATADIR / "features"
LABELS = DATADIR / "labels"
FRAMES = DATADIR / "frames"
RESULTS = ROOT / "results"
FIG = ROOT / "figures"
HERE = RESULTS                      # scripts write their result file here

CORPUS = Path(os.environ.get("CT_CORPUS", DATADIR / "dataset.parquet"))
FULLTEXT = Path(os.environ.get("CT_FULLTEXT", DATADIR / "fulltext"))
EMB = Path(os.environ.get("CT_EMBEDDINGS", DATADIR / "embeddings"))

for d in (RESULTS, FIG):
    d.mkdir(parents=True, exist_ok=True)
