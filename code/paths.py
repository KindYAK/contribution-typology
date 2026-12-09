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


def corpus_table():
    """The corpus metadata table, or a message saying it is absent."""
    if not CORPUS.exists():
        raise SystemExit(f"the corpus metadata table is not at {CORPUS}. It is not redistributed: point "
                         "CT_CORPUS at your copy (README, 'Inputs not redistributed').")
    return CORPUS


def fulltext_dir():
    """The folder of full texts, or a message saying it is absent."""
    if not FULLTEXT.is_dir() or next(FULLTEXT.glob("*.txt"), None) is None:
        raise SystemExit(f"no full texts (.txt, one per paper) in {FULLTEXT}. They are not redistributed: "
                         "point CT_FULLTEXT at your copy (README, 'Inputs not redistributed').")
    return FULLTEXT


def embedding_file(cat):
    """The embedding matrix of one field (exp011_<field>_n<rows>.npy), or a message saying it is absent."""
    hits = sorted(EMB.glob(f"exp011_{cat}_n*.npy"))
    if not hits:
        raise SystemExit(f"no embedding matrix for {cat} in {EMB}. The matrices are not redistributed: "
                         "build them with code/embed_corpus.py or point CT_EMBEDDINGS at your copy "
                         "(README, 'Inputs not redistributed').")
    return hits[0]
