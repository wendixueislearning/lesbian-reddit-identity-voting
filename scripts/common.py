"""Columns and helpers shared by the project scripts."""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data/private"
REFERENCE = ROOT / "data/reference"
MARKERS = ["trans_nb", "lesbian_culture", "bi_pan_ace", "gay_queer", "question", "ally"]
EVERYDAY = "Everyday Experiences and Emotional Sharing"
BERT_EVERYDAY = "Everyday Experiences & Emotional Sharing"
REFERENCE_GROUP = "Flair present, no category matched"
GROUPS = {
    (0, 1, 0, 0): "Lesbian culture only",
    (1, 1, 0, 0): "Trans/NB + Lesbian culture",
    (0, 0, 0, 0): REFERENCE_GROUP,
    (0, 0, 1, 0): "Bi/Pan/Ace only",
    (1, 0, 1, 0): "Trans/NB + Bi/Pan/Ace",
    (1, 0, 0, 0): "Trans/NB only",
    (0, 0, 0, 1): "Gay/Queer only",
}


def topic_map(method):
    return {int(k): v for k, v in json.loads((REFERENCE / "topic_mapping.json").read_text())[method].items()}


def post_ids(series):
    return series.astype("string").str.strip().str.lower().str.removeprefix("t3_").replace("", pd.NA)


def flair_key(series):
    return series.astype("string").str.lower().str.normalize("NFC").str.replace(r"\s+", " ", regex=True).str.strip()


def post_year(frame):
    if "created_datetime" in frame:
        return pd.to_datetime(frame["created_datetime"], errors="coerce", utc=True).dt.year
    return pd.to_datetime(pd.to_numeric(frame["created_utc"], errors="coerce"), unit="s", utc=True).dt.year


def save_parquet(frame, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
