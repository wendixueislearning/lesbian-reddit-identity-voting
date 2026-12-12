"""Attach the reviewed flair labels to posts."""
import pandas as pd

from common import MARKERS, PRIVATE, ROOT
from flair_rules import BI_PAN_ACE, GAY_QUEER, LESBIAN_CULTURE, MANUAL_CORRECTIONS, TRANS_NB

INPUT = ROOT / "outputs/prepared_posts.parquet"
OUTPUT = ROOT / "outputs/classified_posts.parquet"
REBUILD_LOOKUP = False

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
posts = pd.read_parquet(INPUT)
posts["flair_clean"] = (
    posts["author_flair_text"]
    .astype("string")
    .str.lower()
    .str.normalize("NFC")
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

if REBUILD_LOOKUP:
    nonempty = posts["flair_clean"].fillna("").ne("")
    lookup = posts.loc[nonempty, "flair_clean"].value_counts().rename("n_posts").to_frame()
    patterns = [TRANS_NB, LESBIAN_CULTURE, BI_PAN_ACE, GAY_QUEER]
    for marker, pattern in zip(MARKERS, patterns):
        lookup[marker] = lookup.index.str.contains(pattern, na=False)

    review = pd.read_excel(PRIVATE / "flair_question_review.xlsx", sheet_name="Review")
    review = review.set_index("flair_clean")
    for marker in ["question", "ally"]:
        lookup[marker] = review[marker].reindex(lookup.index).fillna(0)

    for marker, texts in MANUAL_CORRECTIONS.items():
        lookup.loc[lookup.index.isin(texts), marker] = 1 if marker == "question" else True
    lookup.rename_axis("flair_clean").reset_index().to_parquet(
        OUTPUT.with_name("flair_lookup_rebuilt.parquet"), index=False
    )
else:
    lookup = pd.read_parquet(PRIVATE / "flair_classification_final.parquet").set_index("flair_clean")

for marker in MARKERS:
    posts[marker] = posts["flair_clean"].map(lookup[marker]).astype("Int8")

posts.to_parquet(OUTPUT, index=False)
print(f"Saved {len(posts):,} posts to {OUTPUT}")
