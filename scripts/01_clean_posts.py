"""Prepare post text for topic modeling."""
from common import PRIVATE, ROOT

import pandas as pd

INPUT = PRIVATE / "posts_2020_clean.parquet"
OUTPUT = ROOT / "outputs/prepared_posts.parquet"

# Clean links, HTML entities, and formatting for LDA while keeping the original full_text.
import re
import html

def clean_lda_text(text):
    text = html.unescape(str(text))

    # Remove Markdown images and keep the visible text of regular links.
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)

    # Remove bare URLs and HTML tags.
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)

    # Remove deletion placeholders and zero-width spaces.
    text = re.sub(
        r"\[(?:deleted by user|deleted|removed)\]",
        " ",
        text,
        flags=re.IGNORECASE
    )
    text = text.replace("\u200b", " ").replace("\ufeff", " ")

    return re.sub(r"\s+", " ", text).strip()


posts = pd.read_parquet(INPUT)
text_check = posts["full_text"].astype("string").str.strip().str.casefold()
deletion_markers = ["[deleted by user]", "[deleted]", "[removed]"]
posts["has_text"] = text_check.fillna("").ne("") & ~text_check.isin(deletion_markers)
usable = posts["has_text"] & ~posts["is_automoderator"].fillna(False)
posts["lda_text"] = posts.loc[usable, "full_text"].map(clean_lda_text)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
posts.to_parquet(OUTPUT, index=False)
print(f"Saved {len(posts):,} posts to {OUTPUT}")
