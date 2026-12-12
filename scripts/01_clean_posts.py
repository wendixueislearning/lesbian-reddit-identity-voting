"""Apply the verified text checks and modeling-text cleanup."""
import argparse
import html
import re
from pathlib import Path

import pandas as pd

from common import post_ids, save_parquet

DELETION_MARKERS = {"[deleted by user]", "[deleted]", "[removed]"}


def clean_model_text(value):
    value = html.unescape(value)
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", value)
    value = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"(?:https?://|www\.)\S+|</?[A-Za-z][^>]*>", " ", value)
    value = re.sub(r"\[(?:deleted by user|deleted|removed)\]", " ", value, flags=re.I)
    return re.sub(r"\s+", " ", value.replace("\u200b", " ").replace("\ufeff", " ")).strip()


def prepare(posts):
    if "full_text" not in posts:
        title = posts["title"].astype("string").fillna("").str.strip()
        body = posts["selftext"].astype("string").fillna("").str.strip()
        posts["full_text"] = (title + " " + body).str.strip()
    posts["id"] = post_ids(posts["id"])
    if posts["id"].isna().any() or not posts["id"].is_unique:
        raise ValueError("Input must have one nonmissing ID per post.")
    full_text = posts["full_text"].astype("string").fillna("").str.strip()
    text_check = full_text.str.casefold()
    posts["has_text"] = (text_check.ne("") & ~text_check.isin(DELETION_MARKERS)).astype("boolean")
    if "is_automoderator" not in posts:
        posts["is_automoderator"] = posts["author"].astype("string").str.casefold().eq("automoderator").fillna(False)
    usable = posts["has_text"] & ~posts["is_automoderator"].fillna(False)
    posts["lda_text"] = full_text.loc[usable].map(clean_model_text)
    return posts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    posts = prepare(pd.read_parquet(args.input))
    save_parquet(posts, args.output)
    print(f"{len(posts):,} posts; {posts.has_text.sum():,} with usable full text before modeling filters.")


if __name__ == "__main__":
    main()
