"""Apply the reviewed INST425 flair lookup or rebuild it from its rules."""
import argparse
from pathlib import Path

import pandas as pd

from common import MARKERS, PRIVATE, flair_key, save_parquet
from flair_rules import BI_PAN_ACE, GAY_QUEER, LESBIAN_CULTURE, MANUAL_CORRECTIONS, TRANS_NB

PATTERNS = dict(zip(MARKERS, [TRANS_NB, LESBIAN_CULTURE, BI_PAN_ACE, GAY_QUEER]))


def build_lookup(keys, review):
    lookup = keys.dropna().loc[lambda s: s.ne("")].value_counts().rename("n_posts").to_frame()
    for label, pattern in PATTERNS.items():
        lookup[label] = lookup.index.str.contains(pattern, na=False)
    reviewed = pd.read_excel(review, sheet_name="Review", dtype={"flair_clean": "string"}).set_index("flair_clean", verify_integrity=True)
    for label in ["question", "ally"]:
        values = pd.to_numeric(reviewed[label], errors="raise")
        if not values.dropna().isin([0, 1]).all():
            raise ValueError(f"Invalid binary review labels in {label}.")
        lookup[label] = values.reindex(lookup.index).fillna(0).astype("int8")
    for label, values in MANUAL_CORRECTIONS.items():
        lookup.loc[lookup.index.isin(values), label] = 1 if label == "question" else True
    return lookup.rename_axis("flair_clean").reset_index()


def attach(posts, lookup):
    keys = flair_key(posts["author_flair_text"])
    lookup = lookup.set_index("flair_clean", verify_integrity=True)
    unknown = keys.fillna("").ne("") & ~keys.isin(lookup.index)
    if unknown.any():
        raise ValueError(f"{unknown.sum():,} nonempty flairs missing from the reviewed lookup.")
    posts["flair_clean"] = keys
    for label in MARKERS:
        posts[label] = keys.map(lookup[label]).astype("Int8")
    return posts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("posts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lookup", type=Path, default=PRIVATE / "flair_classification_final.parquet")
    parser.add_argument("--review", type=Path, help="Rebuild from the original manual review workbook.")
    args = parser.parse_args()
    posts = pd.read_parquet(args.posts)
    if args.review:
        lookup = build_lookup(flair_key(posts["author_flair_text"]), args.review)
        save_parquet(lookup, args.output.with_name("flair_lookup_rebuilt.parquet"))
    else:
        lookup = pd.read_parquet(args.lookup)
    save_parquet(attach(posts, lookup), args.output)


if __name__ == "__main__":
    main()
