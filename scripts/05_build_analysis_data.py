"""Merge the reviewed topics by post ID and build the regression input."""
import argparse
from pathlib import Path

import pandas as pd

from common import MARKERS, PRIVATE, post_ids, post_year, save_parquet, topic_map

ANALYSIS_COLUMNS = [
    "id", "subreddit", "author_fullname", "year", "over_18", "num_comments",
    "upvote_ratio", "ups", "flair_clean", *MARKERS, "lda_topic", "bertopic_topic",
]


def attach_topics(posts, lda, bert):
    posts = posts.copy()
    posts["id"] = post_ids(posts["id"])
    if posts["id"].isna().any() or not posts["id"].is_unique:
        raise ValueError("Source posts must have unique, nonmissing IDs.")
    for method, labels, source in [
        ("lda", lda, "lda_topic_15_run"),
        ("bertopic", bert, "topic"),
    ]:
        ids = post_ids(labels["id"])
        if ids.isna().any() or not ids.is_unique:
            raise ValueError(f"{method} topic labels have missing or duplicate IDs.")
        names = labels[source].map(topic_map(method))
        if names.isna().any():
            raise ValueError(f"{method} contains cluster numbers missing from the reviewed mapping.")
        posts[f"{method}_topic"] = posts["id"].map(pd.Series(names.to_numpy(), index=ids))
    posts["year"] = post_year(posts)
    return posts.loc[posts["year"].ge(2020), ANALYSIS_COLUMNS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("posts", type=Path, help="Post-level file produced by 02_classify_flair.py.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--lda", type=Path, default=PRIVATE / "lda_15_assignments_raw.parquet")
    parser.add_argument("--bertopic", type=Path, default=PRIVATE / "bertopic_assignments.parquet")
    args = parser.parse_args()
    data = attach_topics(
        pd.read_parquet(args.posts),
        pd.read_parquet(args.lda, columns=["id", "lda_topic_15_run"]),
        pd.read_parquet(args.bertopic, columns=["id", "topic"]),
    )
    save_parquet(data, args.output)
    print(data[["lda_topic", "bertopic_topic"]].notna().sum().to_string())


if __name__ == "__main__":
    main()
