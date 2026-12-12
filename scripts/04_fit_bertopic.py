"""Fit HDBSCAN on saved MiniLM–UMAP coordinates and describe the clusters."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import pairwise_distances_argmin_min

from common import post_ids, post_year, save_parquet


def assign_topics(order, coordinates):
    original = HDBSCAN(min_cluster_size=300, min_samples=15, cluster_selection_method="eom").fit_predict(coordinates)
    members = original >= 0
    if not members.any():
        raise ValueError("HDBSCAN found no clusters.")
    topic_ids, group = np.unique(original[members], return_inverse=True)
    centers = np.zeros((len(topic_ids), coordinates.shape[1]), dtype=np.float64)
    np.add.at(centers, group, coordinates[members])
    centers /= np.bincount(group)[:, None]
    nearest, distance = pairwise_distances_argmin_min(coordinates, centers)
    return order.assign(original_topic=original, topic=topic_ids[nearest], distance_to_center=distance)


def describe(assignments, texts, output):
    from bertopic.vectorizers import ClassTfidfTransformer

    joined = assignments.merge(texts, on="dedup_key", validate="one_to_one", how="left")
    if joined["lda_text"].isna().any():
        raise ValueError("Some assignments have no matching text.")
    topics = joined.groupby("topic")["lda_text"].agg(" ".join)
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30_000)
    counts = vectorizer.fit_transform(topics)
    scores = ClassTfidfTransformer().fit_transform(counts)
    terms = vectorizer.get_feature_names_out()
    words = []
    for i, topic in enumerate(topics.index):
        row = scores.getrow(i)
        order = np.argsort(row.data)[::-1][:10]
        words.extend((topic, terms[row.indices[j]], row.data[j]) for j in order)
    pd.DataFrame(words, columns=["topic", "keyword", "c_tf_idf"]).to_csv(output / "bertopic_keywords.csv", index=False)
    original = joined.loc[joined.original_topic.eq(joined.topic)]
    noise = joined.loc[joined.original_topic.eq(-1)]
    with pd.ExcelWriter(output / "bertopic_cluster_review.xlsx", engine="openpyxl") as writer:
        for name, pool in [("Original members", original), ("Former noise", noise)]:
            examples = pool.sample(frac=1, random_state=42).groupby("topic").head(10).sort_values("topic")
            examples.drop(columns="dedup_key").to_excel(writer, sheet_name=name, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("posts", type=Path)
    parser.add_argument("text_order", type=Path)
    parser.add_argument("umap_coordinates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texts", type=Path, help="Text lookup with dedup_key and lda_text for review outputs.")
    args = parser.parse_args()
    posts = pd.read_parquet(args.posts)
    eligible = post_ids(posts.loc[post_year(posts).ge(2020), "id"])
    order = pd.read_parquet(args.text_order, columns=["id", "dedup_key"])
    vectors = np.load(args.umap_coordinates, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (len(order), 10) or not order["dedup_key"].is_unique:
        raise ValueError("The UMAP cache and text order are misaligned.")
    use = post_ids(order["id"]).isin(eligible).to_numpy(dtype=bool)
    result = assign_topics(order.loc[use].reset_index(drop=True), vectors[use])
    save_parquet(result, args.output / "bertopic_assignments.parquet")
    if args.texts:
        describe(result, pd.read_parquet(args.texts, columns=["dedup_key", "lda_text"]), args.output)
    print(f"{len(result):,} texts, {result.topic.nunique()} clusters, {result.original_topic.eq(-1).sum():,} initially labeled noise.")


if __name__ == "__main__":
    main()
