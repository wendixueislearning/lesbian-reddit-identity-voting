"""Fit HDBSCAN on saved MiniLM–UMAP coordinates and describe the clusters."""

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import pairwise_distances_argmin_min

from common import PRIVATE, ROOT, post_ids, post_year

INPUT = PRIVATE / "posts_2020_clean.parquet"
TEXT_ORDER = ROOT / "data/cache/text_order.parquet"
UMAP_COORDINATES = ROOT / "data/cache/umap_embeddings.npy"
TEXT_LOOKUP = None  # Set to cached_vector_text_order.parquet to export keywords and examples.
OUTPUT = ROOT / "outputs/bertopic"


def assign_topics(order, coordinates):
    original = HDBSCAN(min_cluster_size=300, min_samples=15, cluster_selection_method="eom").fit_predict(coordinates)
    members = original >= 0
    topic_ids, group = np.unique(original[members], return_inverse=True)
    centers = np.zeros((len(topic_ids), coordinates.shape[1]), dtype=np.float64)
    np.add.at(centers, group, coordinates[members])
    centers /= np.bincount(group)[:, None]
    nearest, distance = pairwise_distances_argmin_min(coordinates, centers)
    return order.assign(original_topic=original, topic=topic_ids[nearest], distance_to_center=distance)


def describe(assignments, texts, output):
    from bertopic.vectorizers import ClassTfidfTransformer

    joined = assignments.merge(texts, on="dedup_key", validate="one_to_one", how="left")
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


OUTPUT.mkdir(parents=True, exist_ok=True)
posts = pd.read_parquet(INPUT)
eligible = post_ids(posts.loc[post_year(posts).ge(2020), "id"])
order = pd.read_parquet(TEXT_ORDER, columns=["id", "dedup_key"])
vectors = np.load(UMAP_COORDINATES, mmap_mode="r", allow_pickle=False)
assert len(vectors) == len(order), "UMAP rows and text-order rows must match."
use = post_ids(order["id"]).isin(eligible).to_numpy(dtype=bool)
result = assign_topics(order.loc[use].reset_index(drop=True), vectors[use])
result.to_parquet(OUTPUT / "bertopic_assignments.parquet", index=False)
if TEXT_LOOKUP:
    describe(result, pd.read_parquet(TEXT_LOOKUP, columns=["dedup_key", "lda_text"]), OUTPUT)
print(f"{len(result):,} texts, {result.topic.nunique()} clusters, {result.original_topic.eq(-1).sum():,} initially labeled noise.")
