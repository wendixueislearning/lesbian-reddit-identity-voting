"""Fit the 10/15/20-topic LDA candidates and save assignments and top words."""
import argparse
from collections import Counter
from pathlib import Path
import re
import string

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from common import post_year, save_parquet


def tokenize(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    tokens = (w.strip(string.punctuation + "“”‘’").lower() for w in text.split())
    return [w for w in tokens if len(w) > 1 and w.isalpha() and w not in ENGLISH_STOP_WORDS]


def fit(posts, output, topics, workers):
    import tomotopy as tp

    text = posts["full_text"].astype("string").str.strip()
    marker = r"(?:deleted|removed)(?:\s+by\s+[^\]\r\n]+)?"
    unavailable = text.str.contains(rf"\[\s*{marker}\s*\]", case=False, na=False) | text.str.fullmatch(
        r"(?:deleted|removed)(?:\s+by\s+(?:user|moderators?|reddit))?", case=False, na=False
    )
    if "has_deleted_removed_marker" in posts:
        unavailable = posts["has_deleted_removed_marker"].fillna(unavailable).astype(bool)
    selected = post_year(posts).ge(2020) & ~unavailable & text.fillna("").ne("")
    ids = posts.loc[selected, "id"].to_numpy()
    docs = [tokenize(t) for t in text.loc[selected]]
    df, tf = Counter(), Counter()
    for tokens in docs:
        df.update(set(tokens))
        tf.update(tokens)
    keep = [word for word, count in df.items() if 20 <= count <= 0.8 * len(docs)]
    vocab = set(sorted(keep, key=lambda w: (-tf[w], w))[:30_000])
    if not vocab:
        raise ValueError("No eligible terms in the LDA vocabulary.")
    docs = [[w for w in tokens if w in vocab] for tokens in docs]
    output.mkdir(parents=True, exist_ok=True)
    for k in topics:
        model = tp.LDAModel(k=k, alpha=50 / k, eta=0.1, seed=42)
        used_ids = [post_id for post_id, words in zip(ids, docs) if words]
        for words in docs:
            if words:
                model.add_doc(words)
        for _ in range(10):
            model.train(10, workers=workers)
        probabilities = np.stack([doc.get_topic_dist() for doc in model.docs])
        assignments = pd.DataFrame({"id": used_ids, "lda_topic_15_run" if k == 15 else "lda_topic": probabilities.argmax(axis=1), "lda_topic_share": probabilities.max(axis=1)})
        save_parquet(assignments, output / f"lda_{k}_assignments_raw.parquet")
        terms = [", ".join(w for w, _ in model.get_topic_words(t, top_n=12)) for t in range(k)]
        pd.DataFrame({"topic_id": range(k), "top_words": terms}).to_csv(output / f"lda_{k}_top_words.csv", index=False)
        model.save(str(output / f"lda_{k}.bin"), full=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("posts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--topics", nargs="+", type=int, default=[10, 15, 20], choices=[10, 15, 20])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    fit(pd.read_parquet(args.posts), args.output, args.topics, args.workers)


if __name__ == "__main__":
    main()
