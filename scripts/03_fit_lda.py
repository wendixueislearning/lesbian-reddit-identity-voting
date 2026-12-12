"""Fit the 10/15/20-topic LDA candidates and save assignments and top words."""
from collections import Counter
import re
import string

import numpy as np
import tomotopy as tp
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from common import PRIVATE, ROOT, post_year

INPUT = PRIVATE / "posts_2020_clean.parquet"
OUTPUT = ROOT / "outputs/lda"
TOPICS = [10, 15, 20]
WORKERS = 4


def tokenize(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    tokens = (w.strip(string.punctuation + "“”‘’").lower() for w in text.split())
    return [w for w in tokens if len(w) > 1 and w.isalpha() and w not in ENGLISH_STOP_WORDS]


posts = pd.read_parquet(INPUT)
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
docs = [[w for w in tokens if w in vocab] for tokens in docs]
OUTPUT.mkdir(parents=True, exist_ok=True)
for k in TOPICS:
    model = tp.LDAModel(k=k, alpha=50 / k, eta=0.1, seed=42)
    used_ids = [post_id for post_id, words in zip(ids, docs) if words]
    for words in docs:
        if words:
            model.add_doc(words)
    for _ in range(10):
        model.train(10, workers=WORKERS)
    probabilities = np.stack([doc.get_topic_dist() for doc in model.docs])
    assignments = pd.DataFrame({"id": used_ids, "lda_topic_15_run" if k == 15 else "lda_topic": probabilities.argmax(axis=1), "lda_topic_share": probabilities.max(axis=1)})
    assignments.to_parquet(OUTPUT / f"lda_{k}_assignments_raw.parquet", index=False)
    terms = [", ".join(w for w, _ in model.get_topic_words(t, top_n=12)) for t in range(k)]
    pd.DataFrame({"topic_id": range(k), "top_words": terms}).to_csv(OUTPUT / f"lda_{k}_top_words.csv", index=False)
    model.save(str(OUTPUT / f"lda_{k}.bin"), full=True)
