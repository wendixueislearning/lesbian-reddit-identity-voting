"""Add the saved LDA and BERTopic labels to the classified posts."""
import pandas as pd

from common import MARKERS, PRIVATE, ROOT, post_ids, post_year, topic_map

INPUT = ROOT / "outputs/classified_posts.parquet"
OUTPUT = ROOT / "outputs/analysis_posts.parquet"
LDA_FILE = PRIVATE / "lda_15_assignments_raw.parquet"
BERTOPIC_FILE = PRIVATE / "bertopic_assignments.parquet"

posts = pd.read_parquet(INPUT)
lda = pd.read_parquet(LDA_FILE)
bertopic = pd.read_parquet(BERTOPIC_FILE)

posts["id"] = post_ids(posts["id"])
lda["id"] = post_ids(lda["id"])
bertopic["id"] = post_ids(bertopic["id"])

lda["lda_topic"] = lda["lda_topic_15_run"].map(topic_map("lda"))
bertopic["bertopic_topic"] = bertopic["topic"].map(topic_map("bertopic"))
posts = posts.merge(lda[["id", "lda_topic"]], on="id", how="left")
posts = posts.merge(bertopic[["id", "bertopic_topic"]], on="id", how="left")

posts["year"] = post_year(posts)
columns = [
    "id", "subreddit", "author_fullname", "year", "over_18", "num_comments",
    "upvote_ratio", "ups", "flair_clean", *MARKERS, "lda_topic", "bertopic_topic",
]
analysis = posts.loc[posts["year"].ge(2020), columns]
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
analysis.to_parquet(OUTPUT, index=False)
print(analysis[["lda_topic", "bertopic_topic"]].notna().sum())
