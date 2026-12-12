"""Reproduce the LDA–BERTopic cross-tab and aligned heatmap."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import PRIVATE, topic_map

LDA = topic_map("lda")
BERT = topic_map("bertopic")
PAIRS = [
    (LDA[6], "Everyday Experiences & Emotional Sharing", "Everyday experiences"),
    (LDA[1], "Dating & Relationships", "Dating & relationships"),
    (LDA[2], "Seeking Friends & Dates", "Seeking friends & dates"),
    (LDA[0], "Sex & Physical Intimacy", "Sex & intimacy"),
    (LDA[5], "Sexual Attraction & Identity Exploration", "Attraction & identity exploration"),
    (LDA[3], "Lesbian Identity & Belonging", "Lesbian identity & belonging"),
    (LDA[8], "Coming Out & Family Life", "Family & coming out"),
    (LDA[9], "Community Life & Visibility", "Community life"),
    (LDA[10], "Media, Arts & Popular Culture", "Media & culture"),
    (LDA[13], "Appearance, Style & Self-Presentation", "Appearance & expression"),
]
LDA_ORDER, BERT_ORDER, LABELS = map(list, zip(*PAIRS))
BERT_ORDER.append("Unclear Topic")


def tables(sample):
    both = sample.dropna(subset=["lda_topic", "bertopic_topic"])
    counts = pd.crosstab(both["lda_topic"], both["bertopic_topic"]).reindex(
        index=LDA_ORDER, columns=BERT_ORDER, fill_value=0
    )
    row_pct = counts.div(counts.sum(axis=1).replace(0, float("nan")), axis=0).mul(100)
    col_pct = counts.div(counts.sum(axis=0).replace(0, float("nan")), axis=1).mul(100)
    lda, bert = sample["lda_topic"].notna(), sample["bertopic_topic"].notna()
    summary = {
        "eligible_posts": len(sample), "both": len(both), "lda_only": (lda & ~bert).sum(),
        "bertopic_only": (bert & ~lda).sum(), "neither": (~bert & ~lda).sum(),
        "adjusted_rand": adjusted_rand_score(both["lda_topic"], both["bertopic_topic"]) if len(both) > 1 else None,
        "normalized_mutual_information": normalized_mutual_info_score(both["lda_topic"], both["bertopic_topic"]) if len(both) > 1 else None,
    }
    return summary, counts, row_pct, col_pct


def heatmap(row_pct, n, path):
    fig, ax = plt.subplots(figsize=(14, 9), layout="constrained")
    img = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(BERT_ORDER)), LABELS + ["Unclear (BERTopic only)"], rotation=38, ha="right")
    ax.set_yticks(range(len(LDA_ORDER)), LABELS)
    ax.set(xlabel="BERTopic", ylabel="LDA")
    ax.set_title(f"How LDA topics map to BERTopic\n{n:,} posts with flair and both labels", loc="left")
    ax.axvline(len(LDA_ORDER) - 0.5, color="#7A8794")
    for row, values in enumerate(row_pct.to_numpy()):
        for col, value in enumerate(values):
            if pd.notna(value):
                ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=9, color="white" if value >= 55 else "#172734")
        ax.add_patch(Rectangle((row - 0.5, row - 0.5), 1, 1, fill=False, edgecolor="#37637B"))
    fig.colorbar(img, ax=ax, label="Share within each LDA topic (%)", shrink=0.82)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PRIVATE / "analysis_posts_2020_available.parquet")
    parser.add_argument("--output", type=Path, default=Path("outputs/topics"))
    args = parser.parse_args()
    posts = pd.read_parquet(args.data, columns=["year", "flair_clean", "lda_topic", "bertopic_topic"])
    posts = posts.loc[posts["year"].ge(2020)]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with pd.ExcelWriter(args.output / "topic_comparison.xlsx", engine="openpyxl") as writer:
        for label, sample in [("All", posts), ("Flair", posts.loc[posts["flair_clean"].fillna("").ne("")])]:
            stats, counts, row_pct, col_pct = tables(sample)
            summary[label] = stats
            for name, frame in [("counts", counts), ("row pct", row_pct.round(2)), ("col pct", col_pct.round(2))]:
                frame.to_excel(writer, sheet_name=f"{label} {name}")
            if label == "Flair" and stats["both"]:
                heatmap(row_pct, stats["both"], args.output / "topic_agreement_flair.png")
        pd.DataFrame(summary).T.to_excel(writer, sheet_name="Coverage")
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
