"""Regenerate the monthly flair and exact-combination figures from classified posts."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pandas.api.types import is_numeric_dtype

from common import MARKERS

LABELS = dict(zip([*MARKERS[:4], "ally"], ["Trans/NB", "Lesbian culture", "Bi/Pan/Ace", "Gay/Queer", "Ally"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classified_posts", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/flair"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    posts = pd.read_parquet(args.classified_posts, columns=["created_utc", "flair_clean", *LABELS])
    timestamps = posts["created_utc"]
    unit = {"unit": "s"} if is_numeric_dtype(timestamps) else {}
    timestamps = pd.to_datetime(timestamps, utc=True, errors="coerce", **unit)
    posts = posts.loc[timestamps.ge(pd.Timestamp("2020-01-01", tz="UTC"))]
    month = timestamps.loc[posts.index].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    monthly = posts[list(LABELS)].eq(1).fillna(False).groupby(month).sum().rename(columns=LABELS)
    monthly.to_csv(args.output / "monthly_flair.csv")
    ax = monthly.plot(figsize=(13, 5), linewidth=1.6)
    ax.set(xlabel="Month", ylabel="Number of posts", ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.figure.savefig(args.output / "monthly_flair.png", dpi=200, bbox_inches="tight")
    plt.close(ax.figure)

    markers = MARKERS[:4]
    combinations = posts.loc[posts["flair_clean"].fillna("").ne(""), markers].value_counts().rename("n_posts").reset_index()
    combinations.to_csv(args.output / "flair_combinations.csv", index=False)
    fig, (ax, dots) = plt.subplots(2, 1, figsize=(13, 6), sharex=True, height_ratios=[3, 1.4], layout="constrained")
    colors = ["#9CA3AF" if n else "#345B85" for n in combinations[markers].eq(0).all(axis=1)]
    bars = ax.bar(range(len(combinations)), combinations.n_posts, color=colors)
    ax.bar_label(bars, labels=[f"{n:,}" for n in combinations.n_posts], padding=3, fontsize=9)
    ax.set(ylabel="Number of posts")
    ax.margins(y=0.15)
    for i, row in combinations.iterrows():
        active = [j for j, marker in enumerate(markers) if row[marker] == 1]
        dots.scatter([i] * len(markers), range(len(markers)), color="#D1D5DB", s=36)
        if active:
            dots.plot([i, i], [min(active), max(active)], color="#345B85")
            dots.scatter([i] * len(active), active, color="#345B85", s=48, zorder=3)
    dots.set_yticks(range(len(markers)), [LABELS[m] for m in markers])
    dots.set(xticks=[], ylim=(len(markers) - 0.5, -0.5))
    fig.savefig(args.output / "flair_combinations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
