"""Fit the four author-clustered fractional logit models in Table 4."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from common import BERT_EVERYDAY, EVERYDAY, GROUPS, MARKERS, PRIVATE, REFERENCE_GROUP


def fit(data, method, common_sample=False):
    topic = f"{method}_topic"
    reference = EVERYDAY if method == "lda" else BERT_EVERYDAY
    controls = ["over_18", "num_comments", "year", "subreddit", topic]
    columns = ["upvote_ratio", "author_fullname", *MARKERS, *controls]
    eligible = data["year"].ge(2020) & data["flair_clean"].fillna("").ne("")
    if common_sample:
        eligible &= data[["lda_topic", "bertopic_topic"]].notna().all(axis=1)
    sample = data.loc[eligible, columns].copy()
    author = sample["author_fullname"].astype("string").str.strip()
    sample["author_fullname"] = author.mask(author.str.lower().isin(["", "deleted", "[deleted]"]))
    valid = (
        sample[MARKERS].isin([0, 1]).all(axis=1)
        & sample["over_18"].isin([0, 1])
        & sample["upvote_ratio"].between(0, 1)
        & sample["num_comments"].ge(0)
        & np.isfinite(sample["num_comments"])
    )
    sample = sample.loc[valid.fillna(False)].dropna().astype({
        **dict.fromkeys([*MARKERS, "over_18", "year"], int),
        "subreddit": str, "upvote_ratio": float, "num_comments": float,
    })
    if reference not in set(sample[topic]) or sample["author_fullname"].nunique() < 2:
        raise ValueError(f"The {method} model has no topic reference or fewer than two authors.")
    sample["topic"] = pd.Categorical(sample[topic], categories=[reference, *sorted(set(sample[topic]) - {reference})])
    sample["flair_group"] = [GROUPS.get(x, "Other") for x in sample[MARKERS[:4]].itertuples(index=False, name=None)]
    categories = [REFERENCE_GROUP, *sorted(set(sample["flair_group"]) - {REFERENCE_GROUP})]
    if REFERENCE_GROUP not in set(sample["flair_group"]):
        raise ValueError("The flair reference group is missing.")
    sample["flair_group"] = pd.Categorical(sample["flair_group"], categories=categories)
    adjustment = "C(year) + C(subreddit) + over_18 + num_comments + C(topic, Treatment(reference=0))"
    models = {}
    for name, terms in [("individual", " + ".join(MARKERS)), ("combinations", "C(flair_group, Treatment(reference=0))")]:
        models[name] = smf.glm(
            f"upvote_ratio ~ {terms} + {adjustment}", data=sample, family=sm.families.Binomial(), missing="raise"
        ).fit(cov_type="cluster", cov_kwds={"groups": sample["author_fullname"].to_numpy()})
    return models, sample["author_fullname"].nunique()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PRIVATE / "analysis_posts_2020_available.parquet")
    parser.add_argument("--output", type=Path, default=Path("outputs/regression"))
    parser.add_argument("--common-sample", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(args.data)
    stats, contrasts = [], []
    for method in ("lda", "bertopic"):
        fits, authors = fit(data, method, args.common_sample)
        for spec, model in fits.items():
            stats.append((method, spec, int(model.nobs), authors, model.pseudo_rsquared(kind="cs"), model.converged))
            model.summary2().tables[1].to_csv(args.output / f"{method}_{spec}.csv")
            if spec == "combinations":
                terms = [next((t for t in model.params.index if t.endswith(f"[T.{group}]")), None) for group in ("Trans/NB + Lesbian culture", "Trans/NB only")]
                if all(terms):
                    contrast = pd.Series(0.0, index=model.params.index)
                    contrast.loc[terms] = [1.0, -1.0]
                    test = model.t_test(contrast.to_numpy())
                    contrasts.append((method, test.effect.item(), *test.conf_int()[0], test.pvalue.item()))
    models = pd.DataFrame(stats, columns=["method", "specification", "posts", "author_clusters", "cox_snell_r2", "converged"])
    models.to_csv(args.output / "model_summary.csv", index=False)
    pd.DataFrame(contrasts, columns=["method", "estimate", "ci_lower", "ci_upper", "p_value"]).to_csv(args.output / "focal_contrasts.csv", index=False)
    print(models.to_string(index=False))


if __name__ == "__main__":
    main()
