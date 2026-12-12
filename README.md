# Who Counts as “One of Us”?

**Identity Displays and Voting in Lesbian Reddit Communities**

This INST425 project examines how combinations of user-flair markers are associated with post upvote ratios after accounting for post content. The study corpus covers 401,977 posts from r/actuallesbians and r/LesbianActually, January 2020 through March 2025. It uses a reviewed flair lexicon, LDA and BERTopic classifications, and fractional logit models.

![Research questions and analytical workflow](figures/01_research_workflow.png)

## Results

- [The four paper tables](tables/), including the LDA and BERTopic fractional logit estimates
- [The five paper figures](figures/)
- [LDA × BERTopic cross-tab](tables/topic_comparison.xlsx) and [aligned heatmap for posts with flair](figures/05_topic_agreement.png)
- [Interactive visualizations](figures/interactive/)

![LDA and BERTopic topic agreement among posts with flair](figures/05_topic_agreement.png)

The figures and tables above come from the final manuscript or saved analysis outputs. They represent the original analysis. Files re-created by the scripts below are written separately to `outputs/`.

## Reproduce from saved labels

Use Python 3.11 or 3.12. The analysis inputs are included under `data/private/`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/06_fit_regressions.py
python scripts/07_topic_comparison.py
```

Add `--common-sample` to the regression command to require both topic labels. Use a separate `--output` directory to keep those estimates alongside the separate-sample models.

### What the available data reproduce

| Check | Original output | Included archive rerun |
|---|---:|---:|
| LDA regression posts, each specification | 45,537 | 45,537 |
| BERTopic regression posts, each specification | 44,276 | 44,272 |
| Posts with flair and both topic labels | 43,864 | 43,864 |

The complete 10 × 11 cross-tab for posts with flair matched cell for cell. The rerun LDA models reproduce the published sample sizes and rounded fit statistics. The included 2020+ text archive has 388,235 rows. It is an archived subset, so its coverage totals and some BERTopic estimates differ slightly from the full run. See [data provenance](data/README.md) for the exact Drive inputs.

## Scripts and outputs

| Script | Role | Output |
|---|---|---|
| `01_clean_posts.py INPUT OUTPUT` | Apply the verified full-text, deletion-marker, and modeling-text checks to a prepared posts Parquet | Prepared posts Parquet |
| `02_classify_flair.py POSTS OUTPUT` | Normalize flair with NFC and join the reviewed six-marker lookup | Posts with flair indicators |
| `03_fit_lda.py POSTS OUTPUT_DIR` | Fit 10-, 15-, and 20-topic candidates with the original token and vocabulary rules | Assignments, top words, model files |
| `04_fit_bertopic.py POSTS ORDER COORDINATES OUTPUT_DIR` | Fit HDBSCAN on the archived ten-dimensional UMAP coordinates and assign points to nearest original centroids | Cluster assignments and optional keyword/review outputs |
| `05_build_analysis_data.py POSTS OUTPUT` | Join saved topic labels by Reddit post ID and select the analysis columns | Analysis Parquet |
| `06_fit_regressions.py` | Fit individual-marker and combination models with each topic classification | Coefficients, sample statistics, and focal contrasts |
| `07_topic_comparison.py` | Compare topic assignments on matched IDs | Excel cross-tabs and an aligned PNG heatmap |
| `08_flair_figures.py CLASSIFIED_POSTS` | Count flair markers by month and exact marker combinations | Two PNG figures and their CSV data |

Run `python scripts/SCRIPT.py --help` for paths and options. For training or c-TF-IDF descriptions, install `requirements-topics.txt`. Use the saved labels for the manuscript results. Newly trained model IDs require manual alignment and labeling before reuse of the archived broad-topic mapping.

For an analytical rebuild with the included private inputs, first restore the split text archive:

```bash
python scripts/restore_post_archive.py
python scripts/01_clean_posts.py data/private/posts_2020_clean_available.parquet outputs/prepared_posts.parquet
python scripts/02_classify_flair.py outputs/prepared_posts.parquet outputs/classified_posts.parquet
python scripts/05_build_analysis_data.py outputs/classified_posts.parquet outputs/analysis_posts.parquet
python scripts/08_flair_figures.py outputs/classified_posts.parquet
```

The paper’s two workflow diagrams are included as original PNGs. The data archive contains Reddit text, IDs, and author information. It is intended for the private project repository. The cleaned text Parquet is stored in seven parts. The restoration script checks its SHA-256 before writing it.
