# Data provenance

## Included in this private repository

| File | Unit and scope |
|---|---|
| `posts_2020_clean.parquet` | All 401,977 posts in the study period, with all 57 columns from the full cleaned export. Run `python scripts/restore_post_archive.py` to assemble the stored parts. |
| `analysis_posts_2020.parquet` | All 401,977 posts with the reviewed flair lookup and both saved broad-topic variables joined by ID. |
| `lda_15_assignments_raw.parquet` | 379,597 original post-level LDA assignments and dominant-topic probabilities. |
| `bertopic_assignments.parquet` | 355,671 original and final cluster IDs with distance to the assigned centroid. Text is stored in the post archive where available. |
| `flair_classification_final.parquet`, `flair_question_review.xlsx` | Final flair lookup and reviewed question/ally labels. |
| `bertopic_cluster_review.xlsx` | Sampled texts and the final cluster-to-topic review. |

A missing topic denotes a post without a matching assignment. **Unclear Topic** is a reviewed BERTopic category. It remains distinct from a failed join.

The analysis input was also rebuilt directly from the original final flair export, `post_with_diverse_flair_1204.parquet` (596,601 source posts). After filtering to the study period and joining the saved topic labels, all columns and row values matched the 401,977-row analysis file in this repository.

## Full analysis sources in Google Drive

- [INST425 project notebook folder](https://drive.google.com/drive/folders/1nJe_aqpMRhag9LHw1Y_wSqjAWvE2mjcV)
- [Cleaning and topic-preparation notebook](https://colab.research.google.com/drive/190XmdPl9i04bnsMrsz6O4zLk_OcyJR_1)
- [Verified cleaned posts](https://drive.google.com/file/d/1bkwzovKIa5WmPw-DL-9Ume1Iq3RNVkGI/view)
- [Original final flair post file](https://drive.google.com/file/d/16wOyhiSoIaWg0Kf4hlIC0FDQe4hc7IKg/view)
- [Original final BERTopic post file](https://drive.google.com/file/d/1zkDSDwRPAXA6wj7qoHZxIofdcyxGMnEd/view)
- [LDA run directory and full labeled export](https://drive.google.com/drive/folders/16em91ZmiErtVDPsnro-mlx7WGSCw6450)
- [Archived 2020+ LDA clean export](https://drive.google.com/file/d/1KDUMrDNEbVAfm0cKGfUKJIUUMsMbFQIf/view)
- [BERTopic analysis notebook and cached UMAP inputs](https://colab.research.google.com/drive/1gTpv6TEfOqN7qDwM8QZiEwlNd0bs33Wa)
- [Original BERTopic topic assignments and figures](https://drive.google.com/drive/folders/11aRxof_aPUkDojCh_c1taBcI-V79EpnS)

The historical raw-post ingestion and the original UMAP cache are external inputs. The cleaning script consolidates the post text logic from the cleaning notebook and starts from a prepared Parquet export. The BERTopic script uses the saved UMAP coordinate array and its corresponding row-order file. To rebuild the analysis input, restore the cleaned 2020+ Parquet and run scripts 02 and 05 using the supplied flair lookup and label files. The uploaded source export also covers earlier years, which are outside the study period.
