# Amazon Review Sentiment Analysis using NLP and Machine Learning

An end-to-end NLP project analyzing 60,889 Amazon customer-review records. It compares a conventional row-stratified baseline with a duplicate-aware evaluation that keeps identical cleaned review text in a single partition.

> **Current primary evaluation:** the duplicate-aware grouped split. The original stratified result is retained as a comparison baseline, not presented as the final generalization estimate. Labels are derived from star ratings, so this is evaluation against rating-derived proxy labels rather than independently human-annotated sentiment.

## Current evaluation

The notebook's saved outputs report the following results for balanced Logistic Regression:

| Evaluation design | Accuracy | Macro F1 |
|---|---:|---:|
| Original row-stratified split | 80.76% | 0.6392 |
| Duplicate-aware grouped split | 81.68% | 0.6349 |

The grouped split is designed to prevent exact cleaned-review text from appearing in both training and test partitions. The notebook reports that 18.93% of cleaned records are duplicate text instances and that 20.58% of rows in the original random test partition had a cleaned-text match in training. These are exact-text overlap checks; they do not establish that all semantic or near-duplicate leakage is absent.

**Interpretation:** the grouped-split Macro F1 is slightly lower (0.0042 absolute), while accuracy is higher. The result does not support claiming a large leakage-driven performance inflation. The duplicate-aware protocol is nevertheless the more defensible primary estimate for evaluation on unseen review wording.

## Repository status and model artifact caveat

The notebook contains both experiments and saved grouped-split metrics. However, the currently committed API model and vectorizer were exported before the grouped-split experiment, according to the notebook/repository history described in the project audit. They have **not yet been verified or replaced with artifacts trained on the grouped-split training partition**.

Therefore, the API artifacts should be treated as the original row-stratified model until a local, executed retraining/export is completed. Do not interpret the API's predictions as coming from the duplicate-aware experiment.

## Project workflow

1. Load and clean the review records.
2. Explore ratings, categories, and text characteristics.
3. Establish VADER and supervised-model baselines.
4. Evaluate a conventional stratified split.
5. Repeat the supervised evaluation using a duplicate-aware group split.
6. Compare the two evaluation protocols and inspect per-class performance.
7. Serve the currently exported model through FastAPI (artifact provenance caveat above).

## Dataset and labels

The notebook reports 60,889 source records and 60,857 retained records after removing missing/blank review text. Sentiment classes are derived from star ratings: 1–2 stars Negative, 3 stars Neutral, and 4–5 stars Positive. These labels are rating-derived proxies and should not be described as independent human sentiment annotations.

The raw CSV is not included in this repository. Obtain it from the dataset's original source and place it at `data/raw/reviews.csv`. Record and verify the source, version, and redistribution terms before sharing the file.

## Reproducibility

- Python environment used in the saved notebook: Python 3.14.6.
- Install dependencies with `pip install -r requirements.txt`.
- Place the authorized source data at `data/raw/reviews.csv`.
- Run `notebooks/sentiment_analysis_clean.ipynb` from the project root.
- The metrics above are transcribed from saved notebook execution outputs. A clean end-to-end rerun has not been performed as part of this documentation update.

## API

Start the API with:

```bash
uvicorn app:app --reload --port 8000
```

Interactive documentation: `http://127.0.0.1:8000/docs`.

The API currently loads `artifacts/tfidf_vectorizer.joblib` and `artifacts/logistic_regression_model.joblib`. These files must be regenerated from the grouped-split experiment before the API can be described as serving the duplicate-aware champion model.

## Limitations

- Rating-derived labels are imperfect proxies for textual sentiment.
- Exact duplicate grouping does not eliminate near-duplicate or semantic overlap.
- A grouped holdout estimates performance on held-out text groups from this dataset; it is not evidence of deployment performance across different marketplaces or time periods.
- The dataset source and redistribution permission must be documented before redistributing raw data.
- The current API artifact provenance remains the original experiment pending retraining and verification.
