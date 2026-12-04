# Evaluation Report — Customer Review Sentiment Analysis

## Executive summary

The tuned TF-IDF + Logistic Regression pipeline attained **100.00% test accuracy, 100.00% macro-F1, and 100.00% macro one-vs-rest ROC-AUC** on a 2,000-record held-out set. Every tested baseline tied at the displayed precision. Logistic Regression was selected for its native class-probability output for the Streamlit demo—not because it outperformed the other models.

**Important caveat:** the 10,000-row dataset has only 300 distinct exact review texts; this means 9,700 records repeat an existing text. All repeated texts were kept together across training, CV, and test splits. The perfect result still reflects the dataset's highly repetitive, lexically separable examples and should not be read as expected performance on new real-world reviews.

## Dataset and cleaning

- Rows: 10,000; columns: `review_id`, `review_text`, `sentiment`, `category`, `source`.
- Labels: 3,334 Positive, 3,333 Negative, 3,333 Neutral; no meaningful class imbalance.
- Missing review text/labels after cleaning: 0. Exact duplicate rows: 0. Review IDs: unique.
- Unique exact review texts: 300. Median review length: 17 words; mean: 16.3 words.
- The model uses only `review_text`; category/source are explored but not used as predictive inputs.

## Language coverage

The final inference pipeline includes a small phrase normalizer for selected common Romanized Hinglish/Tenglish expressions and selected Hindi/Telugu-script phrases. For example, common forms of “bahut accha,” “bagoledu,” and “చాలా బాగుంది” are converted to English sentiment cues before TF-IDF. This is not machine translation and does not cover all spellings, dialects, idioms, negation scope, sarcasm, or code-switching. The official metrics below are measured on the provided English-heavy dataset only; no representative labeled Hinglish/Tenglish test set was provided, so bilingual support is only manually smoke-tested.

The Streamlit app also has a **Batch CSV** tab. Upload a file with review text, select the text column, analyze, and download the original columns plus predicted label, top-class score, and per-class probabilities. Blank rows are retained without predictions.

## Validation design

- Holdout: 5-fold `StratifiedGroupKFold`, using the first shuffled fold as test (seed 42); 8,000 train rows / 2,000 test rows.
- Group key: exact review text. Training has 240 distinct texts and test has 60; overlap is 0.
- Tuning CV: 3-fold `StratifiedGroupKFold` within training data. Scoring: macro-F1. This prevents duplicates of the same text from leaking across folds.
- Preprocessing: TF-IDF; lowercase and Unicode accent normalization; tune unigrams vs. uni/bigrams and sublinear term frequency. Stop words are retained to preserve negation.

## Model comparison (same text-group holdout)

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 100.00% | 100.00% | 100.00% | 100.00% |
| Logistic Regression | 100.00% | 100.00% | 100.00% | 100.00% |
| Linear SVM | 100.00% | 100.00% | 100.00% | 100.00% |

All three classifiers tie at 100.00% on this evaluation set. Therefore the final selection is based on application suitability: Logistic Regression exposes `predict_proba`, which supports a simple per-class probability display. The displayed probabilities are not calibrated.

## Tuning and final metrics

Grid search selected **C=0.5**, TF-IDF **ngram range (1, 1)**, and **sublinear_tf=True**. Best group-aware CV macro-F1: **100.00%**. The CV/search ceiling means no real performance gain over other settings can be claimed from this dataset.

| Metric | Test score |
|---|---:|
| Accuracy | 100.00% |
| Macro precision | 100.00% |
| Macro recall | 100.00% |
| Macro-F1 | 100.00% |
| Weighted precision | 100.00% |
| Weighted recall | 100.00% |
| Weighted-F1 | 100.00% |
| Macro ROC-AUC (one-vs-rest) | 100.00% |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 100.00% | 100.00% | 100.00% | 669 |
| Neutral | 100.00% | 100.00% | 100.00% | 664 |
| Positive | 100.00% | 100.00% | 100.00% | 667 |

### Confusion matrix

Rows are actual labels and columns are predicted labels; order is Negative, Neutral, Positive.

| Actual \ Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 669 | 0 | 0 |
| Neutral | 0 | 664 | 0 |
| Positive | 0 | 0 | 667 |

## Visual artifacts

- `figures/sentiment_distribution.png` — target label balance.
- `figures/review_length_by_sentiment.png` — review-length distribution by label.
- `figures/category_sentiment_counts.png` — sentiment counts by category.
- `figures/model_comparison.png` — baseline macro-F1.
- `figures/confusion_matrix.png` — final test confusion matrix.
- `figures/roc_ovr.png` — class-specific one-vs-rest ROC curves.

## Model selection rationale and limitations

TF-IDF is a transparent sparse text representation, and Logistic Regression is a standard multi-class baseline that returns class probabilities. The model uses the whole vectorizer-plus-classifier pipeline so inference is consistent with training. Exact duplicate reviews were grouped rather than randomly distributed; otherwise near-identical repeated strings would inflate the score.

The near-ceiling metrics remain a dataset limitation: only 300 unique texts represent 10,000 rows, and wording appears strongly associated with labels. Before real use, collect a broader independent dataset, preserve the same group-aware split strategy, test on unseen sources/time periods, inspect errors, and calibrate probabilities if confidence has decision impact.

## Reproducibility

Run `python train.py` from the project root. The final artifact is `models/sentiment_pipeline.joblib`; metrics and figures are written to `reports/`. Runtime versions used for this run: Python 3.13.15, scikit-learn 1.9.1, pandas 3.0.6, joblib 1.6.0. Dataset SHA-256: `743d72f2d6c9117c0306e2f27181ee8f8603bd9459e47bfc1984cbbbd6b0e643`.
