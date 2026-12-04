# Customer Review Sentiment Analysis

Beginner-to-intermediate end-to-end NLP/ML project for three-way sentiment classification. The full project uses the supplied 10,000-row review dataset and includes a reproducible training script, notebook, tuned serialized pipeline, Streamlit application, evaluation artifacts, and demo guide.

## Quick start

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Open the local Streamlit URL printed in the terminal. To explore the analysis notebook, launch `jupyter notebook` and open `notebooks/sentiment_analysis.ipynb`.

A trained pipeline (`models/sentiment_pipeline.joblib`) is committed, so the app runs without retraining. Run `python train.py` only to reproduce the model and the artifacts in `reports/`.

### Requirements

- Python 3.10+ (developed on Python 3.13)
- Dependencies pinned by ranges in `requirements.txt` (pandas, numpy, scikit-learn, joblib, matplotlib, streamlit, jupyter)

### Running the tests

```bash
python -m unittest discover -s tests -v
```

The smoke tests load the committed model and check English prediction, bilingual phrase normalization, probability validity, and CSV batch inference. No environment variables or API keys are needed to run this project; `.env` files and local virtual environments are excluded by `.gitignore`.

## Dataset

`data/reviews.csv` contains 10,000 records with `review_id`, `review_text`, `sentiment`, `category`, and `source`. The target classes are Positive, Negative, and Neutral. Each label is almost exactly balanced. The dataset has repeated exact review texts (300 unique text templates across 10,000 rows); exact repetitions are preserved as records but grouped together during train/test and cross-validation splits to avoid text leakage.

## Workflow

1. Validate required fields, remove rows with missing/blank text or labels, normalize labels, and preserve repeated examples.
2. Explore class counts, category/source coverage, and review-length distribution.
3. Normalize selected common Hinglish/Tenglish and Hindi/Telugu-script cues, then use TF-IDF with lowercase normalization; tune unigram vs. unigram/bigram features. Stop words are retained because terms such as “not” can reverse sentiment.
4. Compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
5. Tune Logistic Regression with GridSearchCV, macro-F1 selection, and group-aware stratified CV.
6. Evaluate on a held-out set of review-text groups with accuracy, macro/weighted precision/recall/F1, confusion matrix, and multiclass one-vs-rest ROC-AUC.
7. Save the complete language-normalizer + TF-IDF + classifier pipeline to `models/sentiment_pipeline.joblib`.
8. Use that saved pipeline from the Streamlit app; app startup does not retrain. A phrase-normalization stage handles selected common Hinglish/Tenglish and Hindi/Telugu-script sentiment expressions before TF-IDF. The Streamlit app also supports single reviews and CSV batch predictions with downloadable results.

## Results

On the supplied English-heavy dataset, the final group-held-out test accuracy, macro-F1, and macro one-vs-rest ROC-AUC were **100.00%**, **100.00%**, and **100.00%**. All three baseline models tied at these scores; Logistic Regression is used for the app because it exposes class probabilities. See `reports/evaluation_report.md` for the confusion matrix, tuning details, and caveats.

**Dataset caveat:** the 10,000 records contain only 300 distinct exact review texts. The reported metrics are for the supplied English-heavy dataset only; Hinglish/Tenglish phrase support is a small, manually smoke-tested bridge and has not been benchmarked on representative labeled bilingual data. Identical text values are grouped together in holdout and CV splits, but the resulting perfect scores still reflect a highly repetitive corpus and should not be generalized to new real-world reviews. Use a broader independent test set before deployment.

## Project files

- `train.py` — cleaning, group-aware split, baseline comparison, tuning, evaluation, plots, and model serialization.
- `notebooks/sentiment_analysis.ipynb` — annotated walkthrough of the full workflow.
- `app.py` — Streamlit single-review and CSV batch prediction UI with downloadable output.
- `text_normalizer.py` — limited Hindi-English/Telugu-English phrase normalization; not a general translator.
- `batch_predictions.py` — reusable CSV/DataFrame batch inference helper.
- `data/sample_reviews_bilingual.csv` — illustrative Hinglish/Tenglish/Telugu smoke examples for the app.
- `models/sentiment_pipeline.joblib` — trained complete inference pipeline.
- `reports/` — metrics, comparison, confusion matrix, and generated figures.
- `demo_script.md` — short demonstration flow and explanation prompts.

## Notes

The app probability is the classifier's predicted class probability and is not calibrated. The project demonstrates classical NLP/ML rather than deep learning or generative AI.
