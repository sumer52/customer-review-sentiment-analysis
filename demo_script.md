# 3-minute demo script

1. **Problem (20 sec):** “This system classifies customer review text into Positive, Negative, or Neutral.”
2. **Dataset and leakage check (30 sec):** Show the 10,000-row CSV and three balanced labels. Explain that there are 300 unique review texts repeated across rows, so identical texts were kept in one split to avoid leakage.
3. **Text-to-features (35 sec):** Explain TF-IDF: a sparse numeric representation that weights useful terms; unigrams and bigrams capture short phrases. Stop words were not removed so negation such as “not good” is retained.
4. **Model selection (35 sec):** Show the baseline comparison and GridSearchCV results. Logistic Regression returns class probabilities, which makes it practical for this simple interface.
5. **Evaluation (35 sec):** Open the confusion matrix and report macro precision, recall, F1, accuracy, and multiclass ROC-AUC. Mention group-aware split/CV and the limitation that this dataset is template-heavy.
6. **Live app (45 sec):** Run `streamlit run app.py`; submit one positive, one negative, and one neutral example; show the prediction and per-class probabilities. Try the common Hinglish/Tenglish examples in `data/sample_reviews_bilingual.csv`.
7. **Batch mode (30 sec):** Open the Batch CSV tab, upload `data/sample_reviews_bilingual.csv`, select `review_text`, analyze, and download the predictions CSV. Explain that the sample bilingual phrases are demos, not a language benchmark.
8. **Wrap-up (20 sec):** The saved end-to-end pipeline means the app loads one artifact and does not retrain on startup.

Suggested test reviews: “The quality is excellent and I would buy this again.”; “The item is uncomfortable to use and poorly designed. I would not buy it again.”; “The package arrived with a charger and a short cable.”

## Bilingual examples

Use `data/sample_reviews_bilingual.csv` in the Batch CSV tab. It includes illustrative Hindi-English, Telugu-English, and Telugu-script examples. These are smoke-test examples only; the project has not been evaluated on a representative bilingual test set.
