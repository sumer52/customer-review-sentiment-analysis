# Model card

- **Task:** classify a customer review as Positive, Negative, or Neutral.
- **Inputs:** raw review text only.
- **Pipeline:** limited Hindi/Telugu phrase normalizer + TF-IDF word features + Logistic Regression.
- **Selected settings:** C=0.5, ngram range=(1, 1), sublinear TF=True.
- **Artifact:** `sentiment_pipeline.joblib` (complete scikit-learn pipeline).
- **Evaluation:** grouped 80/20-style holdout by exact review text; 2,000 test records, zero text overlap.
- **Observed metrics:** accuracy 100.00%; macro-F1 100.00%; macro OVR ROC-AUC 100.00%.
- **Intended use:** educational demonstration only.
- **Limitations:** 10,000 records but only 300 unique exact review texts; perfect test scores are not evidence of robustness to varied real-world language. Class probabilities are not calibrated.
- **Training runtime:** Python 3.13.15; scikit-learn 1.9.1. Retrain if runtime/library versions differ materially.

- **Language scope:** English metrics only; limited phrase-normalization smoke support for common Hinglish/Tenglish and selected Hindi/Telugu-script cues. Not validated on a representative bilingual test set.
- **Batch use:** app accepts CSV uploads and exports appended predictions.
