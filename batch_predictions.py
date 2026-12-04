"""Reusable helper for annotating a CSV/DataFrame with sentiment predictions."""
import numpy as np
import pandas as pd


def add_predictions(data: pd.DataFrame, text_column: str, pipeline) -> pd.DataFrame:
    """Return a copy with sentiment, max-probability score, and class probabilities.

    Empty reviews remain blank and are not sent through the model.
    """
    if text_column not in data.columns:
        raise KeyError(f'Review text column {text_column!r} was not found.')
    result = data.copy()
    texts = result[text_column].fillna('').astype(str).str.strip()
    valid = texts.ne('')
    result['predicted_sentiment'] = pd.Series(pd.NA, index=result.index, dtype='string')
    result['confidence'] = np.nan
    for label in pipeline.classes_:
        result[f'probability_{label}'] = np.nan
    if valid.any():
        valid_texts = texts.loc[valid].tolist()
        predictions = pipeline.predict(valid_texts)
        probabilities = pipeline.predict_proba(valid_texts)
        result.loc[valid, 'predicted_sentiment'] = predictions
        result.loc[valid, 'confidence'] = probabilities.max(axis=1)
        for column, label in enumerate(pipeline.classes_):
            result.loc[valid, f'probability_{label}'] = probabilities[:, column]
    return result
