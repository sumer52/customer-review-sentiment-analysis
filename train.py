"""Train, tune, evaluate, and serialize the sentiment-analysis pipeline."""
from __future__ import annotations
import json
from pathlib import Path
import warnings
import sys
import sklearn
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from text_normalizer import HinglishNormalizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'reviews.csv'
MODEL_PATH = ROOT / 'models' / 'sentiment_pipeline.joblib'
LABELS = ['Negative', 'Neutral', 'Positive']
RANDOM_STATE = 42


def load_and_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {'review_id', 'review_text', 'sentiment', 'category', 'source'}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f'Missing required columns: {sorted(missing_cols)}')
    df = df.dropna(subset=['review_text', 'sentiment']).copy()
    df['review_text'] = df['review_text'].astype(str).str.strip()
    df['sentiment'] = df['sentiment'].astype(str).str.strip().str.title()
    df = df.loc[df['review_text'].ne('')].copy()
    unexpected = sorted(set(df['sentiment']) - set(LABELS))
    if unexpected:
        raise ValueError(f'Unexpected sentiment labels: {unexpected}')
    # Repeated review_text values are intentional examples; preserve them but keep
    # identical texts in the same split to prevent train/test leakage.
    df = df.drop_duplicates(subset=['review_id'])
    return df.reset_index(drop=True)


def make_figure_outputs(df: pd.DataFrame, y_test, y_pred, comparison: pd.DataFrame, X_test, final_pipeline):
    fig_dir = ROOT / 'reports' / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')

    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    counts = df['sentiment'].value_counts().reindex(LABELS)
    bars = ax.bar(counts.index, counts.values, color=['#d97777','#e5b85c','#4f9b79'])
    ax.set(title='Sentiment class distribution', ylabel='Number of reviews', xlabel='Sentiment')
    ax.bar_label(bars, fmt='{:,.0f}')
    fig.tight_layout(); fig.savefig(fig_dir/'sentiment_distribution.png', dpi=150); plt.close(fig)

    category_counts = pd.crosstab(df['category'], df['sentiment']).reindex(columns=LABELS, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    category_counts.plot(kind='bar', stacked=True, ax=ax, color=['#d97777','#e5b85c','#4f9b79'])
    ax.set(title='Sentiment counts by category', ylabel='Number of reviews', xlabel='Category')
    ax.legend(title='Sentiment', frameon=False); ax.tick_params(axis='x', rotation=30)
    fig.tight_layout(); fig.savefig(fig_dir/'category_sentiment_counts.png', dpi=150); plt.close(fig)

    lengths = df.assign(review_length=df['review_text'].str.split().str.len())
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [lengths.loc[lengths.sentiment.eq(label), 'review_length'] for label in LABELS]
    ax.boxplot(data, tick_labels=LABELS, patch_artist=True,
               boxprops={'facecolor':'#c9d8e8'}, medianprops={'color':'#24476a','linewidth':2})
    ax.set(title='Review length by sentiment', ylabel='Words per review', xlabel='Sentiment')
    fig.tight_layout(); fig.savefig(fig_dir/'review_length_by_sentiment.png', dpi=150); plt.close(fig)

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap='Blues')
    ax.set(xticks=np.arange(len(LABELS)), yticks=np.arange(len(LABELS)),
           xticklabels=LABELS, yticklabels=LABELS, xlabel='Predicted label',
           ylabel='True label', title='Final model — confusion matrix')
    ax.set_ylim(len(LABELS)-0.5, -0.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                    color='white' if cm[i,j] > cm.max()/2 else '#203040')
    fig.colorbar(im, ax=ax, label='Review count'); fig.tight_layout()
    fig.savefig(fig_dir/'confusion_matrix.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ordered = comparison.sort_values('macro_f1', ascending=True)
    bars = ax.barh(ordered.model, ordered.macro_f1, color='#527da8')
    ax.set(xlim=(0, 1), xlabel='Macro F1 (held-out review-text groups)',
           title='Baseline model comparison')
    ax.bar_label(bars, fmt='%.3f', padding=3); fig.tight_layout()
    fig.savefig(fig_dir/'model_comparison.png', dpi=150); plt.close(fig)

    y_bin = label_binarize(y_test, classes=LABELS)
    # The positive class for each curve is one sentiment vs the other two.
    probabilities = final_pipeline.predict_proba(X_test)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for i, label in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probabilities[:, list(final_pipeline.classes_).index(label)])
        ax.plot(fpr, tpr, linewidth=2, label=f'{label} (AUC={auc(fpr, tpr):.3f})')
    ax.plot([0,1], [0,1], linestyle='--', color='#777777', linewidth=1)
    ax.set(xlim=(0,1), ylim=(0,1.02), xlabel='False positive rate', ylabel='True positive rate',
           title='One-vs-rest ROC curves (held-out review-text groups)')
    ax.legend(loc='lower right'); fig.tight_layout()
    fig.savefig(fig_dir/'roc_ovr.png', dpi=150); plt.close(fig)


def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    df = load_and_clean()
    print(f'Data: {len(df):,} rows; {df.review_text.nunique():,} unique review texts')
    print(f'Missing values after required-field cleaning: {int(df[["review_text", "sentiment"]].isna().sum().sum())}')
    print(f'Exact duplicate rows: {int(df.duplicated().sum())}')
    print('Class counts:', df.sentiment.value_counts().reindex(LABELS).to_dict())

    # Split by exact review text because this provided data reuses 300 text templates.
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer_cv.split(df['review_text'], df['sentiment'], groups=df['review_text']))
    X_train = df.iloc[train_idx]['review_text'].reset_index(drop=True)
    X_test = df.iloc[test_idx]['review_text'].reset_index(drop=True)
    y_train = df.iloc[train_idx]['sentiment'].reset_index(drop=True)
    y_test = df.iloc[test_idx]['sentiment'].reset_index(drop=True)
    groups_train = X_train
    overlap = set(X_train).intersection(set(X_test))
    assert not overlap, f'Leakage: {len(overlap)} review texts occur in both splits.'

    # Compare conventional supervised classifiers with one shared TF-IDF representation.
    baseline_vectorizer = TfidfVectorizer(lowercase=True, strip_accents='unicode',
                                          ngram_range=(1,2), sublinear_tf=True)
    X_train_vec = baseline_vectorizer.fit_transform(X_train)
    X_test_vec = baseline_vectorizer.transform(X_test)
    candidates = [
        ('Multinomial Naive Bayes', MultinomialNB(alpha=0.5)),
        ('Logistic Regression', LogisticRegression(C=1.0, max_iter=3000, random_state=RANDOM_STATE)),
        ('Linear SVM', LinearSVC(C=1.0, random_state=RANDOM_STATE)),
    ]
    comparison_rows = []
    for name, estimator in candidates:
        estimator.fit(X_train_vec, y_train)
        pred = estimator.predict(X_test_vec)
        comparison_rows.append({
            'model': name,
            'accuracy': accuracy_score(y_test, pred),
            'macro_precision': precision_score(y_test, pred, average='macro', zero_division=0),
            'macro_recall': recall_score(y_test, pred, average='macro', zero_division=0),
            'macro_f1': f1_score(y_test, pred, average='macro', zero_division=0),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values('macro_f1', ascending=False)
    comparison.to_csv(ROOT/'reports'/'model_comparison.csv', index=False)

    # Tune regularized logistic regression using group-aware stratified CV.
    pipeline = Pipeline([
        ('language_normalizer', HinglishNormalizer()),
        ('tfidf', TfidfVectorizer(lowercase=True, strip_accents='unicode')),
        ('classifier', LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
    ])
    param_grid = {
        'tfidf__ngram_range': [(1,1), (1,2)],
        'tfidf__sublinear_tf': [True, False],
        'classifier__C': [0.5, 1.0, 2.0],
    }
    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipeline, param_grid=param_grid, scoring='f1_macro',
                          cv=inner_cv, n_jobs=-1, refit=True, return_train_score=False)
    search.fit(X_train, y_train, groups=groups_train)
    final_model = search.best_estimator_
    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)

    metrics = {
        'runtime_versions': {'python': sys.version.split()[0], 'scikit_learn': sklearn.__version__,
                             'pandas': pd.__version__, 'joblib': joblib.__version__},
        'dataset_rows': int(len(df)),
        'unique_review_texts': int(df.review_text.nunique()),
        'language_support': 'English + selected Romanized Hinglish/Tenglish and Hindi/Telugu-script phrase normalization; not benchmarked on a labeled multilingual test set',
        'train_rows': int(len(train_idx)), 'test_rows': int(len(test_idx)),
        'train_unique_texts': int(X_train.nunique()), 'test_unique_texts': int(X_test.nunique()),
        'train_test_text_overlap': int(len(overlap)),
        'class_counts': {k:int(v) for k,v in df.sentiment.value_counts().reindex(LABELS).items()},
        'split_strategy': '5-fold StratifiedGroupKFold holdout fold; groups=exact review_text',
        'cv_strategy': '3-fold StratifiedGroupKFold on training rows; groups=exact review_text',
        'best_cv_macro_f1': float(search.best_score_),
        'best_params': {k:(list(v) if isinstance(v, tuple) else v) for k,v in search.best_params_.items()},
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'macro_precision': float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
        'macro_f1': float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
        'weighted_precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
        'weighted_recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
        'weighted_f1': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
        'macro_roc_auc_ovr': float(roc_auc_score(y_test, y_prob, labels=final_model.classes_, multi_class='ovr', average='macro')),
        'classification_report': classification_report(y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        'confusion_matrix_labels': LABELS,
        'confusion_matrix': confusion_matrix(y_test, y_pred, labels=LABELS).tolist(),
        'comparison': comparison.to_dict(orient='records'),
    }
    reports = ROOT/'reports'; reports.mkdir(exist_ok=True)
    (reports/'metrics.json').write_text(json.dumps(metrics, indent=2))
    (reports/'classification_report.csv').write_text(classification_report(
        y_test, y_pred, labels=LABELS, zero_division=0, digits=4))
    pd.DataFrame(metrics['confusion_matrix'], index=LABELS, columns=LABELS).to_csv(reports/'confusion_matrix.csv')
    cv_table = pd.DataFrame(search.cv_results_).sort_values('rank_test_score')
    cv_table[['rank_test_score','mean_test_score','std_test_score','params']].head(12).to_csv(reports/'grid_search_top_results.csv', index=False)
    (ROOT/'models').mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH, compress=3)
    make_figure_outputs(df, y_test, y_pred, comparison, X_test, final_model)
    print('\nBaseline comparison (held-out unique text groups):')
    print(comparison.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\nBest parameters:', search.best_params_)
    print(f'Best CV macro-F1: {search.best_score_:.4f}')
    print('Final test metrics:', {k:round(metrics[k],4) for k in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','macro_roc_auc_ovr']})
    print('Confusion matrix rows=true, columns=predicted (Negative, Neutral, Positive):')
    print(pd.DataFrame(metrics['confusion_matrix'], index=LABELS, columns=LABELS).to_string())
    print(f'Saved model: {MODEL_PATH}')

if __name__ == '__main__':
    main()
