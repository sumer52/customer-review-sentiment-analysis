"""Streamlit app for single and batch English/Hinglish/Tenglish sentiment predictions."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
# Import the custom class so joblib can resolve it from the serialized pipeline.
from text_normalizer import HinglishNormalizer  # noqa: F401
from batch_predictions import add_predictions

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'models' / 'sentiment_pipeline.joblib'

st.set_page_config(page_title='Review Sentiment Analyzer', page_icon='💬', layout='centered')
st.title('💬 Customer Review Sentiment Analyzer')
st.caption('Predicts Positive, Negative, or Neutral sentiment for English and common Hindi-English/Telugu-English phrases.')

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error('The trained model is missing. From the project folder, run `python train.py` first.')
    st.stop()

pipeline = load_model()
single_tab, batch_tab = st.tabs(['Single review', 'Batch CSV'])

with single_tab:
    review = st.text_area('Enter a customer review', placeholder='Example: Ee phone chala bagundi, battery super undi.', height=140)
    if st.button('Analyze sentiment', type='primary', use_container_width=True, key='single_analyze'):
        if not review.strip():
            st.warning('Enter a review before analyzing.')
        else:
            predicted = pipeline.predict([review.strip()])[0]
            probabilities = pipeline.predict_proba([review.strip()])[0]
            confidence = float(probabilities.max())
            color = {'Positive':'green', 'Negative':'red', 'Neutral':'orange'}.get(predicted, 'blue')
            st.markdown(f'### Prediction: :{color}[{predicted}]')
            st.metric('Highest class probability', f'{confidence:.1%}')
            st.caption('This probability is a model score and is not guaranteed to be calibrated.')
            st.markdown('#### Class probabilities')
            for label, probability in sorted(zip(pipeline.classes_, probabilities), key=lambda x: -x[1]):
                st.write(f'**{label}** — {probability:.1%}')
                st.progress(float(probability))
            st.info('Hindi-English and Telugu-English support uses a small list of common phrase translations, not full translation. Unseen spellings, idioms, sarcasm, and complex code-switching may be misclassified.')

with batch_tab:
    st.markdown('Upload a CSV with one review per row. Choose the review column; the download keeps your original columns and adds predictions.')
    uploaded = st.file_uploader('Choose a reviews CSV', type=['csv'], key='batch_csv')
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f'Could not read this CSV: {exc}')
            batch_df = None
        if batch_df is not None:
            text_columns = [c for c in batch_df.columns if pd.api.types.is_string_dtype(batch_df[c]) or batch_df[c].dtype == object]
            if not text_columns:
                st.error('No text columns found. Include a column containing the reviews.')
            else:
                default_idx = text_columns.index('review_text') if 'review_text' in text_columns else 0
                text_col = st.selectbox('Select the review text column', text_columns, index=default_idx)
                st.caption(f'{len(batch_df):,} rows loaded. Blank reviews will remain without a prediction.')
                if st.button('Analyze CSV', type='primary', key='batch_analyze'):
                    result = add_predictions(batch_df, text_col, pipeline)
                    st.session_state['batch_result'] = result
                    st.session_state['batch_uploaded_name'] = uploaded.name
                    st.session_state['batch_result_filename'] = uploaded.name.rsplit('.', 1)[0] + '_sentiment_predictions.csv'

    if (uploaded is not None and 'batch_result' in st.session_state
            and st.session_state.get('batch_uploaded_name') == uploaded.name):
        result = st.session_state['batch_result']
        valid_count = int(result['predicted_sentiment'].notna().sum())
        st.success(f'Predictions ready for {valid_count:,} of {len(result):,} rows.')
        st.dataframe(result.head(100), use_container_width=True)
        if len(result) > 100:
            st.caption('Preview shows the first 100 rows; the downloaded CSV contains all rows.')
        st.download_button('Download predictions CSV', data=result.to_csv(index=False).encode('utf-8-sig'),
                           file_name=st.session_state.get('batch_result_filename', 'predictions.csv'),
                           mime='text/csv', use_container_width=True)

with st.expander('About language support and model limits'):
    st.write('The saved pipeline normalizes a limited list of common Hindi-English and Telugu-English sentiment phrases, then applies TF-IDF and Logistic Regression. Batch predictions add sentiment, highest-class score, and one probability column per class.')
    st.warning('The training CSV is English-heavy and contains only 300 unique exact review texts. This phrase bridge is a demo feature, not a validated multilingual model. Robust language support requires representative labeled Hinglish/Tenglish data and separate language-specific testing.')
