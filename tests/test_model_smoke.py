"""Smoke tests for model inference and bilingual phrase normalization."""
from pathlib import Path
import unittest
import numpy as np
import joblib
import pandas as pd
from batch_predictions import add_predictions
from text_normalizer import normalize_hinglish_text

ROOT = Path(__file__).resolve().parents[1]

class PipelineSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = joblib.load(ROOT / 'models' / 'sentiment_pipeline.joblib')

    def test_predicts_english_sentiment_and_valid_probabilities(self):
        examples = [
            'The quality is excellent and I would buy this again.',
            'The item is uncomfortable to use and poorly designed. I would not buy it again.',
            'The package arrived with a charger and a short cable.',
        ]
        predictions = self.pipeline.predict(examples)
        probabilities = self.pipeline.predict_proba(examples)
        self.assertEqual(list(predictions), ['Positive', 'Negative', 'Neutral'])
        self.assertEqual(probabilities.shape, (3, 3))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0))

    def test_common_hinglish_tenglish_and_telugu_script_smoke_examples(self):
        examples = [
            ('Yeh phone bahut accha hai, battery bhi mast hai.', 'Positive'),
            ('Iska camera bahut bekar hai, mujhe pasand nahi aaya.', 'Negative'),
            ('Package mein charger aur short cable tha.', 'Neutral'),
            ('Ee phone chala bagundi, battery super undi.', 'Positive'),
            ('Ee product chala bagoledu, quality waste ga undi.', 'Negative'),
            ('Package lo charger mariyu short cable unnayi.', 'Neutral'),
            ('ఈ ఫోన్ చాలా బాగుంది, బ్యాటరీ కూడా బాగుంది.', 'Positive'),
            ('ఈ ఉత్పత్తి బాగోలేదు, నాకు నచ్చలేదు.', 'Negative'),
        ]
        for text, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(self.pipeline.predict([text])[0], expected)

    def test_normalizer_preserves_negation_cues(self):
        self.assertIn('not good', normalize_hinglish_text('Quality acchi nahi hai'))
        self.assertIn('not good', normalize_hinglish_text('నాణ్యత బాగోలేదు'))

    def test_batch_predictions_keep_rows_and_leave_blank_reviews_unpredicted(self):
        source = pd.DataFrame({'review_text': [
            'The quality is excellent and I would buy this again.', '', None,
            'Ee product chala bagoledu, quality waste ga undi.'
        ], 'customer_id': [11, 12, 13, 14]})
        result = add_predictions(source, 'review_text', self.pipeline)
        self.assertEqual(len(result), 4)
        self.assertEqual(result.loc[0, 'predicted_sentiment'], 'Positive')
        self.assertTrue(pd.isna(result.loc[1, 'predicted_sentiment']))
        self.assertTrue(pd.isna(result.loc[2, 'predicted_sentiment']))
        self.assertEqual(result.loc[3, 'predicted_sentiment'], 'Negative')
        self.assertIn('probability_Neutral', result.columns)
        self.assertTrue(pd.isna(result.loc[1, 'confidence']))

if __name__ == '__main__':
    unittest.main()
