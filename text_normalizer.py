"""Small phrase-normalization bridge for common Hinglish and Tenglish sentiment.

Supports selected Romanized and native-script Hindi/Telugu cues. This is not a
translator or a substitute for training/evaluating on a representative bilingual corpus.
"""
from __future__ import annotations
import re
import unicodedata
from sklearn.base import BaseEstimator, TransformerMixin

PHRASE_MAP = {
    # Hinglish / Romanized Hindi: phrase forms precede individual-word forms.
    'mujhe bilkul pasand nahi aaya': 'do not like',
    'mujhe bilkul pasand nahi aayi': 'do not like',
    'bilkul pasand nahi aaya': 'do not like',
    'bilkul pasand nahi aayi': 'do not like',
    'bahut zyada kharab': 'very bad', 'bohot zyada kharab': 'very bad',
    'bahut hi kharab': 'very bad', 'bohot hi kharab': 'very bad',
    'bahut badhiya': 'excellent', 'bohot badhiya': 'excellent',
    'bahut badiya': 'excellent', 'bohot badiya': 'excellent',
    'bahut acha nahi': 'not good', 'bahut accha nahi': 'not good',
    'bohot acha nahi': 'not good', 'bohot accha nahi': 'not good',
    'bahut achha nahi': 'not good', 'bohot achha nahi': 'not good',
    'pasand nahi aaya': 'do not like', 'pasand nahi aya': 'do not like',
    'pasand nahi aayi': 'do not like', 'pasand nahin aaya': 'do not like',
    'mujhe pasand nahi': 'do not like', 'bilkul pasand nahi': 'do not like',
    'accha nahi': 'not good', 'acha nahi': 'not good', 'achha nahi': 'not good',
    'acchi nahi': 'not good', 'achi nahi': 'not good', 'achhi nahi': 'not good',
    'accha nahin': 'not good', 'acha nahin': 'not good', 'achha nahin': 'not good',
    'good nahi': 'not good', 'good nahin': 'not good', 'nice nahi': 'not good',
    'pasand aaya': 'like', 'pasand aya': 'like', 'pasand aayi': 'like',
    'mujhe acha laga': 'good experience', 'mujhe accha laga': 'good experience',
    'mujhe achha laga': 'good experience', 'bahut acha': 'very good',
    'bahut accha': 'very good', 'bahut achha': 'very good',
    'bohot acha': 'very good', 'bohot accha': 'very good', 'bohot achha': 'very good',
    'bahut kharab': 'very bad', 'bohot kharab': 'very bad',
    'theek thaak': 'average', 'thik thak': 'average', 'theek-thaak': 'average',
    'theek hai': 'okay', 'thik hai': 'okay',
    'zabardast': 'excellent', 'jabardast': 'excellent',
    'bekaar': 'poor', 'bekar': 'poor', 'bakwas': 'terrible', 'ghatiya': 'terrible',
    'mast': 'excellent', 'kharaab': 'bad', 'kharab': 'bad',
    'accha': 'good', 'acha': 'good', 'achha': 'good',
    'acchi': 'good', 'achi': 'good', 'achhi': 'good',
    'bura': 'bad', 'buri': 'bad', 'bahut': 'very', 'bohot': 'very', 'bahot': 'very',
    'nahin': 'not', 'nahi': 'not',
    # Tenglish / Romanized Telugu
    'chala bagoledu': 'very bad', 'chaala bagoledu': 'very bad',
    'chala baagoledu': 'very bad', 'chaala baagoledu': 'very bad',
    'chala manchidi': 'very good', 'chaala manchidi': 'very good',
    'chala baagundi': 'very good', 'chaala baagundi': 'very good',
    'chala bagundi': 'very good', 'chaala bagundi': 'very good',
    'chala worst': 'very bad', 'chaala worst': 'very bad',
    'naaku nachaledu': 'do not like', 'naku nachaledu': 'do not like',
    'naaku nachaledhu': 'do not like', 'naku nacchaledu': 'do not like',
    'asalu bagoledu': 'not good', 'asalu baagoledu': 'not good',
    'bagoledu': 'not good', 'baagoledu': 'not good', 'baledu': 'not good',
    'baaledu': 'not good', 'baledhu': 'not good', 'baaledhu': 'not good',
    'baga ledu': 'not good', 'baaga ledu': 'not good',
    'naaku nachindi': 'like', 'naku nachindi': 'like', 'chala nachindi': 'like very much',
    'nachaledu': 'do not like', 'nachaledhu': 'do not like', 'nacchaledu': 'do not like',
    'nachindi': 'like', 'nacchindi': 'like', 'nachindhi': 'like',
    'chala manchidi': 'very good', 'chaala manchidi': 'very good',
    'chala bagundi': 'very good', 'chaala bagundi': 'very good',
    'super ga undi': 'excellent', 'super undi': 'excellent',
    'parvaledu': 'okay', 'parledu': 'okay', 'paravaaledu': 'okay',
    'normal ga undi': 'normal', 'average ga undi': 'average', 'okay ga undi': 'okay',
    'bagundi': 'good', 'baagundi': 'good', 'manchidi': 'good', 'baagundhi': 'good',
    'adbhutam': 'excellent', 'chaala': 'very', 'chala': 'very', 'baaga': 'very',
    'chedu': 'bad', 'waste': 'bad',
    # Hindi in Devanagari
    'मुझे बिल्कुल पसंद नहीं आया': 'do not like', 'मुझे बिल्कुल पसंद नहीं आई': 'do not like',
    'पसंद नहीं आया': 'do not like', 'पसंद नहीं आई': 'do not like', 'पसंद नहीं': 'do not like',
    'अच्छा नहीं': 'not good', 'अच्छी नहीं': 'not good', 'अच्छे नहीं': 'not good',
    'बहुत अच्छा': 'very good', 'बहुत अच्छी': 'very good', 'बहुत बढ़िया': 'excellent',
    'बहुत खराब': 'very bad', 'बहुत ख़राब': 'very bad',
    'बढ़िया': 'good', 'अच्छा': 'good', 'अच्छी': 'good', 'अच्छे': 'good',
    'बेकार': 'poor', 'बकवास': 'terrible', 'घटिया': 'terrible',
    'जबरदस्त': 'excellent', 'मस्त': 'excellent', 'खराब': 'bad', 'ख़राब': 'bad',
    'बहुत': 'very', 'नहीं': 'not',
    # Telugu in Telugu script
    'చాలా బాగోలేదు': 'very bad', 'చాలా బాగాలేదు': 'very bad',
    'చాలా బాగుంది': 'very good', 'చాలా మంచిది': 'very good',
    'నాకు నచ్చలేదు': 'do not like', 'నచ్చలేదు': 'do not like',
    'నాకు నచ్చింది': 'like', 'నచ్చింది': 'like',
    'బాగోలేదు': 'not good', 'బాగాలేదు': 'not good', 'బాలేదు': 'not good',
    'బాగుంది': 'good', 'మంచిది': 'good', 'అద్భుతం': 'excellent',
    'చెడ్డది': 'bad', 'చెడు': 'bad', 'పర్వాలేదు': 'okay', 'పర్లేదు': 'okay',
    'జబర్దస్త్': 'excellent', 'మస్త్': 'excellent', 'చాలా': 'very', 'కాదు': 'not',
}
# Dict insertion order is irrelevant: longest phrase first protects negation/idioms.
_SORTED_PHRASES = sorted(PHRASE_MAP.items(), key=lambda item: len(item[0]), reverse=True)
_PATTERNS = [(re.compile(r'(?<!\w)' + re.escape(src) + r'(?!\w)', re.IGNORECASE), dst)
             for src, dst in _SORTED_PHRASES]


def normalize_hinglish_text(text: str) -> str:
    """Map a limited set of common Hindi/Telugu sentiment cues to English cues."""
    value = unicodedata.normalize('NFKC', str(text))
    for pattern, replacement in _PATTERNS:
        value = pattern.sub(replacement, value)
    return value


class HinglishNormalizer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer for the app's small bilingual phrase lexicon."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize_hinglish_text(item) for item in X]
