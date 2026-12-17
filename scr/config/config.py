import os
import re
import spacy

# ============================================================================
# DIRECTORY PATHS AND FILE LOCATIONS
# ============================================================================
ROOTPATH = f"{os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))}/scr/"
CONFIG_DIR_PATH = ROOTPATH + "config/"
RAW_DATA_PATH = ROOTPATH + "data/raw/"

# ============================================================================
# PROCESSED DATA FILES (Cleaned and transformed datasets)
# ============================================================================
PROCESSED_DATA_PATH = ROOTPATH + "data/processed/"


DEFAULT_DATA_PATH = ROOTPATH + "data/default/"


RAW_DATA_FILE = RAW_DATA_PATH + "sentiment_training_hotel_reviews_dataset.csv"
PROCESSED_REVIEWS_FILE = PROCESSED_DATA_PATH + "processed_reviews.csv"
SPELLCACHE = PROCESSED_DATA_PATH + "spell_cache.sqlite"

# ============================================================================
# PICKLE FILES (Serialized Python objects for model persistence)
# ============================================================================
PICKLE_DIR = ROOTPATH + "data/pickles"
BERT_MODEL_PICKLE = PICKLE_DIR + "/bert_sentiment_epoch_3.pkl"

# ============================================================================
# NLP PROCESSING CONFIGURATION
# ============================================================================
# SpaCy English language model for text processing
# Disabled components: NER (Named Entity Recognition) and textcat (Text Classification)
# for performance optimization since we only need tokenization and POS tagging
nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])


# ============================================================================
# SENTIMENT ANALYSIS WORD LISTS
# ============================================================================

# Booster words that intensify sentiment (make positive more positive, negative more negative)
# Used to amplify the sentiment score of adjacent words
boosters = sorted(["very", "really", "extremely", "absolutely", "totally", "much",
                   "completely", "utterly", "highly", "incredibly", "amazingly", "enormously",
                   "super", "ridiculously", "deeply", "profoundly", "perfectly", "entirely",
                   "particularly", "fairly", "ultra", "mega", "quite", "truly", "largely"])

# Downer words that diminish sentiment intensity (make sentiments less strong)
# Used to reduce the sentiment score of adjacent words
downers = sorted(["slightly", "somewhat", "rather", "fairly", "mildly",
                  "partially", "a bit", "a little", "kind of", "sort of",
                  "almost", "nearly", "barely", "hardly", "scarcely", ])

# Contractions dictionary for text normalization
# Maps contracted forms to their expanded equivalents for consistent text processing
# Includes both apostrophe and non-apostrophe versions for robust matching
contractions = {"won't": "will not", "can't": "cannot", "ain't": "am not", "didn't": "did not", "doesn't": "does not",
                "haven't": "have not", "hasn't": "has not", "hadn't": "had not", "shouldn't": "should not", "wouldn't":
                    "would not", "couldn't": "could not", "mustn't": "must not", "mightn't": "might not",
                "shan't": "shall not", "needn't": "need not", "isn't": "is not", "n't": " not", "cant": "cannot",
                "wont": "will not", "aint": "am not", "didnt": "did not", "doesnt": "does not", "havent": "have not",
                "hasnt": "has not", "hadnt": "had not", "shouldnt": "should not", "wouldnt": "would not",
                "couldnt": "could not", "mustnt": "must not", "mightnt": "might not", "shant": "shall not",
                "neednt": "need not", "isnt": "is not", "dont": "do not", "i'm": "i am", "let's": "let us",
                "it's": "it is", "he's": "he is", "she's": "she is", "that's": "that is", "'re": " are",
                "'d": " would", "'ll": " will", "'ve": " have", "'m": " am", "'s": ""}

# Negation words and phrases that flip sentiment polarity
# Used in sentiment analysis to detect when positive words are negated
# Sorted for consistent processing and longer phrases matched first
# negations = sorted(["not", "no", "never", "neither", "nor", "none", "nobody", "noone", "nothing", "nowhere",
#                     # "cannot","cant","wont","dont","without","lacking","minus",  # Commented out contractions (handled separately)
#                     "hardly", "scarcely", "barely", "rarely", "seldom", "little", "few",
#                     "by no means", "in no way", "no longer", "not at all", "no more",
#                     "far from", "anything but", "not exactly", "not quite", "not really",
#                     "not very", "not much", "not many", "not enough"])

with open(DEFAULT_DATA_PATH + "negation.csv") as f:
    _raw_negation = f.read().splitlines()
negations = sorted([w.lower() for w in _raw_negation])


# Load stopwords from external file, excluding negations and downers
# Stopwords are common words ('the', 'and', 'or', etc.) that are typically removed during text processing
# We preserve negations and downers as they're important for sentiment analysis
with open(DEFAULT_DATA_PATH + "stopwords.csv") as f:
    _raw_stopwords = f.read().splitlines()
stopwords = sorted([w.lower() for w in _raw_stopwords if w not in negations + downers])



# ============================================================================
# TEXT PROCESSING REGULAR EXPRESSIONS
# ============================================================================

# Numbers: matches any sequence of digits
NUMBER_RE = re.compile(r"(\d+)")
# Symbols: matches any non-word characters (punctuation, symbols, etc.)
SYMBOL_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
# URLs: matches http/https URLs and www domains
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# HTML tags: matches any HTML tag structure
HTML_RE = re.compile(r"<[^>]+>")
# HTML whitespace entities: matches &nbsp; variations
HTML_WS = re.compile(r"&nbsp;|&nbsp", re.IGNORECASE)
# Whitespace: matches one or more whitespace characters
WS_RE = re.compile(r"\s+")
# Email addresses: matches standard email format
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Emojis: matches Unicode emoji characters
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]", flags=re.UNICODE)
# Escaped whitespace: matches escaped characters like \n, \r, \t, etc.
ESCAPED_WS_RE = re.compile(r"\\[nrtvf]")
# Various apostrophe characters to normalize to standard apostrophe
APOSTROPHE_RE = re.compile(r"[’‘`´ʼ]")
# Contractions, negations, boosters, and downers compiled into regex patterns
CONTRACTIONS_RE = re.compile("|".join(map(re.escape, sorted(contractions, key=len, reverse=True))), flags=re.IGNORECASE)
NEGATION_RE = re.compile("|".join(map(re.escape, sorted(negations, key=len, reverse=True))), flags=re.IGNORECASE)
BOOSTER_RE = re.compile("|".join(map(re.escape, sorted(boosters, key=len, reverse=True))), flags=re.IGNORECASE)
DOWNER_RE = re.compile("|".join(map(re.escape, sorted(downers, key=len, reverse=True))), flags=re.IGNORECASE)

############################################################################################

if __name__ == "__main__":
    print("ROOTPATH: ", ROOTPATH)
    print("CONFIG_DIR_PATH: ", CONFIG_DIR_PATH)
    print("RAW_DATA_FILE: ", RAW_DATA_FILE)
    print("PROCESSED_REVIEWS_FILE: ", PROCESSED_REVIEWS_FILE)