from spellchecker import SpellChecker
from collections.abc import Collection
from typing import List, Sequence, Iterable, Optional
import unicodedata
import html
import re
from functools import lru_cache
from sqlitedict import SqliteDict
from spacy.tokens import Span, Token
from tqdm import tqdm


import threading
import time
import sqlite3

spell = SpellChecker(language='en', distance=2)
_tls = threading.local()


from scr.config import config
from scr.config.config import SPELLCACHE

def normalize_text(text: str) -> str:
    """
    Normalize raw text through comprehensive preprocessing steps.

    Processing Steps:
        1. Unicode canonicalization and HTML entity decoding
        2. Apostrophe normalization and HTML/URL removal
        3. Contraction expansion
        4. Personal information masking
        5. Symbol/punctuation removal and emoji spacing
        6. Spell correction for alphabetic words
        7. Negation and intensifier standardization
        8. Whitespace normalization
    """
    t = text

    # Step 1: Unicode canonicalization & decode HTML entities
    t = unicodedata.normalize("NFKC", t)  # Canonical decomposition + composition
    t = html.unescape(t)  # Convert HTML entities like &amp; to &

    # Step 2: Normalize curly apostrophes to straight apostrophes
    t = config.APOSTROPHE_RE.sub("'", t)

    # Step 3: Remove HTML tags, URLs, and numbers
    t = config.HTML_RE.sub(" ", t)      # Remove HTML tags
    t = config.HTML_WS.sub(" ", t)      # Clean HTML whitespace
    t = config.URL_RE.sub(" ", t)       # Remove URLs
    t = config.NUMBER_RE.sub(" ", t)    # Remove numbers

    # Step 4: Remove literal escaped sequences like '\n' that appear in raw text
    t = config.ESCAPED_WS_RE.sub(" ", t)

    # Step 5: Expand contractions before stripping punctuation
    # This preserves apostrophes in contractions like "don't" -> "do not"
    t = config.CONTRACTIONS_RE.sub(
        lambda m: f" {config.contractions.get(m.group(0).lower(), m.group(0))} ", t
    )

    # Step 6: Remove personal information (emails, etc.)
    t = config.EMAIL_RE.sub(" ", t)

    # Step 7: Remove symbols/punctuation and space-pad emojis
    t = config.SYMBOL_RE.sub(" ", t)
    t = config.EMOJI_RE.sub(lambda m: f" {m.group(0)} ", t)  # Preserve emojis with spacing

    # Step 8: Apply spell correction to alphabetic words longer than 2 characters
    tokens = [(_correct_cached(w) if w.isalpha() and len(w) > 2 else w) for w in t.split()]
    t = " ".join(tokens)

    # Step 9: Standardize negations and intensifiers for sentiment analysis
    t = config.NEGATION_RE.sub("not", t)        # Normalize negations
    t = config.BOOSTER_RE.sub("very", t)        # Normalize intensifiers
    t = config.DOWNER_RE.sub("slightly", t)     # Normalize diminishers

    # Handle conflicting modifiers (not very -> not, not slightly -> not)
    t = t.replace("not very", "not").replace("not slightly", "not")

    # Step 10: Final whitespace normalization
    t = config.WS_RE.sub(" ", t).strip()
    return t

# label encode
def label_encode(x):
    if x == 1 or x == 2:
        return 0
    if x == 3:
        return 1
    if x == 5 or x == 4:
        return 2
    
# label to name
def label2name(x):
    if x == 0:
        return "Negative"
    if x == 1:
        return "Neutral"
    if x == 2:
        return "Positive"

# Methods for Spell Correction and Caching

def _get_db() -> SqliteDict:
    """
    Get thread-local SQLite database connection for spell correction caching.

    Returns:
        SqliteDict instance for the current thread
        
    Configuration:
        - Uses WAL (Write-Ahead Logging) mode for better concurrency
        - Auto-commit enabled for immediate persistence
        - 15-second timeout for database operations
    """
    db = getattr(_tls, "db", None)
    if db is None:
        _tls.db = SqliteDict(
            SPELLCACHE,
            autocommit=True,
            journal_mode="WAL",  # Write-Ahead Logging for better concurrency
            timeout=15.0,        # 15-second timeout for operations
        )
        db = _tls.db
    return db

def _db_get(k: str) -> Optional[str]:
    """
    Retrieve a cached spell correction from the database.
    
    Args:   
        k: Word to look up in the spell correction cache
        
    Returns:
        Cached correction if found, None otherwise
    """
    return _get_db().get(k)

def _db_set(k: str, v: str) -> None:
    """
    Store a spell correction in the database cache with retry logic.

    Args:
        k: Word to cache
        v: Corrected version of the word
    """
    for i in range(5):  # Retry up to 5 times
        try:
            _get_db()[k] = v
            return
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                # Exponential backoff: 0.05, 0.10, 0.15, 0.20, 0.25 seconds
                time.sleep(0.05 * (i + 1))
                continue
            raise  # Re-raise if not a locking error

@lru_cache(maxsize=500000)
def _correct_cached(w: str) -> str:
    """
    Apply spell correction with LRU caching and persistent storage.
    
    This function provides spell correction with two levels of caching:
    1. In-memory LRU cache for fastest access
    2. Persistent SQLite database for cross-session caching
    
    Args:
        w: Word to spell-check and potentially correct
        
    Returns:
        Original word if correct or too short, corrected word otherwise
        
    Caching Strategy:
        - LRU cache holds up to 500,000 entries in memory
        - SQLite database provides persistent caching across sessions
        - Only processes alphabetic words with 3+ characters
    """
    lw = w.lower()
    
    # Skip spell checking for non-alphabetic or short words
    if not lw.isalpha() or len(lw) < 3:
        return w

    # Check persistent cache first
    cached = _db_get(lw)
    if cached is not None:
        return cached

    # Check if word is already correct
    if lw in spell:
        _db_set(lw, lw)  # Cache the correct word
        return lw

    # Apply spell correction
    fixed = spell.correction(lw) or lw  # Use original if no correction found
    _db_set(lw, fixed)  # Cache the correction
    return fixed


def _is_clause_separator(token: Token) -> bool:
    return token.is_space or token.dep_ == "cc" or token.text in {",", ";"}


def _split_coordinated_clauses(sentence: Span) -> list[str]:
    """Split coordinated predicates with their own subject at explicit separators."""
    segments = []
    doc = sentence.doc
    start = sentence.start
    for predicate in sorted(sentence.root.conjuncts, key=lambda token: token.left_edge.i):
        if not any(
            child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
            for child in predicate.children
        ):
            continue
        if "Fin" not in predicate.morph.get("VerbForm") and not any(
            child.dep_ in {"aux", "auxpass", "cop"} and "Fin" in child.morph.get("VerbForm")
            for child in predicate.children
        ):
            continue

        clause_start = predicate.left_edge.i
        # The parser can attach leading punctuation and conjunctions to either clause.
        while clause_start < predicate.i and _is_clause_separator(doc[clause_start]):
            clause_start += 1
        end = clause_start
        while end > start and _is_clause_separator(doc[end - 1]):
            end -= 1
        separators = [token for token in doc[end:clause_start] if not token.is_space]
        if not separators or any(
            token.dep_ == "cc" and token.lower_ not in {"and", "but", "yet"}
            for token in separators
        ):
            continue

        segment = doc[start:end].text.strip()
        if segment:
            segments.append(segment)
            start = clause_start

    tail = doc[start:sentence.end].text.strip()
    if tail:
        segments.append(tail)
    return segments


def sentencify_doc(
    texts: Collection[str] | str, *, split_clauses: bool = False
) -> list[list[str]]:
    """Return one list of sentences or coordinated clause segments per review."""
    if isinstance(texts, str):
        texts = [texts]

    nlp = config.nlp
    unused_components = {"lemmatizer"}
    if not split_clauses:
        unused_components.update({"tagger", "attribute_ruler"})
    unused_pipes = [
        name for name in nlp.pipe_names
        if name in unused_components
    ]
    docs = nlp.pipe(texts, batch_size=64, disable=unused_pipes)
    docs = tqdm(docs, total=len(texts), desc="Splitting reviews")
    if split_clauses:
        return [
            [segment for sentence in doc.sents for segment in _split_coordinated_clauses(sentence)]
            for doc in docs
        ]
    return [
        [sentence for span in doc.sents if (sentence := span.text.strip())]
        for doc in docs
    ]


if __name__ == "__main__":
    samples = [
        ('The sheets were stained, the shower had no hot water, and the front desk never followed up.', 1),
        ('Check-in was quick, but the room smelled damp and street noise kept me awake.', 2),
        ('The room was clean and the bed was fine. Breakfast was basic, but it was okay for one night.', 3),
        ('The staff were friendly and the room was quiet. The slow Wi-Fi was my only complaint.', 4),
        ('The room was spotless, breakfast was excellent, and the staff helped us arrange an early taxi.', 5),
    ]

    for review, rating in samples:
        encoded_label = label_encode(rating)
        sentences = sentencify_doc(review)
        print(sentences)
