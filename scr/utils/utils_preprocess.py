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
from spacy.tokens import Doc


from scr.config import config
import threading
import time
import sqlite3

spell = SpellChecker(language='en', distance=2)
_tls = threading.local()


from scr.config import config
from scr.config.config import stopwords, SPELLCACHE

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

def normalize_doc(texts: Sequence[str], max_workers: int | None = None) -> list[str]:
    """
    Normalize multiple texts with optional parallel processing.

    Args:
        texts: Sequence of text strings to normalize
        max_workers: Maximum number of worker threads (auto-calculated if None)
        
    Returns:
        List of normalized text strings
    """
    if max_workers is None:
        import os
        # Calculate optimal worker count: min(32, CPU_count * 5)
        max_workers = min(32, (os.cpu_count() or 4) * 5)

    total = len(texts)
    
    # TODO: Re-enable threading when stability issues are resolved
    # with ThreadPoolExecutor(max_workers=max_workers) as ex:
    #     return list(tqdm(ex.map(normalize_text, texts), total=total, desc="Normalizing (threads)"))
    
    # Sequential processing with progress tracking
    return [normalize_text(t) for t in tqdm(texts, total=total, desc="Normalizing")]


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


def _has_subject_and_finite_verb(predicate: Token) -> bool:
    return any(
        child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
        for child in predicate.children
    ) and (
        "Fin" in predicate.morph.get("VerbForm")
        or any(
            child.dep_ in {"aux", "auxpass", "cop"} and "Fin" in child.morph.get("VerbForm")
            for child in predicate.children
        )
    )


def _start_after_leading_clause(sentence: Span) -> int | None:
    root = sentence.root
    if not _has_subject_and_finite_verb(root):
        return None

    # A comma splice can be parsed as a complement of the following clause.
    # For commas, require another argument or complement of the root to avoid
    # splitting simple attribution such as "The room was clean, she said."
    for clause in root.lefts:
        separator = clause.right_edge.i + 1
        if (
            clause.dep_ != "ccomp"
            or clause.left_edge.i != sentence.start
            or separator >= root.i
            or any(child.dep_ == "mark" for child in clause.children)
            or not _has_subject_and_finite_verb(clause)
        ):
            continue

        punctuation = sentence.doc[separator].text
        if punctuation == ";" or (
            punctuation == ","
            and any(
                child.dep_ in {"acomp", "attr"}
                or (child.dep_ == "dobj" and child.pos_ in {"NOUN", "PROPN"})
                for child in root.rights
            )
        ):
            return separator + 1
    return None


def _split_sentence_clauses(sentence: Span) -> list[str]:
    """Split independent clauses at explicit separators."""
    segments = []
    doc = sentence.doc
    start = sentence.start
    clause_starts = [
        predicate.left_edge.i
        for predicate in sentence.root.conjuncts
        if _has_subject_and_finite_verb(predicate)
    ]
    root_start = _start_after_leading_clause(sentence)
    if root_start is not None:
        clause_starts.append(root_start)

    for clause_start in sorted(clause_starts):
        # The parser can attach leading punctuation and conjunctions to either clause.
        while clause_start < sentence.end and _is_clause_separator(doc[clause_start]):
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

def sentencify(text: str) -> list[str]:
    """
    Split raw text into a list of sentence strings using spaCy.
    
    This function uses spaCy's sentence boundary detection to split text
    into individual sentences while preserving original punctuation and
    casing for downstream processing decisions.
    
    Args:
        text: Raw text string to split into sentences
        
    Returns:
        List of sentence strings (empty sentences filtered out)
        
    Note:
        - Automatically adjusts spaCy's max_length if text exceeds current limit
        - Uses only sentence segmentation component if available for performance
        - Preserves original formatting for downstream normalization flexibility
    """
    if not text:
        return []

    nlp = config.nlp
    
    # Adjust max_length if text is too long for current setting
    if len(text) + 1 > nlp.max_length:
        nlp.max_length = len(text) + 1

    # Use only sentence segmentation for better performance if available
    if "senter" in nlp.pipe_names:
        with nlp.select_pipes(enable=["senter"]):
            doc = nlp(text)
    else:
        doc = nlp(text)

    # Extract non-empty sentences
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def sentencify_doc(
    texts: Collection[str] | str, *, split_clauses: bool = False
) -> list[list[str]]:
    """Return one list of sentences or clause segments per review."""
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
            [segment for sentence in doc.sents for segment in _split_sentence_clauses(sentence)]
            for doc in docs
        ]
    return [
        [sentence for span in doc.sents if (sentence := span.text.strip())]
        for doc in docs
    ]


def split_comma_delimited_reviews(texts: Collection[str] | str) -> list[list[str]]:
    """Split prepared reviews at commas followed by whitespace or end of text."""
    if isinstance(texts, str):
        texts = [texts]

    return [
        [fragment for part in re.split(r",(?=\s|$)", text) if (fragment := part.strip())]
        for text in texts
    ]


def cleanse(doc: Doc) -> str:
    """
    Extract meaningful tokens and bigrams from a spaCy Doc object.
    """
    out = []
    
    # Track tokens that are already part of bigrams to avoid duplication
    consumed_indices = set()

    for i, token in enumerate(doc):
        if i in consumed_indices:
            continue

        # Rule 1: Create bigrams from sentiment modifiers (negations, boosters, downers)
        if token.lemma_.lower() in {'not', 'very', 'slightly'}:
            next_token = None
            
            # Look ahead to find the target word, skipping function words
            for j in range(i + 1, len(doc)):
                # Skip over punctuation, spaces, determiners, and some adverbs
                if doc[j].pos_ not in ["PUNCT", "SPACE", "DET", "ADV"]:
                    next_token = doc[j]
                    break
                elif j + 1 == len(doc):  # End of document
                    next_token = doc[j]
                    break

            # Create bigram if target is a content word
            if next_token and next_token.pos_ in ["ADJ", "VERB", "NOUN", "ADV"]:
                out.append(f"{token.lemma_.lower()}_{next_token.lemma_.lower()}")
                consumed_indices.add(i)
                consumed_indices.add(next_token.i)

        # Rule 2: Create dependency-based bigrams
        # amod: adjectival modifier (e.g., "good" modifying "food")
        # advmod: adverbial modifier (e.g., "quickly" modifying "responded")
        if (token.dep_ == "amod" and token.head.pos_ == "NOUN") or \
           (token.dep_ == "advmod" and token.head.pos_ == "VERB"):
            
            if token.head.i not in consumed_indices and token.head.lemma_.lower() not in stopwords:
                # Remove duplicate head word if it was already added as unigram
                if len(out) > 1 and out[-1] == token.head.lemma_.lower():
                    out.pop(-1)

                # Create modifier_head bigram
                out.append(f"{token.lemma_.lower()}_{token.head.lemma_.lower()}")
                consumed_indices.add(i)
                consumed_indices.add(token.head.i)
                continue

        # Skip if token was already consumed in a bigram
        if i in consumed_indices:
            continue

        # Rule 3: Add unigrams that pass filtering criteria
        if not (token.is_space or token.is_punct or len(token.text) < 2 or 
                token.lemma_.lower() in config.stopwords):
            out.append(token.lemma_.lower())

    return " ".join(out)

def cleanse_doc(texts: Sequence[str]) -> List[str]:
    """
    Cleanse multiple texts using spaCy NLP processing.
    
    This function processes a collection of texts through spaCy's NLP pipeline
    and applies the cleanse function to extract meaningful tokens and bigrams
    from each text.
    
    Args:
        texts: Sequence of text strings to cleanse
        
    Returns:
        List of cleansed text strings with lemmatized tokens and bigrams
    """
    cleansed_docs = []
    total = len(texts)

    # Process texts through spaCy pipeline in parallel
    spacy_docs = config.nlp.pipe(texts, n_process=1, batch_size=50)
    
    # Apply cleansing to each processed document
    for doc in tqdm(spacy_docs, total=total, desc="Cleaning"):
        cleansed_docs.append(cleanse(doc))

    print(f"Done processing {total} documents")
    return cleansed_docs

def cleanse_text(text: str) -> str:
    """
    Cleanse text using spaCy NLP processing.
    
    This function processes text through spaCy's NLP pipeline and applies
    the cleanse function to extract meaningful tokens and bigrams.
    
    Args:
        text: Input text to cleanse
        
    Returns:
        Cleansed text with lemmatized tokens and meaningful bigrams
    """
    if not text:
        return ""
    return cleanse(config.nlp(text))

def normalize_and_cleanse(texts: Sequence[str]) -> List[str]:
    """
    Apply both normalization and cleansing to multiple texts.

    Args:
        texts: Sequence of text strings to process
        
    Returns:
        List of normalized and cleansed text strings
    """
    normalized_texts = [normalize_text(t) for t in texts]
    return [cleanse_text(x) for x in normalized_texts]

def normalize_and_cleanse_single(text: str) -> str:
    """
    Apply both normalization and cleansing to a single text.

    Args:
        text: Text string to process
        
    Returns:
        Normalized and cleansed text string
    """
    return cleanse_text(normalize_text(text))

def normalize_and_remove_stopwords(texts: List[str], stopwords: Iterable[str] = config.stopwords) -> List[str]:
    """
    Normalize texts and remove stopwords with additional number filtering.
    
    This function applies text normalization followed by stopword removal
    and includes additional processing to remove numbers and normalize whitespace.
    
    Args:
        texts: List of texts to process
        stopwords: Iterable of stopwords to remove
        
    Returns:
        List of normalized texts with stopwords and numbers removed
        
    Processing Steps:
        1. Apply normalize_text() to each text
        2. Remove all digits from tokens
        3. Normalize whitespace
        4. Filter out stopwords and short tokens
        5. Convert to lowercase
    """
    sw = set(stopwords)
    out = []
    for text in texts:
        # Step 1: Apply standard normalization
        normalized = normalize_text(text)
        
        # Step 2: Remove digits from all tokens
        normalized = ' '.join([re.sub(r'\d+', '', s) for s in normalized.split() if s])
        
        # Step 3: Normalize whitespace (fix multiple spaces)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        # Step 4: Tokenize and filter
        tokens = normalized.split()
        out.append(' '.join(t.lower() for t in tokens if t.lower() not in sw and len(t) > 2))
    return out


def de_phrase(texts: List[str], stopwords: Iterable[str] = config.stopwords) -> List[str]:
    """
    Convert bigram phrases back to individual words and remove stopwords.
    
    This function reverses the bigram formation process by converting
    underscore-separated phrases back to individual words, then filters
    out stopwords and short tokens.
    
    Args:
        texts: List of texts containing underscore-separated phrases
        stopwords: Iterable of stopwords to remove
        
    Returns:
        List of texts with phrases converted to words and stopwords removed
        
    Example:
        Input: ["good_food not_clean"]
        Output: ["good food clean"]  # "not" removed as stopword
    """
    sw = set(stopwords)
    out = []
    for text in texts:
        # Convert underscores to spaces to separate bigram components
        tokens = text.replace('_', ' ').split()
        # Filter out stopwords and short tokens
        out.append(' '.join(t for t in tokens if t not in sw and len(t) > 2))
    return out


def de_phrase_single(text: str, stopwords: Iterable[str] = config.stopwords) -> str:
    """
    Convert bigram phrases back to individual words for a single text.
    
    Args:
        text: Text containing underscore-separated phrases
        stopwords: Iterable of stopwords to remove
        
    Returns:
        Text with phrases converted to words and stopwords removed
    """
    sw = set(stopwords)
    tokens = text.replace('_', ' ').split()
    return ' '.join(t for t in tokens if t not in sw)



if __name__ == "__main__":
    samples = [
        ('The sheets were stained, the shower had no hot water, and the front desk never followed up.', 1),
        ("nice hotell expensived parking got good deals stay hotel anniversary, arrived late evening took advice previous reviews did valet parking, check quick easy, little disappointed non-existent view room room clean nice size, bed comfortable woke stiff neck high pillows, not soundproof like heard music room night morning loud bangs doors opening closing hear people talking hallway, maybe just noisy neighbors, aveda bath products nice, did not goldfish stay nice touch taken advantage staying longer, location great walking distance shopping, overall nice experience having pay 40 parking night", 4),
        ('The room was clean and the bed was fine. Breakfast was basic, but it was okay for one night.', 3),
        ("unique, great stay, wonderful time hotel monaco, location excellent short stroll main downtown shopping area, pet friendly room showed no signs animal hair smells, monaco suite sleeping area big striped curtains pulled closed nice touch felt cosy, goldfish named brandi enjoyed, did n't partake free wine coffee/tea service lobby thought great feature, great staff friendly, free wireless internet hotel worked suite 2 laptops, decor lovely eclectic mix pattens color palatte, animal print bathrobes feel like rock stars, nice did n't look like sterile chain hotel hotel personality excellent stay", 4),
        ('This is a great property in Midtown. We two different rooms different rooms during our stay. The first room was in the North tower, which was quite inconvenient. You have to go through the conference area to get to the north elevators.', 5),
    ]

    for review, rating in samples:
        # encoded_label = label_encode(rating)
        segments = sentencify_doc(review, split_clauses=True)
        print(segments)
