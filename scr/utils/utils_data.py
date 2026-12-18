"""
Data Utility Module for Hotel AI

This module provides utility functions for loading, processing, and managing
machine learning models and data for hotel review analysis. It includes
functions for handling TF-IDF vectorizers, sentiment analysis models,
topic models, and review data preprocessing.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
# from scr.config.config import (
#     PROCESSED_REVIEWS_FILE, TFIDF_PICKLE, 
#     SENTIMENT_MNB_MODEL_PICKLE, SENTIMENT_MLP_MODEL_PICKLE, SENTIMENT_LOG_MODEL_PICKLE,
#     ALL_TOPIC_MODEL_PICKLE, POS_TOPIC_MODEL_PICKLE, NEG_TOPIC_MODEL_PICKLE,
#     stopwords
# )
from scr.config.config import (
    PROCESSED_REVIEWS_FILE,
    stopwords
)

import pickle
import pandas as pd
import ast
import re
from typing import Iterable, Sequence, List, Tuple, Callable

# TF-IDF Vectorizer Configuration and Loading
def get_vectorizer(
        max_features=250000,
        min_df=25,
        max_df=0.97
) -> TfidfVectorizer:
    """
    Create a configured TF-IDF vectorizer for text processing.
    """
    return TfidfVectorizer(
        max_features=max_features,  # Limit vocabulary size
        min_df=min_df,              # Ignore rare terms
        max_df=max_df,              # Ignore very common terms
        strip_accents='unicode',    # Remove accents for normalization
        lowercase=True,             # Convert to lowercase
        sublinear_tf=True,          # Apply sublinear TF scaling (1 + log(tf))
        ngram_range=(1, 1),         # Use unigrams only
        norm='l2',                  # Apply L2 normalization
    )

def get_pickled_vectorizer() -> TfidfVectorizer:
    """
    Load a pre-trained TF-IDF vectorizer from pickle file.
    """
    with open(TFIDF_PICKLE, 'rb') as f:
        vectorizer = pickle.load(f)
    return vectorizer

def get_pickled_smnb_model():
    """
    Load a pre-trained Multinomial Naive Bayes sentiment analysis model.
    """
    with open(SENTIMENT_MNB_MODEL_PICKLE, 'rb') as f:
        model = pickle.load(f)
    return model

def get_pickled_smlp_model():
    """
    Load a pre-trained Multi-Layer Perceptron sentiment analysis model.
    """
    with open(SENTIMENT_MLP_MODEL_PICKLE, 'rb') as f:
        model = pickle.load(f)
    return model

def get_pickled_slog_model():
    """
    Load a pre-trained Logistic Regression sentiment analysis model.
    """
    with open(SENTIMENT_LOG_MODEL_PICKLE, 'rb') as f:
        model = pickle.load(f)
    return model

def get_review_data():
    """
    Load and shuffle the processed hotel review dataset.
    
    Loads the processed review data from CSV, properly parsing the Review_Sentences
    column as a list, and returns a shuffled version for training/analysis.
    
    Returns:
        pandas.DataFrame: Shuffled dataset with properly parsed Review_Sentences column
        
    Note:
        - Uses ast.literal_eval to safely parse Review_Sentences from string to list
        - Shuffles data with random_state=42 for reproducibility
        - Resets index after shuffling
    """

    # Load CSV with proper parsing of Review_Sentences column
    df = pd.read_csv(PROCESSED_REVIEWS_FILE, converters={'Review_Sentences': ast.literal_eval})
    
    # Shuffle the dataset for better training distribution
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

def load_pickled_object(path: str):
    """
    Generic function to load any pickled object from a file path.
    
    This is a utility function that can load any Python object that has been
    serialized using pickle. Used throughout the codebase for loading models,
    data structures, and other serialized objects.
    
    Args:
        path: File path to the pickle file
        
    Returns:
        The deserialized Python object
    """
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    return obj

def load_topic_data():
    """
    Load and preprocess review data for topic modeling.
    """
    # Load only the columns needed for topic modeling
    df = pd.read_csv(
        PROCESSED_REVIEWS_FILE, 
        converters={'Review_Sentences': ast.literal_eval}
    )[['Review_Stars', 'Review_Sentences', 'Cleansed_Text']]
    
    # Replace underscores with spaces for better readability
    df['Cleansed_Text'] = df['Cleansed_Text'].astype(str).str.replace('_', ' ', regex=False)
    
    # Remove stopwords from the cleansed text
    df['Cleansed_Text'] = df['Cleansed_Text'].apply(
        lambda x: ' '.join([word for word in x.split() if word.lower() not in stopwords])
    )
    
    return df

def get_topic_model_and_vectorizer(model_type: str = 'all'):
    """
    Load a specific topic model and its associated vectorizer.
    
    Loads pre-trained topic models that have been trained on different
    subsets of review data (all reviews, positive only, or negative only).
    
    Args:
        model_type: Type of model to load. Options:
            - 'all': Model trained on all reviews
            - 'pos': Model trained on positive reviews only
            - 'neg': Model trained on negative reviews only
            
    Returns:
        tuple: (topic_model, vectorizer) pair for the specified model type
    """
    if model_type not in {'all', 'pos', 'neg'}:
        raise ValueError("model_type must be one of {'all', 'pos', 'neg'}")
    
    # Select the appropriate pickle file based on model type
    if model_type == 'neg':
        name = NEG_TOPIC_MODEL_PICKLE  # BUG: Should be ALL_TOPIC_MODEL_PICKLE
    elif model_type == 'pos':
        name = POS_TOPIC_MODEL_PICKLE
    else:  # model_type == 'neg'
        name = ALL_TOPIC_MODEL_PICKLE  # BUG: Should be NEG_TOPIC_MODEL_PICKLE
    
    # Load the model and vectorizer tuple
    with open(name, 'rb') as f:
        model, vectorizer = pickle.load(f)
    return model, vectorizer

def get_all_topic_models_and_vectorizers():
    """
    Load all topic models and their associated vectorizers at once.
    
    This function loads all three topic models (trained on all reviews,
    positive reviews only, and negative reviews only) along with their
    corresponding vectorizers in a single call.
    """
    # Load model trained on all reviews
    with open(ALL_TOPIC_MODEL_PICKLE, 'rb') as f:
        all_model, all_vectorizer = pickle.load(f)
    
    # Load model trained on positive reviews only
    with open(POS_TOPIC_MODEL_PICKLE, 'rb') as f:
        pos_model, pos_vectorizer = pickle.load(f)
    
    # Load model trained on negative reviews only
    with open(NEG_TOPIC_MODEL_PICKLE, 'rb') as f:
        neg_model, neg_vectorizer = pickle.load(f)
    
    return (all_model, all_vectorizer), (pos_model, pos_vectorizer), (neg_model, neg_vectorizer)