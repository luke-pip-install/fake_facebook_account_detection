"""
Aspect Mining Module for Hotel Review Analysis

This module provides functionality to classify hotel review sentences into predefined aspects
(e.g., room, staff, location, food) using word embeddings and centroid-based classification.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from scr.utils.utils_data import load_pickled_object
from scr.config import config
from scr.utils.utils_preprocess import de_phrase, normalize_and_cleanse
from numpy.linalg import norm


class AspectMiner:
    """
    A class for mining and classifying aspects from hotel review sentences.
    """
    def __init__(self):
        """
        Initialize the AspectMiner with pre-trained models and centroids.
        """

        # Load pre-trained word embedding model (Word2Vec/FastText)
        self.model = load_pickled_object(config.ASPECT_MODEL)
        
        # Load pre-computed aspect centroids for classification
        self.centroids: Dict[str, np.ndarray] = load_pickled_object(config.ASPECT_CENTROIDS_PICKLE)

    def _l2norm(self, v: np.ndarray) -> np.ndarray:
        """
        Normalize a vector using L2 normalization.
        
        Args:
            v: Input vector to normalize
            
        Returns:
            L2-normalized vector
            
        Note:
            Adds small epsilon (1e-12) to prevent division by zero
        """
        n = norm(v) + 1e-12  # Add small epsilon to avoid division by zero
        return v / n

    def _get_vec(self, token: str, wv) -> Optional[np.ndarray]:
        """
        Get the L2-normalized word vector for a given token.
        
        Args:
            token: Word token to get vector for
            wv: Word vectors from the embedding model
            
        Returns:
            L2-normalized vector if token exists in vocabulary, None otherwise
        """
        if token in wv.key_to_index:
            return self._l2norm(wv.get_vector(token))
        return None

    def _mean_vec(self, tokens: List[str], wv) -> Optional[np.ndarray]:
        """
        Calculate the mean vector representation of a list of tokens.
        
        Args:
            tokens: List of word tokens
            wv: Word vectors from the embedding model
            
        Returns:
            L2-normalized mean vector if any tokens have embeddings, None otherwise
        """
        # Get vectors for all tokens that exist in vocabulary
        vs = [self._get_vec(t, wv) for t in tokens]
        vs = [v for v in vs if v is not None]  # Filter out None values
        
        if not vs:  # No valid vectors found
            return None
            
        # Return L2-normalized mean of all valid vectors
        return self._l2norm(np.mean(vs, axis=0))

    def _assign_aspect_to_tokens(
            self,
            tokens: List[str],
            threshold: float = 0.25,  # Tunable parameter: 0.20–0.35 works well
            return_top: int = 1,
    ) -> Optional[str] | List[Tuple[str, float]]:
        """
        Assign aspect category to a list of tokens using cosine similarity.
        
        Args:
            tokens: List of preprocessed tokens (normalized, stopwords removed)
            threshold: Minimum similarity score to consider a match (0.20-0.35 recommended)
            return_top: Number of top aspects to return (1 for best match only)
            
        Returns:
            - If return_top=1: Best aspect name (str) or None if below threshold
            - If return_top>1: List of (aspect, score) tuples or None if no matches
        """
        # Calculate mean vector representation of the sentence
        sentence_vec = self._mean_vec(tokens, self.model.wv)
        if sentence_vec is None:
            return None

        # Calculate cosine similarity with each aspect centroid
        # Since vectors are L2-normalized, cosine similarity = dot product
        sims = [(asp, float(np.dot(sentence_vec, avec))) for asp, avec in self.centroids.items()]
        sims.sort(key=lambda x: x[1], reverse=True)  # Sort by similarity (descending)

        if return_top == 1:
            # Return single best aspect if above threshold
            best_aspect, best_sim = sims[0]
            return best_aspect if best_sim >= threshold else None
        else:
            # Return top-k aspects above threshold
            sims = [(a, s) for a, s in sims if s >= threshold]
            return sims[:return_top] if sims else None


    def assign_aspect_to_sentences(
            self,
            sentences: List[str],
    ) -> Dict[str, Dict[str, List[str]]]:
        """
        Classify a list of sentences into hotel review aspects.
        
        This method processes raw sentences through normalization, cleansing,
        and de-phrasing, then assigns each sentence to the most appropriate
        aspect category based on semantic similarity.
        """

        # Get predefined aspect categories from config
        aspects = config.ASPECT_TERMS
        
        # Preprocess sentences: normalize, cleanse, and remove phrases
        dnc_sentences = de_phrase(normalize_and_cleanse(sentences))
        
        # Initialize result structure for each aspect
        result = {asp: {'Raw': [], 'Cleansed': []} for asp in aspects}
        
        # Process each sentence and its preprocessed version
        for sent, dnc_sent in zip(sentences, dnc_sentences):
            tokens = dnc_sent.split()
            if not tokens:  # Skip empty sentences after preprocessing
                continue
                
            # Assign aspect based on token similarity
            aspect = self._assign_aspect_to_tokens(tokens, return_top=1)
            
            if aspect is not None:
                # Store both original and preprocessed versions
                result[aspect]['Raw'].append(sent.strip())
                result[aspect]['Cleansed'].append(dnc_sent)
                
        return result


if __name__ == '__main__':
    """
    Example usage and testing of the AspectMiner class.
    """

    # Sample hotel review sentences for testing
    sentence_list = [
        "the room was clean and spacious",
        "the staff were friendly and helpful", 
        "the location was convenient and close to attractions",
        "the food was delicious and varied",
    ]

    # Initialize the aspect miner
    aspect_miner = AspectMiner()

    # Classify sentences and print results
    results = aspect_miner.assign_aspect_to_sentences(sentence_list)
    print("Aspect Classification Results:")
    print(results)