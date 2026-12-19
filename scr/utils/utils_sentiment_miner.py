"""
Sentiment Mining Module for Hotel Review Analysis

This module provides functionality to classify the sentiment of hotel review
sentences using pre-trained machine learning models. It uses TF-IDF vectorization
combined with logistic regression to predict sentiment polarity.
"""

from scr.config.config import SENTIMENT_LOG_MODEL_PICKLE, TFIDF_PICKLE
from scr.lib.utils_data import load_pickled_object


class SentimentMiner:
    """
    A class for mining and classifying sentiment from hotel review text.
    
    This class uses pre-trained TF-IDF vectorizer and a logistic regression classifier for accurate sentiment
    prediction on hotel review data.
    """
    def __init__(self):
        """
        Initialize the SentimentMiner with pre-trained models.

        The models are loaded from:
        - SENTIMENT_LOG_MODEL_PICKLE: Trained logistic regression classifier
        - TFIDF_PICKLE: Fitted TF-IDF vectorizer for text transformation
        """

        # Load pre-trained sentiment classification model (Logistic Regression)
        self.sentiment_model = load_pickled_object(SENTIMENT_LOG_MODEL_PICKLE)
        print("Loaded sentiment model:", self.sentiment_model.__class__)

        # Load pre-fitted TF-IDF vectorizer for text feature extraction
        self.vectorizer = load_pickled_object(TFIDF_PICKLE)
        print("Loaded vectorizer:", self.vectorizer.__class__)


    def predict_sentiment_from_cleaned_sentence(self, text: str) -> str:
        """
        Predict sentiment for a single cleaned sentence.
        Args:
            text: Cleaned and preprocessed sentence text
            
        Returns:
            Predicted sentiment rating (e.g., 1,2,3,4,5)
            
        Processing Steps:
            1. Convert text to lowercase for consistency
            2. Transform text to TF-IDF feature vector
            3. Apply sentiment model to predict sentiment class
            4. Return the predicted sentiment label
            
        """
        # Convert to lowercase and wrap in list for vectorizer
        vector = self.vectorizer.transform([text.lower()])
        
        # Predict sentiment using the trained model
        prediction = self.sentiment_model.predict(vector)
        
        # Return the first (and only) prediction
        return prediction[0]

    def predict_sentiment_per_cleaned_sentences(self, text: list[str]) -> list[int]:
        """
        Predict sentiment for multiple cleaned sentences in batch.
        """
        # Transform all texts to TF-IDF vectors in batch
        vector = self.vectorizer.transform(text)
        
        # Predict sentiments for all texts at once
        predictions = self.sentiment_model.predict(vector)
        
        # Convert numpy array to Python list for easier handling
        return predictions.tolist()

if __name__ == "__main__":
    """
    Example usage and testing of the SentimentMiner class.
    
    This demonstrates how to use the SentimentMiner to classify sentiment
    in hotel review sentences, showing both batch and individual prediction
    methods with examples across the sentiment spectrum.
    """
    
    # Sample hotel review texts with varying sentiment levels
    texts = [
        # Highly negative review
        "The room was dirty and smelled bad. The staff were rude and unhelpful, and the location was noisy and inconvenient. I would never stay here again.",
        
        # Moderately negative review
        "The food was mediocre and the service was slow. The ambiance was nice, but overall it was a disappointing experience.",
        
        # Neutral/mixed review
        "The hotel was okay. The room was clean, but the staff were not very friendly. The location was convenient, but the amenities were lacking.",
        
        # Moderately positive review
        "The food was very good, and the staff were friendly. The ambiance was nice, and I would consider coming back for the food alone.",
        
        # Highly positive review
        "I can't believe how amazing this hotel is! The staff were incredibly friendly and the amenities were top-notch. I had an unforgettable experience!"
    ]

    # Initialize the sentiment miner
    sentiment_miner = SentimentMiner()

    print("=== Sentiment Analysis Demo ===\n")

    # Demonstrate batch prediction
    print("=== Batch Sentiment Prediction ===")
    batch_predictions = sentiment_miner.predict_sentiment_per_cleaned_sentences(texts)
    print("Batch predictions:", batch_predictions)

    # Output
    """
    Batch predictions: [1, 2, 3, 4, 5]
    """
    print()

    # Demonstrate individual predictions with detailed analysis
    #print("=== Individual Sentiment Predictions ===")
    #print(sentiment_miner.predict_sentiment_per_cleaned_sentences(texts))


    # Highly negative
    print(sentiment_miner.predict_sentiment_from_cleaned_sentence(
        "The room was dirty and smelled bad. The staff were rude and unhelpful, and the location was noisy and inconvenient. I would never stay here again."))
    # bit negative
    print(sentiment_miner.predict_sentiment_from_cleaned_sentence(
        "The food was mediocre and the service was slow. The ambiance was nice, but overall it was a disappointing experience."))
    # neutral
    print(sentiment_miner.predict_sentiment_from_cleaned_sentence(
        "The hotel was okay. The room was clean, but the staff were not very friendly. The location was convenient, but the amenities were lacking."))
    # bit positive
    print(sentiment_miner.predict_sentiment_from_cleaned_sentence(
        "The food was very good, and the staff were friendly. The ambiance was nice, and I would consider coming back for the food alone."))
    # highly positive
    print(sentiment_miner.predict_sentiment_from_cleaned_sentence(
        "I can't believe how amazing this hotel is! The staff were incredibly friendly and the amenities were top-notch. I had an unforgettable experience!"))

    # Output
    """
    1
    2
    3
    4
    5
    """


