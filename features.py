"""
features.py
-----------
Feature engineering for SMS spam detection.

Two feature sets:
  1. TF-IDF features (from vectorizer)
  2. Handcrafted statistical features:
       - message length
       - number of URLs
       - number of digits
       - special character count
       - uppercase word count
"""

import re
import numpy as np
import scipy.sparse as sp


def count_urls(text: str) -> int:
    """Count the number of URLs in raw text."""
    return len(re.findall(r'http\S+|www\S+', text))


def count_digits(text: str) -> int:
    """Count total digit characters."""
    return sum(c.isdigit() for c in text)


def count_special_chars(text: str) -> int:
    """Count characters that are not alphanumeric or whitespace."""
    return sum(not c.isalnum() and not c.isspace() for c in text)


def count_uppercase_words(text: str) -> int:
    """Count words that are fully uppercase (length > 1 to skip single letters)."""
    return sum(1 for w in text.split() if w.isupper() and len(w) > 1)


def extract_handcrafted(messages) -> np.ndarray:
    """
    Build a (n_samples, 5) array of handcrafted features
    from a list/Series of raw (uncleaned) messages.

    Features: [length, url_count, digit_count, special_char_count, uppercase_word_count]
    """
    rows = []
    for msg in messages:
        row = [
            len(msg),                    # message length
            count_urls(msg),             # URL count
            count_digits(msg),           # digit count
            count_special_chars(msg),    # special char count
            count_uppercase_words(msg),  # uppercase word count
        ]
        rows.append(row)
    return np.array(rows, dtype=np.float32)


def build_feature_matrix(tfidf_matrix, handcrafted_array: np.ndarray):
    """
    Horizontally stack sparse TF-IDF features with dense handcrafted features.
    Returns a sparse CSR matrix usable by XGBoost.
    """
    handcrafted_sparse = sp.csr_matrix(handcrafted_array)
    return sp.hstack([tfidf_matrix, handcrafted_sparse], format='csr')
