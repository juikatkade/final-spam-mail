"""
preprocessing.py
----------------
Text cleaning and normalization for SMS messages.
Includes robustness layer against obfuscation (leetspeak).
"""

import re
import string

def normalize_leetspeak(text: str) -> str:
    """Basic normalization for common spambot leetspeak/obfuscation."""
    obfuscation_map = {
        'fr33': 'free',
        'cl1ck': 'click',
        'w1n': 'win',
        'c4sh': 'cash',
        'v1agra': 'viagra',
        'p0rn': 'porn',
        'ur': 'your',
        'l33t': 'leet'
    }
    
    # Simple word replacement
    for k, v in obfuscation_map.items():
        text = re.sub(r'\b' + k + r'\b', v, text)
        
    # Character level normalization (only if word boundaries aren't enough)
    # Be careful not to replace useful numbers, so we do it cautiously.
    # text = text.replace('$', 's').replace('@', 'a').replace('0', 'o')
    return text

def clean_text(text: str) -> str:
    """
    Clean raw SMS text:
    - Lowercase
    - Normalize leetspeak
    - Remove URLs
    - Remove punctuation
    - Strip extra whitespace
    """
    text = text.lower()
    text = normalize_leetspeak(text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Strip extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(messages):
    """
    Apply clean_text to a list/Series of messages.
    Returns a list of cleaned strings.
    """
    return [clean_text(str(msg)) for msg in messages]
