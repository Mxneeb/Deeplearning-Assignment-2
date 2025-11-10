"""Text preprocessing module for legal clauses."""

import re
import numpy as np
from typing import List, Dict
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Handles text cleaning and tokenization for legal clauses.
    
    Builds vocabulary from training data and converts text to sequences
    of token IDs with padding/truncation.
    """
    
    # Special tokens
    PAD_TOKEN = '<PAD>'
    UNK_TOKEN = '<UNK>'
    
    def __init__(self, max_vocab_size: int = 10000, max_seq_length: int = 200):
        """
        Initialize the text preprocessor.
        
        Args:
            max_vocab_size: Maximum vocabulary size (most frequent tokens)
            max_seq_length: Maximum sequence length for padding/truncation
        """
        self.max_vocab_size = max_vocab_size
        self.max_seq_length = max_seq_length
        
        # Vocabulary mappings
        self.word_to_idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx_to_word = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self.vocab_size = 2  # Start with PAD and UNK
        
    def clean_text(self, text: str) -> str:
        """
        Clean legal text for processing.
        
        Performs:
        - Lowercase conversion
        - Removal of extra whitespace
        - Preservation of alphanumeric and basic punctuation
        
        Args:
            text: Raw clause text
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Uses simple whitespace and punctuation-aware tokenization.
        
        Args:
            text: Cleaned text
            
        Returns:
            List of tokens
        """
        # Split on whitespace and punctuation while keeping some punctuation
        tokens = re.findall(r'\b\w+\b', text)
        return tokens
    
    def build_vocabulary(self, texts: List[str], sample_size: int = None) -> None:
        """
        Build vocabulary from training texts.
        
        Creates word-to-index and index-to-word mappings based on
        token frequency, keeping only the most frequent tokens.
        
        Args:
            texts: List of clause texts for vocabulary building
            sample_size: Optional - sample only N texts to save memory
        """
        logger.info("Building vocabulary...")
        
        # Sample texts if dataset is too large
        if sample_size and len(texts) > sample_size:
            import random
            texts = random.sample(texts, sample_size)
            logger.info(f"Sampled {sample_size} texts from {len(texts)} for vocabulary building")
        
        # Count token frequencies incrementally to save memory
        token_counts = Counter()
        
        for i, text in enumerate(texts):
            if i % 10000 == 0 and i > 0:
                logger.info(f"Processed {i}/{len(texts)} texts...")
            
            cleaned = self.clean_text(text)
            tokens = self.tokenize(cleaned)
            token_counts.update(tokens)
        
        logger.info(f"Found {len(token_counts)} unique tokens")
        
        # Get most common tokens (excluding special tokens already added)
        most_common = token_counts.most_common(self.max_vocab_size - 2)
        
        # Build vocabulary mappings
        for token, count in most_common:
            if token not in self.word_to_idx:
                idx = len(self.word_to_idx)
                self.word_to_idx[token] = idx
                self.idx_to_word[idx] = token
        
        self.vocab_size = len(self.word_to_idx)
        logger.info(f"Vocabulary size: {self.vocab_size}")
    
    def text_to_sequence(self, text: str) -> List[int]:
        """
        Convert text to sequence of token IDs.
        
        Args:
            text: Clause text
            
        Returns:
            List of token IDs
        """
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        
        # Convert tokens to IDs (use UNK for unknown tokens)
        sequence = []
        for token in tokens:
            idx = self.word_to_idx.get(token, self.word_to_idx[self.UNK_TOKEN])
            sequence.append(idx)
        
        return sequence
    
    def pad_sequence(self, sequence: List[int]) -> np.ndarray:
        """
        Pad or truncate sequence to max_seq_length.
        
        Args:
            sequence: Token ID sequence
            
        Returns:
            Padded/truncated numpy array of shape (max_seq_length,)
        """
        if len(sequence) > self.max_seq_length:
            # Truncate
            return np.array(sequence[:self.max_seq_length], dtype=np.int64)
        else:
            # Pad with PAD_TOKEN (index 0)
            padded = np.zeros(self.max_seq_length, dtype=np.int64)
            padded[:len(sequence)] = sequence
            return padded
    
    def preprocess_text(self, text: str) -> np.ndarray:
        """
        Complete preprocessing pipeline: clean, tokenize, convert to IDs, and pad.
        
        Args:
            text: Raw clause text
            
        Returns:
            Padded sequence as numpy array
        """
        sequence = self.text_to_sequence(text)
        return self.pad_sequence(sequence)
    
    def get_vocab_size(self) -> int:
        """
        Get the vocabulary size.
        
        Returns:
            Size of vocabulary
        """
        return self.vocab_size
