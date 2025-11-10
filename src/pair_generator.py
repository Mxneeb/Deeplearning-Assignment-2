"""Clause pair generation module for similarity learning."""

import random
import numpy as np
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClausePairGenerator:
    """
    Generates positive and negative clause pairs for similarity learning.
    
    Positive pairs: clauses from the same category (similar)
    Negative pairs: clauses from different categories (dissimilar)
    """
    
    def __init__(self, clauses_by_category: Dict[str, List[str]], balance_ratio: float = 1.0, 
                 max_pairs_per_category: int = None):
        """
        Initialize the pair generator.
        
        Args:
            clauses_by_category: Dictionary mapping categories to clause lists
            balance_ratio: Ratio of negative to positive pairs (1.0 = balanced)
            max_pairs_per_category: Maximum pairs to generate per category (for memory efficiency)
        """
        self.clauses_by_category = clauses_by_category
        self.balance_ratio = balance_ratio
        self.categories = list(clauses_by_category.keys())
        self.max_pairs_per_category = max_pairs_per_category
        
    def generate_positive_pairs(self) -> List[Tuple[str, str, int]]:
        """
        Generate positive pairs (same category).
        
        Creates pairs within each category. If max_pairs_per_category is set,
        randomly samples pairs to limit memory usage.
        
        Returns:
            List of (clause1, clause2, label=1) tuples
        """
        positive_pairs = []
        
        for category, clauses in self.clauses_by_category.items():
            # Calculate possible pairs for this category
            n_clauses = len(clauses)
            max_possible = (n_clauses * (n_clauses - 1)) // 2
            
            if self.max_pairs_per_category and max_possible > self.max_pairs_per_category:
                # Sample random pairs instead of generating all
                sampled = 0
                attempts = 0
                max_attempts = self.max_pairs_per_category * 3
                
                while sampled < self.max_pairs_per_category and attempts < max_attempts:
                    i = random.randint(0, n_clauses - 1)
                    j = random.randint(0, n_clauses - 1)
                    if i != j:
                        positive_pairs.append((clauses[i], clauses[j], 1))
                        sampled += 1
                    attempts += 1
            else:
                # Generate all combinations
                for i in range(n_clauses):
                    for j in range(i + 1, n_clauses):
                        positive_pairs.append((clauses[i], clauses[j], 1))
        
        logger.info(f"Generated {len(positive_pairs)} positive pairs")
        return positive_pairs
    
    def generate_negative_pairs(self, num_pairs: int) -> List[Tuple[str, str, int]]:
        """
        Generate negative pairs (different categories).
        
        Randomly samples pairs from different categories.
        
        Args:
            num_pairs: Number of negative pairs to generate
            
        Returns:
            List of (clause1, clause2, label=0) tuples
        """
        negative_pairs = []
        
        # Get all category pairs
        category_pairs = []
        for i in range(len(self.categories)):
            for j in range(i + 1, len(self.categories)):
                category_pairs.append((self.categories[i], self.categories[j]))
        
        # Generate negative pairs
        for _ in range(num_pairs):
            # Randomly select two different categories
            cat1, cat2 = random.choice(category_pairs)
            
            # Randomly select one clause from each category
            clause1 = random.choice(self.clauses_by_category[cat1])
            clause2 = random.choice(self.clauses_by_category[cat2])
            
            negative_pairs.append((clause1, clause2, 0))
        
        logger.info(f"Generated {len(negative_pairs)} negative pairs")
        return negative_pairs
    
    def generate_all_pairs(self) -> List[Tuple[str, str, int]]:
        """
        Generate balanced dataset of positive and negative pairs.
        
        Returns:
            List of all pairs with labels
        """
        # Generate positive pairs
        positive_pairs = self.generate_positive_pairs()
        
        # Generate negative pairs (balanced with positive)
        num_negative = int(len(positive_pairs) * self.balance_ratio)
        negative_pairs = self.generate_negative_pairs(num_negative)
        
        # Combine and shuffle
        all_pairs = positive_pairs + negative_pairs
        random.shuffle(all_pairs)
        
        logger.info(f"Total pairs: {len(all_pairs)} (Positive: {len(positive_pairs)}, Negative: {len(negative_pairs)})")
        return all_pairs
    
    def split_pairs(self, pairs: List[Tuple[str, str, int]], 
                    train_size: float = 0.7, 
                    val_size: float = 0.15,
                    test_size: float = 0.15,
                    random_state: int = 42) -> Tuple[List, List, List]:
        """
        Split pairs into train, validation, and test sets.
        
        Args:
            pairs: List of clause pairs with labels
            train_size: Proportion for training set
            val_size: Proportion for validation set
            test_size: Proportion for test set
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (train_pairs, val_pairs, test_pairs)
        """
        assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Sizes must sum to 1.0"
        
        # Extract labels for stratified splitting
        labels = [pair[2] for pair in pairs]
        
        # First split: separate test set
        train_val_pairs, test_pairs = train_test_split(
            pairs, 
            test_size=test_size, 
            stratify=labels,
            random_state=random_state
        )
        
        # Second split: separate train and validation
        train_val_labels = [pair[2] for pair in train_val_pairs]
        val_ratio = val_size / (train_size + val_size)
        
        train_pairs, val_pairs = train_test_split(
            train_val_pairs,
            test_size=val_ratio,
            stratify=train_val_labels,
            random_state=random_state
        )
        
        logger.info(f"Split sizes - Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}")
        
        # Log class distribution
        for split_name, split_data in [("Train", train_pairs), ("Val", val_pairs), ("Test", test_pairs)]:
            pos_count = sum(1 for pair in split_data if pair[2] == 1)
            neg_count = len(split_data) - pos_count
            logger.info(f"{split_name} - Positive: {pos_count}, Negative: {neg_count}")
        
        return train_pairs, val_pairs, test_pairs
