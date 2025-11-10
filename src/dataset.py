"""PyTorch Dataset and DataLoader utilities for clause pairs."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
import numpy as np


class ClausePairDataset(Dataset):
    """
    PyTorch Dataset for clause pairs.
    
    Handles loading and batching of preprocessed clause pairs for training.
    """
    
    def __init__(self, pairs: List[Tuple[str, str, int]], preprocessor):
        """
        Initialize the dataset.
        
        Args:
            pairs: List of (clause1_text, clause2_text, label) tuples
            preprocessor: TextPreprocessor instance for converting text to sequences
        """
        self.pairs = pairs
        self.preprocessor = preprocessor
        
    def __len__(self) -> int:
        """
        Get dataset size.
        
        Returns:
            Number of pairs in dataset
        """
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single item from the dataset.
        
        Args:
            idx: Index of the item
            
        Returns:
            Tuple of (clause1_tensor, clause2_tensor, label_tensor)
        """
        clause1_text, clause2_text, label = self.pairs[idx]
        
        # Preprocess both clauses
        clause1_seq = self.preprocessor.preprocess_text(clause1_text)
        clause2_seq = self.preprocessor.preprocess_text(clause2_text)
        
        # Convert to tensors
        clause1_tensor = torch.from_numpy(clause1_seq).long()
        clause2_tensor = torch.from_numpy(clause2_seq).long()
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        return clause1_tensor, clause2_tensor, label_tensor


def create_data_loaders(train_pairs: List[Tuple[str, str, int]],
                       val_pairs: List[Tuple[str, str, int]],
                       test_pairs: List[Tuple[str, str, int]],
                       preprocessor,
                       batch_size: int = 32,
                       num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoader instances for train, validation, and test sets.
    
    Args:
        train_pairs: Training clause pairs
        val_pairs: Validation clause pairs
        test_pairs: Test clause pairs
        preprocessor: TextPreprocessor instance
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = ClausePairDataset(train_pairs, preprocessor)
    val_dataset = ClausePairDataset(val_pairs, preprocessor)
    test_dataset = ClausePairDataset(test_pairs, preprocessor)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, test_loader
