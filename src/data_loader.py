"""Data loading module for legal clause dataset."""

import os
import pandas as pd
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LegalClauseDataset:
    """
    Loads legal clauses from CSV files and organizes them by category.
    
    Each CSV file represents a distinct clause category, containing clause texts
    and their corresponding type labels.
    """
    
    def __init__(self, dataset_dir: str):
        """
        Initialize the dataset loader.
        
        Args:
            dataset_dir: Path to directory containing CSV files with legal clauses
        """
        self.dataset_dir = dataset_dir
        self.clauses_by_category = {}
        
    def load_all_clauses(self) -> Dict[str, List[str]]:
        """
        Load all clauses organized by category.
        
        Reads all CSV files in the dataset directory and organizes clause texts
        by their category (derived from filename).
        
        Returns:
            Dictionary mapping category names to lists of clause texts
        """
        if not os.path.exists(self.dataset_dir):
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
        
        csv_files = [f for f in os.listdir(self.dataset_dir) if f.endswith('.csv')]
        
        if not csv_files:
            raise ValueError(f"No CSV files found in {self.dataset_dir}")
        
        logger.info(f"Found {len(csv_files)} CSV files in {self.dataset_dir}")
        
        for csv_file in csv_files:
            # Extract category name from filename (remove .csv extension)
            category = os.path.splitext(csv_file)[0]
            file_path = os.path.join(self.dataset_dir, csv_file)
            
            try:
                # Read CSV file
                df = pd.read_csv(file_path)
                
                # Check if required columns exist
                if 'clause_text' not in df.columns:
                    logger.warning(f"Skipping {csv_file}: 'clause_text' column not found")
                    continue
                
                # Extract clause texts (remove NaN values)
                clauses = df['clause_text'].dropna().tolist()
                
                # Only add categories with at least 2 clauses (needed for pair generation)
                if len(clauses) >= 2:
                    self.clauses_by_category[category] = clauses
                    logger.info(f"Loaded {len(clauses)} clauses from category '{category}'")
                else:
                    logger.warning(f"Skipping category '{category}': only {len(clauses)} clause(s)")
                    
            except Exception as e:
                logger.error(f"Error loading {csv_file}: {str(e)}")
                continue
        
        if not self.clauses_by_category:
            raise ValueError("No valid clause categories loaded")
        
        logger.info(f"Successfully loaded {len(self.clauses_by_category)} categories")
        return self.clauses_by_category
    
    def get_categories(self) -> List[str]:
        """
        Get list of all clause categories.
        
        Returns:
            List of category names
        """
        return list(self.clauses_by_category.keys())
    
    def get_clause_count(self) -> int:
        """
        Get total number of clauses across all categories.
        
        Returns:
            Total clause count
        """
        return sum(len(clauses) for clauses in self.clauses_by_category.values())
    
    def get_category_statistics(self) -> Dict[str, int]:
        """
        Get statistics about clauses per category.
        
        Returns:
            Dictionary mapping category names to clause counts
        """
        return {category: len(clauses) for category, clauses in self.clauses_by_category.items()}
