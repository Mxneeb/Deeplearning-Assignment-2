"""Model evaluation module with comprehensive metrics."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Evaluates trained models and computes metrics.
    
    Computes accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
    Also extracts example predictions for qualitative analysis.
    """
    
    def __init__(self, model: nn.Module, test_loader: DataLoader, device: str = 'cpu'):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained model
            test_loader: Test data loader
            device: Device for evaluation
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        
        # Store predictions
        self.predictions = None
        self.probabilities = None
        self.true_labels = None
        self.clause_pairs = []
        
    def predict(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions on test set.
        
        Returns:
            Tuple of (predictions, probabilities, true_labels)
        """
        self.model.eval()
        
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        logger.info("Generating predictions on test set...")
        
        with torch.no_grad():
            for clause1, clause2, labels in self.test_loader:
                # Move to device
                clause1 = clause1.to(self.device)
                clause2 = clause2.to(self.device)
                
                # Forward pass
                outputs = self.model(clause1, clause2)
                
                # Get probabilities
                probs = torch.sigmoid(outputs).cpu().numpy()
                
                # Get predictions (threshold at 0.5)
                preds = (probs > 0.5).astype(int)
                
                # Store results
                all_predictions.extend(preds.flatten())
                all_probabilities.extend(probs.flatten())
                all_labels.extend(labels.numpy())
        
        self.predictions = np.array(all_predictions)
        self.probabilities = np.array(all_probabilities)
        self.true_labels = np.array(all_labels)
        
        logger.info(f"Generated {len(self.predictions)} predictions")
        
        return self.predictions, self.probabilities, self.true_labels
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute all evaluation metrics.
        
        Returns:
            Dictionary containing accuracy, precision, recall, F1, ROC-AUC, PR-AUC
        """
        if self.predictions is None:
            self.predict()
        
        logger.info("Computing evaluation metrics...")
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(self.true_labels, self.predictions),
            'precision': precision_score(self.true_labels, self.predictions, zero_division=0),
            'recall': recall_score(self.true_labels, self.predictions, zero_division=0),
            'f1_score': f1_score(self.true_labels, self.predictions, zero_division=0),
            'roc_auc': roc_auc_score(self.true_labels, self.probabilities),
            'pr_auc': average_precision_score(self.true_labels, self.probabilities)
        }
        
        # Compute confusion matrix
        cm = confusion_matrix(self.true_labels, self.predictions)
        logger.info(f"Confusion Matrix:\n{cm}")
        
        # Log metrics
        logger.info("Evaluation Metrics:")
        for metric_name, value in metrics.items():
            logger.info(f"  {metric_name}: {value:.4f}")
        
        return metrics
    
    def get_example_predictions(self, num_examples: int = 10) -> Dict[str, List]:
        """
        Get examples of correct and incorrect predictions.
        
        Args:
            num_examples: Number of examples to retrieve per category
            
        Returns:
            Dictionary with 'correct' and 'incorrect' example lists
        """
        if self.predictions is None:
            self.predict()
        
        logger.info("Extracting example predictions...")
        
        # Get clause pairs from test loader
        clause_pairs = []
        for clause1, clause2, labels in self.test_loader:
            for i in range(len(labels)):
                clause_pairs.append((
                    clause1[i].cpu().numpy(),
                    clause2[i].cpu().numpy(),
                    labels[i].item()
                ))
        
        # Find correct and incorrect predictions
        correct_examples = []
        incorrect_examples = []
        
        for i in range(len(self.predictions)):
            example = {
                'index': i,
                'true_label': int(self.true_labels[i]),
                'predicted_label': int(self.predictions[i]),
                'probability': float(self.probabilities[i]),
                'clause1_tokens': clause_pairs[i][0],
                'clause2_tokens': clause_pairs[i][1]
            }
            
            if self.predictions[i] == self.true_labels[i]:
                correct_examples.append(example)
            else:
                incorrect_examples.append(example)
        
        # Sample examples
        correct_sample = correct_examples[:num_examples] if len(correct_examples) > 0 else []
        incorrect_sample = incorrect_examples[:num_examples] if len(incorrect_examples) > 0 else []
        
        logger.info(f"Found {len(correct_examples)} correct and {len(incorrect_examples)} incorrect predictions")
        
        return {
            'correct': correct_sample,
            'incorrect': incorrect_sample
        }
    
    def get_detailed_examples(self, pairs_with_text: List[Tuple[str, str, int]], 
                            num_examples: int = 5) -> Dict[str, List[Dict]]:
        """
        Get detailed examples with original text.
        
        Args:
            pairs_with_text: List of (clause1_text, clause2_text, label) tuples
            num_examples: Number of examples per category
            
        Returns:
            Dictionary with 'correct' and 'incorrect' examples including text
        """
        if self.predictions is None:
            self.predict()
        
        correct_examples = []
        incorrect_examples = []
        
        for i in range(min(len(self.predictions), len(pairs_with_text))):
            clause1_text, clause2_text, true_label = pairs_with_text[i]
            
            example = {
                'clause1': clause1_text[:200] + '...' if len(clause1_text) > 200 else clause1_text,
                'clause2': clause2_text[:200] + '...' if len(clause2_text) > 200 else clause2_text,
                'true_label': int(self.true_labels[i]),
                'predicted_label': int(self.predictions[i]),
                'probability': float(self.probabilities[i])
            }
            
            if self.predictions[i] == self.true_labels[i]:
                correct_examples.append(example)
            else:
                incorrect_examples.append(example)
        
        return {
            'correct': correct_examples[:num_examples],
            'incorrect': incorrect_examples[:num_examples]
        }
