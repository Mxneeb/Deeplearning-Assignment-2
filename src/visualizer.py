"""Visualization module for training and evaluation results."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)


class ResultVisualizer:
    """
    Creates visualizations for training and evaluation results.
    
    Generates training curves, ROC curves, PR curves, and comparison tables.
    """
    
    def __init__(self, save_dir: str = 'results/figures'):
        """
        Initialize the visualizer.
        
        Args:
            save_dir: Directory to save figures
        """
        self.save_dir = save_dir
        
    def plot_training_history(self, history: Dict[str, List[float]], 
                              model_name: str, save: bool = True) -> None:
        """
        Plot training and validation loss/accuracy curves.
        
        Args:
            history: Training history dictionary with 'train_loss', 'val_loss', 'val_accuracy'
            model_name: Name of the model
            save: Whether to save the figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Plot loss
        ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title(f'{model_name} - Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Plot accuracy
        ax2.plot(epochs, history['val_accuracy'], 'g-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title(f'{model_name} - Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = f"{self.save_dir}/{model_name.lower().replace(' ', '_')}_training_history.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Saved training history plot to {filename}")
        
        plt.show()
        plt.close()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_scores: np.ndarray, 
                       model_name: str, save: bool = True) -> None:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_scores: Predicted probabilities
            model_name: Name of the model
            save: Whether to save the figure
        """
        # Compute ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # Plot
        plt.figure(figsize=(8, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'{model_name} - ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(True, alpha=0.3)
        
        if save:
            filename = f"{self.save_dir}/{model_name.lower().replace(' ', '_')}_roc_curve.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Saved ROC curve to {filename}")
        
        plt.show()
        plt.close()
    
    def plot_pr_curve(self, y_true: np.ndarray, y_scores: np.ndarray, 
                      model_name: str, save: bool = True) -> None:
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_scores: Predicted probabilities
            model_name: Name of the model
            save: Whether to save the figure
        """
        # Compute PR curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        
        # Plot
        plt.figure(figsize=(8, 8))
        plt.plot(recall, precision, color='blue', lw=2, 
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'{model_name} - Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left", fontsize=11)
        plt.grid(True, alpha=0.3)
        
        if save:
            filename = f"{self.save_dir}/{model_name.lower().replace(' ', '_')}_pr_curve.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Saved PR curve to {filename}")
        
        plt.show()
        plt.close()
    
    def plot_comparison_table(self, results: Dict[str, Dict[str, float]], 
                             save: bool = True) -> None:
        """
        Create comparison table for multiple models.
        
        Args:
            results: Dictionary mapping model names to metric dictionaries
            save: Whether to save the figure
        """
        # Convert to DataFrame
        df = pd.DataFrame(results).T
        
        # Round values
        df = df.round(4)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.axis('tight')
        ax.axis('off')
        
        # Create table
        table = ax.table(cellText=df.values,
                        colLabels=df.columns,
                        rowLabels=df.index,
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.12] * len(df.columns))
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style row labels
        for i in range(1, len(df) + 1):
            table[(i, -1)].set_facecolor('#E8F5E9')
            table[(i, -1)].set_text_props(weight='bold')
        
        plt.title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)
        
        if save:
            filename = f"{self.save_dir}/model_comparison_table.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Saved comparison table to {filename}")
        
        plt.show()
        plt.close()
    
    def plot_comparison_bars(self, results: Dict[str, Dict[str, float]], 
                            save: bool = True) -> None:
        """
        Create bar chart comparing models across metrics.
        
        Args:
            results: Dictionary mapping model names to metric dictionaries
            save: Whether to save the figure
        """
        # Convert to DataFrame
        df = pd.DataFrame(results).T
        
        # Create subplots for each metric
        metrics = df.columns
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            df[metric].plot(kind='bar', ax=ax, color=['#2196F3', '#FF9800'])
            ax.set_title(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
            ax.set_ylabel('Score', fontsize=10)
            ax.set_xlabel('')
            ax.set_ylim([0, 1])
            ax.grid(True, alpha=0.3, axis='y')
            ax.tick_params(axis='x', rotation=45)
        
        # Hide extra subplots if any
        for i in range(n_metrics, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save:
            filename = f"{self.save_dir}/model_comparison_bars.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Saved comparison bars to {filename}")
        
        plt.show()
        plt.close()
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             model_name: str, save: bool = True) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save: Whether to save the figure
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Dissimilar', 'Similar'],
                   yticklabels=['Dissimilar', 'Similar'],
                   cbar_kws={'label': 'Count'})
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
        
        if save:
            filename = f"{self.save_dir}/{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {filename}")
        
        plt.show()
        plt.close()
