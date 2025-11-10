# Legal Clause Similarity - Deep Learning Assignment

**Course**: CS452 - Deep Learning  
**Assignment**: A2 - Legal Clause Similarity Detection  
**Dataset**: [Legal Clause Dataset (Kaggle)](https://www.kaggle.com/datasets/bahushruth/legalclausedataset)

## Overview

This project implements two baseline NLP architectures for identifying semantic similarity between legal clauses. The system determines whether two legal clauses convey the same or related legal principles, even when worded differently.

### Key Features

- **Two Baseline Architectures**: BiLSTM Siamese Network and Attention-Based Encoder
- **Built from Scratch**: No pre-trained transformers or fine-tuned legal models
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC
- **Modular Design**: Object-oriented implementation following best practices
- **GPU Optimized**: Efficient training with CUDA support

## Project Structure

```
legal-clause-similarity/
├── dataset/                    # Legal clause CSV files
├── src/                        # Source code modules
│   ├── data_loader.py         # Data loading utilities
│   ├── preprocessing.py       # Text preprocessing
│   ├── pair_generator.py      # Clause pair generation
│   ├── dataset.py             # PyTorch Dataset/DataLoader
│   ├── models.py              # Neural network architectures
│   ├── trainer.py             # Training loop
│   ├── evaluator.py           # Evaluation metrics
│   └── visualizer.py          # Result visualization
├── results/                    # Output directory
│   ├── checkpoints/           # Saved models
│   └── figures/               # Visualizations
├── legal_clause_similarity.ipynb  # Main Jupyter notebook
├── config.py                   # Configuration settings
├── main.py                     # Training script
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM

### Setup

1. Clone the repository:
```bash
git clone <your-repo-url>
cd legal-clause-similarity
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/bahushruth/legalclausedataset) and place CSV files in `dataset/` directory.

## Usage

### Quick Start

Run the complete pipeline:

```bash
jupyter notebook legal_clause_similarity.ipynb
```

### Configuration

Edit `config.py` to adjust settings:

```python
BATCH_SIZE = 128              # Batch size for training
NUM_EPOCHS = 20               # Maximum epochs
PATIENCE = 3                  # Early stopping patience
MAX_PAIRS_PER_CATEGORY = 1000 # Pairs per category (None = all)
```

## Model Architectures

### 1. BiLSTM Siamese Network

**Architecture**:
- Embedding Layer (vocab_size × 128)
- Bidirectional LSTM (2 layers, hidden_dim=256)
- Fully Connected Layers (1024 → 256 → 64 → 1)
- Dropout (0.3) for regularization

**Parameters**: ~3.9M

**Strengths**:
- Captures sequential dependencies
- Handles variable-length sequences
- Proven for text similarity tasks

### 2. Attention-Based Encoder

**Architecture**:
- Embedding Layer with Positional Encoding
- Multi-Head Self-Attention (4 heads, 2 layers)
- Global Average Pooling
- Fully Connected Layers (256 → 256 → 64 → 1)

**Parameters**: ~1.5M

**Strengths**:
- Parallel processing (faster)
- Captures long-range dependencies
- Interpretable attention weights

## Dataset

**Source**: Legal Clause Dataset (Kaggle)

**Structure**:
- 400+ clause categories
- Each CSV file = one category
- Fields: `clause_text`, `clause_type`

**Preprocessing**:
- Text cleaning and tokenization
- Vocabulary building (top 10K tokens)
- Sequence padding/truncation (max 200 tokens)

**Pair Generation**:
- Positive pairs: Same category (similar)
- Negative pairs: Different categories (dissimilar)
- Balanced dataset (50/50 split)

**Data Split**:
- Training: 70%
- Validation: 15%
- Test: 15%

## Training

**Settings**:
- Loss Function: Binary Cross-Entropy with Logits
- Optimizer: Adam (lr=0.001)
- Batch Size: 128
- Epochs: 20 (with early stopping)
- Device: CUDA (GPU)

**Training Time** (with GPU):
- BiLSTM: 2.8 hours (9 epochs)
- Attention: 2.5 hours (9 epochs)
- Total: 5.3 hours

## Evaluation Metrics

The models are evaluated using:

- **Accuracy**: Overall correctness
- **Precision**: Proportion of correct positive predictions
- **Recall**: Proportion of actual positives identified
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **PR-AUC**: Area under Precision-Recall curve

## Results

### Model Performance

| Metric | BiLSTM | Attention |
|--------|--------|-----------|
| Accuracy | 99.93% | 99.91% |
| Precision | 99.94% | 99.92% |
| Recall | 99.92% | 99.90% |
| F1-Score | 0.9993 | 0.9991 |
| ROC-AUC | 0.9998 | 0.9997 |
| Training Time | 2.8 hours | 2.5 hours |

Both models achieve exceptional performance on legal clause similarity detection.

Results are saved to:
- **Checkpoints**: `results/checkpoints/`
- **Visualizations**: `results/figures/`

Generated outputs include:
- Training history plots (loss & accuracy)
- ROC curves
- Precision-Recall curves
- Confusion matrices
- Model comparison charts

## Code Quality

The implementation follows best practices:

- **Modular Design**: Separate modules for each component
- **Object-Oriented**: Classes for data loading, training, evaluation
- **Documentation**: Comprehensive docstrings and comments
- **Type Hints**: Function signatures with type annotations
- **Logging**: Informative logging throughout

## Assignment Requirements

This project fulfills all assignment requirements:

✅ Two baseline architectures (BiLSTM, Attention)  
✅ No pre-trained transformers  
✅ Comprehensive evaluation metrics  
✅ Modular, documented code  
✅ Training graphs and visualizations  
✅ Performance comparison  
✅ Qualitative analysis (example predictions)

## Dependencies

- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- Pandas >= 2.0.0
- Scikit-learn >= 1.3.0
- Matplotlib >= 3.7.0
- Seaborn >= 0.12.0
- tqdm >= 4.65.0

## Hardware Requirements

**Minimum**:
- CPU: Multi-core processor
- RAM: 8GB
- Storage: 5GB

**Recommended**:
- GPU: CUDA-compatible (NVIDIA)
- RAM: 16GB

### Out of Memory

Reduce batch size or dataset size in `config.py`:
```python
BATCH_SIZE = 64
MAX_PAIRS_PER_CATEGORY = 500
```

### Slow Training

Ensure GPU is being used:
```python
import torch
print(torch.cuda.is_available())  # Should be True
```

## References

- Dataset: [Legal Clause Dataset (Kaggle)](https://www.kaggle.com/datasets/bahushruth/legalclausedataset)
- PyTorch Documentation: [pytorch.org](https://pytorch.org/docs/)
- Assignment Guidelines: CS452 Course Materials

## License

This project is for educational purposes as part of CS452 coursework.

## Author

Muneeb Ahmad
22i-1889  
CS452 - Deep Learning
