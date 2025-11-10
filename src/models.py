"""Neural network architectures for legal clause similarity."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class BiLSTMSiameseNetwork(nn.Module):
    """
    Siamese network using BiLSTM encoders for clause similarity.
    
    Architecture:
    - Embedding layer
    - Bidirectional LSTM layers
    - Fully connected layers for similarity scoring
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, 
                 hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.3):
        """
        Initialize BiLSTM Siamese Network.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Hidden dimension of LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(BiLSTMSiameseNetwork, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Dropout after embedding
        self.embedding_dropout = nn.Dropout(dropout)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout after LSTM
        self.lstm_dropout = nn.Dropout(dropout)
        
        # Fully connected layers for similarity scoring
        # Input: concatenated embeddings (2 * hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim * 2 * 2, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)
        
        self.fc_dropout = nn.Dropout(dropout)
        
    def encode_clause(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a clause into a fixed-dimensional vector.
        
        Args:
            x: Input token IDs [batch_size, seq_length]
            
        Returns:
            Encoded representation [batch_size, hidden_dim*2]
        """
        # Embedding: [batch_size, seq_length, embedding_dim]
        embedded = self.embedding(x)
        embedded = self.embedding_dropout(embedded)
        
        # LSTM: output [batch_size, seq_length, hidden_dim*2]
        # hidden: (h_n, c_n) where h_n is [num_layers*2, batch_size, hidden_dim]
        lstm_out, (h_n, c_n) = self.lstm(embedded)
        
        # Apply dropout to LSTM output
        lstm_out = self.lstm_dropout(lstm_out)
        
        # Use the last hidden states from both directions
        # h_n shape: [num_layers*2, batch_size, hidden_dim]
        # Get last layer: forward and backward
        forward_hidden = h_n[-2, :, :]  # [batch_size, hidden_dim]
        backward_hidden = h_n[-1, :, :]  # [batch_size, hidden_dim]
        
        # Concatenate forward and backward
        encoded = torch.cat([forward_hidden, backward_hidden], dim=1)  # [batch_size, hidden_dim*2]
        
        return encoded
    
    def forward(self, clause1: torch.Tensor, clause2: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity score between clause pairs.
        
        Args:
            clause1: First clause token IDs [batch_size, seq_length]
            clause2: Second clause token IDs [batch_size, seq_length]
            
        Returns:
            Similarity scores [batch_size, 1]
        """
        # Encode both clauses
        encoded1 = self.encode_clause(clause1)  # [batch_size, hidden_dim*2]
        encoded2 = self.encode_clause(clause2)  # [batch_size, hidden_dim*2]
        
        # Concatenate encodings
        combined = torch.cat([encoded1, encoded2], dim=1)  # [batch_size, hidden_dim*4]
        
        # Pass through fully connected layers
        x = F.relu(self.fc1(combined))
        x = self.fc_dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc_dropout(x)
        x = self.fc3(x)  # [batch_size, 1]
        
        return x


class AttentionBasedEncoder(nn.Module):
    """
    Attention-based encoder for clause similarity using self-attention.
    
    Architecture:
    - Embedding layer with positional encoding
    - Multi-head self-attention layers
    - Fully connected layers for similarity scoring
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, 
                 num_heads: int = 4, num_layers: int = 2, dropout: float = 0.3):
        """
        Initialize Attention-based Encoder.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            num_heads: Number of attention heads
            num_layers: Number of attention layers
            dropout: Dropout probability
        """
        super(AttentionBasedEncoder, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(embedding_dim, dropout)
        
        # Multi-head attention layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers for similarity scoring
        self.fc1 = nn.Linear(embedding_dim * 2, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)
        
        self.fc_dropout = nn.Dropout(dropout)
        
    def create_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        Create padding mask for attention.
        
        Args:
            x: Input token IDs [batch_size, seq_length]
            
        Returns:
            Mask [batch_size, seq_length] where True indicates padding
        """
        return x == 0  # PAD token is 0
    
    def encode_clause(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode a clause using self-attention.
        
        Args:
            x: Input token IDs [batch_size, seq_length]
            mask: Padding mask [batch_size, seq_length]
            
        Returns:
            Encoded representation [batch_size, embedding_dim]
        """
        # Embedding: [batch_size, seq_length, embedding_dim]
        embedded = self.embedding(x)
        embedded = self.positional_encoding(embedded)
        
        # Create mask if not provided
        if mask is None:
            mask = self.create_padding_mask(x)
        
        # Transformer encoder
        # mask should be [batch_size, seq_length] with True for padding
        encoded = self.transformer_encoder(embedded, src_key_padding_mask=mask)
        
        # Apply dropout
        encoded = self.dropout(encoded)
        
        # Global average pooling (ignoring padding)
        # Create inverse mask for averaging
        mask_expanded = (~mask).unsqueeze(-1).float()  # [batch_size, seq_length, 1]
        sum_encoded = (encoded * mask_expanded).sum(dim=1)  # [batch_size, embedding_dim]
        count = mask_expanded.sum(dim=1)  # [batch_size, 1]
        avg_encoded = sum_encoded / (count + 1e-9)  # [batch_size, embedding_dim]
        
        return avg_encoded
    
    def forward(self, clause1: torch.Tensor, clause2: torch.Tensor,
                mask1: torch.Tensor = None, mask2: torch.Tensor = None) -> torch.Tensor:
        """
        Compute similarity score between clause pairs.
        
        Args:
            clause1: First clause token IDs [batch_size, seq_length]
            clause2: Second clause token IDs [batch_size, seq_length]
            mask1: Mask for first clause [batch_size, seq_length]
            mask2: Mask for second clause [batch_size, seq_length]
            
        Returns:
            Similarity scores [batch_size, 1]
        """
        # Encode both clauses
        encoded1 = self.encode_clause(clause1, mask1)  # [batch_size, embedding_dim]
        encoded2 = self.encode_clause(clause2, mask2)  # [batch_size, embedding_dim]
        
        # Concatenate encodings
        combined = torch.cat([encoded1, encoded2], dim=1)  # [batch_size, embedding_dim*2]
        
        # Pass through fully connected layers
        x = F.relu(self.fc1(combined))
        x = self.fc_dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc_dropout(x)
        x = self.fc3(x)  # [batch_size, 1]
        
        return x


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer models.
    
    Adds position information to embeddings using sine and cosine functions.
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Embedding dimension
            dropout: Dropout probability
            max_len: Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input embeddings [batch_size, seq_length, d_model]
            
        Returns:
            Embeddings with positional encoding
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
