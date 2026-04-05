import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalFeedForward(nn.Module):

    """
    Implements the Position-wise Feed-Forward Network (FFN).

    This network applies a two-layer multi-layer perceptron (MLP) with a ReLU 
    activation function independently to each position (token) in the sequence. 
    Mathematically: FFN(x) = max(0, xW_1 + b_1)W_2 + b_2.

    Args:
        d_model (int): The number of expected features in the input (embedding dimension).
        d_ff (int): The dimension of the inner hidden feed-forward layer (expansion space).
        dropout (float, optional): The dropout probability applied to the hidden layer. 
                                   Defaults to 0.1.
    """

    def __init__(self, d_model : int, d_ff : int, dropout : float = 0.1):
        super().__init__()

        #  We need our first linear projection (W1 and b1)
        # It takes a vector of size 'd_model' and expands it to 'd_ff'
        self.linear1 = nn.Linear(d_model, d_ff)
        
        # We need our second linear projection (W2 and b2)
        # It takes the expanded vector of size 'd_ff' and compresses it back to 'd_model'
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # We need a dropout layer for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        """
        Executes the forward pass of the feed-forward network.

        Args:
            x (torch.Tensor): The input sequence tensor. 
                              Expected shape: (batch_size, sequence_length, d_model).

        Returns:
            torch.Tensor: The transformed sequence tensor. 
                          Output shape: (batch_size, sequence_length, d_model).
        """
        first_transformation = self.linear1(x)
        first_relu = F.relu(first_transformation)
        dropped_out = self.dropout(first_relu)
        return self.linear2(dropped_out)


class PositionalEncoding(nn.Module):

    """
    Injects deterministic positional information into the sequence embeddings.

    Since the Transformer attention mechanism is permutation equivariant, it requires 
    positional encodings to distinguish token order. This uses
    trigonometric functions of varying frequencies to generate those encodings.

    Args:
        d_model (int): The embedding dimension of the model.
        max_length (int): The maximum expected sequence length to pre-compute.
    """

    def __init__(self, d_model : int, max_length : int, dropout: float = 0.1):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be an even number"


        # Regularization applied directly to the sum of embeddings and PE
        self.dropout = nn.Dropout(dropout)

        # Positional encoding matrix, initialized to 0,'s
        pe = torch.zeros(max_length, d_model)

        # max_lengthx1 column vector for all possible positions
        positions = torch.arange(0, max_length).float().unsqueeze(1)

        even_dimensions = torch.arange(0, d_model, 2).float() 


        frequ_i = torch.exp(even_dimensions * -(math.log(10000) / d_model))

        # Filling out the positional encoding matrix using broadcasting
        pe[:, 0::2] = torch.sin(positions * frequ_i)
        pe[:, 1::2] = torch.cos(positions * frequ_i)

        self.register_buffer('pe', pe)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
    
        """
        Adds the pre-computed positional encoding to the embedded sequence x.

        Args:
            x (torch.Tensor): The embedded sequence tensor.
                              Expected shape: (batch_size, sequence_length, d_model).

        Returns:
            torch.Tensor: The sequence tensor with added positional encodings.
        """


        seq_len = x.size(1)
        
        # Simple length check
        if seq_len > self.pe.size(0):
            raise RuntimeError(
                f"Input sequence length ({seq_len}) exceeds the pre-computed "
                f"PositionalEncoding maximum length ({self.pe.size(0)})."
            )
        

        x = x + self.pe[:seq_len, :]
        return self.dropout(x)


