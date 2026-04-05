
import math
import torch
import torch.nn as nn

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


