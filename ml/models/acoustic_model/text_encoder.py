import math
import torch
import torch.nn as nn
from typing import Optional

from ..G2Ptransformer.blocks import EncoderLayer
from ..G2Ptransformer.embeddings import PositionalEncoding


class TextEncoder(nn.Module):
    """
    Converts discrete phoneme tokens into rich, contextualized continuous vectors.

    Args:
        vocab_size (int): The total number of unique phonemes (sounds) your dictionary knows about.
        d_model (int): The "resolution" or vector size for each phoneme (default: 256).
        num_heads (int): The number of "perspectives" the attention mechanism uses (default: 4).
        num_layers (int): How many Transformer blocks to stack on top of each other (default: 4).
        d_ff (int): The expansion size inside the Feed-Forward network (default: 1024).
        max_seq_length (int): The absolute maximum number of phonemes allowed in a single batch (default: 1000).
        dropout (float): The percentage of network connections to randomly turn off during training to prevent memorization (default: 0.1).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        num_heads: int = 2,
        num_layers: int = 6,
        d_ff: int = 1536,
        max_seq_length: int = 1000,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        # Pre-LN stacks need a final norm: the last layer's output is the raw
        # residual stream, never normalized. Without this, downstream modules
        # (variance adapter, mel decoder) get high-magnitude unnormalized features.
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Raw phoneme tokens. Shape: (batch_size, sequence_length)
            src_mask: Boolean mask to ignore padding.

        Returns:
            Contextualized text vectors. Shape: (batch_size, sequence_length, d_model)
        """
        # Embed and scale
        x = self.embedding(x) * math.sqrt(self.d_model)

        # Add positional information
        x = self.pe(x)

        # Pass the sequence through the attention layers
        for layer in self.layers:
            x = layer(x, src_mask)
        x = self.final_norm(x)

        return x
