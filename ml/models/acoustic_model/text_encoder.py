import math
import torch
import torch.nn as nn
from typing import Optional

from ..G2Ptransformer.blocks import EncoderLayer
from ..G2Ptransformer.embeddings import PositionalEncoding


class TextEncoder(nn.Module):
    """Phoneme tokens to contextualized vectors."""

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
        # Pre-LN stacks need this final norm; the last layer emits the raw
        # residual stream, which would reach the decoder unnormalized.
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """(B, T) tokens -> (B, T, d_model)."""
        x = self.embedding(x) * math.sqrt(self.d_model)

        x = self.pe(x)

        for layer in self.layers:
            x = layer(x, src_mask)
        x = self.final_norm(x)

        return x
