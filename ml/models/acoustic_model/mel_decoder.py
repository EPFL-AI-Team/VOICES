import torch
import torch.nn as nn
from typing import Optional

from ..G2Ptransformer.blocks import EncoderLayer
from ..G2Ptransformer.embeddings import PositionalEncoding


class MelDecoder(nn.Module):
    """
    Translates length-regulated hidden states into mel-spectrogram frames.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        num_mels: int = 80,
        max_seq_length: int = 4000,
    ):
        super().__init__()

        self.pe = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.linear_projection = nn.Linear(d_model, num_mels)

    def forward(
        self, x: torch.Tensor, mel_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        x shape: (batch_size, max_frame_length, d_model)
        mel_mask: True = valid, False = padding.
          Shape broadcastable to attention - (batch_size, num_heads, T, T)
        """
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, mel_mask)
        x = self.final_norm(x)
        return self.linear_projection(x)
