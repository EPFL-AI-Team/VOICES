import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding added to token embeddings."""

    def __init__(self, d_model: int, max_length: int, dropout: float = 0.1):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}")

        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_length, d_model)

        positions = torch.arange(0, max_length).float().unsqueeze(1)

        even_dimensions = torch.arange(0, d_model, 2).float()

        frequ_i = torch.exp(even_dimensions * -(math.log(10000) / d_model))

        pe[:, 0::2] = torch.sin(positions * frequ_i)
        pe[:, 1::2] = torch.cos(positions * frequ_i)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to x (B, T, d_model)."""

        seq_len = x.size(1)

        if seq_len > self.pe.size(0):
            raise RuntimeError(
                f"Input sequence length ({seq_len}) exceeds the pre-computed "
                f"PositionalEncoding maximum length ({self.pe.size(0)})."
            )

        x = x + self.pe[:seq_len, :]
        return self.dropout(x)
