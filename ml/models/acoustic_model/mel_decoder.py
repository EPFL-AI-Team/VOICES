import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..G2Ptransformer.blocks import EncoderLayer
from ..G2Ptransformer.embeddings import PositionalEncoding


class MelDecoder(nn.Module):
    """
    Translates length-regulated hidden states into mel-spectrogram frames.
    """

    def __init__(
        self,
        d_model: int = 384,
        num_heads: int = 2,
        num_layers: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.2,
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


class PostNet(nn.Module):
    """Tacotron-2-style 5-layer convolutional post-net.

    A non-autoregressive decoder trained on L1 alone produces over-smoothed
    mels — the blurry spectrograms behind the metallic vocoder output. The
    post-net predicts a *residual* added back to the coarse mel, sharpening
    formants and harmonic detail. Both the coarse and the refined mel are
    supervised during training.
    """

    def __init__(
        self,
        num_mels: int = 80,
        channels: int = 512,
        kernel_size: int = 5,
        num_layers: int = 5,
        dropout: float = 0.5,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.dropout = dropout
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = num_mels if i == 0 else channels
            out_ch = num_mels if i == num_layers - 1 else channels
            self.convs.append(
                nn.Sequential(
                    nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding),
                    nn.BatchNorm1d(out_ch),
                )
            )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: (batch, time, num_mels) -> residual of the same shape."""
        x = mel.transpose(1, 2)  # (B, num_mels, T) for Conv1d
        last = len(self.convs) - 1
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i != last:
                x = torch.tanh(x)
            x = F.dropout(x, self.dropout, self.training)
        return x.transpose(1, 2)  # back to (B, T, num_mels)
