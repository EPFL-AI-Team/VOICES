import torch
import torch.nn as nn

from ..G2Ptransformer.blocks import EncoderLayer

class MelDecoder(nn.Module):
    """
    Translates length-regulated hidden states into mel-spectrogram frames.
    """
    def __init__(self, d_model: int = 256, num_heads: int = 4, num_layers: int = 4, d_ff: int = 1024, dropout: float = 0.1, num_mels: int = 80):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.linear_projection = nn.Linear(d_model, num_mels)

    def forward(self, x: torch.Tensor, mel_mask: torch.Tensor = None) -> torch.Tensor:
        """
        x shape: (batch_size, max_frame_length, d_model)
        mel_mask shape: (batch_size, max_frame_length)
        """
        for layer in self.layers:
            x = layer(x, mel_mask)