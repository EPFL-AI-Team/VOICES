import torch
import torch.nn as nn

from .text_encoder import TextEncoder
from .variance_adapter import VarianceAdapter
from .mel_decoder import MelDecoder


class AcousticModel(nn.Module):
    """
    The complete non-autoregressive FastSpeech-style acoustic model.
    """

    def __init__(self, vocab_size: int, d_model: int = 256, num_mels: int = 80):
        super().__init__()

        self.encoder = TextEncoder(vocab_size=vocab_size, d_model=d_model)
        self.variance_adapter = VarianceAdapter(d_model=d_model)
        self.decoder = MelDecoder(d_model=d_model, num_mels=num_mels)

    def forward(
        self,
        text_tokens: torch.Tensor,
        src_mask: torch.Tensor,
        mel_mask: torch.Tensor = None,
        target_durations: torch.Tensor = None,
        target_pitch: torch.Tensor = None,
        target_energy: torch.Tensor = None,
    ):
        """
        Executes the full text-to-spectrogram forward pass.
        """
        # Expand 2D masks (B, T) to 4D (B, 1, 1, T) for attention broadcasting
        if src_mask is not None and src_mask.dim() == 2:
            src_mask = src_mask.unsqueeze(1).unsqueeze(1)
        if mel_mask is not None and mel_mask.dim() == 2:
            mel_mask = mel_mask.unsqueeze(1).unsqueeze(1)

        # 1. Encode text integers into hidden states
        encoded_text = self.encoder(text_tokens, src_mask)

        # 2. Predict variances, inject embeddings, and expand to frame-length
        regulated_text, p_durations, p_pitch, p_energy = self.variance_adapter(
            encoded_text, src_mask, target_durations, target_pitch, target_energy
        )

        # 3. Decode the expanded states into acoustic features
        mel_predictions = self.decoder(regulated_text, mel_mask)

        return mel_predictions, p_durations, p_pitch, p_energy
