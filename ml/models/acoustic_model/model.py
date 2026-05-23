import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional

from .text_encoder import TextEncoder
from .variance_adapter import VarianceAdapter
from .mel_decoder import MelDecoder, PostNet


class AcousticModel(nn.Module):
    """
    The complete non-autoregressive FastSpeech-style acoustic model.
    """

    def __init__(self, vocab_size: int, d_model: int = 384, num_mels: int = 80):
        super().__init__()

        self.encoder = TextEncoder(vocab_size=vocab_size, d_model=d_model)
        self.variance_adapter = VarianceAdapter(d_model=d_model)
        self.decoder = MelDecoder(d_model=d_model, num_mels=num_mels)
        self.postnet = PostNet(num_mels=num_mels)

    def forward(
        self,
        text_tokens: torch.Tensor,
        src_mask: torch.Tensor,
        mel_mask: Optional[torch.Tensor] = None,
        target_durations: Optional[torch.Tensor] = None,
        target_pitch: Optional[torch.Tensor] = None,
        target_energy: Optional[torch.Tensor] = None,
        speed_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
        mdn_temperature: float = 1.0,
    ):
        # 1. Expand 2D masks to 4D for multi-head attention broadcasting.
        # Explicitly expand the query dimension (dim=2) to avoid torch.compile / Triton broadcasting bugs.
        src_mask_4d = src_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, src_mask.size(1), -1) if (src_mask is not None and src_mask.dim() == 2) else src_mask
        mel_mask_4d = mel_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, mel_mask.size(1), -1) if (mel_mask is not None and mel_mask.dim() == 2) else mel_mask

        # 2. Encode text
        encoded_text = self.encoder(text_tokens, src_mask_4d)

        # 3. Variance Adaptation
        regulated_text, p_durations, p_pitch, p_energy = self.variance_adapter(
            encoded_text, src_mask, target_durations, target_pitch, target_energy,
            speed_control, pitch_control, energy_control, mdn_temperature
        )

        # Align regulated_text temporal length with ground-truth mel_mask length.
        # F.pad format for 3D tensors: (pad_last_dim_left, pad_last_dim_right, pad_second_last_left, pad_second_last_right)
        if mel_mask is not None:
            max_mel_len = mel_mask.shape[-1]
            reg_len = regulated_text.shape[1]

            if reg_len < max_mel_len:
                # Pad the time dimension (dim=1) of regulated_text with zeros
                regulated_text = F.pad(regulated_text, (0, 0, 0, max_mel_len - reg_len))
            elif reg_len > max_mel_len:
                # Truncate regulated_text to match
                regulated_text = regulated_text[:, :max_mel_len, :]

        # 4. Decode to a coarse mel, then refine it with the post-net residual.
        mel_coarse = self.decoder(regulated_text, mel_mask_4d)
        mel_refined = mel_coarse + self.postnet(mel_coarse)

        # mel_refined is the final output and comes first, so existing callers
        # (`mel, *_ = model(...)`) automatically pick up the refined mel.
        # mel_coarse is returned so the trainer can supervise both.
        return mel_refined, mel_coarse, p_durations, p_pitch, p_energy
