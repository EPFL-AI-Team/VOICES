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
        # Expand 2D masks to 4D for attention broadcasting.
        # Query dim expanded explicitly to dodge a torch.compile broadcasting bug.
        src_mask_4d = src_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, src_mask.size(1), -1) if (src_mask is not None and src_mask.dim() == 2) else src_mask
        mel_mask_4d = mel_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, mel_mask.size(1), -1) if (mel_mask is not None and mel_mask.dim() == 2) else mel_mask

        encoded_text = self.encoder(text_tokens, src_mask_4d)

        regulated_text, p_durations, p_pitch, p_energy = self.variance_adapter(
            encoded_text, src_mask, target_durations, target_pitch, target_energy,
            speed_control, pitch_control, energy_control, mdn_temperature
        )

        # Match regulated_text length to mel_mask.
        if mel_mask is not None:
            max_mel_len = mel_mask.shape[-1]
            reg_len = regulated_text.shape[1]

            if reg_len < max_mel_len:
                regulated_text = F.pad(regulated_text, (0, 0, 0, max_mel_len - reg_len))
            elif reg_len > max_mel_len:
                regulated_text = regulated_text[:, :max_mel_len, :]

        # Coarse mel, then post-net residual refinement.
        mel_coarse = self.decoder(regulated_text, mel_mask_4d)
        mel_refined = mel_coarse + self.postnet(mel_coarse)

        # Refined mel first so `mel, *_ = model(...)` picks it up; coarse is
        # returned for the trainer to supervise too.
        return mel_refined, mel_coarse, p_durations, p_pitch, p_energy
