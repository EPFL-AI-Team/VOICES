import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class VariancePredictor(nn.Module):
    """Conv1D predictor mapping phoneme hiddens to Gaussian mixture params."""

    def __init__(
        self,
        d_model: int,
        filter_size: Optional[int] = None,
        kernel_size: int = 3,
        dropout: float = 0.2,
        num_mixtures: int = 5,
    ):
        super().__init__()

        if filter_size is None:
            filter_size = d_model

        padding = (kernel_size - 1) // 2

        self.conv1 = nn.Conv1d(d_model, filter_size, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(filter_size, filter_size, kernel_size, padding=padding)

        self.layer_norm1 = nn.LayerNorm(filter_size)
        self.layer_norm2 = nn.LayerNorm(filter_size)
        self.dropout = nn.Dropout(dropout)
        
        self.num_mixtures = num_mixtures
        self.linear_layer = nn.Linear(filter_size, num_mixtures * 3)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """MDN params, (B, T, num_mixtures * 3). Mask accepts (B, T) or (B, 1, 1, T)."""
        x = x.transpose(1, 2)

        x = self.dropout(
            self.layer_norm1(F.relu(self.conv1(x)).transpose(1, 2)).transpose(1, 2)
        )
        x = self.dropout(
            self.layer_norm2(F.relu(self.conv2(x)).transpose(1, 2)).transpose(1, 2)
        )

        x = x.transpose(1, 2)
        out = self.linear_layer(x)

        if mask is not None:
            if mask.dim() == 4:
                mask = mask.squeeze(1).squeeze(1)
            out = out.masked_fill(~mask.unsqueeze(-1), 0.0)

        return out


class VarianceAdapter(nn.Module):
    """Predicts duration, pitch and energy, then length-regulates to frame rate."""

    def __init__(self, d_model: int = 256):
        super().__init__()

        self.duration_predictor = VariancePredictor(d_model)
        self.pitch_predictor = VariancePredictor(d_model)
        self.energy_predictor = VariancePredictor(d_model)

        self.pitch_projection = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=9, padding=4),
            nn.Dropout(0.2)
        )
        self.energy_projection = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=9, padding=4),
            nn.Dropout(0.2)
        )

    def length_regulate(self, x: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        """Expand phoneme hiddens by their integer durations."""
        expanded_sequences = []
        for i in range(x.size(0)):
            expanded_seq = torch.repeat_interleave(x[i], durations[i], dim=0)
            expanded_sequences.append(expanded_seq)

        return nn.utils.rnn.pad_sequence(expanded_sequences, batch_first=True)
        
    def _sample_from_mdn(self, mdn_out: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        num_mixtures = mdn_out.size(-1) // 3
        
        if temperature <= 0.0:
            pi_logits = mdn_out[..., :num_mixtures]
            mu = mdn_out[..., num_mixtures:2*num_mixtures]
            mix_idx = torch.argmax(pi_logits, dim=-1).unsqueeze(-1)
            sampled_mu = torch.gather(mu, -1, mix_idx).squeeze(-1)
            return sampled_mu

        pi_logits = mdn_out[..., :num_mixtures] / temperature
        mu = mdn_out[..., num_mixtures:2*num_mixtures]
        log_sigma = mdn_out[..., 2*num_mixtures:]
        sigma = torch.exp(log_sigma) * temperature
        
        pi_dist = torch.distributions.Categorical(logits=pi_logits)
        mix_idx = pi_dist.sample().unsqueeze(-1)
        
        sampled_mu = torch.gather(mu, -1, mix_idx).squeeze(-1)
        sampled_sigma = torch.gather(sigma, -1, mix_idx).squeeze(-1)
        
        normal = torch.distributions.Normal(sampled_mu, sampled_sigma)
        return normal.sample()

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        target_durations: Optional[torch.Tensor] = None,
        target_pitch: Optional[torch.Tensor] = None,
        target_energy: Optional[torch.Tensor] = None,
        speed_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
        mdn_temperature: float = 1.0,
    ):
        """Teacher-forced when targets are given. Returns frame hiddens plus the three MDN params."""
        predicted_durations = self.duration_predictor(x, src_mask)
        predicted_pitch = self.pitch_predictor(x, src_mask)
        predicted_energy = self.energy_predictor(x, src_mask)

        # Teacher forcing when targets are supplied.
        if target_durations is not None:
            use_durations = target_durations
        else:
            # log-duration -> integer frame counts
            sampled_dur = self._sample_from_mdn(predicted_durations, temperature=mdn_temperature)
            use_durations = torch.clamp(
                torch.round((torch.exp(sampled_dur) - 1) / speed_control).long(),
                min=0,
            )
            
        use_pitch = target_pitch if target_pitch is not None else (self._sample_from_mdn(predicted_pitch, temperature=mdn_temperature) * pitch_control)
        use_energy = target_energy if target_energy is not None else (self._sample_from_mdn(predicted_energy, temperature=mdn_temperature) * energy_control)

        # Zero padded durations, else pads expand into the mel sequence.
        if src_mask is not None:
            pad_mask_2d = src_mask
            if pad_mask_2d.dim() == 4:
                pad_mask_2d = pad_mask_2d.squeeze(1).squeeze(1)
            use_durations = use_durations.masked_fill(~pad_mask_2d, 0)

        # Project prosody with a 1D conv.
        pitch_embeddings = self.pitch_projection(use_pitch.unsqueeze(1)).transpose(1, 2)
        energy_embeddings = self.energy_projection(use_energy.unsqueeze(1)).transpose(1, 2)
        x = x + pitch_embeddings + energy_embeddings

        regulated_x = self.length_regulate(x, use_durations)

        return regulated_x, predicted_durations, predicted_pitch, predicted_energy

