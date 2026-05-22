import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class VariancePredictor(nn.Module):
    """
    Predicts prosodic variance features (duration, pitch, or energy) from phoneme hidden states.

    This module utilizes a 1D Convolutional network architecture to model the local contextual
    dependencies of the phoneme sequence, projecting the hidden states to a scalar variance sequence.

    Args:
        d_model (int): The hidden dimension of the input sequence.
        filter_size (int): The number of channels in the convolutional layers.
        kernel_size (int): The size of the convolutional kernel.
        dropout (float): The dropout probability for regularization.
    """

    def __init__(
        self,
        d_model: int,
        filter_size: Optional[int] = None,
        kernel_size: int = 3,
        dropout: float = 0.2,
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

        self.linear_layer = nn.Linear(filter_size, 1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Executes the forward pass of the variance predictor.

        Args:
            x (torch.Tensor): Phoneme hidden states. Shape: (batch_size, seq_length, d_model).
            mask (torch.Tensor, optional): Boolean mask. True = valid, False = padding.
                               Accepts shape (batch_size, seq_length) or the
                               4D attention-mask shape (batch_size, 1, 1, seq_length).

        Returns:
            torch.Tensor: Predicted scalar variance sequence. Shape: (batch_size, seq_length).
        """
        x = x.transpose(1, 2)

        x = self.dropout(
            self.layer_norm1(F.relu(self.conv1(x)).transpose(1, 2)).transpose(1, 2)
        )
        x = self.dropout(
            self.layer_norm2(F.relu(self.conv2(x)).transpose(1, 2)).transpose(1, 2)
        )

        x = x.transpose(1, 2)
        out = self.linear_layer(x).squeeze(-1)

        if mask is not None:
            # Accept both 2D (B, T) and 4D (B, 1, 1, T) shapes
            if mask.dim() == 4:
                mask = mask.squeeze(1).squeeze(1)
            out = out.masked_fill(~mask, 0.0)

        return out


class VarianceAdapter(nn.Module):
    """
    Bridges the temporal resolution gap between phoneme-level and frame-level representations.

    This module predicts pitch, energy, and duration. It injects pitch and energy embeddings
    into the phoneme hidden states, and subsequently utilizes a Length Regulator to expand
    the temporal dimension of the hidden states to match the target acoustic frames.

    Args:
        d_model (int): The hidden dimension of the input sequence.
    """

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
        """
        Expands the phoneme hidden states according to the provided temporal durations.

        Args:
            x (torch.Tensor): Phoneme hidden states. Shape: (batch_size, seq_length, d_model).
            durations (torch.Tensor): Integer durations per phoneme. Shape: (batch_size, seq_length).

        Returns:
            torch.Tensor: Frame-level hidden states. Shape: (batch_size, max_frame_length, d_model).
        """
        expanded_sequences = []
        for i in range(x.size(0)):
            expanded_seq = torch.repeat_interleave(x[i], durations[i], dim=0)
            expanded_sequences.append(expanded_seq)

        return nn.utils.rnn.pad_sequence(expanded_sequences, batch_first=True)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        target_durations: Optional[torch.Tensor] = None,
        target_pitch: Optional[torch.Tensor] = None,
        target_energy: Optional[torch.Tensor] = None,
    ):
        """
        Executes the forward pass, applying teacher forcing if target distributions are provided.

        Args:
            x (torch.Tensor): Phoneme hidden states from the text encoder. Shape: (batch_size, seq_length, d_model).
            src_mask (torch.Tensor, optional): Boolean padding mask for the text sequence.
            target_durations (torch.Tensor, optional): Ground-truth durations (used for teacher forcing).
            target_pitch (torch.Tensor, optional): Ground-truth pitch values, typically z-scored.
            target_energy (torch.Tensor, optional): Ground-truth energy values, typically z-scored.

        Returns:
            tuple:
                - torch.Tensor: Frame-level hidden states. Shape: (batch_size, frame_length, d_model).
                - torch.Tensor: Predicted durations (log scale).
                - torch.Tensor: Predicted pitch.
                - torch.Tensor: Predicted energy.
        """
        predicted_durations = self.duration_predictor(x, src_mask)
        predicted_pitch = self.pitch_predictor(x, src_mask)
        predicted_energy = self.energy_predictor(x, src_mask)

        # Teacher forcing logic: utilize ground-truth targets during training if provided
        if target_durations is not None:
            use_durations = target_durations
        else:
            # log-duration -> integer frame counts
            use_durations = torch.clamp(
                torch.round(torch.exp(predicted_durations) - 1).long(),
                min=0,
            )
        use_pitch = target_pitch if target_pitch is not None else predicted_pitch
        use_energy = target_energy if target_energy is not None else predicted_energy

        # Zero out durations at padded positions so they don't get expanded into the frame sequence.
        if src_mask is not None:
            pad_mask_2d = src_mask
            if pad_mask_2d.dim() == 4:
                pad_mask_2d = pad_mask_2d.squeeze(1).squeeze(1)
            use_durations = use_durations.masked_fill(~pad_mask_2d, 0)

        # Inject prosodic embeddings using 1D Conv (B, 1, T) -> (B, d_model, T) -> (B, T, d_model)
        pitch_embeddings = self.pitch_projection(use_pitch.unsqueeze(1)).transpose(1, 2)
        energy_embeddings = self.energy_projection(use_energy.unsqueeze(1)).transpose(1, 2)
        x = x + pitch_embeddings + energy_embeddings

        # Expand temporal dimension
        regulated_x = self.length_regulate(x, use_durations)

        return regulated_x, predicted_durations, predicted_pitch, predicted_energy
