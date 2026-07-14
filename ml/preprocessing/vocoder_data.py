"""
Dataset for HiFi-GAN vocoder training. Wraps any BaseTTSDataLoader (or list
thereof via ConcatDataset) and yields (mel, audio_segment) pairs with random
fixed-length audio crops.

Mel-spectrograms are computed from the cropped audio (not pre-computed and sliced)
so the audio and mel are guaranteed aligned.

The input mel is computed from the *pre-emphasized* waveform — AudioPreprocessor
(ml/preprocessing/audio_preprocessor.py) pre-emphasizes before its mel transform,
so the acoustic model predicts mels in that domain. The *target* audio stays raw
and natural, so the vocoder learns mel(pre-emphasized) -> raw natural waveform.
"""

import random
import torch
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset


def apply_preemphasis(waveform: torch.Tensor, coeff: float = 0.97) -> torch.Tensor:
    """Pre-emphasis high-pass filter: y[n] = x[n] - coeff * x[n-1].

    Mirrors the formula in AudioPreprocessor (audio_preprocessor.py:70-73) exactly,
    keeping the first sample as-is. Works on any tensor of shape (..., T).
    """
    if coeff == 0.0:
        return waveform
    return torch.cat(
        [waveform[..., :1], waveform[..., 1:] - coeff * waveform[..., :-1]],
        dim=-1,
    )


class VocoderDataset(Dataset):
    def __init__(
        self,
        audio_dataset,
        segment_size: int = 8192,
        sample_rate: int = 22050,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        pre_emphasis: float = 0.97,
        split: str = "train",
    ):
        self.audio_dataset = audio_dataset
        self.segment_size = segment_size
        self.hop_length = hop_length
        self.pre_emphasis = pre_emphasis
        self.split = split

        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=True,
        )
        self.amplitude_to_db = T.AmplitudeToDB(top_db=80.0)

    def __len__(self):
        return len(self.audio_dataset)

    def __getitem__(self, idx):
        sample = self.audio_dataset[idx]
        waveform = sample["waveform"]  # (1, T)

        if self.split == "train":
            if waveform.size(1) >= self.segment_size:
                start = random.randint(0, waveform.size(1) - self.segment_size)
                waveform = waveform[:, start : start + self.segment_size]
            else:
                waveform = F.pad(waveform, (0, self.segment_size - waveform.size(1)))

        # Input mel: pre-emphasized domain (matches the acoustic model's mels).
        # Target audio: raw, natural waveform (what we want the vocoder to emit).
        waveform_for_mel = apply_preemphasis(waveform, self.pre_emphasis)
        mel = self.amplitude_to_db(self.mel_spectrogram(waveform_for_mel)).squeeze(0)
        audio = waveform.squeeze(0)
        return mel, audio


def vocoder_collate_fn(batch):
    mels = torch.stack([m for m, _ in batch], dim=0)
    audios = torch.stack([a for _, a in batch], dim=0)
    return mels, audios
