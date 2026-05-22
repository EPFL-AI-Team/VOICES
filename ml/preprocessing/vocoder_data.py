"""
Dataset for HiFi-GAN vocoder training. Wraps any BaseTTSDataLoader (or list
thereof via ConcatDataset) and yields (mel, audio_segment) pairs with random
fixed-length audio crops.

Mel-spectrograms are computed from the cropped audio (not pre-computed and sliced)
so the audio and mel are guaranteed aligned.
"""

import random
import torch
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset


PRE_EMPHASIS = 0.97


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
        split: str = "train",
    ):
        self.audio_dataset = audio_dataset
        self.segment_size = segment_size
        self.hop_length = hop_length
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

        # Apply the same pre-emphasis filter used by AudioPreprocessor.
        # The acoustic model predicts mels in the pre-emphasized domain, so the
        # vocoder must also learn to invert pre-emphasized mels → raw audio.
        # Target audio stays raw (waveform) so the vocoder reconstructs natural sound.
        waveform_preemph = torch.cat(
            [waveform[:, :1], waveform[:, 1:] - PRE_EMPHASIS * waveform[:, :-1]],
            dim=1,
        )
        mel = self.amplitude_to_db(self.mel_spectrogram(waveform_preemph)).squeeze(0)
        audio = waveform.squeeze(0)
        return mel, audio


def vocoder_collate_fn(batch):
    mels = torch.stack([m for m, _ in batch], dim=0)
    audios = torch.stack([a for _, a in batch], dim=0)
    return mels, audios
