import torch
import torchaudio.transforms as T
import pyworld as pw
import numpy as np
import matplotlib.pyplot as plt


class AudioPreprocessor:
    """
    Extracts mel-spectrograms, pitch (F0), and energy features from raw waveforms.
    Does NOT trim silence — MFA alignments are computed against the un-trimmed
        waveform, so trimming here would desync the durations.
    """

    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        pre_emphasis: float = 0.97,
        stats: dict | None = None,
    ):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.pre_emphasis = pre_emphasis

        if stats is not None:
            self.mel_mean = stats["mel_mean"]
            self.mel_std = stats["mel_std"]
            self.pitch_mean = stats["pitch_mean"]
            self.pitch_std = stats["pitch_std"]
            self.energy_mean = stats["energy_mean"]
            self.energy_std = stats["energy_std"]
        else:
            self.mel_mean = self.mel_std = None
            self.pitch_mean = self.pitch_std = None
            self.energy_mean = self.energy_std = None

        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=True,
        )
        self.amplitude_to_db = T.AmplitudeToDB(top_db=80.0)

        self.spectrogram = T.Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            power=2.0,
            center=True,
        )

    def process(self, waveform: torch.Tensor) -> dict:
        """
        Processes a raw audio waveform into aligned acoustic features.

        Args:
            waveform (torch.Tensor): Raw audio tensor of shape (1, T).

        Returns:
            dict: Contains 'mel' (n_mels, frames), 'energy' (frames,), and 'pitch' (frames,).
        """
        # Apply pre-emphasis filter to amplify high frequencies
        waveform_preemph = torch.cat(
            [waveform[:, :1], waveform[:, 1:] - self.pre_emphasis * waveform[:, :-1]],
            dim=1,
        )

        # Mel-spectrogram generation
        mel_spec = self.amplitude_to_db(self.mel_spectrogram(waveform_preemph))
        mel_spec = mel_spec.squeeze(0)
        if self.mel_mean is not None:
            mel_spec = (mel_spec - self.mel_mean) / (self.mel_std + 1e-8)
        num_frames = mel_spec.size(1)

        # Energy computation
        spec = self.spectrogram(waveform_preemph).squeeze(0)
        energy = torch.sqrt(spec.sum(dim=0))

        # Pitch is extracted from the raw waveform; pre-emphasis distorts low-frequency content.
        wav_np = np.ascontiguousarray(
            waveform.squeeze(0).cpu().numpy().astype(np.float64)
        )
        frame_period_ms = (self.hop_length / self.sample_rate) * 1000.0

        _f0, time_axis = pw.dio(wav_np, self.sample_rate, frame_period=frame_period_ms)
        f0 = pw.stonemask(wav_np, _f0, time_axis, self.sample_rate)
        pitch = torch.from_numpy(f0).float()

        # 4. Strict frame synchronization
        pitch = self._enforce_length(pitch, num_frames)
        energy = self._enforce_length(energy, num_frames)

        if self.pitch_mean is not None:
            pitch = (pitch - self.pitch_mean) / (self.pitch_std + 1e-8)
            energy = (energy - self.energy_mean) / (self.energy_std + 1e-8)

        return {"mel": mel_spec, "energy": energy, "pitch": pitch}

    def _enforce_length(self, tensor: torch.Tensor, target_length: int) -> torch.Tensor:
        """
        Forces 1D tensors to match the target frame length.
        External libraries like PyWorld often output +/- 1 frame due to boundary rounding.
        """
        current_length = tensor.size(0)
        if current_length == target_length:
            return tensor
        elif current_length > target_length:
            return tensor[:target_length]
        else:
            padding = torch.zeros(
                target_length - current_length, dtype=tensor.dtype, device=tensor.device
            )
            return torch.cat([tensor, padding])

    # Plotting functions (readapted from https://docs.pytorch.org/audio/stable/tutorials/audio_feature_extractions_tutorial.html)
    def plot_waveform(self, waveform, title=None, ax=None):
        waveform = waveform.numpy()

        num_channels, num_frames = waveform.shape
        time_axis = torch.arange(0, num_frames) / self.sample_rate

        if ax is None:
            _, axes = plt.subplots(num_channels, 1, squeeze=False)
            axes = [axes] if num_channels == 1 else axes
        else:
            axes = [ax] if num_channels == 1 else ax

        for i, ax in enumerate(axes):
            ax.plot(time_axis, waveform[i], linewidth=1)
            ax.grid(True)
            ax.set_xlim([0, time_axis[-1]])

        if title is not None:
            axes[0].set_title(title)

    def plot_spectrogram(self, specgram, title=None, ylabel="freq_bin", ax=None):
        if ax is None:
            _, ax = plt.subplots(1, 1)
        if title is not None:
            ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.imshow(
            specgram.squeeze(0), origin="lower", aspect="auto", interpolation="nearest"
        )
