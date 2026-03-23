import torch
import torchaudio
import torchaudio.transforms as T
import librosa.effects as effects
import matplotlib.pyplot as plt

class AudioPreprocessor:
    def __init__(self, 
                 sample_rate, 
                 n_mels=80, 
                 n_fft=1024, 
                 hop_length=256, 
                 win_length=1024, 
                 pre_emphasis=0.97):
        self.sample_rate = sample_rate
        self.pre_emphasis = pre_emphasis
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length
        )
        self.amplitude_to_db = T.AmplitudeToDB(top_db=80.0)

    def load(self, file_path):
        waveform, file_sr = torchaudio.load(file_path)

        # Stereo -> mono conversion
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resampling in case of different sample rates
        if file_sr != self.sample_rate:
            waveform = T.Resample(file_sr, self.sample_rate)(waveform)

        return waveform

    def process(self, waveform):
        # Trimming beginning and end silences
        trimmed, _ = effects.trim(waveform.numpy()[0])
        waveform = torch.from_numpy(trimmed).unsqueeze(0)

        # Amplitude normalization
        waveform = waveform / (waveform.abs().max() + 1e-8)

        # Pre-emphasis (high-pass filter)
        waveform = torch.cat([waveform[:, :1], waveform[:, 1:] - self.pre_emphasis * waveform[:, :-1]], dim=1)

        # Log-mel-spectrogram generation and normalization
        mel_spec = self.amplitude_to_db(self.mel_spectrogram(waveform))
        mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)

        return mel_spec

    # Plotting functions (readapted from https://docs.pytorch.org/audio/stable/tutorials/audio_feature_extractions_tutorial.html)
    def plot_waveform(self, waveform, sample_rate, title=None, ax=None):
        waveform = waveform.numpy()

        num_channels, num_frames = waveform.shape
        time_axis = torch.arange(0, num_frames) / sample_rate

        if ax is None:
            _, axes = plt.subplots(num_channels, 1)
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
        ax.imshow(specgram.squeeze(0), origin="lower", aspect="auto", interpolation="nearest")