import torch
import soundfile as sf
import torchaudio.transforms as T
from test_acoustic_gl import test_gl
import numpy as np

# 1. Load audio with soundfile
audio_np, sr = sf.read('test.wav')
waveform = torch.from_numpy(audio_np).unsqueeze(0).float()
if waveform.dim() == 3:
    waveform = waveform.mean(dim=2)

# 2. Extract Mel (just like training)
pre_emphasis = 0.97
waveform_preemph = torch.cat(
    [waveform[:, :1], waveform[:, 1:] - pre_emphasis * waveform[:, :-1]],
    dim=1,
)

mel_spectrogram = T.MelSpectrogram(
    sample_rate=22050,
    n_mels=80,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    center=True,
)
amplitude_to_db = T.AmplitudeToDB(top_db=80.0)

mel = amplitude_to_db(mel_spectrogram(waveform_preemph)).squeeze(0)
torch.save(mel, 'test_gt_mel.pt')

# 3. Run Griffin-Lim on the Ground Truth Mel
test_gl('test_gt_mel.pt')
