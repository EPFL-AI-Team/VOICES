"""
Owns the singleton TTSPipeline and produces the JSON-ready payload the
frontend expects. Response shape (sample_rate, duration_s, audio_b64, mel,
mel_min, mel_max, waveform_peaks)
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from ml.pipeline import PipelineConfig, PipelineError, TTSPipeline

from ..config import settings

logger = logging.getLogger(__name__)

# Hard caps on payload size
MAX_MEL_FRAMES = 2000  # ~23s of audio at NeMo's frame rate
WAVEFORM_DOWNSAMPLE = 256  # one peak per ~256 samples


_pipeline: Optional[TTSPipeline] = None


def get_pipeline() -> TTSPipeline:
    global _pipeline
    if _pipeline is None:
        cfg = PipelineConfig(
            g2p_checkpoint=settings.G2P_CHECKPOINT,
            acoustic_backend=settings.ACOUSTIC_BACKEND,
            vocoder_backend=settings.VOCODER_BACKEND,
            acoustic_checkpoint=settings.ACOUSTIC_CHECKPOINT,
            vocoder_checkpoint=settings.VOCODER_CHECKPOINT,
            device=settings.DEVICE,
            sample_rate=settings.SAMPLE_RATE,
            strict_our_g2p=settings.STRICT_OUR_G2P,
        )
        _pipeline = TTSPipeline(cfg)
    return _pipeline


def synthesize_response(text: str) -> dict:
    """Run the pipeline and pack the result into the frontend's response shape."""
    pipeline = get_pipeline()
    out = pipeline.synthesize(text)

    waveform = out["audio"].clamp(-1.0, 1.0)
    sample_rate = out["sample_rate"]
    duration_s = float(waveform.shape[0] / sample_rate)

    # Encode WAV in memory. soundfile writes to a BytesIO directly;
    # torchaudio 2.10's TorchCodec encoder cannot target an in-memory buffer.
    buf = io.BytesIO()
    sf.write(buf, waveform.numpy(), sample_rate, format="WAV", subtype="PCM_16")
    audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Downsample mel if very long, then JSON-serialize.
    mel = out["mel"].numpy()  # (n_mels, T_frames)
    if mel.shape[1] > MAX_MEL_FRAMES:
        stride = max(1, mel.shape[1] // MAX_MEL_FRAMES)
        mel = mel[:, ::stride]
    mel_min = float(mel.min())
    mel_max = float(mel.max())

    peaks = _downsample_peaks(waveform.numpy(), WAVEFORM_DOWNSAMPLE)

    return {
        "sample_rate": sample_rate,
        "duration_s": duration_s,
        "audio_b64": audio_b64,
        "mel": mel.tolist(),
        "mel_min": mel_min,
        "mel_max": mel_max,
        "waveform_peaks": peaks.tolist(),
    }


def _downsample_peaks(waveform: np.ndarray, factor: int) -> np.ndarray:
    n = waveform.shape[0]
    n_peaks = max(1, n // factor)
    trimmed = waveform[: n_peaks * factor]
    reshaped = trimmed.reshape(n_peaks, factor)
    peaks = np.abs(reshaped).max(axis=1)
    mx = float(peaks.max())
    if mx > 0:
        peaks = peaks / mx
    return peaks.astype(np.float32)
