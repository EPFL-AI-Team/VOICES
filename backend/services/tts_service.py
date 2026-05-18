"""
TTS synthesis service.

Currently a stub: returns a hardcoded WAV file regardless of input text.
When the ML pipeline is ready, this is the ONLY file that needs to change.
The `synthesize` signature stays the same, so callers (the route) don't move.

Future shape (sketch):

    from ml.text_processing.processor import TextProcessor
    from ml.models.G2Ptransformer.model import Transformer
    from ml.models.acoustic_model.model import AcousticModel
    from ml.models.hifigan.generator import Generator

    _models = load_models_once()

    def synthesize(text: str) -> bytes:
        token_batches = _models.text_processor.process(text)
        phonemes = _models.g2p.generate(token_batches, ...)
        mel, *_ = _models.acoustic(phonemes, ...)
        waveform = _models.vocoder(mel)
        return _waveform_to_wav_bytes(waveform, sample_rate=22050)
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..config import settings

logger = logging.getLogger(__name__)


class SynthesisError(RuntimeError):
    """Raised when synthesis fails. The route maps this to HTTP 500."""


def synthesize(text: str) -> bytes:
    """
    Synthesize speech from text and return WAV-encoded bytes.

    Args:
        text: Normalized-or-raw input text. Currently ignored (stub).

    Returns:
        bytes: The contents of a WAV file (sample rate, channels, etc.
        are whatever the file on disk happens to be — once real inference
        lands, this will be 22050 Hz mono).

    Raises:
        SynthesisError: If the underlying audio source cannot be read.
    """
    logger.info("synthesize() called with text of length %d", len(text))

    audio_path: Path = settings.AUDIO_PATH
    if not audio_path.is_file():
        raise SynthesisError(
            f"Test audio file not found at {audio_path}. "
            "Place a WAV there or override AUDIO_PATH in the environment."
        )

    try:
        return audio_path.read_bytes()
    except OSError as e:
        raise SynthesisError(f"Failed to read audio file: {e}") from e
