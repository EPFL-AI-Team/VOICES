from pydantic import BaseModel, Field


class G2PRequest(BaseModel):
    text: str = Field(..., description="Input text to phonemize.")


class G2PResponse(BaseModel):
    phonemes: list[str] = Field(..., description="ARPAbet phonemes (no stress).")


class TTSRequest(BaseModel):
    text: str = Field(..., description="Input text to synthesize.")


class TTSResponse(BaseModel):
    """All artifacts for the visual demo, in one payload."""

    sample_rate: int = Field(..., description="Audio sample rate in Hz.")
    duration_s: float = Field(..., description="Audio duration in seconds.")

    # Base64-encoded WAV file (PCM_S16, mono, sample_rate Hz).
    audio_b64: str = Field(..., description="Base64-encoded WAV bytes.")

    # 2D mel: (n_mels, n_frames). JSON-serialized as nested lists. For typical
    # demo input (< 10s of audio) this is ~80*850 floats ≈ 250 KB — fine.
    mel: list[list[float]] = Field(..., description="Log-mel spectrogram.")
    mel_min: float
    mel_max: float

    # Pre-downsampled |waveform| peaks in [0,1] for the bar visualizer.
    waveform_peaks: list[float]
