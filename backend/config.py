from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """
    Backend configuration. Override via environment variables or a `.env`
    file next to this module.

    To switch to our own trained models, set:
      ACOUSTIC_BACKEND=ours
      ACOUSTIC_CHECKPOINT=/path/to/acoustic.pt
      VOCODER_BACKEND=ours
      VOCODER_CHECKPOINT=/path/to/vocoder.pt
    """

    # G2P
    G2P_CHECKPOINT: Path = (
        REPO_ROOT / "ml" / "models" / "G2Ptransformer" / "checkpoints" / "best.pt"
    )

    # Stage backends.
    ACOUSTIC_BACKEND: str = "nemo"  # "nemo" | "ours"
    VOCODER_BACKEND: str = "nemo"  # "nemo" | "ours"
    ACOUSTIC_CHECKPOINT: Optional[Path] = None
    VOCODER_CHECKPOINT: Optional[Path] = None

    # Audio config — fixed to NeMo LJSpeech defaults so swapping backends
    # doesn't break the response contract.
    SAMPLE_RATE: int = 22050
    N_MELS: int = 80
    HOP_LENGTH: int = 256

    DEVICE: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"

    # Limits and caps (characters)
    MAX_TEXT_LENGTH: int = 1000

    # Load all models at server startup. Disable for faster dev startup
    # (but slower first request).
    EAGER_LOAD: bool = True

    # Raise instead of falling back to NeMo's G2P if a word isn't in OurG2P's
    # cache. Default on — set False only to debug normalizer mismatches.
    STRICT_OUR_G2P: bool = True

    CORS_ORIGINS: list[str] = ["*"]

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
