from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """
    Backend configuration. Defaults run our own trained G2P + acoustic +
    vocoder, with checkpoint paths resolved relative to the repo — so a fresh
    clone with the checkpoint files in place works with no env config.

    Override via environment variables or a `.env` file in the repo root,
    e.g. ACOUSTIC_BACKEND=nemo to fall back to NeMo's pretrained models.
    """

    # G2P
    G2P_CHECKPOINT: Path = (
        REPO_ROOT / "ml" / "models" / "G2Ptransformer" / "checkpoints" / "best.pt"
    )

    # Stage backends — default to our own models.
    ACOUSTIC_BACKEND: str = "ours"  # "ours" | "nemo"
    VOCODER_BACKEND: str = "ours"  # "ours" | "nemo"
    ACOUSTIC_CHECKPOINT: Optional[Path] = (
        REPO_ROOT / "ml" / "models" / "acoustic_model" / "checkpoints" / "best.pt"
    )
    VOCODER_CHECKPOINT: Optional[Path] = (
        REPO_ROOT / "ml" / "models" / "hifigan" / "checkpoints" / "step_0080000.pt"
    )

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

    model_config = SettingsConfigDict(env_file=str(BACKEND_DIR / ".env"), env_file_encoding="utf-8")


settings = Settings()
