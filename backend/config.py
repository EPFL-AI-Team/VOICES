from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve paths relative to the backend/ directory so the server works
# regardless of where you launch uvicorn from.
BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """
    Backend configuration. Values can be overridden via environment variables
    or a `.env` file placed next to this module (e.g. `AUDIO_PATH=...`).
    """

    # Path to the hardcoded WAV returned by the stub synth service.
    # Replaced by real model inference later — see services/tts_service.py.
    AUDIO_PATH: Path = REPO_ROOT / "ml" / "data" / "testing" / "LJ037-0171.wav"

    # Hard cap on input text length to avoid abuse / runaway inference.
    MAX_TEXT_LENGTH: int = 1000

    # CORS allowed origins. "*" is fine for local dev; tighten for deployment.
    CORS_ORIGINS: list[str] = ["*"]

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
