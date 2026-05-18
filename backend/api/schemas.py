from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    """Request body for POST /api/tts."""

    text: str = Field(..., description="Input text to synthesize.")
