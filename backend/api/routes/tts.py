import logging

from fastapi import APIRouter, HTTPException, status

from ...config import settings
from ...services.tts_service import SynthesisError, synthesize
from ..schemas import TTSRequest, TTSResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/tts", response_model=TTSResponse)
def tts(request: TTSRequest) -> TTSResponse:
    """
    Synthesize speech from text. Returns the full visual payload:
    phonemes via /api/g2p, mel + waveform peaks + base64 WAV here.
    """
    text = request.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="`text` must be a non-empty string.",
        )
    if len(text) > settings.MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"`text` exceeds maximum length of {settings.MAX_TEXT_LENGTH} characters.",
        )

    try:
        result = synthesize(text)
    except SynthesisError as e:
        logger.exception("Synthesis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        ) from e

    return TTSResponse(**result)
