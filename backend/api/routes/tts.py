import logging

from fastapi import APIRouter, HTTPException, Response, status

from ...config import settings
from ...services.tts_service import SynthesisError, synthesize
from ..schemas import TTSRequest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/tts",
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "WAV audio bytes.",
        },
        400: {"description": "Invalid input."},
        500: {"description": "Synthesis failed."},
    },
)
def tts(request: TTSRequest) -> Response:
    """
    Synthesize speech from text. Returns raw WAV bytes (Content-Type: audio/wav).

    The frontend should treat the response body as a Blob, build an object URL,
    and autoplay it from within a user-gesture handler.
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
        wav_bytes = synthesize(text)
    except SynthesisError as e:
        logger.exception("Synthesis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        ) from e

    return Response(content=wav_bytes, media_type="audio/wav")
