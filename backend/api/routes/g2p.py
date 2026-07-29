import logging

from fastapi import APIRouter, HTTPException, status

from ...config import settings
from ...services.g2p_service import predict_phonemes
from ..schemas import G2PRequest, G2PResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/g2p", response_model=G2PResponse)
def g2p(request: G2PRequest) -> G2PResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="`text` must be a non-empty string.",
        )
    if len(text) > settings.MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"`text` exceeds {settings.MAX_TEXT_LENGTH} characters.",
        )

    try:
        phonemes = predict_phonemes(text)
    except Exception as e:
        logger.exception("G2P failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        ) from e

    return G2PResponse(phonemes=phonemes)
