"""
G2P endpoint service. Reuses the same model instance held by the pipeline,
so /api/g2p and /api/tts don't load the checkpoint twice.
"""

from __future__ import annotations

import logging

from .pipeline_service import get_pipeline

logger = logging.getLogger(__name__)


def predict_phonemes(text: str) -> list[str]:
    return get_pipeline().g2p_only(text)
