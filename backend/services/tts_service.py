"""TTS endpoint service. Wraps pipeline_service with error translation."""

from __future__ import annotations

import logging

from ml.pipeline import PipelineError

from .pipeline_service import synthesize_response

logger = logging.getLogger(__name__)


class SynthesisError(RuntimeError):
    """Mapped to HTTP 500 by the route."""


def synthesize(text: str) -> dict:
    logger.info("synthesize() called with text of length %d", len(text))
    try:
        return synthesize_response(text)
    except PipelineError as e:
        raise SynthesisError(str(e)) from e
    except Exception as e:
        logger.exception("Pipeline failed")
        raise SynthesisError(f"Synthesis failed: {e}") from e
