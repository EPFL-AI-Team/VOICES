from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health() -> dict:
    """Lightweight liveness check for the frontend / orchestrator."""
    return {"status": "ok"}
