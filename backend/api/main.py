import logging

from fastapi import FastAPI
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware

from ..config import settings
from .routes import g2p as g2p_route
from .routes import tts as tts_route
from .routes import health as health_route


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.EAGER_LOAD:
        # Pre-load G2P, FastPitch, HiFi-GAN, and CMUdict at startup so the
        # first user request isn't a 60s download + warmup.
        from ..services.pipeline_service import get_pipeline

        get_pipeline()
    yield


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = FastAPI(lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_route.router, prefix="/api")
app.include_router(g2p_route.router, prefix="/api")
app.include_router(tts_route.router, prefix="/api")
