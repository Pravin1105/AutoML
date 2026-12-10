from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.datasets import router as datasets_router
from app.api.routes.models import router as models_router
from app.api.routes.runs import router as runs_router
from app.core.config import settings
from app.core.logging import configure_logging
from app.db.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging(settings.log_level)
    settings.artifact_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(
    title="AutoML Agent API",
    version="0.1.0",
    description="Supervised tabular AutoML API (Phase 1: Foundation and Dataset Management).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets_router)
app.include_router(runs_router)
app.include_router(models_router)


@app.get("/health", tags=["health"])
def health_check() -> Dict[str, str]:
    """Service health endpoint."""
    return {"status": "ok"}
