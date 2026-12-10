import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, Header, Query, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.agent.provider import get_provider_statuses, save_llm_key
from app.core.config import Settings, settings
from app.db.session import get_db
from app.schemas.model import ApprovedModelResponse
from app.schemas.run import (
    ConfigureProviderRequest,
    CreateRunRequest,
    ProviderStatusResponse,
    RunListItem,
    RunResponse,
)
from app.services import model_service, run_service

router = APIRouter(prefix="/runs", tags=["runs"])


def get_app_settings() -> Settings:
    return settings


@router.post("", response_model=RunResponse, status_code=status.HTTP_201_CREATED)
def create_run(
    payload: CreateRunRequest,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> RunResponse:
    """Validate run configuration and enqueue a background AutoML run."""
    return run_service.enqueue_run(payload=payload, db=db, app_settings=app_settings)


@router.get("", response_model=List[RunListItem])
def list_runs(db: Session = Depends(get_db)) -> List[RunListItem]:
    """List experiment run history."""
    return run_service.list_runs(db=db)


@router.get("/providers", response_model=List[ProviderStatusResponse])
def list_llm_providers(
    app_settings: Settings = Depends(get_app_settings),
) -> List[ProviderStatusResponse]:
    """List supported LLM providers and whether each has an API key configured."""
    return [ProviderStatusResponse.model_validate(item) for item in get_provider_statuses(app_settings)]


@router.put("/providers", response_model=List[ProviderStatusResponse])
def configure_llm_provider(
    payload: ConfigureProviderRequest,
    app_settings: Settings = Depends(get_app_settings),
) -> List[ProviderStatusResponse]:
    """Store an API key or default model for an LLM provider in the private artifact directory."""
    save_llm_key(
        artifact_dir=app_settings.artifact_dir,
        provider=payload.provider,
        api_key=payload.api_key,
        model=payload.model,
    )
    return [ProviderStatusResponse.model_validate(item) for item in get_provider_statuses(app_settings)]


@router.get("/{run_id}", response_model=RunResponse)
def get_run(
    run_id: str,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> RunResponse:
    """Get run status, plan, consumed budget, and candidate results."""
    return run_service.get_run(run_id=run_id, db=db, app_settings=app_settings)


@router.post("/{run_id}/cancel", response_model=RunResponse)
def cancel_run(
    run_id: str,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> RunResponse:
    """Request cooperative cancellation for a queued or running run."""
    return run_service.cancel_run(run_id=run_id, db=db, app_settings=app_settings)


@router.post("/{run_id}/resume", response_model=RunResponse)
def resume_run(
    run_id: str,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> RunResponse:
    """Resume an interrupted or failed run from its preserved preprocessing/candidate checkpoint."""
    return run_service.resume_run(run_id=run_id, db=db, app_settings=app_settings)


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: str,
    after_id: int = Query(default=0, ge=0),
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream chronological run progress events via Server-Sent Events (SSE)."""
    cursor = after_id
    if last_event_id and last_event_id.isdigit():
        cursor = max(cursor, int(last_event_id))

    # Validate run exists upfront (raises 404 if missing)
    run_service.get_run(run_id=run_id, db=db)

    async def event_generator() -> AsyncGenerator[str, None]:
        nonlocal cursor
        while True:
            db.expire_all()
            events = run_service.list_run_events(run_id=run_id, after_id=cursor, db=db)
            for ev in events:
                cursor = ev.id
                data_json = json.dumps(ev.model_dump(mode="json"))
                yield f"id: {ev.id}\nevent: {ev.event_type}\ndata: {data_json}\n\n"

            current_run = run_service.get_run(run_id=run_id, db=db)
            if current_run.status in run_service.TERMINAL_RUN_STATUSES and not events:
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/{run_id}/approve", response_model=ApprovedModelResponse)
def approve_run(run_id: str, db: Session = Depends(get_db)) -> ApprovedModelResponse:
    """Explicitly approve a finalized run's model for predictions."""
    return model_service.approve_run_model(run_id=run_id, db=db)


@router.post("/{run_id}/reject", response_model=Dict[str, Any])
def reject_run(
    run_id: str,
    reason: str = Query(default="Rejected after review.", max_length=300),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Record explicit user rejection of a run's finalized candidate model."""
    return model_service.reject_run_model(run_id=run_id, reason=reason, db=db)


@router.get("/{run_id}/artifacts")
def download_run_artifact(
    run_id: str,
    kind: str = Query(default="report_md"),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    """Download an authorized artifact or dataset export for a finalized run."""
    artifact_path = model_service.get_authorized_artifact_path(
        run_id=run_id,
        kind=kind,
        db=db,
        app_settings=app_settings,
    )
    return FileResponse(path=str(artifact_path), filename=artifact_path.name)
