import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings, settings
from app.core.logging import get_logger, sanitize_text
from app.db.models import ApprovedModel, Dataset, DatasetConfiguration, Run, RunEvent
from app.schemas.ml import CandidateResult
from app.schemas.run import (
    ConsumedBudget,
    CreateRunRequest,
    RunBudget,
    RunEventResponse,
    RunListItem,
    RunResponse,
)

logger = get_logger(__name__)

TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled", "budget_exhausted"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _load_agent_state(run: Run, app_settings: Optional[Settings] = None) -> Optional[Dict[str, Any]]:
    diag = run.diagnostics_json or {}
    if isinstance(diag, dict) and isinstance(diag.get("phase4_state"), dict):
        return diag["phase4_state"]
    cfg = app_settings or settings
    state_file = cfg.artifact_dir / "runs" / run.id / "agent_state.json"
    if state_file.exists():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return None


def _to_run_response(run: Run, db: Session = None, app_settings: Optional[Settings] = None) -> RunResponse:
    approved_model_id = None
    rejected_event = None
    if db is not None:
        approved = db.query(ApprovedModel.id).filter(ApprovedModel.run_id == run.id).first()
        if approved is not None:
            approved_model_id = approved[0]
        else:
            rejected_event = (
                db.query(RunEvent.id)
                .filter(RunEvent.run_id == run.id, RunEvent.event_type == "model_rejected")
                .first()
            )

    diagnostics = dict(run.diagnostics_json or {})
    artifacts = dict(run.artifacts_json or {})
    rel_val = diagnostics.get("reliability_validation") or {}
    eligibility = diagnostics.get("approval_eligibility")

    if approved_model_id is not None:
        approval_state = "approved"
    elif rejected_event is not None:
        approval_state = "rejected"
    elif diagnostics.get("outcome") == "no_satisfactory_model" or rel_val.get("approval_state") == "no_satisfactory_model":
        approval_state = "no_satisfactory_model"
    elif rel_val and not bool(rel_val.get("reliability_passed", True)):
        approval_state = "reliability_validation_failed"
    elif run.finalized_at is not None and artifacts:
        approval_state = "ready_for_approval"
    elif run.status in ("failed", "cancelled"):
        approval_state = run.status
    else:
        approval_state = "awaiting_finalization"

    export_keys: List[str] = []
    if artifacts.get("report_md_path"):
        export_keys.append("report_md")
    if artifacts.get("report_json_path"):
        export_keys.append("report_json")
    if artifacts.get("model_artifact_path"):
        export_keys.append("model_bundle")
    if artifacts.get("fitted_preprocessing_path"):
        export_keys.append("fitted_preprocessing")
    if artifacts.get("reliability_report_path"):
        export_keys.append("reliability_report")
    if artifacts.get("resource_report_path"):
        export_keys.append("resource_report")
    for k, path_val in (artifacts.get("export_paths") or {}).items():
        if path_val and k not in export_keys:
            export_keys.append(str(k))

    return RunResponse(
        id=run.id,
        dataset_id=run.dataset_id,
        configuration_id=run.configuration_id,
        objective=run.objective,
        status=run.status,  # type: ignore[arg-type]
        cancel_requested=run.cancel_requested,
        current_stage=run.current_stage,
        plan=run.plan_json or [],
        budget=RunBudget.model_validate(run.budget_json),
        consumed_budget=ConsumedBudget.model_validate(run.consumed_budget_json),
        candidates=[CandidateResult.model_validate(c) for c in (run.candidates_json or [])],
        best_candidate=CandidateResult.model_validate(run.best_candidate_json)
        if run.best_candidate_json
        else None,
        llm_usage=run.llm_usage_json or {},
        stop_reason=run.stop_reason,
        error_message=run.error_message,
        test_metrics=run.test_metrics_json,
        diagnostics=run.diagnostics_json,
        explanations=run.explanations_json,
        mlflow_run_id=run.mlflow_run_id,
        finalized_at=run.finalized_at,
        approved_model_id=approved_model_id,
        approval_state=approval_state,
        approval_eligibility=eligibility,
        model_version=artifacts.get("model_version") or diagnostics.get("model_version"),
        pipeline_version=artifacts.get("pipeline_version") or diagnostics.get("pipeline_version"),
        available_exports=export_keys,
        agent_state=_load_agent_state(run, app_settings=app_settings),
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


def enqueue_run(
    payload: CreateRunRequest,
    db: Session,
    app_settings: Settings,
) -> RunResponse:
    """Validate dataset/configuration and enqueue a new AutoML run."""
    dataset = db.query(Dataset).filter(Dataset.id == payload.dataset_id).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")

    config = (
        db.query(DatasetConfiguration)
        .filter(
            DatasetConfiguration.id == payload.configuration_id,
            DatasetConfiguration.dataset_id == payload.dataset_id,
        )
        .first()
    )
    if config is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset configuration not found.")

    req_budget = payload.budget or RunBudget(
        max_candidates=app_settings.max_candidates_per_run,
        max_tuning_trials=app_settings.max_tuning_trials,
        max_llm_calls=app_settings.max_llm_calls,
        max_wall_clock_seconds=app_settings.max_wall_clock_seconds,
    )
    enforced_budget = RunBudget(
        max_candidates=min(req_budget.max_candidates, app_settings.max_candidates_per_run),
        max_tuning_trials=min(req_budget.max_tuning_trials, app_settings.max_tuning_trials),
        max_llm_calls=min(req_budget.max_llm_calls, app_settings.max_llm_calls),
        max_wall_clock_seconds=min(req_budget.max_wall_clock_seconds, app_settings.max_wall_clock_seconds),
    )

    run_id = str(uuid.uuid4())
    run = Run(
        id=run_id,
        dataset_id=dataset.id,
        configuration_id=config.id,
        objective=sanitize_text(payload.objective, max_length=1000),
        status="queued",
        cancel_requested=False,
        current_stage="queued",
        plan_json=[],
        budget_json=enforced_budget.model_dump(),
        consumed_budget_json=ConsumedBudget().model_dump(),
        candidates_json=[],
        best_candidate_json=None,
        llm_usage_json={
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "provider": payload.llm_provider or app_settings.llm_provider,
            **({"model": payload.llm_model.strip()} if payload.llm_model and payload.llm_model.strip() else {}),
        },
    )
    db.add(run)
    db.flush()

    event = RunEvent(
        run_id=run.id,
        event_type="status_changed",
        stage="queued",
        summary="Run queued for background execution.",
        payload_json={"status": "queued"},
    )
    db.add(event)
    db.commit()
    db.refresh(run)

    logger.info(
        "Run enqueued",
        extra={"extra_fields": {"run_id": run.id, "dataset_id": dataset.id, "configuration_id": config.id}},
    )
    return _to_run_response(run)


def list_runs(db: Session) -> List[RunListItem]:
    """List runs ordered by newest first."""
    records = db.query(Run).order_by(Run.created_at.desc()).all()
    return [
        RunListItem(
            id=r.id,
            dataset_id=r.dataset_id,
            configuration_id=r.configuration_id,
            objective=r.objective,
            status=r.status,  # type: ignore[arg-type]
            current_stage=r.current_stage,
            created_at=r.created_at,
            completed_at=r.completed_at,
        )
        for r in records
    ]


def get_run(run_id: str, db: Session, app_settings: Optional[Settings] = None) -> RunResponse:
    """Fetch full run details."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    return _to_run_response(run, db=db, app_settings=app_settings)


def cancel_run(run_id: str, db: Session, app_settings: Optional[Settings] = None) -> RunResponse:
    """Atomically request cooperative cancellation of a queued or running run."""
    now = _utcnow()
    # 1. Atomically cancel if still queued
    queued_updated = (
        db.query(Run)
        .filter(Run.id == run_id, Run.status == "queued")
        .update(
            {
                "cancel_requested": True,
                "status": "cancelled",
                "current_stage": "cancelled",
                "stop_reason": "Cancelled before worker start.",
                "completed_at": now,
            },
            synchronize_session=False,
        )
    )
    if queued_updated == 1:
        db.add(
            RunEvent(
                run_id=run_id,
                event_type="run_cancelled",
                stage="cancelled",
                summary="Run cancelled while queued.",
                payload_json={"cancel_requested": True, "status": "cancelled"},
            )
        )
        db.commit()
    else:
        # 2. Atomically flag cancel_requested if currently running
        running_updated = (
            db.query(Run)
            .filter(Run.id == run_id, Run.status == "running")
            .update({"cancel_requested": True}, synchronize_session=False)
        )
        if running_updated == 1:
            db.add(
                RunEvent(
                    run_id=run_id,
                    event_type="status_changed",
                    stage="running",
                    summary="Cancellation requested; stopping at next safe checkpoint.",
                    payload_json={"cancel_requested": True, "status": "running"},
                )
            )
            db.commit()

    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    return _to_run_response(run, db=db, app_settings=app_settings)


def resume_run(run_id: str, db: Session, app_settings: Optional[Settings] = None) -> RunResponse:
    """Re-queue an interrupted or failed run while preserving completed preprocessing & candidate checkpoints."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    if run.status in ("queued", "running"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run is currently '{run.status}' and cannot be resumed.",
        )
    if run.status == "completed" and run.finalized_at is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Run has already completed and finalized.",
        )

    preserved_cands = len(run.candidates_json or [])
    run.status = "queued"
    run.cancel_requested = False
    run.current_stage = "queued"
    run.stop_reason = None
    run.error_message = None
    run.completed_at = None

    db.add(
        RunEvent(
            run_id=run.id,
            event_type="status_changed",
            stage="queued",
            summary=f"Run queued for resume from preserved checkpoint ({preserved_cands} candidate(s)).",
            payload_json={"status": "queued", "resumed": True, "preserved_candidates": preserved_cands},
        )
    )
    db.commit()
    db.refresh(run)
    return _to_run_response(run, db=db, app_settings=app_settings)


def list_run_events(run_id: str, after_id: int, db: Session) -> List[RunEventResponse]:
    """Fetch run events with id > after_id in chronological order."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    events = (
        db.query(RunEvent)
        .filter(RunEvent.run_id == run_id, RunEvent.id > after_id)
        .order_by(RunEvent.id.asc())
        .all()
    )
    return [
        RunEventResponse(
            id=e.id,
            run_id=e.run_id,
            event_type=e.event_type,
            stage=e.stage,
            summary=e.summary,
            payload=e.payload_json or {},
            created_at=e.created_at,
        )
        for e in events
    ]
