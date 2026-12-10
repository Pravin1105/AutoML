import hashlib
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger, sanitize_text
from app.db.models import ApprovedModel, Dataset, DatasetConfiguration, Run, RunEvent
from app.ml.finalizer import load_standalone_model_bundle, predict_from_standalone_bundle
from app.ml.modalities import default_modality_registry
from app.ml.profiler import DatasetValidationError
from app.schemas.model import (
    ApprovedModelResponse,
    InputFeatureSchema,
    PredictRequest,
    PredictResponse,
)

logger = get_logger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_modality_from_record(model: ApprovedModel, db: Optional[Session] = None) -> str:
    if db is not None:
        run_row = db.query(Run.artifacts_json).filter(Run.id == model.run_id).first()
        if run_row and run_row[0] and run_row[0].get("modality"):
            return str(run_row[0]["modality"])
        ds_row = db.query(Dataset.profile_json).filter(Dataset.id == model.dataset_id).first()
        if ds_row and ds_row[0] and ds_row[0].get("modality"):
            return str(ds_row[0]["modality"])
    col_names = {item["name"] for item in model.input_schema_json}
    if "r_mean" in col_names and "grid_0" in col_names:
        return "image_archive"
    return "tabular"


def _to_approved_response(model: ApprovedModel, db: Optional[Session] = None) -> ApprovedModelResponse:
    model_version: Optional[str] = None
    pipeline_version: Optional[str] = None
    calibration_applied = False
    reliability_summary: Optional[Dict[str, Any]] = None
    if db is not None:
        run_row = (
            db.query(Run.artifacts_json, Run.diagnostics_json)
            .filter(Run.id == model.run_id)
            .first()
        )
        if run_row:
            artifacts = run_row[0] or {}
            diagnostics = run_row[1] or {}
            model_version = artifacts.get("model_version") or diagnostics.get("model_version")
            pipeline_version = artifacts.get("pipeline_version") or diagnostics.get("pipeline_version")
            cal = diagnostics.get("calibration") or {}
            calibration_applied = bool((cal.get("config") or {}).get("enabled", False))
            rel = diagnostics.get("reliability_validation")
            parity = diagnostics.get("training_serving_parity") or {}
            if rel is not None:
                reliability_summary = {
                    "reliability_passed": rel.get("reliability_passed"),
                    "approval_state": rel.get("approval_state"),
                    "parity_passed": parity.get("passed"),
                    "warnings": list(rel.get("warnings") or [])[:5],
                }
    return ApprovedModelResponse(
        id=model.id,
        run_id=model.run_id,
        dataset_id=model.dataset_id,
        modality=_infer_modality_from_record(model, db=db),
        model_family=model.model_family,
        task_type=model.task_type,
        primary_metric=model.primary_metric,
        input_schema=[InputFeatureSchema.model_validate(item) for item in model.input_schema_json],
        test_metrics=model.test_metrics_json,
        approved_at=model.approved_at,
        model_version=model_version,
        pipeline_version=pipeline_version,
        calibration_applied=calibration_applied,
        reliability_summary=reliability_summary,
    )


def approve_run_model(run_id: str, db: Session) -> ApprovedModelResponse:
    """Explicitly approve a finalized, parity-validated, and reliability-checked run model."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    if run.finalized_at is None or not run.artifacts_json or not run.best_candidate_json:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Run has not been finalized with a valid evaluated model and cannot be approved.",
        )

    existing = db.query(ApprovedModel).filter(ApprovedModel.run_id == run_id).first()
    if existing is not None:
        return _to_approved_response(existing, db=db)

    config = db.query(DatasetConfiguration).filter(DatasetConfiguration.id == run.configuration_id).first()
    if config is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run configuration not found.")

    diagnostics = dict(run.diagnostics_json or {})
    non_baseline_tried = any(not c.get("is_baseline") for c in (run.candidates_json or []))
    if diagnostics.get("outcome") == "no_satisfactory_model" or (
        non_baseline_tried and run.best_candidate_json.get("model_family") == "dummy_baseline"
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Approval blocked: no satisfactory model outperformed the baseline.",
        )

    parity = diagnostics.get("training_serving_parity")
    if isinstance(parity, dict) and not parity.get("passed", False):
        reasons = "; ".join(str(r) for r in (parity.get("blocking_reasons") or ["parity check failed"]))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Approval blocked: training-serving parity validation failed ({reasons}).",
        )

    rel_val = diagnostics.get("reliability_validation")
    if isinstance(rel_val, dict) and not rel_val.get("reliability_passed", False):
        blockers = "; ".join(str(b) for b in (rel_val.get("blocking_issues") or ["reliability check failed"]))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Approval blocked: reliability validation failed ({blockers}).",
        )

    test_metrics = run.test_metrics_json or {}
    primary_val = test_metrics.get(config.primary_metric)
    if primary_val is None or not math.isfinite(float(primary_val)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Approval blocked: held-out test metric '{config.primary_metric}' is invalid or missing.",
        )

    artifacts = run.artifacts_json
    model_path = _resolve_safe_artifact_path(artifacts["model_artifact_path"])
    if not model_path.exists():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Approval blocked: serialized model bundle does not exist on disk.",
        )
    if _sha256_file(model_path) != artifacts.get("model_sha256"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Approval blocked: model artifact SHA-256 integrity mismatch.",
        )
    try:
        loaded_bundle = load_standalone_model_bundle(model_path)
        schema_cols = [item["name"] for item in artifacts["input_schema"]]
        if list(loaded_bundle["feature_columns"]) != schema_cols:
            raise ValueError("Serialized feature_columns do not match approved input_schema order.")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Approval blocked: serialized model bundle validation failed ({exc}).",
        ) from exc

    approved = ApprovedModel(
        run_id=run.id,
        dataset_id=run.dataset_id,
        model_family=run.best_candidate_json["model_family"],
        task_type=config.task_type,
        primary_metric=config.primary_metric,
        input_schema_json=artifacts["input_schema"],
        model_artifact_path=artifacts["model_artifact_path"],
        model_sha256=artifacts["model_sha256"],
        test_metrics_json=test_metrics,
    )
    db.add(approved)
    db.add(
        RunEvent(
            run_id=run.id,
            event_type="model_approved",
            stage="approved",
            summary=f"Model '{approved.model_family}' explicitly approved for predictions.",
            payload_json={"approved_model_id": approved.id},
        )
    )
    db.commit()
    db.refresh(approved)

    logger.info(
        "Model approved for prediction",
        extra={"extra_fields": {"run_id": run.id, "approved_model_id": approved.id}},
    )
    return _to_approved_response(approved, db=db)


def reject_run_model(run_id: str, reason: str, db: Session) -> Dict[str, Any]:
    """Explicitly record user rejection of a run's finalized candidate without promoting it."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    existing = db.query(ApprovedModel).filter(ApprovedModel.run_id == run_id).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Model was already approved and cannot be rejected retroactively.",
        )
    clean_reason = sanitize_text(reason, max_length=300) or "Rejected after review."
    diag = dict(run.diagnostics_json or {})
    elig = dict(diag.get("approval_eligibility") or {})
    elig["approval_state"] = "rejected"
    elig["rejected_reason"] = clean_reason
    diag["approval_eligibility"] = elig
    run.diagnostics_json = diag
    db.add(
        RunEvent(
            run_id=run.id,
            event_type="model_rejected",
            stage="rejected",
            summary=f"Candidate model explicitly rejected: {clean_reason}",
            payload_json={"reason": clean_reason},
        )
    )
    db.commit()
    return {"run_id": run.id, "approval_state": "rejected", "reason": clean_reason}


def list_approved_models(db: Session) -> List[ApprovedModelResponse]:
    """List all explicitly approved models."""
    records = db.query(ApprovedModel).order_by(ApprovedModel.approved_at.desc()).all()
    return [_to_approved_response(r, db=db) for r in records]


def get_approved_model(model_id: str, db: Session) -> ApprovedModelResponse:
    """Get a single approved model."""
    record = db.query(ApprovedModel).filter(ApprovedModel.id == model_id).first()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approved model not found.")
    return _to_approved_response(record, db=db)


def _resolve_safe_artifact_path(
    raw_path: str,
    artifact_root: Optional[Path] = None,
) -> Path:
    """Validate that an artifact path is traversal-free and inside artifact_root when configured."""
    cand = Path(str(raw_path))
    if ".." in cand.parts:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Artifact path rejected: traversal segments are not permitted.",
        )
    resolved = cand.resolve()
    if artifact_root is not None:
        root_res = artifact_root.resolve()
        try:
            inside = os.path.commonpath([str(root_res), str(resolved)]) == str(root_res)
        except ValueError:
            inside = False
        if not inside or resolved == root_res:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Artifact path rejected: path lies outside configured artifact directory.",
            )
    return resolved


def get_authorized_artifact_path(
    run_id: str,
    kind: str,
    db: Session,
    app_settings: Optional[Settings] = None,
) -> Path:
    """Return an authorized artifact or dataset export file path for a finalized run."""
    run = db.query(Run).filter(Run.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    if not run.artifacts_json:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No finalized artifacts available for this run.",
        )

    key_map = {
        "report_md": "report_md_path",
        "report_json": "report_json_path",
        "model_bundle": "model_artifact_path",
        "fitted_preprocessing": "fitted_preprocessing_path",
        "reliability_report": "reliability_report_path",
        "resource_report": "resource_report_path",
    }
    export_paths = dict((run.artifacts_json or {}).get("export_paths") or {})
    if kind in key_map and run.artifacts_json.get(key_map[kind]):
        raw_target = run.artifacts_json[key_map[kind]]
    elif kind in export_paths and export_paths[kind]:
        raw_target = export_paths[kind]
    else:
        allowed = sorted(set(key_map.keys()) | set(export_paths.keys()))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid or unavailable artifact kind '{kind}'. Choose from: {allowed}",
        )

    artifact_path = _resolve_safe_artifact_path(
        raw_target,
        artifact_root=app_settings.artifact_dir if app_settings is not None else None,
    )
    if not artifact_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found on disk.")
    return artifact_path


def predict_with_approved_model(
    model_id: str,
    payload: PredictRequest,
    db: Session,
) -> PredictResponse:
    """Validate input schema, verify trusted artifact checksum, and run inference."""
    model_record = db.query(ApprovedModel).filter(ApprovedModel.id == model_id).first()
    if model_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approved model not found. Only explicitly approved models can serve predictions.",
        )

    artifact_path = _resolve_safe_artifact_path(model_record.model_artifact_path)
    if not artifact_path.exists():
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Model artifact missing.")
    if _sha256_file(artifact_path) != model_record.model_sha256:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model artifact integrity check failed.",
        )

    schema = model_record.input_schema_json
    expected_cols = [item["name"] for item in schema]
    expected_set = set(expected_cols)

    validated_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(payload.records):
        row_keys = set(row.keys())
        missing = expected_set - row_keys
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Record {idx} is missing required feature(s): {sorted(missing)}",
            )
        extra = row_keys - expected_set
        if extra:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Record {idx} contains unexpected feature(s): {sorted(extra)}",
            )
        clean_row: Dict[str, Any] = {}
        for item in schema:
            col = item["name"]
            val = row[col]
            if isinstance(val, (dict, list)):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Record {idx} feature '{col}' must be a scalar value.",
                )
            if item["dtype"] == "numeric":
                if val is None:
                    clean_row[col] = None
                elif isinstance(val, bool):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=f"Record {idx} feature '{col}' must be numeric, not boolean.",
                    )
                else:
                    try:
                        parsed = float(val)
                    except (TypeError, ValueError) as exc:
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=f"Record {idx} feature '{col}' must be numeric.",
                        ) from exc
                    if not math.isfinite(parsed):
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=f"Record {idx} feature '{col}' must be finite.",
                        )
                    clean_row[col] = parsed
            else:
                clean_row[col] = None if val is None else str(val)
        validated_rows.append(clean_row)

    df_input = pd.DataFrame(validated_rows, columns=expected_cols)
    bundle = load_standalone_model_bundle(artifact_path)
    out = predict_from_standalone_bundle(
        bundle,
        df_input,
        include_local_explanations=(len(df_input) == 1),
    )
    rel = out.get("reliability") or {}
    return PredictResponse(
        model_id=model_record.id,
        task_type=model_record.task_type,
        predictions=out["predictions"],
        probabilities=out.get("probabilities"),
        decision_scores=out.get("decision_scores"),
        prediction_intervals=out.get("prediction_intervals"),
        validation_warnings=list(rel.get("validation_warnings") or []),
        reliability_warnings=list(rel.get("reliability_warnings") or []),
        ood_detected=bool(rel.get("ood_detected", False)),
        abstain_recommended=bool(rel.get("abstain_recommended", False)),
        confidence_status=rel.get("confidence_status"),
        model_version=out.get("model_version"),
        pipeline_version=out.get("pipeline_version"),
        calibration_applied=bool(out.get("calibration_applied", False)),
        local_explanation=out.get("local_explanation"),
    )


def predict_image_with_approved_model(
    model_id: str,
    image_bytes: bytes,
    db: Session,
) -> PredictResponse:
    """Extract features via the persisted modality adapter & config and serve validated prediction."""
    model_record = db.query(ApprovedModel).filter(ApprovedModel.id == model_id).first()
    if model_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approved model not found. Only explicitly approved models can serve predictions.",
        )

    artifact_path = _resolve_safe_artifact_path(model_record.model_artifact_path)
    if not artifact_path.exists():
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Model artifact missing.")
    if _sha256_file(artifact_path) != model_record.model_sha256:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model artifact integrity check failed.",
        )

    bundle = load_standalone_model_bundle(artifact_path)
    modality = str(bundle.get("modality") or _infer_modality_from_record(model_record, db=db))
    modality_config = dict(bundle.get("modality_config") or {})
    if not modality_config:
        ds_row = db.query(Dataset.profile_json).filter(Dataset.id == model_record.dataset_id).first()
        if ds_row and ds_row[0]:
            modality_config = dict(ds_row[0].get("modality_config") or {})

    expected_cols = [item["name"] for item in model_record.input_schema_json]
    try:
        adapter = default_modality_registry.get(modality)
        features, preview_url = adapter.extract_inference_record(
            image_bytes,
            modality_config=modality_config,
            expected_columns=expected_cols,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    resp = predict_with_approved_model(
        model_id=model_id,
        payload=PredictRequest(records=[features]),
        db=db,
    )
    if float(features.get("intensity_std", 1.0) or 0.0) <= 1e-4:
        resp.reliability_warnings = [
            *resp.reliability_warnings,
            "Uploaded image has near-zero contrast / blank pixel intensity distribution.",
        ]
        resp.ood_detected = True
    resp.preprocessed_image_data_url = preview_url
    return resp
