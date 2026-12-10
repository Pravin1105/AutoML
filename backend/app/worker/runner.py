import fcntl
import json
import multiprocessing
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, IO, Optional, Tuple

from sqlalchemy.orm import sessionmaker

from app.agent.graph import build_automl_graph, create_initial_agent_state, hydrate_resumed_agent_state
from app.agent.provider import LLMProvider, LLMProviderError, compute_training_metadata_summary, create_llm_provider
from app.agent.tools import EvaluatePipelineInput, ToolRegistry, TrainCandidateInput
from app.core.config import Settings
from app.core.logging import configure_logging, get_logger, redact_dict, sanitize_text
from app.core.resources import ESTIMATOR_N_JOBS, configure_single_thread_runtime_env, limit_numerical_threads
from app.db.models import Dataset, DatasetConfiguration, Run, RunEvent
from app.db.session import SessionLocal, create_db_engine
from app.ml.diagnostics import (
    build_structured_data_diagnosis,
    compute_predictive_signal_diagnostics,
    diagnose_experiment_state,
    prioritize_data_issues,
    validate_feature_and_target_readiness,
)
from app.ml.engine import (
    _prepare_targets,
    mark_cpu_signal_exceeded,
    reset_cpu_signal_flag,
    select_best_pipeline_candidate,
    run_phase5_selective_refinement,
)
from app.ml.finalizer import finalize_and_evaluate
from app.ml.pipeline_builder import build_evidence_driven_pipeline_spec
from app.ml.preprocessing import split_feature_types
from app.ml.profiler import load_and_validate_csv
from app.schemas.agent import PreprocessingHypothesis
from app.schemas.dataset import DataQualityDiagnosis, DatasetProfile
from app.schemas.ml import CandidateResult, raw_representation_config
from app.schemas.run import ConsumedBudget, RunBudget

logger = get_logger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def claim_run_atomically(run_id: str, session_factory: sessionmaker) -> bool:
    """Atomically transition a queued, non-cancelled run to running."""
    with session_factory() as db:
        updated = (
            db.query(Run)
            .filter(
                Run.id == run_id,
                Run.status == "queued",
                Run.cancel_requested.is_(False),
            )
            .update(
                {
                    "status": "running",
                    "current_stage": "planning",
                    "started_at": _utcnow(),
                },
                synchronize_session=False,
            )
        )
        if updated != 1:
            db.rollback()
            return False

        db.add(
            RunEvent(
                run_id=run_id,
                event_type="status_changed",
                stage="planning",
                summary="Worker claimed run and started agent execution.",
                payload_json={"status": "running"},
            )
        )
        db.commit()
        return True


def claim_next_queued_run(session_factory: sessionmaker) -> Optional[str]:
    """Find and atomically claim the oldest queued run."""
    with session_factory() as db:
        candidates = (
            db.query(Run.id)
            .filter(Run.status == "queued", Run.cancel_requested.is_(False))
            .order_by(Run.created_at.asc())
            .limit(5)
            .all()
        )
    for (cand_id,) in candidates:
        if claim_run_atomically(cand_id, session_factory):
            return cand_id
    return None


def acquire_single_worker_lock(artifact_dir: Path) -> IO[str]:
    """Acquire an exclusive non-blocking lockfile to enforce single-worker operation."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    lock_path = artifact_dir / "worker.lock"
    lock_file = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_file.close()
        raise RuntimeError(f"Another AutoML worker already holds lock '{lock_path.name}'.") from exc
    return lock_file


_CLEARED_FINALIZATION_FIELDS: Dict[str, Any] = {
    "test_metrics_json": None,
    "diagnostics_json": None,
    "explanations_json": None,
    "artifacts_json": None,
    "mlflow_run_id": None,
    "finalized_at": None,
}


def _commit_atomic_terminal_state(
    session_factory: sessionmaker,
    run_id: str,
    target_status: str,
    stop_reason: Optional[str],
    error_message: Optional[str] = None,
    snapshot_fields: Optional[Dict[str, Any]] = None,
    finalization_result: Optional[Dict[str, Any]] = None,
    event_type: Optional[str] = None,
    event_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Atomically commit a terminal run state, honoring concurrent cancellation requests."""
    now = _utcnow()
    with session_factory() as db:
        if target_status != "cancelled":
            update_fields: Dict[str, Any] = {
                "status": target_status,
                "current_stage": target_status,
                "stop_reason": stop_reason,
                "error_message": error_message,
                "completed_at": now,
            }
            if snapshot_fields:
                update_fields.update(snapshot_fields)
            if finalization_result is not None and target_status in ("completed", "budget_exhausted"):
                update_fields.update(
                    {
                        "test_metrics_json": finalization_result["test_metrics"],
                        "diagnostics_json": finalization_result["diagnostics"],
                        "explanations_json": finalization_result["explanations"],
                        "artifacts_json": {
                            "model_artifact_path": finalization_result["model_artifact_path"],
                            "model_sha256": finalization_result["model_sha256"],
                            "fitted_preprocessing_path": finalization_result.get("fitted_preprocessing_path"),
                            "report_md_path": finalization_result["report_md_path"],
                            "report_json_path": finalization_result["report_json_path"],
                            "reliability_report_path": finalization_result.get("reliability_report_path"),
                            "resource_report_path": finalization_result.get("resource_report_path"),
                            "export_paths": finalization_result.get("export_paths", {}),
                            "input_schema": finalization_result["input_schema"],
                            "modality": finalization_result.get("modality", "tabular"),
                            "modality_config": finalization_result.get("modality_config", {}),
                            "model_version": finalization_result.get("model_version"),
                            "pipeline_version": finalization_result.get("pipeline_version"),
                        },
                        "mlflow_run_id": finalization_result["mlflow_run_id"],
                        "finalized_at": now,
                    }
                )

            updated = (
                db.query(Run)
                .filter(
                    Run.id == run_id,
                    Run.status == "running",
                    Run.cancel_requested.is_(False),
                )
                .update(update_fields, synchronize_session=False)
            )
            if updated == 1:
                resolved_event = event_type or ("run_failed" if target_status == "failed" else "run_completed")
                summary = stop_reason or f"Run finished with status '{target_status}'."
                payload = {"status": target_status, **(event_payload or {})}
                db.add(
                    RunEvent(
                        run_id=run_id,
                        event_type=resolved_event,
                        stage=target_status,
                        summary=sanitize_text(summary, max_length=512),
                        payload_json=redact_dict(payload),
                    )
                )
                db.commit()
                return True, target_status

            db.rollback()
            row = db.query(Run.status, Run.cancel_requested).filter(Run.id == run_id).first()
            if row is None:
                return False, "failed"
            current_status, cancel_requested = row[0], bool(row[1])
            if not (current_status == "running" and cancel_requested):
                return False, current_status

        cancel_stop_reason = (
            stop_reason
            if target_status == "cancelled" and stop_reason
            else "Cancellation requested by user."
        )
        cancel_fields: Dict[str, Any] = {
            "status": "cancelled",
            "current_stage": "cancelled",
            "stop_reason": cancel_stop_reason,
            "error_message": None,
            "completed_at": now,
            **_CLEARED_FINALIZATION_FIELDS,
        }
        if snapshot_fields:
            cancel_fields.update(snapshot_fields)

        updated_cancel = (
            db.query(Run)
            .filter(Run.id == run_id, Run.status == "running")
            .update(cancel_fields, synchronize_session=False)
        )
        if updated_cancel == 1:
            payload = {"status": "cancelled", **(event_payload or {})}
            db.add(
                RunEvent(
                    run_id=run_id,
                    event_type="run_cancelled",
                    stage="cancelled",
                    summary=sanitize_text(cancel_stop_reason, max_length=512),
                    payload_json=redact_dict(payload),
                )
            )
            db.commit()
            return True, "cancelled"

        db.rollback()
        row = db.query(Run.status).filter(Run.id == run_id).first()
        return False, (row[0] if row is not None else "cancelled")


def recover_interrupted_runs(
    session_factory: sessionmaker,
    stale_after_seconds: Optional[int] = None,
) -> int:
    """Atomically mark leftover 'running' jobs from a crashed worker as failed or cancelled."""
    now = _utcnow()
    with session_factory() as db:
        query = db.query(Run).filter(Run.status == "running")
        if stale_after_seconds is not None:
            cutoff = now - timedelta(seconds=stale_after_seconds)
            query = query.filter(Run.started_at.isnot(None), Run.started_at < cutoff)

        interrupted_ids = [row[0] for row in query.with_entities(Run.id).all()]

    count = 0
    for run_id in interrupted_ids:
        updated_now, _ = _commit_atomic_terminal_state(
            session_factory=session_factory,
            run_id=run_id,
            target_status="failed",
            stop_reason="Worker interrupted before completion.",
            error_message="Run interrupted by worker restart or crash.",
            event_type="run_failed",
        )
        if updated_now:
            count += 1
    return count


def _apply_child_resource_limits(
    max_memory_mb: int,
    max_wall_clock_seconds: int,
    max_cpu_seconds: Optional[int] = None,
) -> None:
    """Apply OS CPU (soft catchable SIGXCPU + hard grace cap) and memory limits inside an isolated child."""
    try:
        import resource

        soft_cpu = max(30, int(max_cpu_seconds or (int(max_wall_clock_seconds) + 30)))
        hard_cpu = soft_cpu + 20
        resource.setrlimit(resource.RLIMIT_CPU, (soft_cpu, hard_cpu))
        if sys.platform.startswith("linux"):
            mem_bytes = int(max_memory_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        # Platform-specific rlimit restrictions should not abort execution
        pass


def _try_read_sample_image_bytes(profile_meta: Optional[Dict[str, Any]]) -> Optional[bytes]:
    """Read first sample image bytes from a ZIP archive source when available for parity checking."""
    meta = profile_meta or {}
    src = meta.get("source_archive_path") or meta.get("archive_path")
    if not src:
        return None
    arch_path = Path(str(src))
    if not arch_path.exists() or arch_path.suffix.lower() != ".zip":
        return None
    try:
        import zipfile

        with zipfile.ZipFile(arch_path, "r") as zf:
            for name in zf.namelist():
                low = name.lower()
                if not name.endswith("/") and low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                    data = zf.read(name)
                    if 0 < len(data) <= 4_000_000:
                        return data
    except Exception:
        return None
    return None


def _finalize_with_phase5(
    run_id: str,
    best_cand_obj: CandidateResult,
    df: Any,
    split_data: Dict[str, Any],
    target_column: str,
    feature_columns: Any,
    task_type: str,
    primary_metric: str,
    random_seed: int,
    artifact_dir: Path,
    mlflow_tracking_uri: str,
    fit_counter: Optional[Dict[str, int]],
    modality: str,
    modality_config: Dict[str, Any],
    profile_meta: Optional[Dict[str, Any]] = None,
    diag_payload: Optional[Dict[str, Any]] = None,
    transformation_history: Optional[Any] = None,
    resource_report: Optional[Dict[str, Any]] = None,
    beats_baseline_ok: bool = True,
) -> Dict[str, Any]:
    sample_img = _try_read_sample_image_bytes(profile_meta) if modality == "image_archive" else None
    meta = profile_meta or {}
    dataset_fp = str(meta.get("file_hash") or meta.get("sha256") or "") or None
    dup_rep = (diag_payload or {}).get("duplicate_report") or split_data.get("duplicate_report") or meta.get("duplicates")
    with limit_numerical_threads(ESTIMATOR_N_JOBS):
        return finalize_and_evaluate(
            run_id=run_id,
            best_candidate=best_cand_obj,
            df=df,
            train_indices=split_data["train_indices"],
            val_indices=split_data["val_indices"],
            test_indices=split_data["test_indices"],
            target_column=target_column,
            feature_columns=list(feature_columns),
            task_type=task_type,  # type: ignore[arg-type]
            primary_metric=primary_metric,  # type: ignore[arg-type]
            random_seed=random_seed,
            artifact_dir=artifact_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            fit_counter=fit_counter,
            modality=modality,
            modality_config=modality_config,
            dataset_fingerprint=dataset_fp,
            group_column=split_data.get("group_column"),
            data_profile=meta,
            data_diagnosis=diag_payload,
            duplicate_report=dup_rep,
            transformation_history=list(transformation_history or []),
            resource_report=resource_report,
            beats_baseline_ok=beats_baseline_ok,
            sample_image_bytes=sample_img,
        )


def _finalize_recovered_best_candidate(
    run_id: str,
    best_candidate_dict: Dict[str, Any],
    session_factory: sessionmaker,
    app_settings: Settings,
    fit_counter: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Persist and evaluate the already-validated best candidate cleanly after child resource exhaustion."""
    try:
        with session_factory() as db:
            run = db.query(Run).filter(Run.id == run_id).first()
            if run is None:
                return None
            dataset = db.query(Dataset).filter(Dataset.id == run.dataset_id).first()
            config = db.query(DatasetConfiguration).filter(DatasetConfiguration.id == run.configuration_id).first()
            if dataset is None or config is None:
                return None
            dataset_file_path = dataset.file_path
            profile_meta = dataset.profile_json or {}
            modality = str(profile_meta.get("modality", "tabular"))
            modality_config = dict(profile_meta.get("modality_config") or {})
            splits_path = Path(config.splits_artifact_path)
            target_column = config.target_column
            task_type = config.task_type
            primary_metric = config.primary_metric
            excluded_columns = set(config.excluded_columns or [])
            random_seed = config.random_seed

        df = load_and_validate_csv(
            dataset_file_path,
            max_rows=app_settings.max_rows,
            max_columns=app_settings.max_columns,
        )
        split_data = json.loads(splits_path.read_text(encoding="utf-8"))
        feature_columns = [c for c in df.columns if c != target_column and c not in excluded_columns]
        best_cand_obj = CandidateResult.model_validate(best_candidate_dict)
        return _finalize_with_phase5(
            run_id=run_id,
            best_cand_obj=best_cand_obj,
            df=df,
            split_data=split_data,
            target_column=target_column,
            feature_columns=feature_columns,
            task_type=task_type,
            primary_metric=primary_metric,
            random_seed=random_seed,
            artifact_dir=app_settings.artifact_dir,
            mlflow_tracking_uri=app_settings.mlflow_tracking_uri,
            fit_counter=fit_counter,
            modality=modality,
            modality_config=modality_config,
            profile_meta=profile_meta,
            resource_report={"sigxcpu_observed": True, "recovered_best_candidate": True},
        )
    except Exception as exc:
        logger.warning(
            "Recovery finalization failed after resource limit exhaustion",
            extra={"extra_fields": {"run_id": run_id, "error": sanitize_text(str(exc), 200)}},
        )
        return None


def _extract_phase4_state(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Extract sanitized Phase 4 agent memory for atomic checkpointing and UI inspection."""
    cands = list(snapshot.get("candidate_results") or [])
    raw_base = snapshot.get("raw_baseline_candidate")
    best_cand = snapshot.get("best_candidate")
    ref_base = next((c for c in cands if not c.get("is_baseline") and c.get("candidate_id") != (raw_base or {}).get("candidate_id")), None)
    return {
        "modality": snapshot.get("modality", "tabular"),
        "prioritized_issues": snapshot.get("prioritized_issues", []),
        "current_hypothesis": snapshot.get("current_hypothesis"),
        "execution_plan": snapshot.get("execution_plan", []),
        "transformation_history": snapshot.get("transformation_history", []),
        "accepted_operations": snapshot.get("accepted_operations", []),
        "rejected_operations": snapshot.get("rejected_operations", []),
        "resolved_issues": snapshot.get("resolved_issues", []),
        "unresolved_issues": snapshot.get("unresolved_issues", []),
        "model_diagnostics": snapshot.get("model_diagnostics"),
        "error_diagnosis": snapshot.get("model_diagnostics"),
        "raw_baseline_candidate": raw_base,
        "raw_baseline_candidate_id": (raw_base or {}).get("candidate_id") or next((c.get("candidate_id") for c in cands if c.get("is_baseline")), None),
        "baseline_candidate_id": (ref_base or {}).get("candidate_id") or next((c.get("candidate_id") for c in cands if c.get("is_baseline")), None),
        "best_candidate_id": (best_cand or {}).get("candidate_id"),
        "last_corrective_action": snapshot.get("last_corrective_action"),
        "termination_category": snapshot.get("termination_category"),
        "termination_reason": snapshot.get("stop_reason"),
        "remaining_budget": snapshot.get("remaining_budget", {}),
        "status": snapshot.get("status"),
        "stop_reason": snapshot.get("stop_reason"),
    }


def _load_saved_agent_state_file(artifact_dir: Path, run_id: str) -> Optional[Dict[str, Any]]:
    target = artifact_dir / "runs" / run_id / "agent_state.json"
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _execute_deterministic_fallback_state(
    *,
    initial_state: Dict[str, Any],
    tools: ToolRegistry,
    X_train: Any,
    feature_columns: Any,
    task_type: str,
    primary_metric: str,
    signal_diag: Dict[str, Any],
    random_seed: int,
    preflight: Dict[str, Any],
    emit_event: Any,
    is_cancelled: Any,
    persist_state: Any,
) -> Dict[str, Any]:
    """Run deterministic baseline + evidence-driven preprocessing cleanly when live LLM API is unreachable."""
    state = dict(initial_state)
    cands = list(state.get("candidate_results") or [])
    consumed = dict(state.get("consumed_budget") or ConsumedBudget().model_dump())
    budget = dict(state.get("budget") or {})
    start_t = float(state.get("start_time") or time.monotonic())
    start_cpu = float(state.get("start_cpu_time") or time.process_time())

    if not state.get("prioritized_issues"):
        state["prioritized_issues"] = prioritize_data_issues(
            signal_diagnostics=signal_diag,
            diagnosis_payload=state.get("diagnosis_payload"),
            modality=str(state.get("modality") or "tabular"),
        )
        state["unresolved_issues"] = [str(it["issue"]) for it in state["prioritized_issues"]]

    def _refresh_budget() -> None:
        consumed["elapsed_seconds"] = round(max(0.0, time.monotonic() - start_t), 4)
        consumed["cpu_seconds"] = round(max(0.0, time.process_time() - start_cpu), 4)
        consumed["estimator_fits"] = int(tools.fit_counter.get("attempted_fits", 0))
        state["consumed_budget"] = dict(consumed)
        state["remaining_budget"] = {
            "candidates_remaining": max(0, int(budget.get("max_candidates", 20)) - int(consumed.get("candidates_run", 0))),
            "tuning_trials_remaining": max(0, int(budget.get("max_tuning_trials", 100)) - int(consumed.get("tuning_trials_used", 0))),
            "llm_calls_remaining": max(0, int(budget.get("max_llm_calls", 50)) - int(consumed.get("llm_calls_used", 0))),
            "wall_clock_remaining_seconds": max(0.0, float(budget.get("max_wall_clock_seconds", 3600)) - consumed["elapsed_seconds"]),
        }

    # 1. Mandatory baseline if not already preserved from resume
    if not cands and not is_cancelled():
        base_res = tools.run_train_candidate(candidate_index=0, payload=TrainCandidateInput(model_family="dummy_baseline"))
        cands.append(base_res.model_dump())
        consumed["candidates_run"] = int(consumed.get("candidates_run", 0)) + 1
        consumed["tuning_trials_used"] = int(consumed.get("tuning_trials_used", 0)) + 1
        emit_event("tool_completed", "baseline", f"Baseline dummy_baseline complete: val {primary_metric}={base_res.primary_val_score:.4f}.", {"candidate_id": base_res.candidate_id})

    # 2. Raw-feature tree baseline anchor if not present
    if state.get("raw_baseline_candidate") is None and not is_cancelled():
        try:
            raw_res = tools.run_train_candidate(
                candidate_index=len(cands),
                payload=TrainCandidateInput(model_family="decision_tree", preprocessing=raw_representation_config()),
            )
            raw_dump = raw_res.model_dump()
            raw_dump["acceptance_status"] = "baseline"
            raw_dump["acceptance_reason"] = "Unmodified raw-feature tree anchor (deterministic fallback)."
            cands.append(raw_dump)
            state["raw_baseline_candidate"] = raw_dump
            consumed["candidates_run"] = int(consumed.get("candidates_run", 0)) + 1
            consumed["tuning_trials_used"] = int(consumed.get("tuning_trials_used", 0)) + 1
        except Exception:
            pass

    # 3. Deterministic evidence-driven data-centric preprocessing pipeline evaluation
    if not is_cancelled():
        spec = build_evidence_driven_pipeline_spec(
            signal_diagnostics=signal_diag,
            task_type=task_type,
            feature_columns=list(feature_columns),
            X_train=X_train,
            random_seed=random_seed,
        )
        ref_est = "logistic_regression" if task_type == "classification" else "ridge"
        hyp = PreprocessingHypothesis(
            identified_problem=str((state["prioritized_issues"][0]["issue"]) if state.get("prioritized_issues") else "baseline_preparation"),
            supporting_evidence="Training-only EDA & signal diagnostics (deterministic offline fallback)",
            proposed_operation=str(spec.steps[-1].operation),
            affected_target="all_features",
            expected_improvement="Address diagnosed data-quality issues independently of LLM availability",
            acceptance_criteria="Beat dummy baseline with verified training-only transforms",
            rejection_criteria="Preserve simpler baseline if validation degrades",
        )
        try:
            dc_res = tools.run_evaluate_pipeline(
                candidate_index=len(cands),
                payload=EvaluatePipelineInput(
                    hypothesis=hyp,
                    pipeline_spec=spec,
                    reference_estimator=ref_est,  # type: ignore[arg-type]
                ),
            )
            dc_dump = dc_res.model_dump()
            dc_dump["acceptance_status"] = "accepted"
            dc_dump["acceptance_reason"] = "Deterministic evidence-driven preprocessing fallback."
            cands.append(dc_dump)
            state["accepted_operations"] = [
                {"operation": st.operation, "params": st.params or {}, "candidate_id": dc_res.candidate_id}
                for st in spec.steps
            ]
            consumed["candidates_run"] = int(consumed.get("candidates_run", 0)) + 1
            consumed["tuning_trials_used"] = int(consumed.get("tuning_trials_used", 0)) + 1
            emit_event(
                "pipeline_accepted",
                "evaluating",
                f"Deterministic preprocessing fallback '{dc_res.candidate_id}' complete: val {primary_metric}={dc_res.primary_val_score:.4f}.",
                {"candidate_id": dc_res.candidate_id, "operations": [s.operation for s in spec.steps]},
            )
        except Exception as exc:
            err_clean = sanitize_text(str(exc), max_length=250)
            state["errors"] = list(state.get("errors") or []) + [err_clean]
            emit_event("tool_failed", "evaluating", f"Deterministic preprocessing step failed: {err_clean}", {"error": err_clean})

    state["candidate_results"] = cands
    if cands:
        parsed = [CandidateResult.model_validate(c) for c in cands]
        best_obj = select_best_pipeline_candidate(parsed, primary_metric=primary_metric)  # type: ignore[arg-type]
        state["best_candidate"] = best_obj.model_dump()
    model_diag = diagnose_experiment_state(
        candidates=cands,
        signal_diagnostics=signal_diag,
        primary_metric=primary_metric,  # type: ignore[arg-type]
        min_baseline_improvement=float(state.get("min_baseline_improvement", 0.005)),
        raw_baseline_candidate=state.get("raw_baseline_candidate"),
    )
    state["model_diagnostics"] = model_diag
    state["baseline_gate_passed"] = bool(model_diag.get("meets_baseline_gate", True))
    _refresh_budget()
    err_cat = str(preflight.get("error_category") or "connectivity_failure")
    state["status"] = "cancelled" if is_cancelled() else ("completed" if state.get("best_candidate") is not None else "failed")
    state["termination_category"] = "llm_unavailable_fallback"
    state["stop_reason"] = (
        f"LLM provider unavailable ({err_cat}); completed deterministic data-centric preprocessing without consuming LLM budget."
    )
    state["plan"] = [
        f"Preflight failed ({err_cat}); preserved budget (0 LLM calls consumed)",
        "Completed deterministic EDA and evidence-driven preprocessing pipeline",
        "Preserved best validated pipeline for selective refinement & finalization",
    ]
    persist_state(state)
    return state


def _persist_agent_state_file(artifact_dir: Path, run_id: str, snapshot: Dict[str, Any]) -> None:
    run_state_dir = artifact_dir / "runs" / run_id
    run_state_dir.mkdir(parents=True, exist_ok=True)
    target = run_state_dir / "agent_state.json"
    tmp_path = run_state_dir / "agent_state.json.tmp"
    payload = _extract_phase4_state(snapshot)
    tmp_path.write_text(json.dumps(redact_dict(payload), indent=2, default=str), encoding="utf-8")
    tmp_path.replace(target)


def execute_run(
    run_id: str,
    session_factory: sessionmaker,
    app_settings: Settings,
    provider_override: Optional[LLMProvider] = None,
    already_claimed: bool = False,
    enable_pilot: Optional[bool] = None,
    enable_phase5_refinement: Optional[bool] = None,
) -> str:
    """Execute a single queued run using persisted dataset & split artifacts."""
    if not already_claimed:
        if not claim_run_atomically(run_id, session_factory):
            with session_factory() as chk_db:
                existing = chk_db.query(Run).filter(Run.id == run_id).first()
                if existing is None:
                    raise ValueError(f"Run '{run_id}' not found.")
                if existing.cancel_requested:
                    return "cancelled"
                return existing.status

    with session_factory() as db:
        run = db.query(Run).filter(Run.id == run_id).first()
        if run is None:
            raise ValueError(f"Run '{run_id}' not found.")
        cancel_early = bool(run.cancel_requested or run.status == "cancelled")

        dataset = db.query(Dataset).filter(Dataset.id == run.dataset_id).first()
        config = db.query(DatasetConfiguration).filter(DatasetConfiguration.id == run.configuration_id).first()
        missing_refs = dataset is None or config is None
        if not cancel_early and not missing_refs:
            dataset_id = dataset.id
            config_id = config.id
            dataset_file_path = dataset.file_path
            profile_meta = dataset.profile_json or {}
            dataset_modality = str(profile_meta.get("modality", "tabular"))
            dataset_modality_config = dict(profile_meta.get("modality_config") or {})
            splits_path = Path(config.splits_artifact_path)
            target_column = config.target_column
            task_type = config.task_type
            primary_metric = config.primary_metric
            excluded_columns = set(config.excluded_columns or [])
            random_seed = config.random_seed
            budget = RunBudget.model_validate(run.budget_json)
            objective = run.objective
            resumed_candidates = list(run.candidates_json or [])
            resumed_best_candidate = dict(run.best_candidate_json) if run.best_candidate_json else None
            resumed_consumed_budget = dict(run.consumed_budget_json or {})
            resumed_llm_usage = dict(run.llm_usage_json or {})
            resumed_plan = list(run.plan_json or [])
            resumed_diag_json = dict(run.diagnostics_json or {})

    if cancel_early:
        _, result_status = _commit_atomic_terminal_state(
            session_factory=session_factory,
            run_id=run_id,
            target_status="cancelled",
            stop_reason="Cancellation requested before execution.",
        )
        return result_status

    if missing_refs:
        _, result_status = _commit_atomic_terminal_state(
            session_factory=session_factory,
            run_id=run_id,
            target_status="failed",
            stop_reason="Associated dataset or configuration not found.",
            error_message="Associated dataset or configuration not found.",
            event_type="run_failed",
        )
        return result_status

    def emit_event(event_type: str, stage: str, summary: str, payload: Dict[str, Any]) -> None:
        with session_factory() as ev_db:
            ev_db.add(
                RunEvent(
                    run_id=run_id,
                    event_type=event_type,
                    stage=stage,
                    summary=sanitize_text(summary, max_length=512),
                    payload_json=redact_dict(payload),
                )
            )
            run_row = ev_db.query(Run).filter(Run.id == run_id).first()
            if run_row is not None:
                run_row.current_stage = stage
            ev_db.commit()

    def is_cancelled() -> bool:
        with session_factory() as chk_db:
            row = chk_db.query(Run.cancel_requested).filter(Run.id == run_id).first()
            return bool(row and row[0])

    def persist_state(snapshot: Dict[str, Any]) -> None:
        _persist_agent_state_file(app_settings.artifact_dir, run_id, snapshot)
        with session_factory() as st_db:
            run_row = st_db.query(Run).filter(Run.id == run_id).first()
            if run_row is None:
                return
            run_row.plan_json = snapshot.get("plan", [])
            run_row.consumed_budget_json = snapshot.get("consumed_budget", {})
            run_row.candidates_json = snapshot.get("candidate_results", [])
            run_row.best_candidate_json = snapshot.get("best_candidate")
            run_row.llm_usage_json = snapshot.get("llm_usage", {})
            st_db.commit()

    fit_counter: Dict[str, int] = {"attempted_fits": 0}
    try:
        df = load_and_validate_csv(
            dataset_file_path,
            max_rows=app_settings.max_rows,
            max_columns=app_settings.max_columns,
        )
        split_data = json.loads(splits_path.read_text(encoding="utf-8"))
        train_indices = split_data["train_indices"]
        val_indices = split_data["val_indices"]
        # Explicitly never load test_indices during Phase 3 agent selection

        feature_columns = [c for c in df.columns if c != target_column and c not in excluded_columns]
        X_train = df.iloc[train_indices][feature_columns]
        X_val = df.iloc[val_indices][feature_columns]
        y_train, y_val = _prepare_targets(
            df.iloc[train_indices][target_column],
            df.iloc[val_indices][target_column],
            task_type=task_type,  # type: ignore[arg-type]
        )

        train_meta = compute_training_metadata_summary(X_train, y_train, task_type=task_type)
        signal_diag = compute_predictive_signal_diagnostics(
            X_train,
            y_train,
            task_type=task_type,  # type: ignore[arg-type]
            random_seed=random_seed,
        )
        validate_feature_and_target_readiness(
            X_train,
            y_train,
            task_type=task_type,  # type: ignore[arg-type]
            diagnostics=signal_diag,
        )
        diag_path = splits_path.with_name(f"{config_id}.diagnosis.json")
        if diag_path.exists():
            structured_diag = DataQualityDiagnosis.model_validate_json(
                diag_path.read_text(encoding="utf-8")
            )
        else:
            parsed_profile: Optional[DatasetProfile] = None
            if profile_meta and "columns" in profile_meta:
                try:
                    parsed_profile = DatasetProfile.model_validate(profile_meta)
                except Exception:
                    parsed_profile = None
            structured_diag = build_structured_data_diagnosis(
                df=df,
                train_indices=train_indices,
                target_column=target_column,
                feature_columns=feature_columns,
                task_type=task_type,  # type: ignore[arg-type]
                profile=parsed_profile,
                group_column=split_data.get("group_column"),
                time_column=split_data.get("time_column"),
                split_column=split_data.get("split_column"),
                split_strategy=split_data.get("split_strategy"),
                dataset_id=dataset_id,
                configuration_id=config_id,
                random_seed=random_seed,
            )
        diag_payload = structured_diag.model_dump()
        signal_diag["contradictory_samples"] = diag_payload["contradictory_samples"]
        signal_diag["missing_and_invalid_summary"] = diag_payload["missing_and_invalid_summary"]
        signal_diag["structured_findings"] = diag_payload["findings"]
        if diag_payload.get("image_diagnostics") is not None:
            signal_diag["image_diagnostics"] = diag_payload["image_diagnostics"]
        n_issues = max(len(signal_diag.get("eda_diagnosis", [])), len(diag_payload.get("findings", [])))
        emit_event(
            "signal_diagnostics",
            "diagnostics",
            f"Training-only EDA & signal diagnostics complete: signal_strength={signal_diag['signal_strength']}, findings={n_issues}.",
            signal_diag,
        )
        requested_llm = dict(resumed_llm_usage or {})
        provider: LLMProvider = provider_override or create_llm_provider(
            app_settings=app_settings,
            provider_override=requested_llm.get("provider"),
            model_override=requested_llm.get("model"),
        )

        resolved_pilot = (provider_override is None) if enable_pilot is None else bool(enable_pilot)
        initial_state = create_initial_agent_state(
            run_id=run_id,
            objective=objective,
            task_type=task_type,
            primary_metric=primary_metric,
            num_rows=len(df),
            num_features=len(feature_columns),
            numeric_feature_count=train_meta["numeric_feature_count"],
            categorical_feature_count=train_meta["categorical_feature_count"],
            budget=budget,
            missingness_summary=train_meta["missingness_summary"],
            cardinality_summary=train_meta["cardinality_summary"],
            class_balance=train_meta["class_balance"],
            signal_diagnostics=signal_diag,
            enable_pilot=resolved_pilot,
            min_baseline_improvement=app_settings.min_baseline_improvement,
            max_corrective_retries=app_settings.max_corrective_retries,
            max_unproductive_steps=app_settings.max_unproductive_steps,
            modality=dataset_modality,
            modality_config=dataset_modality_config,
            diagnosis_payload=diag_payload,
        )
        saved_disk_state = _load_saved_agent_state_file(app_settings.artifact_dir, run_id)
        saved_phase4 = resumed_diag_json.get("phase4_state") if isinstance(resumed_diag_json.get("phase4_state"), dict) else None
        resumed_cp = saved_disk_state or saved_phase4
        if resumed_candidates or resumed_cp:
            initial_state = hydrate_resumed_agent_state(
                initial_state,
                checkpoint=resumed_cp,
                candidates=resumed_candidates,
                best_candidate=resumed_best_candidate,
                consumed_budget=resumed_consumed_budget,
                llm_usage=requested_llm,
                plan=resumed_plan,
            )

        tools = ToolRegistry(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            task_type=task_type,  # type: ignore[arg-type]
            primary_metric=primary_metric,  # type: ignore[arg-type]
            cv_folds=5,
            random_seed=random_seed,
            is_cancelled=is_cancelled,
            deadline=initial_state["deadline"],
            cpu_deadline=initial_state["cpu_deadline"],
            fit_counter=fit_counter,
            modality=dataset_modality,
        )

        # Lightweight provider connectivity check prior to launching LLM planning calls
        preflight = provider.check_connectivity(timeout_seconds=5.0)

        emit_event(
            "provider_connectivity",
            "planning",
            f"LLM provider connectivity {'passed' if preflight.get('ok') else 'failed'} ({preflight.get('provider')}/{preflight.get('model')}).",
            {k: v for k, v in preflight.items() if k != "api_key"},
        )

        used_deterministic_fallback = False
        if not preflight.get("ok") and provider_override is None:
            used_deterministic_fallback = True
            emit_event(
                "llm_fallback",
                "planning",
                f"LLM provider unavailable ({preflight.get('error_category')}); continuing with deterministic data-centric preprocessing without consuming LLM budget.",
                {"connectivity": preflight},
            )
            final_state = _execute_deterministic_fallback_state(
                initial_state=initial_state,
                tools=tools,
                X_train=X_train,
                feature_columns=feature_columns,
                task_type=task_type,
                primary_metric=primary_metric,
                signal_diag=signal_diag,
                random_seed=random_seed,
                preflight=preflight,
                emit_event=emit_event,
                is_cancelled=is_cancelled,
                persist_state=persist_state,
            )
        else:
            graph = build_automl_graph(
                provider=provider,
                tools=tools,
                emit_event=emit_event,
                is_cancelled=is_cancelled,
                persist_state=persist_state,
            )
            final_state = graph.invoke(initial_state, config={"recursion_limit": 100})
        final_status = final_state.get("status", "failed")
        stop_reason = final_state.get("stop_reason")

        if is_cancelled() or final_status == "cancelled":
            final_status = "cancelled"
            stop_reason = stop_reason or "Cancellation requested by user."
        elif final_status == "running":
            # Guard against unexpected exit without explicit terminal status
            final_status = "failed"
            stop_reason = stop_reason or "Agent exited without reaching a valid terminal state."

        best_candidate_dict = final_state.get("best_candidate")
        outcome = final_state.get("outcome", "model_selected")
        if final_status == "completed" and best_candidate_dict is None and outcome != "no_satisfactory_model":
            final_status = "failed"
            stop_reason = "Run ended without a valid candidate model."

        run_p5_refinement = (
            enable_phase5_refinement
            if enable_phase5_refinement is not None
            else (provider_override is None and resolved_pilot)
        )
        phase5_summary: Optional[Dict[str, Any]] = None
        if (
            run_p5_refinement
            and final_status == "completed"
            and outcome != "no_satisfactory_model"
            and final_state.get("baseline_gate_passed", True)
            and best_candidate_dict is not None
            and not is_cancelled()
        ):
            consumed_now = dict(final_state.get("consumed_budget") or {})
            rem_cand = max(0, int(budget.max_candidates) - int(consumed_now.get("candidates_run", 0)))
            rem_trials = max(0, int(budget.max_tuning_trials) - int(consumed_now.get("tuning_trials_used", 0)))
            unresolved_critical = any(
                it.get("status") != "resolved"
                and str(it.get("severity", "")).lower() in ("critical", "high")
                and str(it.get("issue", "")) in ("missing_values", "invalid_numeric_values", "leakage_suspects", "duplicate_rows")
                for it in (final_state.get("prioritized_issues") or [])
            )
            if rem_cand >= 1 and rem_trials >= 1:
                phase5_summary = run_phase5_selective_refinement(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    task_type=task_type,  # type: ignore[arg-type]
                    primary_metric=primary_metric,  # type: ignore[arg-type]
                    candidates=list(final_state.get("candidate_results") or []),
                    raw_baseline=final_state.get("raw_baseline_candidate"),
                    signal_diagnostics=signal_diag,
                    unresolved_issues=list(final_state.get("unresolved_issues") or []),
                    cv_folds=5,
                    random_seed=random_seed,
                    remaining_candidates=rem_cand,
                    remaining_tuning_trials=rem_trials,
                    has_unresolved_critical_defect=unresolved_critical,
                    baseline_gate_passed=bool(final_state.get("baseline_gate_passed", True)),
                    is_cancelled=is_cancelled,
                    deadline=initial_state.get("deadline"),
                    cpu_deadline=initial_state.get("cpu_deadline"),
                    fit_counter=fit_counter,
                    modality=dataset_modality,
                )
                final_state["candidate_results"] = phase5_summary["candidates"]
                if phase5_summary.get("best_candidate") is not None:
                    best_candidate_dict = phase5_summary["best_candidate"]
                    final_state["best_candidate"] = best_candidate_dict
                consumed_now["candidates_run"] = int(consumed_now.get("candidates_run", 0)) + int(phase5_summary["new_candidates_evaluated"])
                consumed_now["tuning_trials_used"] = int(consumed_now.get("tuning_trials_used", 0)) + int(phase5_summary["tuning_trials_used"])
                final_state["consumed_budget"] = consumed_now
                emit_event(
                    "tool_completed",
                    "selecting",
                    f"Phase 5 selective refinement evaluated {phase5_summary['new_candidates_evaluated']} candidate(s); best={best_candidate_dict['candidate_id']}.",
                    {k: v for k, v in phase5_summary.items() if k not in ("candidates", "best_candidate")},
                )

        consumed_snapshot = dict(final_state.get("consumed_budget") or {})
        consumed_snapshot["estimator_fits"] = max(
            int(consumed_snapshot.get("estimator_fits", 0)),
            int(fit_counter.get("attempted_fits", 0)),
        )
        resource_report_payload = {
            "wall_clock_seconds": round(float(consumed_snapshot.get("elapsed_seconds", 0.0)), 4),
            "cpu_seconds": round(float(consumed_snapshot.get("cpu_seconds", 0.0)), 4),
            "max_wall_clock_seconds": int(budget.max_wall_clock_seconds),
            "max_cpu_seconds": int(budget.max_cpu_seconds or budget.max_wall_clock_seconds),
            "max_worker_memory_mb": int(app_settings.max_worker_memory_mb),
            "candidates_run": int(consumed_snapshot.get("candidates_run", 0)),
            "max_candidates": int(budget.max_candidates),
            "tuning_trials_used": int(consumed_snapshot.get("tuning_trials_used", 0)),
            "max_tuning_trials": int(budget.max_tuning_trials),
            "estimator_fits_total": int(consumed_snapshot["estimator_fits"]),
            "llm_calls_used": int(consumed_snapshot.get("llm_calls_used", 0)),
            "sigxcpu_observed": False,
        }

        finalization_result: Optional[Dict[str, Any]] = None
        if (
            final_status in ("completed", "budget_exhausted")
            and outcome != "no_satisfactory_model"
            and best_candidate_dict is not None
            and not is_cancelled()
        ):
            emit_event(
                "tool_started",
                "finalizing",
                "Freezing best configuration, running dev calibration & stability checks, refitting train+val, evaluating test once, and verifying parity.",
                {"candidate_id": best_candidate_dict["candidate_id"]},
            )
            best_cand_obj = CandidateResult.model_validate(best_candidate_dict)
            cands_list = list(final_state.get("candidate_results") or [])
            non_baseline_tried = any(not c.get("is_baseline") for c in cands_list)
            beats_baseline_flag = (
                bool(final_state.get("baseline_gate_passed", True))
                and outcome != "no_satisfactory_model"
                and (not non_baseline_tried or best_cand_obj.model_family != "dummy_baseline")
            )
            finalization_result = _finalize_with_phase5(
                run_id=run_id,
                best_cand_obj=best_cand_obj,
                df=df,
                split_data=split_data,
                target_column=target_column,
                feature_columns=feature_columns,
                task_type=task_type,
                primary_metric=primary_metric,
                random_seed=random_seed,
                artifact_dir=app_settings.artifact_dir,
                mlflow_tracking_uri=app_settings.mlflow_tracking_uri,
                fit_counter=fit_counter,
                modality=dataset_modality,
                modality_config=dataset_modality_config,
                profile_meta=profile_meta,
                diag_payload=diag_payload,
                transformation_history=final_state.get("transformation_history"),
                resource_report=resource_report_payload,
                beats_baseline_ok=beats_baseline_flag,
            )
            emit_event(
                "tool_completed",
                "finalizing",
                f"Finalized '{best_cand_obj.model_family}', parity={finalization_result['training_serving_parity']['passed']}, state={finalization_result['reliability_validation']['approval_state']}.",
                {
                    "test_metrics": finalization_result["test_metrics"],
                    "mlflow_run_id": finalization_result["mlflow_run_id"],
                    "training_serving_parity_passed": finalization_result["training_serving_parity"]["passed"],
                    "approval_state": finalization_result["reliability_validation"]["approval_state"],
                },
            )

        if is_cancelled():
            final_status = "cancelled"
            stop_reason = "Cancellation requested by user."
            finalization_result = None
        elif final_status == "completed" and outcome == "no_satisfactory_model":
            finalization_result = None
        elif final_status == "completed" and finalization_result is None:
            final_status = "failed"
            stop_reason = "Finalization failed to produce a validated model."

        llm_usage = dict(final_state.get("llm_usage", {}))
        llm_usage["provider"] = provider.provider_name if provider is not None else str(preflight.get("provider") or app_settings.llm_provider)
        llm_usage["model"] = provider.model_name if provider is not None else str(preflight.get("model") or "unknown")
        llm_usage["connectivity_check"] = {k: v for k, v in preflight.items() if k != "api_key"}
        if used_deterministic_fallback:
            llm_usage["fallback_mode"] = "deterministic_data_centric"
        consumed_budget = dict(final_state.get("consumed_budget", {}))
        consumed_budget["estimator_fits"] = max(
            int(consumed_budget.get("estimator_fits", 0)),
            int(fit_counter.get("attempted_fits", 0)),
        )
        errors = final_state.get("errors", [])
        err_msg = "; ".join(errors) if final_status == "failed" and errors else None
        snapshot_fields: Dict[str, Any] = {
            "plan_json": final_state.get("plan", []),
            "consumed_budget_json": consumed_budget,
            "candidates_json": final_state.get("candidate_results", []),
            "best_candidate_json": best_candidate_dict,
            "llm_usage_json": llm_usage,
        }
        _persist_agent_state_file(app_settings.artifact_dir, run_id, final_state)
        phase4_summary = _extract_phase4_state(final_state)
        if outcome == "no_satisfactory_model":
            diag_summary = final_state.get("model_diagnostics") or diagnose_experiment_state(
                candidates=final_state.get("candidate_results", []),
                signal_diagnostics=signal_diag,
                primary_metric=primary_metric,  # type: ignore[arg-type]
                min_baseline_improvement=app_settings.min_baseline_improvement,
                raw_baseline_candidate=final_state.get("raw_baseline_candidate"),
            )
            snapshot_fields["diagnostics_json"] = {
                "type": "no_satisfactory_model",
                "outcome": "no_satisfactory_model",
                "signal_diagnostics": signal_diag,
                "issues": diag_summary.get("issues", []),
                "recommendations": diag_summary.get("recommendations", []),
                "best_improvement_over_baseline": diag_summary.get("best_improvement_over_baseline", 0.0),
                "phase4_state": phase4_summary,
            }
        elif finalization_result is not None:
            finalization_result["diagnostics"]["signal_diagnostics"] = signal_diag
            finalization_result["diagnostics"]["phase4_state"] = phase4_summary
            if phase5_summary is not None:
                finalization_result["diagnostics"]["phase5_selection"] = {
                    k: v for k, v in phase5_summary.items() if k not in ("candidates", "best_candidate")
                }
        _, final_status = _commit_atomic_terminal_state(
            session_factory=session_factory,
            run_id=run_id,
            target_status=final_status,
            stop_reason=stop_reason,
            error_message=err_msg,
            snapshot_fields=snapshot_fields,
            finalization_result=finalization_result,
        )

        return final_status

    except Exception as exc:
        err_clean = sanitize_text(str(exc), max_length=400)
        logger.exception("Run execution failed", extra={"extra_fields": {"run_id": run_id}})
        _, resulting_status = _commit_atomic_terminal_state(
            session_factory=session_factory,
            run_id=run_id,
            target_status="failed",
            stop_reason="Unhandled execution error.",
            error_message=err_clean,
            event_type="run_failed",
            event_payload={"error": err_clean},
        )
        return resulting_status


def _on_child_sigxcpu(_signum, _frame) -> None:
    """Handle SIGXCPU inside child process so Optuna/CV unwinds cleanly and preserves best model."""
    mark_cpu_signal_exceeded()


def _isolated_child_entry(run_id: str, settings_json: str) -> None:
    """Entrypoint executed inside a dedicated OS child process."""
    configure_single_thread_runtime_env()
    reset_cpu_signal_flag()
    if hasattr(signal, "SIGXCPU"):
        signal.signal(signal.SIGXCPU, _on_child_sigxcpu)

    child_settings = Settings.model_validate_json(settings_json)
    configure_logging(child_settings.log_level)

    engine = create_db_engine(child_settings.database_url)
    ChildSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with ChildSession() as db:
        run_row = db.query(Run).filter(Run.id == run_id).first()
        bjson = (run_row.budget_json or {}) if run_row else {}
        wall_limit = int(bjson.get("max_wall_clock_seconds", child_settings.max_wall_clock_seconds))
        cpu_limit = bjson.get("max_cpu_seconds")
        resolved_cpu = int(cpu_limit) if cpu_limit is not None else wall_limit
    _apply_child_resource_limits(child_settings.max_worker_memory_mb, wall_limit, max_cpu_seconds=resolved_cpu)
    try:
        with limit_numerical_threads(ESTIMATOR_N_JOBS):
            execute_run(
                run_id=run_id,
                session_factory=ChildSession,
                app_settings=child_settings,
                already_claimed=True,
            )
    finally:
        engine.dispose()


def run_isolated_job(
    run_id: str,
    session_factory: sessionmaker,
    app_settings: Settings,
    timeout_grace_seconds: float = 5.0,
) -> str:
    """Execute a claimed run in an isolated child process with hard timeout & termination fallback."""
    configure_single_thread_runtime_env()
    with session_factory() as db:
        run_row = db.query(Run).filter(Run.id == run_id).first()
        if run_row is None:
            raise ValueError(f"Run '{run_id}' not found.")
        wall_limit = float(
            run_row.budget_json.get("max_wall_clock_seconds", app_settings.max_wall_clock_seconds)
            if run_row.budget_json
            else app_settings.max_wall_clock_seconds
        )

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_isolated_child_entry,
        args=(run_id, app_settings.model_dump_json()),
    )
    proc.start()

    start = time.monotonic()
    cancel_seen_at: Optional[float] = None
    terminated_reason: Optional[str] = None

    while proc.is_alive():
        proc.join(timeout=0.25)
        if not proc.is_alive():
            break

        now = time.monotonic()
        if now - start > wall_limit + timeout_grace_seconds:
            terminated_reason = "wall_clock_timeout"
            break

        with session_factory() as chk_db:
            row = chk_db.query(Run.cancel_requested).filter(Run.id == run_id).first()
            if row and row[0]:
                if cancel_seen_at is None:
                    cancel_seen_at = now
                elif now - cancel_seen_at > timeout_grace_seconds:
                    terminated_reason = "cancelled_forced"
                    break

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)

    with session_factory() as fin_db:
        run_row = fin_db.query(Run).filter(Run.id == run_id).first()
        if run_row is None:
            return "failed"
        current_status = run_row.status
        cancel_requested = bool(run_row.cancel_requested)
        best_cand_checkpoint = dict(run_row.best_candidate_json) if run_row.best_candidate_json else None

    if current_status != "running":
        return current_status

    sigxcpu_exit = -int(getattr(signal, "SIGXCPU", 24))
    recovery_finalization: Optional[Dict[str, Any]] = None

    if terminated_reason == "cancelled_forced" or cancel_requested:
        next_status = "cancelled"
        stop_msg = "Run terminated after cancellation request."
        err_msg = None
        ev_type = "run_cancelled"
    elif proc.exitcode == sigxcpu_exit:
        if best_cand_checkpoint is not None:
            recovery_finalization = _finalize_recovered_best_candidate(
                run_id=run_id,
                best_candidate_dict=best_cand_checkpoint,
                session_factory=session_factory,
                app_settings=app_settings,
            )
            next_status = "budget_exhausted"
            if recovery_finalization is not None:
                stop_msg = (
                    f"CPU time limit exceeded (SIGXCPU / exit code {sigxcpu_exit}); "
                    "preserved and finalized best validated candidate pipeline."
                )
            else:
                stop_msg = (
                    f"CPU time limit exceeded (SIGXCPU / exit code {sigxcpu_exit}); "
                    "preserved best validated candidate."
                )
            err_msg = None
            ev_type = "budget_exhausted"
        else:
            next_status = "failed"
            stop_msg = f"CPU time limit exceeded (SIGXCPU / exit code {sigxcpu_exit}) before any valid candidate completed."
            err_msg = f"Process terminated by OS CPU limit (SIGXCPU, exit code {sigxcpu_exit})."
            ev_type = "run_failed"
    elif terminated_reason == "wall_clock_timeout":
        if best_cand_checkpoint is not None:
            recovery_finalization = _finalize_recovered_best_candidate(
                run_id=run_id,
                best_candidate_dict=best_cand_checkpoint,
                session_factory=session_factory,
                app_settings=app_settings,
            )
        next_status = "budget_exhausted"
        stop_msg = (
            "Hard wall-clock timeout enforced by worker supervisor; preserved best validated pipeline."
            if recovery_finalization is not None
            else "Hard wall-clock timeout enforced by worker supervisor."
        )
        err_msg = None
        ev_type = "budget_exhausted"
    else:
        next_status = "failed"
        stop_msg = "Worker child process exited unexpectedly."
        err_msg = f"Child exit code: {proc.exitcode}"
        ev_type = "run_failed"

    _, resulting_status = _commit_atomic_terminal_state(
        session_factory=session_factory,
        run_id=run_id,
        target_status=next_status,
        stop_reason=stop_msg,
        error_message=err_msg,
        finalization_result=recovery_finalization,
        event_type=ev_type,
        event_payload={
            "exit_code": proc.exitcode,
            "sigxcpu": (proc.exitcode == sigxcpu_exit),
            "recovered_best_candidate": best_cand_checkpoint is not None,
        },
    )
    return resulting_status
