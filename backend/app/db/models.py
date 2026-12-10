import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _new_uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    """Uploaded CSV dataset metadata and profiling summary."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    num_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    num_columns: Mapped[int] = mapped_column(Integer, nullable=False)
    profile_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    configurations: Mapped[List["DatasetConfiguration"]] = relationship(
        "DatasetConfiguration",
        back_populates="dataset",
        cascade="all, delete-orphan",
    )


class DatasetConfiguration(Base):
    """Validated target/task configuration and reproducible data split artifact."""

    __tablename__ = "dataset_configurations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    target_column: Mapped[str] = mapped_column(String(255), nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), nullable=False)
    primary_metric: Mapped[str] = mapped_column(String(64), nullable=False)
    excluded_columns: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    split_strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    test_size: Mapped[float] = mapped_column(Float, nullable=False)
    val_size: Mapped[float] = mapped_column(Float, nullable=False)
    random_seed: Mapped[int] = mapped_column(Integer, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    val_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    test_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    splits_artifact_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    warnings_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="configurations")


class Run(Base):
    """Persisted AutoML experiment run, budget, agent state, and candidate results."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    configuration_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("dataset_configurations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued", index=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    current_stage: Mapped[str] = mapped_column(String(64), nullable=False, default="queued")

    plan_json: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    budget_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    consumed_budget_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    candidates_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    best_candidate_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    llm_usage_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    stop_reason: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Phase 4: Controlled finalization, held-out test metrics, explainability, and artifacts
    test_metrics_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    diagnostics_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    explanations_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    artifacts_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    mlflow_run_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    finalized_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    events: Mapped[List["RunEvent"]] = relationship(
        "RunEvent",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="RunEvent.id",
    )


class RunEvent(Base):
    """Chronological run progress and tool execution event for SSE streaming."""

    __tablename__ = "run_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(String(512), nullable=False)
    payload_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    run: Mapped["Run"] = relationship("Run", back_populates="events")


class ApprovedModel(Base):
    """Explicitly user-approved model available for validated predictions."""

    __tablename__ = "approved_models"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("runs.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    dataset_id: Mapped[str] = mapped_column(String(36), nullable=False)
    model_family: Mapped[str] = mapped_column(String(64), nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), nullable=False)
    primary_metric: Mapped[str] = mapped_column(String(64), nullable=False)
    input_schema_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    model_artifact_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    model_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    test_metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
