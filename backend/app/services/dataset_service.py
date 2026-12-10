import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.models import Dataset, DatasetConfiguration
from app.ml.diagnostics import build_structured_data_diagnosis
from app.ml.modalities import default_modality_registry
from app.ml.profiler import (
    DatasetValidationError,
    detect_training_leakage,
    load_and_validate_csv,
    profile_dataframe,
    validate_configuration,
)
from app.ml.splitter import (
    count_exact_feature_duplicates,
    create_reproducible_splits,
    save_split_artifact,
)
from app.schemas.dataset import (
    DataQualityDiagnosis,
    DataWarning,
    DatasetConfigurationResponse,
    DatasetConfigureRequest,
    DatasetListItem,
    DatasetProfile,
    DatasetResponse,
    SplitStrategy,
)

logger = get_logger(__name__)

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: Optional[str], ext: str = ".csv") -> str:
    base = Path(filename or f"dataset{ext}").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = f"dataset{ext}"
    if not cleaned.lower().endswith(ext):
        cleaned = f"{cleaned}{ext}"
    return cleaned[:255]


async def ingest_dataset(
    file: UploadFile,
    db: Session,
    app_settings: Settings,
) -> DatasetResponse:
    """Validate, store, and profile an uploaded CSV dataset or ZIP folder of images."""
    original_name = file.filename or ""
    try:
        adapter = default_modality_registry.resolve_for_filename(original_name)
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    source_ext = next(
        (ext for ext in adapter.supported_extensions if original_name.lower().endswith(ext)),
        adapter.supported_extensions[0],
    )
    dataset_id = str(uuid.uuid4())
    safe_name = _sanitize_filename(original_name, ext=source_ext)
    dataset_dir = app_settings.artifact_dir / "datasets" / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)
    raw_path = dataset_dir / "raw.csv"
    upload_path = raw_path if source_ext == ".csv" else (dataset_dir / f"raw{source_ext}")

    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB chunks to support up to 1 GB uploads safely
    try:
        with upload_path.open("wb") as out_f:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > app_settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {app_settings.max_upload_mb} MB.",
                    )
                out_f.write(chunk)
    except HTTPException:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise

    if total_bytes == 0:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file is empty.",
        )

    try:
        ingest_result = adapter.ingest(
            source_path=upload_path,
            output_csv_path=raw_path,
            app_settings=app_settings,
        )
        if ingest_result.cleanup_source:
            upload_path.unlink(missing_ok=True)
        df = ingest_result.df
        profile = profile_dataframe(
            df,
            modality=ingest_result.modality,
            modality_config=ingest_result.modality_config,
        )
    except DatasetValidationError as exc:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    record = Dataset(
        id=dataset_id,
        name=safe_name,
        file_path=str(raw_path),
        file_size_bytes=total_bytes,
        num_rows=profile.num_rows,
        num_columns=profile.num_columns,
        profile_json=profile.model_dump(),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    logger.info(
        "Dataset ingested",
        extra={
            "extra_fields": {
                "dataset_id": record.id,
                "num_rows": record.num_rows,
                "num_columns": record.num_columns,
            }
        },
    )

    return DatasetResponse(
        id=record.id,
        name=record.name,
        file_size_bytes=record.file_size_bytes,
        num_rows=record.num_rows,
        num_columns=record.num_columns,
        profile=profile,
        created_at=record.created_at,
    )


def list_datasets(db: Session) -> List[DatasetListItem]:
    """List uploaded datasets ordered by newest first."""
    records = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return [
        DatasetListItem(
            id=r.id,
            name=r.name,
            file_size_bytes=r.file_size_bytes,
            num_rows=r.num_rows,
            num_columns=r.num_columns,
            created_at=r.created_at,
        )
        for r in records
    ]


def get_dataset(dataset_id: str, db: Session) -> DatasetResponse:
    """Fetch a single dataset and its profile."""
    record = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    return DatasetResponse(
        id=record.id,
        name=record.name,
        file_size_bytes=record.file_size_bytes,
        num_rows=record.num_rows,
        num_columns=record.num_columns,
        profile=DatasetProfile.model_validate(record.profile_json),
        created_at=record.created_at,
    )


def _load_split_sidecar_metadata(splits_artifact_path: str, config_id: str) -> Dict[str, Optional[object]]:
    """Load split role metadata and Phase 1 diagnosis sidecar stored alongside the split JSON."""
    split_path = Path(splits_artifact_path)
    meta: Dict[str, Optional[object]] = {
        "group_column": None,
        "time_column": None,
        "split_column": None,
        "data_diagnosis": None,
    }
    if split_path.exists():
        try:
            raw_split = json.loads(split_path.read_text(encoding="utf-8"))
            meta["group_column"] = raw_split.get("group_column")
            meta["time_column"] = raw_split.get("time_column")
            meta["split_column"] = raw_split.get("split_column")
        except Exception:
            pass

    diag_path = split_path.with_name(f"{config_id}.diagnosis.json")
    if diag_path.exists():
        try:
            meta["data_diagnosis"] = DataQualityDiagnosis.model_validate_json(
                diag_path.read_text(encoding="utf-8")
            )
        except Exception:
            pass
    return meta


def configure_dataset(
    dataset_id: str,
    payload: DatasetConfigureRequest,
    db: Session,
    app_settings: Settings,
) -> DatasetConfigurationResponse:
    """Validate target/task configuration, detect training-only leakage/diagnosis, and persist fixed splits."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")

    profile = DatasetProfile.model_validate(dataset.profile_json)
    split_strategy: SplitStrategy = payload.split_strategy or (
        "stratified" if payload.task_type == "classification" else "random"
    )
    effective_excluded = list(
        dict.fromkeys(
            [
                *payload.excluded_columns,
                *(c for c in (payload.group_column, payload.split_column) if c),
            ]
        )
    )

    try:
        df = load_and_validate_csv(
            dataset.file_path,
            max_rows=app_settings.max_rows,
            max_columns=app_settings.max_columns,
        )
        for col_label, col_name in (
            ("group_column", payload.group_column),
            ("time_column", payload.time_column),
            ("split_column", payload.split_column),
        ):
            if col_name and col_name not in df.columns:
                raise DatasetValidationError(f"{col_label} '{col_name}' not found in dataset.")

        feature_columns = validate_configuration(
            df=df,
            target_column=payload.target_column,
            task_type=payload.task_type,
            excluded_columns=effective_excluded,
        )

        predefined_split_labels: Optional[List[str]] = None
        if split_strategy == "predefined" and payload.split_column is None:
            meta_sidecar = Path(dataset.file_path).parent / "image_meta.json"
            if meta_sidecar.exists():
                meta_raw = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                per_row = meta_raw.get("per_row") or []
                predefined_split_labels = [
                    str(r.get("split")) if r.get("split") is not None else "" for r in per_row
                ]

        train_idx, val_idx, test_idx = create_reproducible_splits(
            df=df,
            target_column=payload.target_column,
            task_type=payload.task_type,
            split_strategy=split_strategy,
            test_size=payload.test_size,
            val_size=payload.val_size,
            random_seed=payload.random_seed,
            feature_columns=feature_columns,
            group_column=payload.group_column,
            time_column=payload.time_column,
            split_column=payload.split_column,
            predefined_split_labels=predefined_split_labels,
        )
        warnings = detect_training_leakage(
            df_train=df.iloc[train_idx],
            target_column=payload.target_column,
            feature_columns=feature_columns,
        )
        dup_feat_count = count_exact_feature_duplicates(df, feature_columns)
        if dup_feat_count > 0 and split_strategy not in ("duplicate_aware", "group_aware"):
            warnings.append(
                DataWarning(
                    code="duplicate_feature_rows",
                    severity="medium",
                    message=(
                        f"Found {dup_feat_count} rows sharing identical feature values. "
                        "Consider split_strategy='duplicate_aware' to prevent train/test duplicate leakage."
                    ),
                )
            )
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    config_id = str(uuid.uuid4())
    split_path = save_split_artifact(
        artifact_dir=app_settings.artifact_dir,
        dataset_id=dataset.id,
        config_id=config_id,
        split_strategy=split_strategy,
        random_seed=payload.random_seed,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        group_column=payload.group_column,
        time_column=payload.time_column,
        split_column=payload.split_column,
    )

    data_diagnosis = build_structured_data_diagnosis(
        df=df,
        train_indices=train_idx,
        target_column=payload.target_column,
        feature_columns=feature_columns,
        task_type=payload.task_type,
        profile=profile,
        group_column=payload.group_column,
        time_column=payload.time_column,
        split_column=payload.split_column,
        split_strategy=split_strategy,
        dataset_id=dataset.id,
        configuration_id=config_id,
        random_seed=payload.random_seed,
    )
    diag_path = split_path.with_name(f"{config_id}.diagnosis.json")
    diag_path.write_text(data_diagnosis.model_dump_json(indent=2), encoding="utf-8")

    config_record = DatasetConfiguration(
        id=config_id,
        dataset_id=dataset.id,
        target_column=payload.target_column,
        task_type=payload.task_type,
        primary_metric=payload.primary_metric,
        excluded_columns=effective_excluded,
        split_strategy=split_strategy,
        test_size=payload.test_size,
        val_size=payload.val_size,
        random_seed=payload.random_seed,
        train_rows=len(train_idx),
        val_rows=len(val_idx),
        test_rows=len(test_idx),
        splits_artifact_path=str(split_path),
        warnings_json=[w.model_dump() for w in warnings],
    )
    db.add(config_record)
    db.commit()
    db.refresh(config_record)

    logger.info(
        "Dataset configured and split created",
        extra={
            "extra_fields": {
                "dataset_id": dataset.id,
                "config_id": config_record.id,
                "task_type": config_record.task_type,
                "split_strategy": config_record.split_strategy,
                "train_rows": config_record.train_rows,
                "val_rows": config_record.val_rows,
                "test_rows": config_record.test_rows,
            }
        },
    )

    return DatasetConfigurationResponse(
        id=config_record.id,
        dataset_id=config_record.dataset_id,
        target_column=config_record.target_column,
        task_type=config_record.task_type,  # type: ignore[arg-type]
        primary_metric=config_record.primary_metric,  # type: ignore[arg-type]
        excluded_columns=config_record.excluded_columns,
        feature_columns=feature_columns,
        split_strategy=config_record.split_strategy,  # type: ignore[arg-type]
        group_column=payload.group_column,
        time_column=payload.time_column,
        split_column=payload.split_column,
        test_size=config_record.test_size,
        val_size=config_record.val_size,
        random_seed=config_record.random_seed,
        train_rows=config_record.train_rows,
        val_rows=config_record.val_rows,
        test_rows=config_record.test_rows,
        warnings=warnings,
        data_diagnosis=data_diagnosis,
        created_at=config_record.created_at,
    )


def get_dataset_configuration(
    dataset_id: str,
    config_id: str,
    db: Session,
) -> DatasetConfigurationResponse:
    """Retrieve a persisted dataset configuration."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")

    config_record = (
        db.query(DatasetConfiguration)
        .filter(
            DatasetConfiguration.id == config_id,
            DatasetConfiguration.dataset_id == dataset_id,
        )
        .first()
    )
    if config_record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset configuration not found.")

    profile = DatasetProfile.model_validate(dataset.profile_json)
    excluded = set(config_record.excluded_columns)
    feature_columns = [
        c.name for c in profile.columns if c.name != config_record.target_column and c.name not in excluded
    ]
    sidecar = _load_split_sidecar_metadata(config_record.splits_artifact_path, config_record.id)

    return DatasetConfigurationResponse(
        id=config_record.id,
        dataset_id=config_record.dataset_id,
        target_column=config_record.target_column,
        task_type=config_record.task_type,  # type: ignore[arg-type]
        primary_metric=config_record.primary_metric,  # type: ignore[arg-type]
        excluded_columns=config_record.excluded_columns,
        feature_columns=feature_columns,
        split_strategy=config_record.split_strategy,  # type: ignore[arg-type]
        group_column=sidecar["group_column"],  # type: ignore[arg-type]
        time_column=sidecar["time_column"],  # type: ignore[arg-type]
        split_column=sidecar["split_column"],  # type: ignore[arg-type]
        test_size=config_record.test_size,
        val_size=config_record.val_size,
        random_seed=config_record.random_seed,
        train_rows=config_record.train_rows,
        val_rows=config_record.val_rows,
        test_rows=config_record.test_rows,
        warnings=[DataWarning.model_validate(w) for w in config_record.warnings_json],
        data_diagnosis=sidecar["data_diagnosis"],  # type: ignore[arg-type]
        created_at=config_record.created_at,
    )
