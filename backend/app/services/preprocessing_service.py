from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
import joblib
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Dataset, DatasetConfiguration
from app.ml.capability_registry import default_capability_registry
from app.ml.cleaners import PreprocessingValidationError
from app.ml.diagnostics import build_structured_data_diagnosis
from app.ml.image_dataset import ImageFeatureConfig
from app.ml.pipeline_builder import (
    ComposablePreprocessingPipeline,
    build_minimal_baseline_spec,
    compute_pipeline_spec_hash,
)
from app.ml.preprocessing import split_feature_roles
from app.ml.profiler import load_and_validate_csv
from app.schemas.dataset import DataQualityDiagnosis, DatasetProfile
from app.schemas.preprocessing import (
    PreprocessingCapabilitiesResponse,
    PreprocessingPipelineSpec,
    VersionedPreprocessingResponse,
)

# Bounded in-memory LRU cache preventing redundant transformation recomputation on identical train partitions
_MAX_CACHE_ENTRIES = 32
_VALIDATION_CACHE: "OrderedDict[str, VersionedPreprocessingResponse]" = OrderedDict()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _get_dataset_and_config(
    dataset_id: str,
    config_id: str,
    db: Session,
) -> tuple[Dataset, DatasetConfiguration, List[int], List[str], DatasetProfile]:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    config = (
        db.query(DatasetConfiguration)
        .filter(
            DatasetConfiguration.id == config_id,
            DatasetConfiguration.dataset_id == dataset_id,
        )
        .first()
    )
    if config is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset configuration not found.")

    split_path = Path(config.splits_artifact_path)
    if not split_path.exists():
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Split artifact missing.")
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    train_indices = [int(i) for i in split_data["train_indices"]]

    profile = DatasetProfile.model_validate(dataset.profile_json)
    excluded = set(config.excluded_columns or [])
    feature_columns = [
        c.name for c in profile.columns if c.name != config.target_column and c.name not in excluded
    ]
    return dataset, config, train_indices, feature_columns, profile


def _preprocessing_dir(app_settings: Settings, config_id: str) -> Path:
    d = app_settings.artifact_dir / "preprocessing" / config_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_manifest(prep_dir: Path) -> Dict[str, Any]:
    path = prep_dir / "manifest.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"active_version_id": None, "versions": []}


def _save_manifest(prep_dir: Path, manifest: Dict[str, Any]) -> None:
    (prep_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _record_cache(cache_key: str, item: VersionedPreprocessingResponse) -> None:
    _VALIDATION_CACHE[cache_key] = item
    _VALIDATION_CACHE.move_to_end(cache_key)
    while len(_VALIDATION_CACHE) > _MAX_CACHE_ENTRIES:
        _VALIDATION_CACHE.popitem(last=False)


def _dataset_file_fingerprint(file_path: str) -> str:
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()[:16]
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _train_partition_signature(
    train_indices: List[int],
    feature_columns: List[str],
    *,
    dataset_fingerprint: str = "",
    split_config_id: str = "",
    random_seed: int = 42,
    task_type: Optional[str] = None,
) -> str:
    raw = json.dumps(
        {
            "dataset_fingerprint": dataset_fingerprint,
            "split_config_id": split_config_id,
            "random_seed": int(random_seed),
            "task_type": task_type,
            "train_indices": train_indices,
            "features": feature_columns,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def get_capabilities_and_recommendations(
    dataset_id: str,
    config_id: str,
    db: Session,
    app_settings: Settings,
) -> PreprocessingCapabilitiesResponse:
    """Return registered preprocessing capabilities linked to Phase 1 training-only diagnoses."""
    dataset, config, train_indices, feature_columns, profile = _get_dataset_and_config(
        dataset_id, config_id, db
    )
    df = load_and_validate_csv(
        dataset.file_path,
        max_rows=app_settings.max_rows,
        max_columns=app_settings.max_columns,
    )
    X_train = df.iloc[train_indices][feature_columns]
    num_cols, cat_cols, text_cols = split_feature_roles(X_train)

    diag_path = Path(config.splits_artifact_path).with_name(f"{config_id}.diagnosis.json")
    if diag_path.exists():
        diagnosis = DataQualityDiagnosis.model_validate_json(diag_path.read_text(encoding="utf-8"))
    else:
        diagnosis = build_structured_data_diagnosis(
            df=df,
            train_indices=train_indices,
            target_column=config.target_column,
            feature_columns=feature_columns,
            task_type=config.task_type,  # type: ignore[arg-type]
            profile=profile,
            dataset_id=dataset_id,
            configuration_id=config_id,
            random_seed=config.random_seed,
        )

    caps = default_capability_registry.list_capabilities(modality=profile.modality)
    recs = default_capability_registry.recommend_for_diagnosis(diagnosis, modality=profile.modality)
    return PreprocessingCapabilitiesResponse(
        dataset_id=dataset_id,
        configuration_id=config_id,
        modality=profile.modality,
        capabilities=caps,
        recommended_by_issue=recs,
        feature_columns=feature_columns,
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
        text_columns=text_cols,
    )


def _execute_and_persist_version(
    *,
    X_train: pd.DataFrame,
    y_train: Any,
    spec: PreprocessingPipelineSpec,
    dataset_id: str,
    config_id: str,
    modality: str,
    modality_config: Dict[str, Any],
    prep_dir: Path,
    train_sig: str,
    is_baseline: bool,
    rollback_on_error: bool,
) -> VersionedPreprocessingResponse:
    spec_hash = compute_pipeline_spec_hash(spec)
    version_id = f"{spec.version}_{spec_hash[:8]}" if not is_baseline else "v0_baseline"
    cache_key = f"{config_id}:{train_sig}:{spec_hash}"

    meta_path = prep_dir / f"{version_id}.json"
    bundle_path = prep_dir / f"{version_id}.joblib"
    lineage_path = prep_dir / f"{version_id}.lineage.json"
    manifest = _load_manifest(prep_dir)

    cached = _VALIDATION_CACHE.get(cache_key)
    if cached is not None and bundle_path.exists():
        _VALIDATION_CACHE.move_to_end(cache_key)
        hit_report = cached.validation_report.model_copy(
            update={"cache_hit": True, "cache_key_fingerprint": cache_key}
        )
        return cached.model_copy(update={"validation_report": hit_report})

    if meta_path.exists() and bundle_path.exists():
        stored = VersionedPreprocessingResponse.model_validate_json(meta_path.read_text(encoding="utf-8"))
        hit_report = stored.validation_report.model_copy(
            update={"cache_hit": True, "cache_key_fingerprint": cache_key}
        )
        stored_hit = stored.model_copy(update={"validation_report": hit_report})
        _record_cache(cache_key, stored_hit)
        return stored_hit

    builder = ComposablePreprocessingPipeline(spec=spec, modality=modality)
    _, _, report = builder.fit_transform_validated(
        X_train,
        y_train,
        dataset_id=dataset_id,
        configuration_id=config_id,
        is_baseline=is_baseline,
        rollback_on_error=rollback_on_error,
    )
    resolved_report = report.model_copy(
        update={
            "pipeline_version_id": version_id,
            "is_baseline": is_baseline,
            "cache_key_fingerprint": cache_key,
        }
    )

    resolved_img_cfg = dict(modality_config or {})
    if spec.image_config is not None:
        resolved_img_cfg = {
            **resolved_img_cfg,
            **ImageFeatureConfig.from_image_spec(spec.image_config).model_dump(),
        }
    valid_img_fields = set(ImageFeatureConfig.model_fields.keys())
    for step in spec.steps:
        if step.operation.startswith("image_"):
            for k, v in (step.params or {}).items():
                if k in valid_img_fields:
                    resolved_img_cfg[k] = v

    lineage_payload = {
        "version_id": version_id,
        "dataset_id": dataset_id,
        "configuration_id": config_id,
        "cache_key_fingerprint": cache_key,
        "record_count": len(builder.sample_lineage_),
        "records": builder.sample_lineage_,
    }
    lineage_path.write_text(json.dumps(lineage_payload, indent=2), encoding="utf-8")

    joblib.dump(
        {
            "version_id": version_id,
            "spec": spec.model_dump(),
            "pipeline": builder,
            "sklearn_pipeline": builder.fitted_pipeline_,
            "inference_pipeline": builder.inference_pipeline_,
            "sample_weights": builder.sample_weights_,
            "class_weights": builder.class_weights_,
            "sample_lineage_count": len(builder.sample_lineage_),
            "feature_names_in": builder.feature_names_in_,
            "feature_names_out": builder.feature_names_out_,
            "modality": modality,
            "modality_config": resolved_img_cfg,
        },
        bundle_path,
    )

    resp = VersionedPreprocessingResponse(
        version_id=version_id,
        dataset_id=dataset_id,
        configuration_id=config_id,
        created_at=_utcnow(),
        is_active=True,
        is_baseline=is_baseline,
        spec=spec,
        validation_report=resolved_report,
        artifact_path=str(bundle_path),
    )
    meta_path.write_text(resp.model_dump_json(indent=2), encoding="utf-8")

    versions = [v for v in manifest.get("versions", []) if v != version_id]
    versions.append(version_id)
    manifest["versions"] = versions
    manifest["active_version_id"] = version_id
    _save_manifest(prep_dir, manifest)

    _record_cache(cache_key, resp)
    return resp


def apply_versioned_preprocessing(
    dataset_id: str,
    config_id: str,
    spec: PreprocessingPipelineSpec,
    db: Session,
    app_settings: Settings,
    *,
    rollback_on_error: bool = False,
) -> VersionedPreprocessingResponse:
    """Validate, cache, fit on training partition only, and store versioned preprocessing artifacts."""
    dataset, config, train_indices, feature_columns, profile = _get_dataset_and_config(
        dataset_id, config_id, db
    )
    df = load_and_validate_csv(
        dataset.file_path,
        max_rows=app_settings.max_rows,
        max_columns=app_settings.max_columns,
    )
    X_train = df.iloc[train_indices][feature_columns]
    y_train = df.iloc[train_indices][config.target_column]

    prep_dir = _preprocessing_dir(app_settings, config_id)
    dataset_fp = _dataset_file_fingerprint(dataset.file_path)
    effective_spec = spec if spec.task_type else spec.model_copy(update={"task_type": config.task_type})
    train_sig = _train_partition_signature(
        train_indices,
        feature_columns,
        dataset_fingerprint=dataset_fp,
        split_config_id=config_id,
        random_seed=effective_spec.random_seed,
        task_type=effective_spec.task_type,
    )

    try:
        # Ensure minimal unmodified reference baseline always exists before storing derived versions
        if not (prep_dir / "v0_baseline.json").exists():
            baseline_spec = build_minimal_baseline_spec(random_seed=config.random_seed).model_copy(
                update={"task_type": config.task_type}
            )
            _execute_and_persist_version(
                X_train=X_train,
                y_train=y_train,
                spec=baseline_spec,
                dataset_id=dataset_id,
                config_id=config_id,
                modality=profile.modality,
                modality_config=profile.modality_config,
                prep_dir=prep_dir,
                train_sig=train_sig,
                is_baseline=True,
                rollback_on_error=False,
            )

        return _execute_and_persist_version(
            X_train=X_train,
            y_train=y_train,
            spec=effective_spec,
            dataset_id=dataset_id,
            config_id=config_id,
            modality=profile.modality,
            modality_config=profile.modality_config,
            prep_dir=prep_dir,
            train_sig=train_sig,
            is_baseline=False,
            rollback_on_error=rollback_on_error,
        )
    except PreprocessingValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


def list_preprocessing_versions(
    dataset_id: str,
    config_id: str,
    db: Session,
    app_settings: Settings,
) -> List[VersionedPreprocessingResponse]:
    """List persisted versioned preprocessing configurations and mark the active version."""
    _get_dataset_and_config(dataset_id, config_id, db)
    prep_dir = _preprocessing_dir(app_settings, config_id)
    manifest = _load_manifest(prep_dir)
    active_id = manifest.get("active_version_id")
    out: List[VersionedPreprocessingResponse] = []
    for vid in manifest.get("versions", []):
        meta_path = prep_dir / f"{vid}.json"
        if not meta_path.exists():
            continue
        item = VersionedPreprocessingResponse.model_validate_json(meta_path.read_text(encoding="utf-8"))
        out.append(item.model_copy(update={"is_active": (vid == active_id)}))
    return out


def rollback_preprocessing_version(
    dataset_id: str,
    config_id: str,
    db: Session,
    app_settings: Settings,
    *,
    target_version_id: Optional[str] = None,
) -> VersionedPreprocessingResponse:
    """Roll back the active preprocessing configuration to an earlier version or minimal baseline."""
    _get_dataset_and_config(dataset_id, config_id, db)
    prep_dir = _preprocessing_dir(app_settings, config_id)
    manifest = _load_manifest(prep_dir)
    versions = list(manifest.get("versions", []))
    if not versions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No preprocessing versions exist to roll back to.",
        )

    chosen_id = target_version_id or ("v0_baseline" if "v0_baseline" in versions else versions[0])
    if chosen_id not in versions or not (prep_dir / f"{chosen_id}.json").exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target preprocessing version '{chosen_id}' not found.",
        )

    manifest["active_version_id"] = chosen_id
    _save_manifest(prep_dir, manifest)

    restored = VersionedPreprocessingResponse.model_validate_json(
        (prep_dir / f"{chosen_id}.json").read_text(encoding="utf-8")
    )
    updated_report = restored.validation_report.model_copy(
        update={
            "rolled_back": True,
            "rollback_reason": f"Rolled back active configuration to '{chosen_id}'.",
        }
    )
    return restored.model_copy(update={"is_active": True, "validation_report": updated_report})


_SAFE_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _resolve_version_artifact(prep_dir: Path, version_id: str, suffix: str) -> Path:
    """Safely resolve a preprocessing version file strictly inside prep_dir."""
    if not version_id or ".." in version_id or not _SAFE_VERSION_ID_RE.match(version_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid preprocessing version_id format.",
        )
    root = prep_dir.resolve()
    target = (prep_dir / f"{version_id}{suffix}").resolve()
    try:
        inside = os.path.commonpath([str(root), str(target)]) == str(root)
    except ValueError:
        inside = False
    if not inside or target == root:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid preprocessing version_id path.",
        )
    return target


def get_preprocessing_lineage(
    dataset_id: str,
    config_id: str,
    version_id: str,
    db: Session,
    app_settings: Settings,
) -> Dict[str, Any]:
    """Return sample-level source/augmentation lineage metadata persisted for a preprocessing version."""
    _get_dataset_and_config(dataset_id, config_id, db)
    prep_dir = _preprocessing_dir(app_settings, config_id)
    lineage_path = _resolve_version_artifact(prep_dir, version_id, ".lineage.json")
    if not lineage_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lineage artifact for preprocessing version '{version_id}' not found.",
        )
    return json.loads(lineage_path.read_text(encoding="utf-8"))


def get_preprocessing_export_path(
    dataset_id: str,
    config_id: str,
    version_id: str,
    kind: str,
    db: Session,
    app_settings: Settings,
) -> Path:
    """Resolve an exportable preprocessing artifact (.joblib, metadata JSON, or lineage JSON) without model approval."""
    _get_dataset_and_config(dataset_id, config_id, db)
    prep_dir = _preprocessing_dir(app_settings, config_id)
    ext_map = {
        "joblib": ".joblib",
        "metadata": ".json",
        "lineage": ".lineage.json",
    }
    if kind not in ext_map:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid preprocessing export kind '{kind}'. Choose from: {sorted(ext_map.keys())}",
        )
    target = _resolve_version_artifact(prep_dir, version_id, ext_map[kind])
    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preprocessing artifact '{target.name}' not found.",
        )
    return target
