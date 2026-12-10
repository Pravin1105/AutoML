from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Body, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, settings
from app.db.session import get_db
from app.schemas.dataset import (
    DatasetConfigurationResponse,
    DatasetConfigureRequest,
    DatasetListItem,
    DatasetResponse,
)
from app.schemas.preprocessing import (
    PreprocessingCapabilitiesResponse,
    PreprocessingPipelineSpec,
    VersionedPreprocessingResponse,
)
from app.services import dataset_service, preprocessing_service

router = APIRouter(prefix="/datasets", tags=["datasets"])


def get_app_settings() -> Settings:
    return settings


@router.post("", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> DatasetResponse:
    """Upload a CSV dataset, validate schema/size, and generate a profile."""
    return await dataset_service.ingest_dataset(file=file, db=db, app_settings=app_settings)


@router.get("", response_model=List[DatasetListItem])
def list_datasets(db: Session = Depends(get_db)) -> List[DatasetListItem]:
    """List uploaded datasets."""
    return dataset_service.list_datasets(db=db)


@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> DatasetResponse:
    """Get dataset metadata and column profile."""
    return dataset_service.get_dataset(dataset_id=dataset_id, db=db)


@router.post(
    "/{dataset_id}/configure",
    response_model=DatasetConfigurationResponse,
    status_code=status.HTTP_201_CREATED,
)
def configure_dataset(
    dataset_id: str,
    payload: DatasetConfigureRequest,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> DatasetConfigurationResponse:
    """Validate target/task configuration, check leakage, and create fixed data splits."""
    return dataset_service.configure_dataset(
        dataset_id=dataset_id,
        payload=payload,
        db=db,
        app_settings=app_settings,
    )


@router.get("/{dataset_id}/configurations/{config_id}", response_model=DatasetConfigurationResponse)
def get_dataset_configuration(
    dataset_id: str,
    config_id: str,
    db: Session = Depends(get_db),
) -> DatasetConfigurationResponse:
    """Retrieve a saved dataset configuration and split summary."""
    return dataset_service.get_dataset_configuration(
        dataset_id=dataset_id,
        config_id=config_id,
        db=db,
    )


@router.get(
    "/{dataset_id}/configurations/{config_id}/preprocessing/capabilities",
    response_model=PreprocessingCapabilitiesResponse,
)
def get_preprocessing_capabilities(
    dataset_id: str,
    config_id: str,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> PreprocessingCapabilitiesResponse:
    """Return registered preprocessing capabilities connected to Phase 1 training diagnoses."""
    return preprocessing_service.get_capabilities_and_recommendations(
        dataset_id=dataset_id,
        config_id=config_id,
        db=db,
        app_settings=app_settings,
    )


@router.get(
    "/{dataset_id}/configurations/{config_id}/preprocessing/versions",
    response_model=List[VersionedPreprocessingResponse],
)
def list_preprocessing_versions(
    dataset_id: str,
    config_id: str,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> List[VersionedPreprocessingResponse]:
    """List persisted versioned preprocessing configurations and before-and-after statistics."""
    return preprocessing_service.list_preprocessing_versions(
        dataset_id=dataset_id,
        config_id=config_id,
        db=db,
        app_settings=app_settings,
    )


@router.post(
    "/{dataset_id}/configurations/{config_id}/preprocessing/apply",
    response_model=VersionedPreprocessingResponse,
    status_code=status.HTTP_201_CREATED,
)
def apply_preprocessing_pipeline(
    dataset_id: str,
    config_id: str,
    payload: PreprocessingPipelineSpec,
    rollback_on_error: bool = Query(default=False),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> VersionedPreprocessingResponse:
    """Validate, cache, fit on training partition only, and store a versioned preprocessing pipeline."""
    return preprocessing_service.apply_versioned_preprocessing(
        dataset_id=dataset_id,
        config_id=config_id,
        spec=payload,
        db=db,
        app_settings=app_settings,
        rollback_on_error=rollback_on_error,
    )


@router.post(
    "/{dataset_id}/configurations/{config_id}/preprocessing/rollback",
    response_model=VersionedPreprocessingResponse,
)
def rollback_preprocessing_pipeline(
    dataset_id: str,
    config_id: str,
    target_version_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> VersionedPreprocessingResponse:
    """Roll back active preprocessing version to an earlier version or the minimal baseline."""
    return preprocessing_service.rollback_preprocessing_version(
        dataset_id=dataset_id,
        config_id=config_id,
        db=db,
        app_settings=app_settings,
        target_version_id=target_version_id,
    )


@router.get(
    "/{dataset_id}/configurations/{config_id}/preprocessing/versions/{version_id}/lineage",
    response_model=Dict[str, Any],
)
def get_preprocessing_version_lineage(
    dataset_id: str,
    config_id: str,
    version_id: str,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
) -> Dict[str, Any]:
    """Inspect source and synthetic sample lineage recorded for a preprocessing version."""
    return preprocessing_service.get_preprocessing_lineage(
        dataset_id=dataset_id,
        config_id=config_id,
        version_id=version_id,
        db=db,
        app_settings=app_settings,
    )


@router.get(
    "/{dataset_id}/configurations/{config_id}/preprocessing/versions/{version_id}/export",
)
def export_preprocessing_version_artifact(
    dataset_id: str,
    config_id: str,
    version_id: str,
    kind: str = Query(default="joblib"),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_app_settings),
):
    """Export fitted preprocessing artifact, metadata, or sample lineage independently of model approval."""
    from fastapi.responses import FileResponse

    artifact_path = preprocessing_service.get_preprocessing_export_path(
        dataset_id=dataset_id,
        config_id=config_id,
        version_id=version_id,
        kind=kind,
        db=db,
        app_settings=app_settings,
    )
    return FileResponse(path=str(artifact_path), filename=artifact_path.name)
