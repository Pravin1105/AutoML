from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.model import ApprovedModelResponse, PredictRequest, PredictResponse
from app.services import model_service

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=List[ApprovedModelResponse])
def list_approved_models(db: Session = Depends(get_db)) -> List[ApprovedModelResponse]:
    """List all explicitly approved models."""
    return model_service.list_approved_models(db=db)


@router.get("/{model_id}", response_model=ApprovedModelResponse)
def get_approved_model(model_id: str, db: Session = Depends(get_db)) -> ApprovedModelResponse:
    """Get metadata and input schema for an approved model."""
    return model_service.get_approved_model(model_id=model_id, db=db)


@router.post("/{model_id}/predict", response_model=PredictResponse)
def predict(
    model_id: str,
    payload: PredictRequest,
    db: Session = Depends(get_db),
) -> PredictResponse:
    """Run validated prediction using an explicitly approved model."""
    return model_service.predict_with_approved_model(model_id=model_id, payload=payload, db=db)


@router.post("/{model_id}/predict-image", response_model=PredictResponse)
async def predict_image(
    model_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> PredictResponse:
    """Extract image features via persisted modality config and run validated prediction."""
    img_bytes = await file.read(25 * 1024 * 1024 + 1)
    if not img_bytes:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Uploaded image is empty.")
    if len(img_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Image exceeds 25 MB limit.")
    return model_service.predict_image_with_approved_model(
        model_id=model_id,
        image_bytes=img_bytes,
        db=db,
    )
