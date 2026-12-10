from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class InputFeatureSchema(BaseModel):
    """Expected input feature schema for an approved model."""

    name: str
    dtype: str


class ApprovedModelResponse(BaseModel):
    """Approved model metadata and input schema."""

    id: str
    run_id: str
    dataset_id: str
    modality: str = "tabular"
    model_family: str
    task_type: str
    primary_metric: str
    input_schema: List[InputFeatureSchema]
    test_metrics: Dict[str, Optional[float]]
    approved_at: datetime
    model_version: Optional[str] = None
    pipeline_version: Optional[str] = None
    calibration_applied: bool = False
    reliability_summary: Optional[Dict[str, Any]] = None


class PredictRequest(BaseModel):
    """Validated batch/single prediction request."""

    records: List[Dict[str, Any]] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    """Prediction output from an explicitly approved model."""

    model_id: str
    task_type: str
    predictions: List[Any]
    probabilities: Optional[List[Dict[str, float]]] = None
    decision_scores: Optional[List[Dict[str, float]]] = None
    preprocessed_image_data_url: Optional[str] = None
    prediction_intervals: Optional[List[Dict[str, float]]] = None
    validation_warnings: List[str] = Field(default_factory=list)
    reliability_warnings: List[str] = Field(default_factory=list)
    ood_detected: bool = False
    abstain_recommended: bool = False
    confidence_status: Optional[str] = None
    model_version: Optional[str] = None
    pipeline_version: Optional[str] = None
    calibration_applied: bool = False
    local_explanation: Optional[Dict[str, Any]] = None
