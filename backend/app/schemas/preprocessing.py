from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

CapabilityCategory = Literal[
    "cleaning",
    "numerical",
    "categorical",
    "image",
    "imbalance",
    "augmentation",
    "feature_engineering",
    "feature_selection",
    "dimensionality_reduction",
]

OperationMode = Literal["fitted_transform", "training_only_resampling", "diagnostic_only"]


class CapabilityDescriptor(BaseModel):
    """Metadata describing a registered Phase 2/3 preprocessing or feature engineering capability."""

    name: str
    category: CapabilityCategory
    operation_mode: OperationMode = "fitted_transform"
    description: str
    supported_modalities: List[str] = Field(default_factory=list)
    supported_feature_types: List[str] = Field(default_factory=list)
    applicable_issues: List[str] = Field(default_factory=list)
    parameters_schema: Dict[str, Any] = Field(default_factory=dict)
    preconditions: List[str] = Field(default_factory=list)
    compatibility_restrictions: List[str] = Field(default_factory=list)
    requires_fit: bool = True
    destructive: bool = False
    requires_justification: bool = False
    estimated_cost: Dict[str, Any] = Field(default_factory=dict)
    training_behavior: str
    inference_behavior: str


class ResourceLimitsConfig(BaseModel):
    """Configurable computational, expansion, and memory bounds for Phase 3 execution."""

    max_augmentation_ratio: float = Field(default=3.0, ge=1.0, le=10.0)
    max_generated_samples: int = Field(default=5000, ge=1, le=50000)
    max_feature_dimensionality: int = Field(default=5000, ge=2, le=10000)
    max_poly_features: int = Field(default=20, ge=2, le=40)
    max_nn_cells: int = Field(default=2_000_000, ge=1000, le=20_000_000)
    max_image_resolution: int = Field(default=32, ge=8, le=64)
    max_memory_mb: int = Field(default=256, ge=16, le=2048)
    max_cpu_seconds: float = Field(default=60.0, ge=1.0, le=600.0)


class ImagePreprocessingSpec(BaseModel):
    """Generic, domain-agnostic Phase 2/3 image preprocessing and representation parameters."""

    color_mode: Literal["rgb", "grayscale"] = "rgb"
    normalize_intensity: bool = True
    preserve_aspect_ratio: bool = True
    grid_size: int = Field(default=16, ge=8, le=64)
    separate_foreground_background: bool = True
    foreground_crop: bool = True
    center_on_canvas: bool = True
    padding_ratio: float = Field(default=0.08, ge=0.0, le=0.35)
    contrast_enhancement: Literal["none", "autocontrast", "equalize"] = "none"
    noise_reduction: Literal["none", "median_filter", "gaussian_blur", "border_speckle_removal"] = (
        "border_speckle_removal"
    )
    include_pixels: bool = True
    extract_hog: bool = True
    hog_cells: int = Field(default=4, ge=2, le=8)
    hog_bins: int = Field(default=8, ge=4, le=12)
    include_color_stats: bool = True
    extract_lbp: bool = False
    extract_color_hist: bool = False
    color_hist_bins: int = Field(default=8, ge=4, le=32)
    extract_edge_descriptors: bool = False
    extract_texture_stats: bool = False


class PipelineStepSpec(BaseModel):
    """Single configurable operation step inside a composable Phase 2/3 pipeline."""

    step_id: Optional[str] = Field(default=None, max_length=64)
    operation: str = Field(..., min_length=1, max_length=80)
    columns: Optional[List[str]] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    justification: Optional[str] = Field(default=None, max_length=400)


class PreprocessingPipelineSpec(BaseModel):
    """Ordered, feature-specific Phase 2/3 preprocessing, augmentation, and engineering specification."""

    version: str = Field(default="v1", min_length=1, max_length=64)
    name: Optional[str] = Field(default=None, max_length=120)
    task_type: Optional[Literal["classification", "regression"]] = None
    steps: List[PipelineStepSpec] = Field(default_factory=list)
    image_config: Optional[ImagePreprocessingSpec] = None
    resource_limits: ResourceLimitsConfig = Field(default_factory=ResourceLimitsConfig)
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)


class StepExecutionStats(BaseModel):
    """Before-and-after validation telemetry recorded for one executed pipeline step."""

    step_id: str
    operation: str
    category: str
    operation_mode: str = "fitted_transform"
    parameters: Dict[str, Any] = Field(default_factory=dict)
    justification: Optional[str] = None
    input_shape: List[int]
    output_shape: List[int]
    samples_before: int = 0
    samples_after: int = 0
    generated_samples: int = 0
    removed_samples: int = 0
    class_counts_before: Optional[Dict[str, int]] = None
    class_counts_after: Optional[Dict[str, int]] = None
    imbalance_ratio_before: Optional[float] = None
    imbalance_ratio_after: Optional[float] = None
    missing_before: int
    missing_after: int
    invalid_before: int
    invalid_after: int
    duplicates_before: int = 0
    duplicates_after: int = 0
    synthetic_constraint_violations: int = 0
    affected_records: int
    retained_features: List[str] = Field(default_factory=list)
    removed_features: List[str] = Field(default_factory=list)
    modified_features: List[str] = Field(default_factory=list)
    added_features: List[str] = Field(default_factory=list)
    selection_criterion: Optional[str] = None
    explained_variance_ratio: Optional[float] = None
    explained_variance_per_component: Optional[List[float]] = None
    distribution_changes: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    execution_time_seconds: float
    cpu_time_seconds: float = 0.0
    memory_bytes_before: int
    memory_bytes_after: int
    peak_traced_memory_bytes: int = 0


class TransformationValidationReport(BaseModel):
    """Complete validation report summarizing a fitted Phase 2/3 pipeline on training data."""

    pipeline_version_id: str
    spec_hash: str
    cache_key_fingerprint: Optional[str] = None
    dataset_id: Optional[str] = None
    configuration_id: Optional[str] = None
    analysis_scope: Literal["training_split_only"] = "training_split_only"
    predictive_utility_evaluated: bool = False
    predictive_note: str = (
        "Statistical cleanliness or balanced class counts do not prove predictive gain; "
        "predictive effectiveness will be evaluated in Phase 4."
    )
    cache_hit: bool = False
    is_baseline: bool = False
    rolled_back: bool = False
    rollback_reason: Optional[str] = None
    input_shape: List[int]
    output_shape: List[int]
    total_samples_before: int = 0
    total_samples_after: int = 0
    generated_samples: int = 0
    removed_samples: int = 0
    class_counts_before: Optional[Dict[str, int]] = None
    class_counts_after: Optional[Dict[str, int]] = None
    imbalance_ratio_before: Optional[float] = None
    imbalance_ratio_after: Optional[float] = None
    synthetic_constraint_violations: int = 0
    sample_weights_applied: bool = False
    class_weights: Optional[Dict[str, float]] = None
    sample_lineage_count: int = 0
    sample_lineage_sample: List[Dict[str, Any]] = Field(default_factory=list)
    feature_names_in: List[str] = Field(default_factory=list)
    feature_names_out: List[str] = Field(default_factory=list)
    total_missing_before: int
    total_missing_after: int
    total_invalid_before: int
    total_invalid_after: int
    total_execution_time_seconds: float
    total_cpu_time_seconds: float = 0.0
    estimated_memory_bytes: int
    resource_estimate: Dict[str, Any] = Field(default_factory=dict)
    duplicate_and_contradiction_audit: Dict[str, Any] = Field(default_factory=dict)
    image_preprocessing_summary: Optional[Dict[str, Any]] = None
    steps: List[StepExecutionStats] = Field(default_factory=list)


class PreprocessingCapabilitiesResponse(BaseModel):
    """Registered capabilities paired with Phase 1 training-diagnosis recommendations."""

    dataset_id: str
    configuration_id: str
    modality: str
    capabilities: List[CapabilityDescriptor]
    recommended_by_issue: List[Dict[str, Any]] = Field(default_factory=list)
    feature_columns: List[str] = Field(default_factory=list)
    numeric_columns: List[str] = Field(default_factory=list)
    categorical_columns: List[str] = Field(default_factory=list)
    text_columns: List[str] = Field(default_factory=list)


class VersionedPreprocessingResponse(BaseModel):
    """Persisted versioned preprocessing configuration, validation stats, and fitted pipeline artifact ref."""

    version_id: str
    dataset_id: str
    configuration_id: str
    created_at: datetime
    is_active: bool = True
    is_baseline: bool = False
    spec: PreprocessingPipelineSpec
    validation_report: TransformationValidationReport
    artifact_path: Optional[str] = None
