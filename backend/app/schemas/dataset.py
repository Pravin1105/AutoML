from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


TaskType = Literal["classification", "regression"]
SplitStrategy = Literal["stratified", "random", "duplicate_aware", "group_aware", "chronological", "predefined"]
ClassificationMetric = Literal["f1", "precision", "recall", "accuracy", "roc_auc"]
RegressionMetric = Literal["mae", "rmse", "r2"]
PrimaryMetric = Literal["f1", "precision", "recall", "accuracy", "roc_auc", "mae", "rmse", "r2"]

CLASSIFICATION_METRICS = {"f1", "precision", "recall", "accuracy", "roc_auc"}
REGRESSION_METRICS = {"mae", "rmse", "r2"}


class DataWarning(BaseModel):
    """Structured warning for data quality, schema, or leakage issues."""

    code: str
    severity: Literal["low", "medium", "high"]
    column: Optional[str] = None
    message: str


class ColumnProfile(BaseModel):
    """Summary profile for a single dataset column."""

    name: str
    dtype: str
    inferred_type: Literal["numeric", "categorical", "boolean", "text", "all_null"]
    missing_count: int
    missing_ratio: float
    invalid_count: int = 0
    invalid_ratio: float = 0.0
    unique_count: int
    unique_ratio: float
    numeric_stats: Optional[Dict[str, Optional[float]]] = None
    top_values: Optional[List[Dict[str, Any]]] = None
    cardinality_tier: Optional[Literal["binary", "low", "medium", "high", "identifier_like"]] = None
    rare_category_count: Optional[int] = None
    metadata_role: Optional[Literal["identifier", "temporal", "split_marker"]] = None


class TaskRecommendation(BaseModel):
    """Application-agnostic dataset schema and task recommendation."""

    recommended_target: str
    recommended_task_type: TaskType
    recommended_metric: PrimaryMetric
    recommended_split_strategy: SplitStrategy
    recommended_group_column: Optional[str] = None
    recommended_time_column: Optional[str] = None
    recommended_split_column: Optional[str] = None
    confidence: Literal["high", "medium", "low"] = "medium"
    reasoning: str


class DataQualityIssue(BaseModel):
    """Structured data-quality diagnosis issue with statistical evidence and strategies."""

    issue: str
    severity: Literal["low", "medium", "high", "critical"]
    evidence: Dict[str, Any] = Field(default_factory=dict)
    affected: List[str] = Field(default_factory=list)
    impact: str
    recommended_strategies: List[str] = Field(default_factory=list)


class DataQualityDiagnosis(BaseModel):
    """Structured Phase 1 diagnosis computed with target-dependent checks strictly on training data."""

    dataset_id: Optional[str] = None
    configuration_id: Optional[str] = None
    modality: str = "tabular"
    task_type: TaskType
    target_column: str
    analysis_scope: Literal["training_split_only"] = "training_split_only"
    training_samples_analyzed: int
    feature_count: int
    test_set_isolated: bool = True
    class_distribution: Optional[Dict[str, Any]] = None
    target_distribution: Optional[Dict[str, Any]] = None
    contradictory_samples: Dict[str, Any] = Field(default_factory=dict)
    missing_and_invalid_summary: Dict[str, Any] = Field(default_factory=dict)
    duplicates_summary: Dict[str, Any] = Field(default_factory=dict)
    correlation_and_redundancy: Dict[str, Any] = Field(default_factory=dict)
    predictive_relationships: Dict[str, Any] = Field(default_factory=dict)
    image_diagnostics: Optional[Dict[str, Any]] = None
    findings: List[DataQualityIssue] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    """Dataset-level profiling summary."""

    modality: str = "tabular"
    modality_config: Dict[str, Any] = Field(default_factory=dict)
    num_rows: int
    num_columns: int
    duplicate_rows: int
    duplicate_feature_rows: int = 0
    columns: List[ColumnProfile]
    warnings: List[DataWarning] = Field(default_factory=list)
    task_recommendation: Optional[TaskRecommendation] = None
    eda_report: Dict[str, Any] = Field(default_factory=dict)


class DatasetResponse(BaseModel):
    """API response for an uploaded dataset."""

    id: str
    name: str
    file_size_bytes: int
    num_rows: int
    num_columns: int
    profile: DatasetProfile
    created_at: datetime


class DatasetListItem(BaseModel):
    """Compact dataset summary for listing."""

    id: str
    name: str
    file_size_bytes: int
    num_rows: int
    num_columns: int
    created_at: datetime


class DatasetConfigureRequest(BaseModel):
    """Request payload to configure target, task, metric, exclusions, and splits."""

    target_column: str = Field(..., min_length=1, max_length=255)
    task_type: TaskType
    primary_metric: PrimaryMetric
    excluded_columns: List[str] = Field(default_factory=list)
    split_strategy: Optional[SplitStrategy] = None
    group_column: Optional[str] = Field(default=None, max_length=255)
    time_column: Optional[str] = Field(default=None, max_length=255)
    split_column: Optional[str] = Field(default=None, max_length=255)
    test_size: float = Field(default=0.2, ge=0.05, le=0.4)
    val_size: float = Field(default=0.2, ge=0.05, le=0.4)
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def validate_task_and_metric(self) -> "DatasetConfigureRequest":
        if self.task_type == "classification" and self.primary_metric not in CLASSIFICATION_METRICS:
            raise ValueError(
                f"Metric '{self.primary_metric}' is not valid for classification. "
                f"Choose from: {sorted(CLASSIFICATION_METRICS)}"
            )
        if self.task_type == "regression" and self.primary_metric not in REGRESSION_METRICS:
            raise ValueError(
                f"Metric '{self.primary_metric}' is not valid for regression. "
                f"Choose from: {sorted(REGRESSION_METRICS)}"
            )
        if self.test_size + self.val_size >= 0.85:
            raise ValueError("Combined test_size and val_size must be less than 0.85 to leave sufficient training data.")
        if self.target_column in self.excluded_columns:
            raise ValueError("target_column cannot be included in excluded_columns.")
        if self.target_column in {c for c in (self.group_column, self.time_column, self.split_column) if c}:
            raise ValueError("group_column, time_column, and split_column must differ from target_column.")
        return self


class DatasetConfigurationResponse(BaseModel):
    """API response after validating dataset configuration and generating splits."""

    id: str
    dataset_id: str
    target_column: str
    task_type: TaskType
    primary_metric: PrimaryMetric
    excluded_columns: List[str]
    feature_columns: List[str]
    split_strategy: SplitStrategy
    group_column: Optional[str] = None
    time_column: Optional[str] = None
    split_column: Optional[str] = None
    test_size: float
    val_size: float
    random_seed: int
    train_rows: int
    val_rows: int
    test_rows: int
    warnings: List[DataWarning] = Field(default_factory=list)
    data_diagnosis: Optional[DataQualityDiagnosis] = None
    created_at: datetime
