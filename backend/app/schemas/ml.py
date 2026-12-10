from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.dataset import PrimaryMetric, TaskType


ModelFamily = Literal[
    "dummy_baseline",
    "logistic_regression",
    "linear_regression",
    "ridge",
    "lasso",
    "decision_tree",
    "random_forest",
    "xgboost",
    "svm",
    "knn",
]


class PreprocessingConfig(BaseModel):
    """Configuration for leakage-safe fold-local preprocessing and feature engineering."""

    numeric_impute: Literal["median", "mean", "mode", "constant", "knn"] = "median"
    numeric_fill_value: Optional[float] = None
    knn_impute_neighbors: int = Field(default=5, ge=1, le=50)
    add_missing_indicators: bool = False
    drop_constant_nzv: bool = False
    collinearity_threshold: Optional[float] = Field(default=None, ge=0.7, le=0.999)
    scale_numeric: bool = True
    scaler: Literal["standard", "robust", "minmax", "maxabs", "none"] = "standard"
    numeric_transform: Literal[
        "none",
        "identity",
        "yeo_johnson",
        "box_cox",
        "quantile_normal",
        "quantile_uniform",
        "log",
        "log1p",
        "log1p_abs",
    ] = "none"
    outlier_clip: Literal[
        "none",
        "iqr",
        "zscore",
        "winsorize",
        "quantile_01_99",
        "iqr_flag",
        "zscore_flag",
        "isolation_forest_flag",
    ] = "none"
    feature_interactions: Literal["none", "poly_degree2", "row_stats"] = "none"
    feature_selection: Literal["none", "variance", "kbest_mi", "kbest_f"] = "none"
    select_k: Optional[int] = Field(default=None, ge=2, le=500)
    pca_components: Optional[int] = Field(default=None, ge=2, le=256)
    categorical_standardize: bool = False
    categorical_missing_strategy: Literal["most_frequent", "constant"] = "most_frequent"
    categorical_fill_value: str = "__MISSING__"
    categorical_encode: Literal["onehot", "ordinal", "frequency"] = "onehot"
    rare_category_min_freq: float = Field(default=0.0, ge=0.0, le=0.25)
    max_onehot_categories: int = Field(default=50, ge=2, le=200)
    feature_transforms: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    text_encode: Literal["tfidf", "tfidf_svd", "ignore"] = "tfidf"
    text_max_features: int = Field(default=100, ge=16, le=500)
    text_svd_components: Optional[int] = Field(default=None, ge=2, le=128)
    class_weight: Literal["none", "balanced"] = "none"
    augmentation: Literal["none", "minority_oversample", "minority_jitter", "gaussian_jitter", "image_spatial"] = "none"


def raw_representation_config() -> PreprocessingConfig:
    """Return a minimal unmodified-feature preprocessing baseline config."""
    return PreprocessingConfig(
        numeric_impute="median",
        add_missing_indicators=False,
        drop_constant_nzv=False,
        collinearity_threshold=None,
        scale_numeric=False,
        scaler="none",
        numeric_transform="none",
        outlier_clip="none",
        feature_interactions="none",
        feature_selection="none",
        pca_components=None,
        categorical_standardize=False,
        categorical_encode="ordinal",
        rare_category_min_freq=0.0,
        feature_transforms={},
        text_encode="tfidf",
        class_weight="none",
        augmentation="none",
    )


class CandidateResult(BaseModel):
    """Measured CV and validation results for a single candidate configuration."""

    candidate_id: str
    model_family: ModelFamily
    is_baseline: bool = False
    preprocessing: PreprocessingConfig
    pipeline_spec: Optional[Dict[str, Any]] = None
    pipeline_fingerprint: Optional[str] = None
    reference_estimator: Optional[str] = None
    hypothesis: Optional[Dict[str, Any]] = None
    preprocessing_validation: Optional[Dict[str, Any]] = None
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    n_trials: int = 1
    cv_mean_score: float
    cv_std_score: float
    train_metrics: Dict[str, Optional[float]] = Field(default_factory=dict)
    val_metrics: Dict[str, Optional[float]]
    primary_val_score: float
    fit_time_seconds: float
    cpu_time_seconds: float = 0.0
    estimator_fits: int = 1
    memory_peak_bytes: int = 0
    transformation_complexity: int = 0
    improvement_over_baseline: Optional[float] = None
    improvement_over_raw_baseline: Optional[float] = None
    improvement_over_best: Optional[float] = None
    acceptance_status: Optional[Literal["baseline", "accepted", "rejected", "rolled_back"]] = None
    acceptance_reason: Optional[str] = None
    resolved_issues: List[str] = Field(default_factory=list)
    unresolved_issues: List[str] = Field(default_factory=list)
    error_analysis: Optional[Dict[str, Any]] = None
    error_diagnosis: Optional[Dict[str, Any]] = None


class DeterministicRunConfig(BaseModel):
    """Configuration for a deterministic (non-agentic) Phase 2 ML run."""

    task_type: TaskType
    primary_metric: PrimaryMetric
    target_column: str
    feature_columns: List[str]
    cv_folds: int = Field(default=5, ge=2, le=10)
    tuning_trials_per_model: int = Field(default=10, ge=1, le=50)
    max_wall_clock_seconds: Optional[int] = Field(default=None, ge=10, le=3600)
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)


class DeterministicRunResult(BaseModel):
    """Complete output of the deterministic Phase 2 ML pipeline."""

    task_type: TaskType
    primary_metric: PrimaryMetric
    metric_direction: Literal["maximize", "minimize"]
    baseline_score: float
    best_candidate: CandidateResult
    beats_baseline: bool
    leaderboard: List[CandidateResult]
    total_runtime_seconds: float
    total_estimator_fits: int = 0
