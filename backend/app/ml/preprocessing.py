from functools import partial
import json
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

from app.core.config import settings
from app.ml.cleaners import (
    CategoricalStandardizer,
    InvalidValueCleaner,
    MAX_KNN_IMPUTE_CELLS,
    MissingnessIndicatorTransformer,
    OutlierHandler,
    PreprocessingValidationError,
    StrictNumericTransformer,
    ValidatedNumericImputer,
    signed_log1p,
)
from app.ml.profiler import is_free_text_series
from app.schemas.dataset import TaskType
from app.schemas.ml import PreprocessingConfig

MAX_EXPANDED_COLUMNS = 5000
MAX_INTERACTION_NUMERIC_COLS = 20


class PreprocessingLimitError(ValueError):
    """Raised when preprocessed feature dimensionality or memory exceeds configured bounds."""


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    """Picklable monotonic log1p transform supporting zero and negative values."""
    return signed_log1p(x)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Fold-local picklable numeric outlier clipper using IQR fences or empirical quantiles."""

    def __init__(self, method: str = "iqr") -> None:
        self.method = method

    def fit(self, X, y=None):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_cols = arr.shape[1]
        lower = np.full(n_cols, -np.inf, dtype=float)
        upper = np.full(n_cols, np.inf, dtype=float)
        for j in range(n_cols):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size < 4:
                continue
            if self.method == "quantile_01_99":
                lo = float(np.percentile(finite, 1.0))
                hi = float(np.percentile(finite, 99.0))
            else:
                q1 = float(np.percentile(finite, 25.0))
                q3 = float(np.percentile(finite, 75.0))
                iqr = q3 - q1
                if iqr <= 1e-12:
                    continue
                lo = q1 - 1.5 * iqr
                hi = q3 + 1.5 * iqr
            if hi > lo + 1e-12:
                lower[j] = lo
                upper[j] = hi
        self.lower_ = lower
        self.upper_ = upper
        self.n_features_in_ = n_cols
        return self

    def transform(self, X):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class TextSeriesPreparer(BaseEstimator, TransformerMixin):
    """Picklable helper converting a 1D pandas/array text column into clean strings for TfidfVectorizer."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            series = X
        else:
            arr = np.asarray(X)
            series = pd.Series(arr.ravel())
        return series.where(series.notna(), "").astype(str).tolist()


class DenseFloatArrayTransformer(BaseEstimator, TransformerMixin):
    """Convert sparse matrices (e.g. TF-IDF) into dense float arrays with feature names preserved."""

    def __init__(self, feature_prefix: str = "tfidf") -> None:
        self.feature_prefix = feature_prefix

    def fit(self, X, y=None):  # noqa: N803
        self.n_features_in_ = int(X.shape[1]) if hasattr(X, "shape") else 1
        return self

    def transform(self, X):  # noqa: N803
        if hasattr(X, "toarray"):
            return X.toarray().astype(np.float64)
        return np.asarray(X, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"{self.feature_prefix}_{i}" for i in range(self.n_features_in_)], dtype=object)


class BoundedSelectKBest(BaseEstimator, TransformerMixin):
    """SelectKBest wrapper that clamps k dynamically to actual post-encoding column count in each fold."""

    def __init__(self, score_func, k: int = 30) -> None:
        self.score_func = score_func
        self.k = k

    def fit(self, X, y):  # noqa: N803
        eff_k = max(1, min(int(self.k), int(X.shape[1])))
        self._selector = SelectKBest(score_func=self.score_func, k=eff_k)
        self._selector.fit(X, y)
        return self

    def transform(self, X):  # noqa: N803
        return self._selector.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self._selector.get_feature_names_out(input_features)


class BoundedPCA(BaseEstimator, TransformerMixin):
    """PCA wrapper that clamps n_components safely to fold sample and feature dimensions."""

    def __init__(self, n_components: int = 16, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):  # noqa: N803
        eff_n = max(1, min(int(self.n_components), int(X.shape[0]), int(X.shape[1])))
        self._pca = PCA(n_components=eff_n, random_state=self.random_state)
        self._pca.fit(X, y)
        return self

    def transform(self, X):  # noqa: N803
        return self._pca.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self._pca.get_feature_names_out(input_features)


class NearZeroVarianceFilter(BaseEstimator, TransformerMixin):
    """Fold-local filter removing constant or >=99%-dominant-value numeric columns while keeping >=1 column."""

    def __init__(self, dominant_threshold: float = 0.99) -> None:
        self.dominant_threshold = dominant_threshold

    def fit(self, X, y=None):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_cols = arr.shape[1]
        keep: List[int] = []
        for j in range(n_cols):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size <= 1:
                continue
            _, counts = np.unique(finite, return_counts=True)
            if counts.size <= 1:
                continue
            top_ratio = float(counts.max()) / float(finite.size)
            if float(np.std(finite)) > 1e-12 and top_ratio < float(self.dominant_threshold):
                keep.append(j)
        if not keep and n_cols > 0:
            stds = [float(np.nanstd(arr[:, j])) for j in range(n_cols)]
            keep = [int(np.argmax(stds))]
        self.keep_indices_ = np.asarray(keep, dtype=int)
        self.n_features_in_ = n_cols
        return self

    def transform(self, X):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr[:, self.keep_indices_]

    def get_feature_names_out(self, input_features=None):
        base = (
            [str(f) for f in input_features]
            if input_features is not None
            else [f"x{i}" for i in range(self.n_features_in_)]
        )
        return np.asarray([base[int(i)] for i in self.keep_indices_], dtype=object)


class CollinearityFilter(BaseEstimator, TransformerMixin):
    """Fold-local filter pruning strongly collinear numeric columns greedily by variance."""

    def __init__(self, threshold: float = 0.95, max_checked_cols: int = 120) -> None:
        self.threshold = threshold
        self.max_checked_cols = max_checked_cols

    def fit(self, X, y=None):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_rows, n_cols = arr.shape
        if n_cols <= 1 or n_rows < 3:
            self.keep_indices_ = np.arange(n_cols, dtype=int)
            self.n_features_in_ = n_cols
            return self

        stds = np.std(arr, axis=0)
        order = np.argsort(-stds)
        if len(order) > self.max_checked_cols:
            check_idx = order[: self.max_checked_cols]
            tail_idx = order[self.max_checked_cols :]
        else:
            check_idx = order
            tail_idx = np.asarray([], dtype=int)

        sub = arr[:, check_idx]
        means = np.mean(sub, axis=0)
        s = np.std(sub, axis=0)
        safe_s = np.where(s > 1e-12, s, 1.0)
        normed = (sub - means) / safe_s
        normed[:, s <= 1e-12] = 0.0
        corr = np.abs((normed.T @ normed) / float(n_rows))

        kept_positions: List[int] = []
        for pos in range(len(check_idx)):
            if not kept_positions:
                kept_positions.append(pos)
                continue
            if float(np.max(corr[pos, kept_positions])) < float(self.threshold):
                kept_positions.append(pos)

        kept_orig = sorted([int(check_idx[p]) for p in kept_positions] + [int(t) for t in tail_idx])
        if not kept_orig:
            kept_orig = [0]
        self.keep_indices_ = np.asarray(kept_orig, dtype=int)
        self.n_features_in_ = n_cols
        return self

    def transform(self, X):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr[:, self.keep_indices_]

    def get_feature_names_out(self, input_features=None):
        base = (
            [str(f) for f in input_features]
            if input_features is not None
            else [f"x{i}" for i in range(self.n_features_in_)]
        )
        return np.asarray([base[int(i)] for i in self.keep_indices_], dtype=object)


class RowSummaryTransformer(BaseEstimator, TransformerMixin):
    """Domain-agnostic row-wise numeric statistics appended alongside original features."""

    def fit(self, X, y=None):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.n_features_in_ = arr.shape[1]
        self.enabled_ = arr.shape[1] >= 3
        return self

    def transform(self, X):  # noqa: N803
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if not self.enabled_:
            return arr
        row_mean = np.mean(arr, axis=1, keepdims=True)
        row_std = np.std(arr, axis=1, keepdims=True)
        row_min = np.min(arr, axis=1, keepdims=True)
        row_max = np.max(arr, axis=1, keepdims=True)
        return np.hstack([arr, row_mean, row_std, row_min, row_max])

    def get_feature_names_out(self, input_features=None):
        base = (
            [str(f) for f in input_features]
            if input_features is not None
            else [f"x{i}" for i in range(self.n_features_in_)]
        )
        if not getattr(self, "enabled_", False):
            return np.asarray(base, dtype=object)
        return np.asarray(base + ["row_mean", "row_std", "row_min", "row_max"], dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group training-fold rare categorical values below min_freq into '__RARE__'."""

    def __init__(self, min_freq: float = 0.01) -> None:
        self.min_freq = min_freq

    def fit(self, X, y=None):  # noqa: N803
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_rows, n_cols = arr.shape
        frequent_sets: List[set] = []
        min_count = max(2, int(np.ceil(float(self.min_freq) * max(n_rows, 1))))
        for j in range(n_cols):
            vals = pd.Series(arr[:, j]).astype(str)
            vc = vals.value_counts()
            frequent = set(vc[vc >= min_count].index.tolist())
            if not frequent and not vc.empty:
                frequent = {str(vc.index[0])}
            frequent_sets.append(frequent)
        self.frequent_sets_ = frequent_sets
        self.n_features_in_ = n_cols
        return self

    def transform(self, X):  # noqa: N803
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = arr.astype(object).copy()
        for j in range(self.n_features_in_):
            freq = self.frequent_sets_[j]
            col_strs = pd.Series(arr[:, j]).astype(str).to_numpy()
            out[:, j] = np.where(np.isin(col_strs, list(freq)), col_strs, "__RARE__")
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"cat_{i}" for i in range(self.n_features_in_)], dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Fold-local categorical frequency encoder mapping unseen categories to 0.0."""

    def fit(self, X, y=None):  # noqa: N803
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_rows, n_cols = arr.shape
        mappings: List[Dict[str, float]] = []
        denom = float(max(n_rows, 1))
        for j in range(n_cols):
            vc = pd.Series(arr[:, j]).astype(str).value_counts()
            mappings.append({str(k): float(v) / denom for k, v in vc.items()})
        self.mappings_ = mappings
        self.n_features_in_ = n_cols
        return self

    def transform(self, X):  # noqa: N803
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = np.zeros((arr.shape[0], self.n_features_in_), dtype=np.float64)
        for j in range(self.n_features_in_):
            mapping = self.mappings_[j]
            col_vals = pd.Series(arr[:, j]).astype(str)
            out[:, j] = col_vals.map(mapping).fillna(0.0).to_numpy(dtype=np.float64)
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray([f"{c}_freq" for c in input_features], dtype=object)
        return np.asarray([f"cat_freq_{i}" for i in range(self.n_features_in_)], dtype=object)


def split_feature_roles(X: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Separate numeric, categorical/boolean, and auto-detected free-text columns."""
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    text_cols: List[str] = []

    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(col)
        elif not pd.api.types.is_bool_dtype(series) and is_free_text_series(series, col_name=str(col)):
            text_cols.append(col)
        else:
            categorical_cols.append(col)

    return numeric_cols, categorical_cols, text_cols


def split_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Separate numeric and non-numeric (categorical/boolean/text) feature column names."""
    numeric_cols, categorical_cols, text_cols = split_feature_roles(X)
    return numeric_cols, categorical_cols + text_cols


def _resolve_column_config(base: PreprocessingConfig, overrides: Dict[str, Any]) -> PreprocessingConfig:
    """Merge feature-specific overrides into a base PreprocessingConfig."""
    if not overrides:
        return base
    merged = base.model_dump()
    for key, val in overrides.items():
        if key in merged and key != "feature_transforms":
            merged[key] = val
    return PreprocessingConfig.model_validate(merged)


def estimate_preprocessed_memory_bytes(
    X_sample: pd.DataFrame,
    config: PreprocessingConfig,
) -> Tuple[int, int]:
    """Estimate expanded feature column count and dense float64 matrix size in bytes."""
    numeric_cols, categorical_cols, text_cols = split_feature_roles(X_sample)
    num_count = len(numeric_cols)
    if config.numeric_impute == "knn" and len(X_sample) * max(num_count, 1) > MAX_KNN_IMPUTE_CELLS:
        raise PreprocessingLimitError(
            f"KNN imputation exceeds max cell budget ({len(X_sample) * max(num_count, 1)} > {MAX_KNN_IMPUTE_CELLS})."
        )
    if config.add_missing_indicators and num_count > 0:
        num_count *= 2
    if config.outlier_clip in ("iqr_flag", "zscore_flag") and num_count > 0:
        num_count *= 2
    elif config.outlier_clip == "isolation_forest_flag" and num_count > 0:
        num_count += 1
    if config.feature_interactions == "poly_degree2" and num_count > 0:
        if num_count > MAX_INTERACTION_NUMERIC_COLS:
            raise PreprocessingLimitError(
                f"Polynomial degree-2 interactions require <= {MAX_INTERACTION_NUMERIC_COLS} numeric columns "
                f"(got {num_count}); apply PCA or feature selection instead."
            )
        num_count = (num_count * (num_count + 3)) // 2
    elif config.feature_interactions == "row_stats" and num_count >= 3:
        num_count += 4

    estimated_cols = num_count
    for col in categorical_cols:
        col_cfg = _resolve_column_config(config, config.feature_transforms.get(col, {}))
        if col_cfg.categorical_encode == "onehot":
            n_unique = max(1, int(X_sample[col].nunique(dropna=True)))
            estimated_cols += min(n_unique, col_cfg.max_onehot_categories)
        else:
            estimated_cols += 1

    if config.text_encode != "ignore" and text_cols:
        per_text_cols = (
            config.text_svd_components
            if config.text_encode == "tfidf_svd" and config.text_svd_components is not None
            else (min(32, config.text_max_features) if config.text_encode == "tfidf_svd" else config.text_max_features)
        )
        estimated_cols += len(text_cols) * per_text_cols

    estimated_bytes = len(X_sample) * estimated_cols * 8
    return estimated_cols, estimated_bytes


def _build_scaler(config: PreprocessingConfig):
    if not config.scale_numeric or config.scaler == "none":
        return None
    if config.scaler == "robust":
        return RobustScaler()
    if config.scaler == "minmax":
        return MinMaxScaler()
    if config.scaler == "maxabs":
        return MaxAbsScaler()
    return StandardScaler()


def _build_numeric_pipeline(config: PreprocessingConfig, n_rows: int, random_seed: int) -> Pipeline:
    """Build fold-local cleaning, outlier handling, transformation, and scaling steps for numeric columns."""
    has_missing_strategy = config.numeric_impute in ("median", "mean", "mode", "constant", "knn")
    if has_missing_strategy:
        num_steps: List[Tuple[str, object]] = [
            ("invalid_clean", InvalidValueCleaner(coerce_numeric=True, max_coerced_ratio=1.0)),
            (
                "imputer",
                ValidatedNumericImputer(
                    strategy=config.numeric_impute,
                    fill_value=config.numeric_fill_value,
                    n_neighbors=config.knn_impute_neighbors,
                    add_indicator=config.add_missing_indicators,
                ),
            ),
        ]
    else:
        num_steps = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=config.add_missing_indicators))
        ]

    if config.drop_constant_nzv:
        num_steps.append(("nzv_filter", NearZeroVarianceFilter()))
    if config.collinearity_threshold is not None:
        num_steps.append(("collinear_filter", CollinearityFilter(threshold=config.collinearity_threshold)))

    if config.outlier_clip in ("iqr", "zscore", "winsorize", "quantile_01_99"):
        num_steps.append(("outlier_clip", OutlierHandler(method=config.outlier_clip, mode="clip")))
    elif config.outlier_clip in ("iqr_flag", "zscore_flag", "isolation_forest_flag"):
        method = config.outlier_clip.replace("_flag", "")
        num_steps.append(("outlier_flag", OutlierHandler(method=method, mode="flag", random_state=random_seed)))

    if config.numeric_transform not in ("none", "identity"):
        num_steps.append(
            (
                "numeric_transform",
                StrictNumericTransformer(
                    method=config.numeric_transform,
                    n_quantiles=min(1000, max(10, n_rows)),
                    random_state=random_seed,
                ),
            )
        )

    if config.feature_interactions == "poly_degree2":
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    elif config.feature_interactions == "row_stats":
        num_steps.append(("row_stats", RowSummaryTransformer()))

    scaler = _build_scaler(config)
    if scaler is not None:
        num_steps.append(("scaler", scaler))

    return Pipeline(steps=num_steps)


def _build_categorical_pipeline(config: PreprocessingConfig) -> Pipeline:
    """Build fold-local standardization, missingness handling, rare grouping, and encoding for categorical columns."""
    cat_steps: List[Tuple[str, object]] = []
    if config.categorical_standardize:
        cat_steps.append(("standardize", CategoricalStandardizer()))

    fill_val = config.categorical_fill_value if config.categorical_missing_strategy == "constant" else None
    cat_steps.append(
        (
            "imputer",
            SimpleImputer(
                strategy=config.categorical_missing_strategy,
                fill_value=fill_val,
            ),
        )
    )
    if config.rare_category_min_freq > 0.0:
        cat_steps.append(("rare_grouper", RareCategoryGrouper(min_freq=config.rare_category_min_freq)))

    if config.categorical_encode == "onehot":
        encoder: object = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            max_categories=config.max_onehot_categories,
            sparse_output=False,
        )
    elif config.categorical_encode == "frequency":
        encoder = FrequencyEncoder()
    else:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
    cat_steps.append(("encoder", encoder))
    return Pipeline(steps=cat_steps)


def _group_columns_by_override(
    cols: List[str],
    config: PreprocessingConfig,
    prefix: str,
) -> List[Tuple[str, PreprocessingConfig, List[str]]]:
    """Group columns sharing identical effective config so default groups retain clean legacy names."""
    if not cols:
        return []
    default_cols = [c for c in cols if c not in config.feature_transforms]
    groups: List[Tuple[str, PreprocessingConfig, List[str]]] = []
    if default_cols:
        groups.append((prefix, config, default_cols))

    buckets: Dict[str, Tuple[PreprocessingConfig, List[str]]] = {}
    for col in cols:
        if col not in config.feature_transforms:
            continue
        sub_cfg = _resolve_column_config(config, config.feature_transforms[col])
        sig = json.dumps(sub_cfg.model_dump(), sort_keys=True)
        if sig not in buckets:
            buckets[sig] = (sub_cfg, [])
        buckets[sig][1].append(col)

    for idx, (_, (sub_cfg, sub_cols)) in enumerate(buckets.items()):
        groups.append((f"{prefix}_{idx}", sub_cfg, sub_cols))
    return groups


def build_preprocessor(
    X_sample: pd.DataFrame,
    config: PreprocessingConfig,
    max_preprocessed_mb: int = settings.max_preprocessed_mb,
    task_type: TaskType = "classification",
    random_seed: int = 42,
) -> Union[ColumnTransformer, Pipeline]:
    """Build a bounded, unfitted preprocessor for fold-local feature cleaning & transformation."""
    estimated_cols, estimated_bytes = estimate_preprocessed_memory_bytes(X_sample, config)
    if estimated_cols > MAX_EXPANDED_COLUMNS:
        raise PreprocessingLimitError(
            f"Preprocessed dimensionality ({estimated_cols} features) exceeds limit of {MAX_EXPANDED_COLUMNS}."
        )
    max_bytes = max_preprocessed_mb * 1024 * 1024
    if estimated_bytes > max_bytes:
        raise PreprocessingLimitError(
            f"Estimated preprocessed matrix size ({estimated_bytes / (1024 * 1024):.1f} MB) "
            f"exceeds limit of {max_preprocessed_mb} MB."
        )

    numeric_cols, categorical_cols, text_cols = split_feature_roles(X_sample)
    transformers = []

    for name, grp_cfg, grp_cols in _group_columns_by_override(numeric_cols, config, "num"):
        transformers.append((name, _build_numeric_pipeline(grp_cfg, len(X_sample), random_seed), grp_cols))

    for name, grp_cfg, grp_cols in _group_columns_by_override(categorical_cols, config, "cat"):
        transformers.append((name, _build_categorical_pipeline(grp_cfg), grp_cols))

    if text_cols and config.text_encode != "ignore":
        for t_col in text_cols:
            t_steps: List[Tuple[str, object]] = [
                ("prep", TextSeriesPreparer()),
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=config.text_max_features,
                        ngram_range=(1, 2),
                        token_pattern=r"(?u)\b\w+\b",
                        min_df=1,
                    ),
                ),
            ]
            if config.text_encode == "tfidf_svd":
                svd_k = max(2, min(config.text_svd_components or 24, max(len(X_sample) - 1, 2), config.text_max_features - 1))
                t_steps.append(("svd", TruncatedSVD(n_components=svd_k, random_state=random_seed)))
            else:
                t_steps.append(("to_dense", DenseFloatArrayTransformer(feature_prefix=f"txt_{t_col}")))
            transformers.append((f"txt_{t_col}", Pipeline(steps=t_steps), t_col))

    col_transformer = ColumnTransformer(transformers=transformers, remainder="drop")

    if config.feature_selection == "none" and config.pca_components is None:
        return col_transformer

    post_steps: List[Tuple[str, object]] = [("columns", col_transformer)]
    effective_cols = estimated_cols

    if config.feature_selection != "none":
        post_steps.append(("variance", VarianceThreshold(threshold=0.0)))
        if config.feature_selection in ("kbest_mi", "kbest_f"):
            k = min(config.select_k or min(30, effective_cols), effective_cols)
            if config.feature_selection == "kbest_mi":
                score_func = partial(
                    mutual_info_classif if task_type == "classification" else mutual_info_regression,
                    random_state=random_seed,
                )
            else:
                score_func = f_classif if task_type == "classification" else f_regression
            post_steps.append(("select_kbest", BoundedSelectKBest(score_func=score_func, k=k)))
            effective_cols = k

    if config.pca_components is not None:
        max_pca = max(2, min(config.pca_components, len(X_sample) - 1, effective_cols))
        post_steps.append(("pca", BoundedPCA(n_components=max_pca, random_state=random_seed)))

    return Pipeline(steps=post_steps)
