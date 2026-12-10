from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from app.ml.splitter import compute_feature_hashes

_SENTINEL_MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "?",
    "-",
    "--",
    "inf",
    "-inf",
    "+inf",
    "infinity",
    "-infinity",
    "missing",
    "unknown",
}
_BOOL_TRUE_TOKENS = {"true", "t", "yes", "y", "1", "1.0"}
_BOOL_FALSE_TOKENS = {"false", "f", "no", "n", "0", "0.0"}

MAX_KNN_IMPUTE_CELLS = 2_000_000


class PreprocessingValidationError(ValueError):
    """Raised when a preprocessing precondition, compatibility check, or stability invariant fails."""


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Picklable monotonic log1p transform supporting zero and negative values."""
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


def identity_array(x: np.ndarray) -> np.ndarray:
    """Picklable numeric identity pass-through."""
    return x


def _as_dataframe(X: Any, column_names: Optional[List[str]] = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = column_names if column_names and len(column_names) == arr.shape[1] else [f"f_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def _as_2d_float(X: Any) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        arr = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def assert_no_missing_target(y: Any) -> None:
    """Enforce Phase 2 invariant: target labels must never be imputed."""
    series = pd.Series(y)
    if series.isna().any():
        raise PreprocessingValidationError(
            f"Target contains {int(series.isna().sum())} missing label(s); missing targets must never be imputed."
        )


class InvalidValueCleaner(BaseEstimator, TransformerMixin):
    """Sanitize numeric infinities and sentinel missing strings consistently across train and serving."""

    def __init__(self, coerce_numeric: bool = True, max_coerced_ratio: float = 0.95) -> None:
        self.coerce_numeric = coerce_numeric
        self.max_coerced_ratio = max_coerced_ratio

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        self.numeric_cols_: List[str] = [
            col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
        ]
        # Detect object columns that are predominantly numeric with sentinel/mixed invalid entries
        if self.coerce_numeric:
            for col in df.columns:
                if col in self.numeric_cols_ or pd.api.types.is_bool_dtype(df[col]):
                    continue
                non_null = df[col].dropna()
                if len(non_null) >= 4:
                    parsed = pd.to_numeric(non_null, errors="coerce")
                    if float(parsed.notna().mean()) >= 0.60:
                        self.numeric_cols_.append(col)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: Any):  # noqa: N803
        df = _as_dataframe(X, list(self.feature_names_in_))
        is_df = isinstance(X, pd.DataFrame)
        for col in df.columns:
            if col in self.numeric_cols_:
                s_num = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if len(s_num) > 0:
                    bad_ratio = float((s_num.isna() & df[col].notna()).mean())
                    if bad_ratio > float(self.max_coerced_ratio):
                        raise PreprocessingValidationError(
                            f"Column '{col}' contains {bad_ratio * 100:.1f}% non-numeric invalid entries."
                        )
                df[col] = s_num.astype(np.float64)
            else:
                s = df[col]
                if s.dtype == object or pd.api.types.is_string_dtype(s):
                    stripped = s.astype(object).where(s.notna(), None)
                    cleaned = []
                    for v in stripped:
                        if v is None or (isinstance(v, float) and np.isnan(v)):
                            cleaned.append(np.nan)
                        elif str(v).strip().lower() in _SENTINEL_MISSING_TOKENS:
                            cleaned.append(np.nan)
                        else:
                            cleaned.append(v)
                    df[col] = pd.Series(cleaned, index=df.index, dtype=object)
        return df if is_df else df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class TypeCorrectionTransformer(BaseEstimator, TransformerMixin):
    """Validate and enforce stable numeric, boolean, and string feature types."""

    def __init__(
        self,
        column_types: Optional[Dict[str, str]] = None,
        strict_numeric_threshold: float = 0.5,
    ) -> None:
        self.column_types = column_types
        self.strict_numeric_threshold = strict_numeric_threshold

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        inferred: Dict[str, str] = {}
        explicit = dict(self.column_types or {})
        for col in df.columns:
            if col in explicit:
                inferred[col] = explicit[col]
            elif pd.api.types.is_bool_dtype(df[col]):
                inferred[col] = "boolean"
            elif pd.api.types.is_numeric_dtype(df[col]):
                inferred[col] = "numeric"
            else:
                non_null = df[col].dropna()
                if len(non_null) >= 4:
                    lower = {str(v).strip().lower() for v in non_null.unique()}
                    if lower and lower.issubset(_BOOL_TRUE_TOKENS | _BOOL_FALSE_TOKENS):
                        inferred[col] = "boolean"
                    elif float(pd.to_numeric(non_null, errors="coerce").notna().mean()) >= 0.70:
                        inferred[col] = "numeric"
                    else:
                        inferred[col] = "categorical"
                else:
                    inferred[col] = "categorical"
        self.resolved_types_ = inferred
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: Any):  # noqa: N803
        df = _as_dataframe(X, list(self.feature_names_in_))
        for col, ctype in self.resolved_types_.items():
            if col not in df.columns:
                continue
            if ctype == "numeric":
                parsed = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                non_null_mask = df[col].notna()
                if int(non_null_mask.sum()) > 0:
                    unparsed_ratio = float((parsed.isna() & non_null_mask).sum()) / float(int(non_null_mask.sum()))
                    if unparsed_ratio > float(self.strict_numeric_threshold):
                        raise PreprocessingValidationError(
                            f"Type validation failed for numeric column '{col}': {unparsed_ratio * 100:.1f}% non-numeric values."
                        )
                df[col] = parsed.astype(np.float64)
            elif ctype == "boolean":
                mapped: List[float] = []
                for v in df[col]:
                    if pd.isna(v):
                        mapped.append(np.nan)
                    else:
                        tok = str(v).strip().lower()
                        if tok in _BOOL_TRUE_TOKENS:
                            mapped.append(1.0)
                        elif tok in _BOOL_FALSE_TOKENS:
                            mapped.append(0.0)
                        else:
                            raise PreprocessingValidationError(
                                f"Invalid boolean token '{v}' encountered in column '{col}'."
                            )
                df[col] = pd.Series(mapped, index=df.index, dtype=np.float64)
            else:
                df[col] = df[col].where(df[col].notna(), np.nan).map(
                    lambda v: np.nan if pd.isna(v) else str(v)
                )
        return df if isinstance(X, pd.DataFrame) else df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class CategoricalStandardizer(BaseEstimator, TransformerMixin):
    """Trim whitespace, collapse inner spacing, normalize casing, and convert sentinel tokens to NaN."""

    def __init__(self, case: str = "lower", strip_whitespace: bool = True) -> None:
        self.case = case
        self.strip_whitespace = strip_whitespace

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: Any):  # noqa: N803
        df = _as_dataframe(X, list(self.feature_names_in_))
        for col in df.columns:
            out_vals: List[Any] = []
            for v in df[col]:
                if pd.isna(v):
                    out_vals.append(np.nan)
                    continue
                s = str(v)
                if self.strip_whitespace:
                    s = " ".join(s.split())
                if s.lower() in _SENTINEL_MISSING_TOKENS:
                    out_vals.append(np.nan)
                    continue
                if self.case == "lower":
                    s = s.lower()
                elif self.case == "upper":
                    s = s.upper()
                out_vals.append(s)
            df[col] = pd.Series(out_vals, index=df.index, dtype=object)
        return df if isinstance(X, pd.DataFrame) else df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class MissingnessIndicatorTransformer(BaseEstimator, TransformerMixin):
    """Append binary missingness indicator columns without dropping or mutating input columns."""

    def __init__(self, features: str = "missing-only") -> None:
        self.features = features

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self._indicator = MissingIndicator(features=self.features, error_on_new=False)
        self._indicator.fit(df)
        idx = getattr(self._indicator, "features_", np.array([], dtype=int))
        self.indicated_cols_ = [str(self.feature_names_in_[int(i)]) for i in idx]
        return self

    def transform(self, X: Any):  # noqa: N803
        df = _as_dataframe(X, list(self.feature_names_in_))
        ind = self._indicator.transform(df)
        if ind.shape[1] > 0:
            for j, col in enumerate(self.indicated_cols_):
                df[f"{col}_missing"] = ind[:, j].astype(np.float64)
        return df if isinstance(X, pd.DataFrame) else df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = (
            [str(f) for f in input_features]
            if input_features is not None
            else [str(f) for f in self.feature_names_in_]
        )
        return np.asarray(base + [f"{c}_missing" for c in self.indicated_cols_], dtype=object)


class ValidatedNumericImputer(BaseEstimator, TransformerMixin):
    """Fold-local numeric imputer supporting mean, median, mode, constant, and resource-bounded KNN."""

    def __init__(
        self,
        strategy: str = "median",
        fill_value: Optional[float] = None,
        n_neighbors: int = 5,
        add_indicator: bool = False,
        max_knn_cells: int = MAX_KNN_IMPUTE_CELLS,
    ) -> None:
        self.strategy = strategy
        self.fill_value = fill_value
        self.n_neighbors = n_neighbors
        self.add_indicator = add_indicator
        self.max_knn_cells = max_knn_cells

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        arr = _as_2d_float(X)
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = (
            np.asarray(list(X.columns), dtype=object)
            if isinstance(X, pd.DataFrame)
            else np.asarray([f"num_{i}" for i in range(self.n_features_in_)], dtype=object)
        )
        if np.isinf(arr).any():
            raise PreprocessingValidationError(
                "Numeric imputation precondition failed: clean ±inf values with invalid_value_clean first."
            )
        if self.strategy == "knn":
            cells = int(arr.shape[0]) * int(arr.shape[1])
            if cells > int(self.max_knn_cells):
                raise PreprocessingValidationError(
                    f"KNN imputation requires <= {self.max_knn_cells} matrix cells (got {cells}); "
                    "use mean/median imputation instead."
                )
            eff_k = max(1, min(int(self.n_neighbors), max(1, int(arr.shape[0]) - 1)))
            self._imputer: Any = KNNImputer(n_neighbors=eff_k, keep_empty_features=True)
            self._indicator: Optional[MissingIndicator] = (
                MissingIndicator(features="missing-only", error_on_new=False).fit(arr)
                if self.add_indicator
                else None
            )
        else:
            sk_strategy = "most_frequent" if self.strategy == "mode" else self.strategy
            fill_val = 0.0 if (sk_strategy == "constant" and self.fill_value is None) else self.fill_value
            self._imputer = SimpleImputer(
                strategy=sk_strategy,
                fill_value=fill_val,
                add_indicator=self.add_indicator,
                keep_empty_features=True,
            )
            self._indicator = None
        self._imputer.fit(arr)
        return self

    def transform(self, X: Any):  # noqa: N803
        arr = _as_2d_float(X)
        if np.isinf(arr).any():
            arr = np.where(np.isinf(arr), np.nan, arr)
        out = self._imputer.transform(arr)
        if self._indicator is not None:
            ind = self._indicator.transform(arr)
            if ind.shape[1] > 0:
                out = np.hstack([out, ind.astype(np.float64)])
        if isinstance(X, pd.DataFrame):
            names = list(self.get_feature_names_out(X.columns))
            return pd.DataFrame(out, index=X.index, columns=names)
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = (
            [str(f) for f in input_features]
            if input_features is not None
            else [str(f) for f in self.feature_names_in_]
        )
        if self._indicator is not None:
            idx = getattr(self._indicator, "features_", np.array([], dtype=int))
            return np.asarray(base + [f"{base[int(i)]}_missing" for i in idx], dtype=object)
        if self.add_indicator and hasattr(self._imputer, "indicator_") and self._imputer.indicator_ is not None:
            idx = getattr(self._imputer.indicator_, "features_", np.array([], dtype=int))
            return np.asarray(base + [f"{base[int(i)]}_missing" for i in idx], dtype=object)
        return np.asarray(base, dtype=object)


class ConstantAndEmptyFeatureRemover(BaseEstimator, TransformerMixin):
    """Remove all-null, constant, and optional near-zero-variance columns learned strictly on fit."""

    def __init__(self, drop_near_zero_variance: bool = False, dominant_threshold: float = 0.99) -> None:
        self.drop_near_zero_variance = drop_near_zero_variance
        self.dominant_threshold = dominant_threshold

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        keep_cols: List[str] = []
        removed_cols: List[str] = []
        for col in df.columns:
            s = df[col]
            non_null = s.dropna()
            if non_null.empty:
                removed_cols.append(col)
                continue
            if int(non_null.nunique()) <= 1:
                removed_cols.append(col)
                continue
            if self.drop_near_zero_variance:
                top_ratio = float(non_null.astype(str).value_counts(normalize=True).iloc[0])
                if top_ratio >= float(self.dominant_threshold):
                    removed_cols.append(col)
                    continue
            keep_cols.append(col)
        if not keep_cols and len(df.columns) > 0:
            keep_cols = [str(df.columns[0])]
            removed_cols = [str(c) for c in df.columns[1:]]
        self.keep_cols_ = keep_cols
        self.removed_features_ = removed_cols
        return self

    def transform(self, X: Any):  # noqa: N803
        df = _as_dataframe(X, list(self.feature_names_in_))
        out = df[self.keep_cols_].copy()
        return out if isinstance(X, pd.DataFrame) else out.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.keep_cols_, dtype=object)


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Detect outliers via IQR, Z-score, or Isolation Forest and apply non-destructive flagging or clipping."""

    def __init__(
        self,
        method: str = "iqr",
        mode: str = "clip",
        threshold: Optional[float] = None,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        contamination: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.method = method
        self.mode = mode
        self.threshold = threshold
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        if self.method == "isolation_forest" and self.mode in ("clip", "winsorize"):
            raise PreprocessingValidationError(
                "Isolation Forest detects joint row anomalies and only supports mode='flag', not coordinate clipping."
            )
        if self.method == "winsorize" and self.mode == "flag":
            self.lower_quantile = float(self.lower_quantile)
        arr = _as_2d_float(X)
        n_rows, n_cols = arr.shape
        self.n_features_in_ = n_cols
        self.feature_names_in_ = (
            np.asarray(list(X.columns), dtype=object)
            if isinstance(X, pd.DataFrame)
            else np.asarray([f"num_{i}" for i in range(n_cols)], dtype=object)
        )
        self.lower_ = np.full(n_cols, -np.inf, dtype=float)
        self.upper_ = np.full(n_cols, np.inf, dtype=float)
        self._iso: Optional[IsolationForest] = None
        outlier_counts = np.zeros(n_cols, dtype=int)

        if self.method == "isolation_forest":
            if np.isnan(arr).any():
                raise PreprocessingValidationError(
                    "Isolation Forest outlier detection requires imputed finite numeric values first."
                )
            contam = max(0.005, min(0.49, float(self.contamination)))
            iso = IsolationForest(contamination=contam, random_state=self.random_state, n_estimators=100)
            preds = iso.fit_predict(arr)
            self._iso = iso
            self.iso_train_outliers_ = int((preds == -1).sum())
            return self

        for j in range(n_cols):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size < 4:
                continue
            if self.method in ("winsorize", "quantile_01_99"):
                lo = float(np.percentile(finite, 100.0 * float(self.lower_quantile)))
                hi = float(np.percentile(finite, 100.0 * float(self.upper_quantile)))
            elif self.method == "zscore":
                mean = float(np.mean(finite))
                std = float(np.std(finite, ddof=0))
                if std <= 1e-12:
                    continue
                k = float(self.threshold if self.threshold is not None else 3.0)
                lo = mean - k * std
                hi = mean + k * std
            else:
                q1 = float(np.percentile(finite, 25.0))
                q3 = float(np.percentile(finite, 75.0))
                iqr = q3 - q1
                if iqr <= 1e-12:
                    continue
                k = float(self.threshold if self.threshold is not None else 1.5)
                lo = q1 - k * iqr
                hi = q3 + k * iqr
            if hi > lo + 1e-12:
                self.lower_[j] = lo
                self.upper_[j] = hi
                outlier_counts[j] = int(((finite < lo) | (finite > hi)).sum())

        self.outlier_counts_ = outlier_counts
        return self

    def transform(self, X: Any):  # noqa: N803
        arr = _as_2d_float(X)
        if self.method == "isolation_forest":
            if self._iso is None:
                raise RuntimeError("OutlierHandler must be fitted before transform.")
            if np.isnan(arr).any():
                raise PreprocessingValidationError(
                    "Isolation Forest transform received missing values; impute missing values before detection."
                )
            flags = (self._iso.predict(arr) == -1).astype(np.float64).reshape(-1, 1)
            out = np.hstack([arr, flags])
        elif self.mode == "flag":
            flag_cols = ((arr < self.lower_) | (arr > self.upper_)).astype(np.float64)
            out = np.hstack([arr, flag_cols])
        else:
            out = np.clip(arr, self.lower_, self.upper_)

        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(out, index=X.index, columns=list(self.get_feature_names_out(X.columns)))
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = (
            [str(f) for f in input_features]
            if input_features is not None
            else [str(f) for f in self.feature_names_in_]
        )
        if self.method == "isolation_forest":
            return np.asarray(base + ["isolation_forest_outlier"], dtype=object)
        if self.mode == "flag":
            return np.asarray(base + [f"{c}_outlier" for c in base], dtype=object)
        return np.asarray(base, dtype=object)


class StrictNumericTransformer(BaseEstimator, TransformerMixin):
    """Domain-validated numerical transforms checking strict mathematical preconditions and stability."""

    def __init__(
        self,
        method: str = "identity",
        n_quantiles: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.method = method
        self.n_quantiles = n_quantiles
        self.random_state = random_state

    def _validate_domain(self, arr: np.ndarray, context: str) -> None:
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise PreprocessingValidationError(
                f"Transform '{self.method}' ({context}) requires imputed finite values without NaN or Inf."
            )
        if arr.size == 0:
            return
        if self.method in ("log", "box_cox") and float(np.min(arr)) <= 0.0:
            raise PreprocessingValidationError(
                f"Transform '{self.method}' ({context}) requires strictly positive (> 0) values; got min={float(np.min(arr)):.4g}."
            )
        if self.method == "log1p" and float(np.min(arr)) < 0.0:
            raise PreprocessingValidationError(
                f"Transform 'log1p' ({context}) requires non-negative (>= 0) values; use 'log1p_abs' for signed inputs."
            )

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        arr = _as_2d_float(X)
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = (
            np.asarray(list(X.columns), dtype=object)
            if isinstance(X, pd.DataFrame)
            else np.asarray([f"num_{i}" for i in range(self.n_features_in_)], dtype=object)
        )
        self._validate_domain(arr, "fit")

        if self.method in ("none", "identity"):
            self._inner: Any = FunctionTransformer(identity_array, validate=False)
        elif self.method == "log":
            self._inner = FunctionTransformer(np.log, validate=False)
        elif self.method == "log1p":
            self._inner = FunctionTransformer(np.log1p, validate=False)
        elif self.method == "log1p_abs":
            self._inner = FunctionTransformer(signed_log1p, validate=False)
        elif self.method == "box_cox":
            stds = np.std(arr, axis=0)
            if np.any(stds <= 1e-12):
                raise PreprocessingValidationError(
                    "Transform 'box_cox' requires non-constant feature variance (std > 0)."
                )
            self._inner = PowerTransformer(method="box-cox", standardize=False)
        elif self.method == "yeo_johnson":
            self._inner = PowerTransformer(method="yeo-johnson", standardize=False)
        elif self.method in ("quantile_normal", "quantile_uniform"):
            if arr.shape[0] < 2:
                raise PreprocessingValidationError("Quantile transformation requires at least 2 training samples.")
            eff_q = min(int(self.n_quantiles), max(2, int(arr.shape[0])))
            out_dist = "uniform" if self.method == "quantile_uniform" else "normal"
            self._inner = QuantileTransformer(
                n_quantiles=eff_q,
                output_distribution=out_dist,
                random_state=self.random_state,
            )
        elif self.method == "standard":
            self._inner = StandardScaler()
        elif self.method == "minmax":
            self._inner = MinMaxScaler()
        elif self.method == "robust":
            self._inner = RobustScaler()
        elif self.method == "maxabs":
            self._inner = MaxAbsScaler()
        else:
            raise PreprocessingValidationError(f"Unsupported numeric transformation '{self.method}'.")

        self._inner.fit(arr)
        return self

    def transform(self, X: Any):  # noqa: N803
        arr = _as_2d_float(X)
        self._validate_domain(arr, "transform")
        out = self._inner.transform(arr)
        if not np.all(np.isfinite(out)):
            raise PreprocessingValidationError(
                f"Transform '{self.method}' produced non-finite values during transform."
            )
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(out, index=X.index, columns=list(self.get_feature_names_out(X.columns)))
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class ValidatedOrdinalEncoder(BaseEstimator, TransformerMixin):
    """Ordinal encoder enforcing explicit ordering evidence or documented justification."""

    def __init__(
        self,
        ordered_categories: Optional[Dict[str, List[str]]] = None,
        allow_arbitrary_order: bool = False,
    ) -> None:
        self.ordered_categories = ordered_categories
        self.allow_arbitrary_order = allow_arbitrary_order

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        cats_spec: Any = "auto"
        if self.ordered_categories:
            ordered_lists: List[List[str]] = []
            for col in df.columns:
                if col not in self.ordered_categories:
                    if not self.allow_arbitrary_order:
                        raise PreprocessingValidationError(
                            f"Ordinal encoding requires explicit ordered_categories for '{col}' or documented justification."
                        )
                    vals = sorted(df[col].dropna().astype(str).unique().tolist())
                    ordered_lists.append(vals if vals else ["__MISSING__"])
                else:
                    ordered_lists.append([str(v) for v in self.ordered_categories[col]])
            cats_spec = ordered_lists
        elif not self.allow_arbitrary_order:
            raise PreprocessingValidationError(
                "Ordinal encoding must not assume arbitrary category order without 'ordered_categories' or documented justification."
            )

        self._enc = OrdinalEncoder(
            categories=cats_spec,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        str_df = df.astype(object).where(df.notna(), "__MISSING__").astype(str)
        self._enc.fit(str_df)
        return self

    def transform(self, X: Any):  # noqa: N803
        df = _as_dataframe(X, list(self.feature_names_in_))
        str_df = df.astype(object).where(df.notna(), "__MISSING__").astype(str)
        out = self._enc.transform(str_df)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(out, index=X.index, columns=list(self.feature_names_in_))
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


def audit_training_duplicates_and_contradictions(
    X_train: pd.DataFrame,
    y_train: Optional[Any] = None,
) -> Dict[str, Any]:
    """Identify exact duplicates and contradictory feature-target records strictly inside training data."""
    if len(X_train) == 0:
        return {
            "exact_duplicate_feature_rows": 0,
            "contradictory_groups": 0,
            "contradictory_rows": 0,
            "deduplicated": False,
        }

    cols = list(X_train.columns)
    hashes = compute_feature_hashes(X_train, cols) if cols else np.arange(len(X_train)).astype(str)
    unique_count = int(len(pd.unique(hashes)))
    exact_dup_count = int(len(hashes) - unique_count)

    contradictory_groups = 0
    contradictory_rows = 0
    if y_train is not None:
        y_ser = pd.Series(y_train).astype(str).to_numpy()
        pair_df = pd.DataFrame({"_h": hashes, "_y": y_ser})
        grp = pair_df.groupby("_h", sort=False)["_y"].agg(["count", "nunique"])
        conflicts = grp[grp["nunique"] > 1]
        contradictory_groups = int(len(conflicts))
        contradictory_rows = int(conflicts["count"].sum()) if not conflicts.empty else 0

    return {
        "exact_duplicate_feature_rows": exact_dup_count,
        "contradictory_groups": contradictory_groups,
        "contradictory_rows": contradictory_rows,
        "deduplicated": False,
    }


def deduplicate_training_partition(
    X_train: pd.DataFrame,
    y_train: Any,
    *,
    justification: str,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """Explicitly deduplicate identical training feature+target records while preserving val/test untouched."""
    if not justification or not str(justification).strip():
        raise PreprocessingValidationError(
            "Destructive training deduplication requires a documented non-empty justification."
        )
    assert_no_missing_target(y_train)
    audit = audit_training_duplicates_and_contradictions(X_train, y_train)
    cols = list(X_train.columns)
    hashes = compute_feature_hashes(X_train, cols) if cols else np.arange(len(X_train)).astype(str)
    y_arr = np.asarray(y_train)
    combined = pd.Series([f"{h}::{y_val}" for h, y_val in zip(hashes, y_arr)], index=X_train.index)
    keep_mask = ~combined.duplicated(keep="first")
    X_clean = X_train.loc[keep_mask].copy()
    y_clean = y_arr[keep_mask.to_numpy()]
    dropped = int(len(X_train) - len(X_clean))
    audit.update(
        {
            "deduplicated": dropped > 0,
            "rows_before": int(len(X_train)),
            "rows_after": int(len(X_clean)),
            "rows_dropped": dropped,
            "justification": justification.strip(),
        }
    )
    return X_clean, y_clean, audit
