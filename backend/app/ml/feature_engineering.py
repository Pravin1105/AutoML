from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import LogisticRegression, Ridge

from app.core.resources import ESTIMATOR_N_JOBS
from app.ml.cleaners import PreprocessingValidationError, assert_no_missing_target


def _as_numeric_df(X: Any, cols: Optional[List[str]] = None) -> Tuple[pd.DataFrame, List[str]]:
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=cols)
    use_cols = cols if cols is not None else [str(c) for c in df.columns]
    for col in use_cols:
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            raise PreprocessingValidationError(
                f"Operation requires numeric finite values; column '{col}' has dtype '{df[col].dtype}'."
            )
        arr = df[col].to_numpy(dtype=float)
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise PreprocessingValidationError(
                f"Operation requires imputed finite numeric values; clean NaN/Inf in '{col}' first."
            )
    return df[use_cols].astype(np.float64), use_cols


class PolynomialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Bounded polynomial expansion preventing uncontrolled combinatorial feature explosion."""

    def __init__(
        self,
        degree: int = 2,
        interaction_only: bool = False,
        max_input_cols: int = 20,
        max_output_cols: int = 500,
    ) -> None:
        self.degree = degree
        self.interaction_only = interaction_only
        self.max_input_cols = max_input_cols
        self.max_output_cols = max_output_cols

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        num_df, cols = _as_numeric_df(X)
        if len(cols) > int(self.max_input_cols):
            raise PreprocessingValidationError(
                f"Polynomial features capped at {self.max_input_cols} input numeric columns (got {len(cols)})."
            )
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)

        powers: List[str] = []
        if not self.interaction_only:
            powers = [str(c) for c in cols]
            for i in range(len(cols)):
                for j in range(i, len(cols)):
                    if i == j:
                        powers.append(f"{cols[i]}_pow2")
                    else:
                        powers.append(f"{cols[i]}_x_{cols[j]}")
        else:
            powers = [str(c) for c in cols]
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    powers.append(f"{cols[i]}_x_{cols[j]}")
        if len(powers) > int(self.max_output_cols):
            raise PreprocessingValidationError(
                f"Expanded polynomial output ({len(powers)} features) exceeds cap of {self.max_output_cols}."
            )
        self.output_names_ = powers
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, cols = _as_numeric_df(X, list(self.feature_names_in_))
        arr = num_df.to_numpy(dtype=np.float64)
        parts = [arr]
        n = len(cols)
        for i in range(n):
            start_j = i if not self.interaction_only else i + 1
            for j in range(start_j, n):
                parts.append((arr[:, i] * arr[:, j]).reshape(-1, 1))
        out = np.hstack(parts)
        if not np.all(np.isfinite(out)):
            raise PreprocessingValidationError("Polynomial expansion produced non-finite values.")
        return pd.DataFrame(out, index=num_df.index, columns=self.output_names_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)

class PairwiseInteractionTransformer(BaseEstimator, TransformerMixin):
    """Create bounded multiplicative pairwise interaction terms preserving existing feature names."""

    def __init__(self, pairs: Optional[List[Tuple[str, str]]] = None, max_pairs: int = 30) -> None:
        self.pairs = pairs
        self.max_pairs = max_pairs

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        num_df, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)
        if self.pairs is not None:
            resolved = [(str(a), str(b)) for a, b in self.pairs]
            for a, b in resolved:
                if a not in cols or b not in cols:
                    raise PreprocessingValidationError(f"Interaction pair ({a}, {b}) references missing numeric column.")
        else:
            resolved = []
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    resolved.append((cols[i], cols[j]))
                    if len(resolved) >= int(self.max_pairs):
                        break
                if len(resolved) >= int(self.max_pairs):
                    break
        if len(resolved) > int(self.max_pairs):
            raise PreprocessingValidationError(f"Pairwise interactions exceed limit of {self.max_pairs} pairs.")
        self.resolved_pairs_ = resolved
        self.output_names_ = list(cols) + [f"{a}_x_{b}" for a, b in resolved]
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        out = num_df.copy()
        for a, b in self.resolved_pairs_:
            prod = out[a].to_numpy(dtype=np.float64) * out[b].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(prod)):
                raise PreprocessingValidationError(f"Pairwise product {a} * {b} produced non-finite values.")
            out[f"{a}_x_{b}"] = prod
        return out[self.output_names_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)

class RatioDifferenceTransformer(BaseEstimator, TransformerMixin):
    """Create bounded ratio (a / b) and difference (a - b) features with zero-division validation."""

    def __init__(
        self,
        pairs: Optional[List[Tuple[str, str]]] = None,
        mode: str = "both",
        zero_policy: str = "reject",
        eps: float = 1e-6,
        max_pairs: int = 15,
    ) -> None:
        self.pairs = pairs
        self.mode = mode
        self.zero_policy = zero_policy
        self.eps = eps
        self.max_pairs = max_pairs

    def _compute_ratio(self, num: np.ndarray, den: np.ndarray, a: str, b: str) -> np.ndarray:
        near_zero = np.abs(den) <= float(self.eps)
        if self.zero_policy == "reject" and near_zero.any():
            raise PreprocessingValidationError(
                f"Ratio feature '{a} / {b}' blocked: denominator '{b}' contains zero/near-zero values."
            )
        safe_den = np.where(near_zero, np.where(den >= 0, float(self.eps), -float(self.eps)), den)
        res = num / safe_den
        if not np.all(np.isfinite(res)):
            raise PreprocessingValidationError(f"Ratio feature '{a} / {b}' produced non-finite output.")
        return res

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        num_df, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)
        if self.mode not in ("ratio", "difference", "both"):
            raise PreprocessingValidationError(f"Unsupported RatioDifference mode '{self.mode}'.")

        if self.pairs is not None:
            resolved = [(str(a), str(b)) for a, b in self.pairs]
        else:
            resolved = [(cols[i], cols[i + 1]) for i in range(0, min(len(cols) - 1, int(self.max_pairs)))]

        for a, b in resolved:
            if a not in cols or b not in cols:
                raise PreprocessingValidationError(f"Ratio/difference pair ({a}, {b}) references missing numeric column.")
            if self.mode in ("ratio", "both"):
                self._compute_ratio(num_df[a].to_numpy(dtype=float), num_df[b].to_numpy(dtype=float), a, b)

        extra: List[str] = []
        for a, b in resolved:
            if self.mode in ("difference", "both"):
                extra.append(f"{a}_minus_{b}")
            if self.mode in ("ratio", "both"):
                extra.append(f"{a}_div_{b}")
        self.resolved_pairs_ = resolved
        self.output_names_ = list(cols) + extra
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        out = num_df.copy()
        for a, b in self.resolved_pairs_:
            va = out[a].to_numpy(dtype=np.float64)
            vb = out[b].to_numpy(dtype=np.float64)
            if self.mode in ("difference", "both"):
                out[f"{a}_minus_{b}"] = va - vb
            if self.mode in ("ratio", "both"):
                out[f"{a}_div_{b}"] = self._compute_ratio(va, vb, a, b)
        return out[self.output_names_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)

class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract inference-safe single-row calendar components cleanly from temporal string columns."""

    _ALLOWED_PARTS = ("year", "month", "day", "dayofweek", "hour", "is_weekend")

    def __init__(self, components: Optional[List[str]] = None) -> None:
        self.components = components

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.feature_names_in_ = np.asarray([str(c) for c in df.columns], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        parts = self.components or ["year", "month", "day", "dayofweek", "is_weekend"]
        invalid_parts = [p for p in parts if p not in self._ALLOWED_PARTS]
        if invalid_parts:
            raise PreprocessingValidationError(f"Unsupported datetime components: {invalid_parts}")
        self.active_parts_ = list(parts)
        for col in self.feature_names_in_:
            parsed = pd.to_datetime(df[col], format="mixed", errors="coerce")
            if float(parsed.notna().mean()) < 0.5:
                raise PreprocessingValidationError(
                    f"Column '{col}' could not be parsed cleanly as datetime (< 50% valid timestamps)."
                )
        out_names: List[str] = []
        for col in self.feature_names_in_:
            for part in self.active_parts_:
                out_names.append(f"{col}_{part}")
        self.output_names_ = out_names
        return self

    def transform(self, X: Any):  # noqa: N803
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        out_data: Dict[str, np.ndarray] = {}
        for col in self.feature_names_in_:
            parsed = pd.to_datetime(df[col], format="mixed", errors="coerce")
            for part in self.active_parts_:
                if part == "year":
                    vals = parsed.dt.year
                elif part == "month":
                    vals = parsed.dt.month
                elif part == "day":
                    vals = parsed.dt.day
                elif part == "dayofweek":
                    vals = parsed.dt.dayofweek
                elif part == "hour":
                    vals = parsed.dt.hour
                else:
                    vals = (parsed.dt.dayofweek >= 5).astype(float)
                out_data[f"{col}_{part}"] = vals.fillna(0.0).to_numpy(dtype=np.float64)
        return pd.DataFrame(out_data, index=df.index, columns=self.output_names_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)

class CyclicalFeatureEncoder(BaseEstimator, TransformerMixin):
    """Encode periodic numeric variables onto unit-circle (sin, cos) components."""

    def __init__(self, period: float = 12.0, drop_original: bool = True) -> None:
        self.period = period
        self.drop_original = drop_original

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        if float(self.period) <= 0.0:
            raise PreprocessingValidationError(f"Cyclical encoding requires positive period > 0 (got {self.period}).")
        _, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)
        out_names: List[str] = []
        for col in cols:
            if not self.drop_original:
                out_names.append(col)
            out_names.extend([f"{col}_sin", f"{col}_cos"])
        self.output_names_ = out_names
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, cols = _as_numeric_df(X, list(self.feature_names_in_))
        out_data: Dict[str, np.ndarray] = {}
        for col in cols:
            vals = num_df[col].to_numpy(dtype=np.float64)
            angles = 2.0 * np.pi * (vals / float(self.period))
            if not self.drop_original:
                out_data[col] = vals
            out_data[f"{col}_sin"] = np.sin(angles)
            out_data[f"{col}_cos"] = np.cos(angles)
        return pd.DataFrame(out_data, index=num_df.index, columns=self.output_names_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)

class TrainingGroupAggregateTransformer(BaseEstimator, TransformerMixin):
    """Learn feature-only category group means/stds inside training split for leak-free inference."""

    def __init__(self, group_column: str, value_columns: List[str]) -> None:
        self.group_column = group_column
        self.value_columns = value_columns

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.group_column not in df.columns:
            raise PreprocessingValidationError(f"Group aggregate column '{self.group_column}' not found.")
        missing_vals = [c for c in self.value_columns if c not in df.columns]
        if missing_vals:
            raise PreprocessingValidationError(f"Value column(s) {missing_vals} not found for group aggregation.")
        self.feature_names_in_ = np.asarray([str(c) for c in df.columns], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)

        keys = df[self.group_column].fillna("__MISSING__").astype(str)
        means_map: Dict[str, Dict[str, float]] = {}
        stds_map: Dict[str, Dict[str, float]] = {}
        global_means: Dict[str, float] = {}
        global_stds: Dict[str, float] = {}
        extra_cols: List[str] = []

        for vcol in self.value_columns:
            vals = pd.to_numeric(df[vcol], errors="coerce").replace([np.inf, -np.inf], np.nan)
            g_mean = float(vals.mean()) if vals.notna().any() else 0.0
            g_std = float(vals.std(ddof=0)) if vals.notna().sum() > 1 else 0.0
            global_means[vcol] = g_mean
            global_stds[vcol] = g_std
            grp = pd.DataFrame({"_k": keys, "_v": vals}).groupby("_k")["_v"]
            means_map[vcol] = {str(k): float(v) for k, v in grp.mean().fillna(g_mean).items()}
            stds_map[vcol] = {str(k): float(v) for k, v in grp.std(ddof=0).fillna(g_std).items()}
            extra_cols.extend([f"{vcol}_grp_mean", f"{vcol}_grp_std"])

        self.means_map_ = means_map
        self.stds_map_ = stds_map
        self.global_means_ = global_means
        self.global_stds_ = global_stds
        self.output_names_ = list(self.feature_names_in_) + extra_cols
        return self

    def transform(self, X: Any):  # noqa: N803
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        keys = df[self.group_column].fillna("__MISSING__").astype(str)
        out = df.copy()
        for vcol in self.value_columns:
            out[f"{vcol}_grp_mean"] = keys.map(self.means_map_[vcol]).fillna(self.global_means_[vcol]).astype(np.float64)
            out[f"{vcol}_grp_std"] = keys.map(self.stds_map_[vcol]).fillna(self.global_stds_[vcol]).astype(np.float64)
        return out[self.output_names_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)

class VarianceFeatureSelector(BaseEstimator, TransformerMixin):
    """Threshold-based variance selector tracking exact retained/removed feature names."""

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = threshold

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        num_df, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)
        sel = VarianceThreshold(threshold=float(self.threshold)).fit(num_df)
        support = sel.get_support()
        if not support.any() and len(cols) > 0:
            vars_ = np.var(num_df.to_numpy(dtype=np.float64), axis=0)
            support = np.zeros(len(cols), dtype=bool)
            support[int(np.argmax(vars_))] = True
        self.keep_cols_ = [c for c, keep in zip(cols, support) if keep]
        self.removed_features_ = [c for c, keep in zip(cols, support) if not keep]
        self.selection_criterion_ = f"variance_threshold >= {self.threshold}"
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        return num_df[self.keep_cols_].copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.keep_cols_, dtype=object)


class TaskValidatedSelectKBest(BaseEstimator, TransformerMixin):
    """Supervised SelectKBest enforcing task-compatible scoring functions cleanly."""

    def __init__(
        self,
        method: str = "mutual_info",
        k: int = 10,
        task_type: str = "classification",
        random_state: int = 42,
    ) -> None:
        self.method = method
        self.k = k
        self.task_type = task_type
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        if y is None:
            raise PreprocessingValidationError("Supervised feature selection requires target labels y_train.")
        assert_no_missing_target(y)
        num_df, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)

        if self.method == "chi2":
            if self.task_type != "classification":
                raise PreprocessingValidationError("chi2 scoring is only valid for classification targets.")
            if float(num_df.to_numpy().min()) < 0.0:
                raise PreprocessingValidationError("chi2 scoring requires non-negative (>= 0) numeric inputs.")
            score_func = chi2
        elif self.method == "f_test":
            score_func = f_classif if self.task_type == "classification" else f_regression
        elif self.method == "mutual_info":
            raw_fn = mutual_info_classif if self.task_type == "classification" else mutual_info_regression
            score_func = partial(raw_fn, random_state=self.random_state)
        else:
            raise PreprocessingValidationError(f"Unsupported feature selection scoring method '{self.method}'.")

        eff_k = max(1, min(int(self.k), len(cols)))
        sel = SelectKBest(score_func=score_func, k=eff_k).fit(num_df, np.asarray(y))
        support = sel.get_support()
        self.keep_cols_ = [c for c, keep in zip(cols, support) if keep]
        self.removed_features_ = [c for c, keep in zip(cols, support) if not keep]
        self.scores_ = [round(float(s), 6) if np.isfinite(s) else 0.0 for s in getattr(sel, "scores_", [])]
        self.selection_criterion_ = f"select_kbest({self.method}, task={self.task_type}, k={eff_k})"
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        return num_df[self.keep_cols_].copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.keep_cols_, dtype=object)


class ModelBasedFeatureSelector(BaseEstimator, TransformerMixin):
    """Select features cleanly via SelectFromModel fit solely inside training data."""

    def __init__(
        self,
        task_type: str = "classification",
        estimator_type: str = "forest",
        max_features: Optional[int] = None,
        threshold: str = "median",
        random_state: int = 42,
    ) -> None:
        self.task_type = task_type
        self.estimator_type = estimator_type
        self.max_features = max_features
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        if y is None:
            raise PreprocessingValidationError("Model-based feature selection requires training labels y_train.")
        assert_no_missing_target(y)
        num_df, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)

        if self.task_type == "classification":
            est: BaseEstimator = (
                LogisticRegression(penalty="l1", solver="liblinear", random_state=self.random_state, max_iter=1000)
                if self.estimator_type == "linear"
                else RandomForestClassifier(n_estimators=50, max_depth=8, random_state=self.random_state, n_jobs=ESTIMATOR_N_JOBS)
            )
        else:
            est = (
                Ridge(random_state=self.random_state)
                if self.estimator_type == "linear"
                else RandomForestRegressor(n_estimators=50, max_depth=8, random_state=self.random_state, n_jobs=ESTIMATOR_N_JOBS)
            )

        sel = SelectFromModel(est, threshold=self.threshold, max_features=self.max_features).fit(num_df, np.asarray(y))
        support = sel.get_support()
        if not support.any() and len(cols) > 0:
            support[0] = True
        self.keep_cols_ = [c for c, keep in zip(cols, support) if keep]
        self.removed_features_ = [c for c, keep in zip(cols, support) if not keep]
        self.selection_criterion_ = f"select_from_model({self.estimator_type}, threshold={self.threshold})"
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        return num_df[self.keep_cols_].copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.keep_cols_, dtype=object)


class BoundedRFESelector(BaseEstimator, TransformerMixin):
    """Computationally bounded Recursive Feature Elimination fit exclusively on training data."""

    def __init__(
        self,
        n_features_to_select: int = 10,
        task_type: str = "classification",
        max_rfe_features: int = 60,
        max_rfe_cells: int = 300_000,
        random_state: int = 42,
    ) -> None:
        self.n_features_to_select = n_features_to_select
        self.task_type = task_type
        self.max_rfe_features = max_rfe_features
        self.max_rfe_cells = max_rfe_cells
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        if y is None:
            raise PreprocessingValidationError("RFE feature selection requires training labels y_train.")
        assert_no_missing_target(y)
        num_df, cols = _as_numeric_df(X)
        if len(cols) > int(self.max_rfe_features):
            raise PreprocessingValidationError(
                f"RFE capped at <= {self.max_rfe_features} features (got {len(cols)}); use SelectKBest or VarianceThreshold first."
            )
        cells = len(num_df) * max(len(cols), 1)
        if cells > int(self.max_rfe_cells):
            raise PreprocessingValidationError(
                f"RFE exceeds matrix cell budget ({cells} > {self.max_rfe_cells}); use SelectFromModel or SelectKBest."
            )

        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)
        est: BaseEstimator = (
            LogisticRegression(max_iter=1000, random_state=self.random_state)
            if self.task_type == "classification"
            else Ridge(random_state=self.random_state)
        )
        eff_k = max(1, min(int(self.n_features_to_select), len(cols)))
        rfe = RFE(estimator=est, n_features_to_select=eff_k, step=max(1, len(cols) // 5)).fit(num_df, np.asarray(y))
        support = rfe.get_support()
        self.keep_cols_ = [c for c, keep in zip(cols, support) if keep]
        self.removed_features_ = [c for c, keep in zip(cols, support) if not keep]
        self.selection_criterion_ = f"rfe(k={eff_k}, task={self.task_type})"
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        return num_df[self.keep_cols_].copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.keep_cols_, dtype=object)


class ExplainedVarianceReducer(BaseEstimator, TransformerMixin):
    """PCA or TruncatedSVD reducer recording explained variance ratios cleanly."""

    def __init__(self, method: str = "pca", n_components: int = 8, random_state: int = 42) -> None:
        self.method = method
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        num_df, cols = _as_numeric_df(X)
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)
        n_rows, n_cols = num_df.shape

        if self.method == "svd":
            if n_cols < 2:
                raise PreprocessingValidationError("TruncatedSVD requires at least 2 numeric features.")
            eff_n = max(1, min(int(self.n_components), n_cols - 1, n_rows))
            self._reducer: Any = TruncatedSVD(n_components=eff_n, random_state=self.random_state).fit(num_df)
            prefix = "svd"
        else:
            eff_n = max(1, min(int(self.n_components), n_rows, n_cols))
            self._reducer = PCA(n_components=eff_n, random_state=self.random_state).fit(num_df)
            prefix = "pca"

        ratios = [round(float(v), 6) for v in self._reducer.explained_variance_ratio_]
        self.explained_variance_per_component_ = ratios
        self.explained_variance_ratio_ = round(float(sum(ratios)), 6)
        self.output_names_ = [f"{prefix}_{i}" for i in range(eff_n)]
        self.removed_features_ = list(cols)
        self.selection_criterion_ = f"{self.method}(n_components={eff_n}, explained={self.explained_variance_ratio_:.4f})"
        return self

    def transform(self, X: Any):  # noqa: N803
        num_df, _ = _as_numeric_df(X, list(self.feature_names_in_))
        arr = self._reducer.transform(num_df)
        return pd.DataFrame(arr, index=num_df.index, columns=self.output_names_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)


class ImageRepresentationTransformer(BaseEstimator, TransformerMixin):
    """Toggle/derive pixels, HOG, LBP, edge, texture, and color stats deterministically on extracted image DataFrames."""

    _COLOR_STAT_COLS = ("r_mean", "g_mean", "b_mean", "gray_mean", "gray_std", "fg_coverage")

    def __init__(
        self,
        include_pixels: bool = True,
        extract_hog: bool = True,
        extract_lbp: bool = False,
        extract_edge_descriptors: bool = False,
        extract_texture_stats: bool = False,
        include_color_stats: bool = True,
        hog_cells: int = 4,
        hog_bins: int = 8,
    ) -> None:
        self.include_pixels = include_pixels
        self.extract_hog = extract_hog
        self.extract_lbp = extract_lbp
        self.extract_edge_descriptors = extract_edge_descriptors
        self.extract_texture_stats = extract_texture_stats
        self.include_color_stats = include_color_stats
        self.hog_cells = hog_cells
        self.hog_bins = hog_bins

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols = [str(c) for c in df.columns]
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        self.n_features_in_ = len(cols)

        grid_cols = sorted(
            [c for c in cols if c.startswith("grid_") and c[5:].isdigit()],
            key=lambda c: int(c[5:]),
        )
        grid_side = int(round(np.sqrt(len(grid_cols)))) if grid_cols else 0
        if not grid_cols or grid_side * grid_side != len(grid_cols):
            raise PreprocessingValidationError(
                "image_feature_extract representation transform requires square 'grid_*' pixel columns."
            )
        self.grid_cols_ = grid_cols
        self.grid_side_ = grid_side
        self.existing_hog_cols_ = sorted([c for c in cols if c.startswith("hog_") and c[4:].isdigit()], key=lambda c: int(c[4:]))
        self.existing_color_cols_ = [c for c in self._COLOR_STAT_COLS if c in cols]
        self.passthrough_extra_cols_ = [
            c
            for c in cols
            if not c.startswith(("grid_", "hog_", "lbp_", "chist_", "edge_", "tex_"))
            and c not in self._COLOR_STAT_COLS
        ]

        sample_out = self.transform(df.iloc[:1])
        self.output_names_ = [str(c) for c in sample_out.columns]
        return self

    def transform(self, X: Any):  # noqa: N803
        from app.ml.image_dataset import (
            _compute_edge_descriptors,
            _compute_hog_features,
            _compute_lbp_features,
            _compute_texture_stats,
        )

        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        grid_mat = df[self.grid_cols_].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        parts: List[pd.DataFrame] = []
        if self.include_pixels:
            parts.append(pd.DataFrame(grid_mat, index=df.index, columns=self.grid_cols_))

        if self.extract_hog:
            if self.existing_hog_cols_ and self.hog_cells == 4 and self.hog_bins == 8:
                parts.append(df[self.existing_hog_cols_].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy())
            else:
                hog_rows = [
                    _compute_hog_features(
                        grid_mat[i].reshape(self.grid_side_, self.grid_side_),
                        cells=int(self.hog_cells),
                        bins=int(self.hog_bins),
                    )
                    for i in range(len(df))
                ]
                hog_arr = np.vstack(hog_rows) if hog_rows else np.zeros((0, 0), dtype=np.float32)
                parts.append(
                    pd.DataFrame(hog_arr, index=df.index, columns=[f"hog_{j}" for j in range(hog_arr.shape[1])])
                )

        if self.extract_lbp:
            lbp_rows = [
                _compute_lbp_features(grid_mat[i].reshape(self.grid_side_, self.grid_side_))
                for i in range(len(df))
            ]
            lbp_arr = np.vstack(lbp_rows) if lbp_rows else np.zeros((0, 16), dtype=np.float32)
            parts.append(
                pd.DataFrame(lbp_arr, index=df.index, columns=[f"lbp_{j}" for j in range(lbp_arr.shape[1])])
            )

        if self.extract_edge_descriptors:
            edge_rows = [
                _compute_edge_descriptors(grid_mat[i].reshape(self.grid_side_, self.grid_side_))
                for i in range(len(df))
            ]
            parts.append(pd.DataFrame(edge_rows, index=df.index))

        if self.extract_texture_stats:
            tex_rows = [
                _compute_texture_stats(grid_mat[i].reshape(self.grid_side_, self.grid_side_))
                for i in range(len(df))
            ]
            parts.append(pd.DataFrame(tex_rows, index=df.index))

        if self.include_color_stats and self.existing_color_cols_:
            parts.append(df[self.existing_color_cols_].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy())

        if self.passthrough_extra_cols_:
            parts.append(df[self.passthrough_extra_cols_].copy())

        if not parts:
            parts.append(pd.DataFrame(grid_mat, index=df.index, columns=self.grid_cols_))
        return pd.concat(parts, axis=1)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_names_, dtype=object)
