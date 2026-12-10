import hashlib
import json
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

from imblearn.pipeline import Pipeline as ImblearnPipeline
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from app.core.config import settings
from app.ml.augmentation import TabularAugmenterSampler, validate_synthetic_constraints
from app.ml.capability_registry import PreprocessingCapabilityRegistry, default_capability_registry
from app.ml.cleaners import (
    CategoricalStandardizer,
    ConstantAndEmptyFeatureRemover,
    InvalidValueCleaner,
    MissingnessIndicatorTransformer,
    OutlierHandler,
    PreprocessingValidationError,
    StrictNumericTransformer,
    TypeCorrectionTransformer,
    ValidatedNumericImputer,
    ValidatedOrdinalEncoder,
    assert_no_missing_target,
    audit_training_duplicates_and_contradictions,
    deduplicate_training_partition,
)
from app.ml.feature_engineering import (
    BoundedRFESelector,
    CyclicalFeatureEncoder,
    DateTimeFeatureExtractor,
    ExplainedVarianceReducer,
    ImageRepresentationTransformer,
    ModelBasedFeatureSelector,
    PairwiseInteractionTransformer,
    PolynomialFeatureEngineer,
    RatioDifferenceTransformer,
    TaskValidatedSelectKBest,
    TrainingGroupAggregateTransformer,
    VarianceFeatureSelector,
)
from app.ml.image_augmentation import ImageFeatureAugmenterSampler, validate_image_label_preservation
from app.ml.imbalance import ImbalanceResamplerStep, analyze_class_distribution, compute_imbalance_weights
from app.ml.preprocessing import (
    CollinearityFilter,
    FrequencyEncoder,
    MAX_EXPANDED_COLUMNS,
    RareCategoryGrouper,
    RowSummaryTransformer,
    split_feature_roles,
)
from app.ml.profiler import _count_invalid_values
from app.schemas.preprocessing import (
    PipelineStepSpec,
    PreprocessingPipelineSpec,
    ResourceLimitsConfig,
    StepExecutionStats,
    TransformationValidationReport,
)


class _DuplicateNoOpStep(BaseEstimator, TransformerMixin):
    """Training-only deduplication placeholder that acts as an identity pass-through at transform/inference."""

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        cols = list(X.columns) if isinstance(X, pd.DataFrame) else [f"f_{i}" for i in range(np.asarray(X).shape[1])]
        self.feature_names_in_ = np.asarray(cols, dtype=object)
        return self

    def transform(self, X: Any):  # noqa: N803
        return X.copy() if isinstance(X, pd.DataFrame) else X

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class OrderedColumnTransformerWrapper(BaseEstimator, TransformerMixin):
    """Wrap sklearn ColumnTransformer while preserving deterministic original column order and names."""

    def __init__(self, transformer: BaseEstimator, target_columns: List[str]) -> None:
        self.transformer = transformer
        self.target_columns = target_columns

    def fit(self, X: Any, y: Any = None):  # noqa: N803
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.input_columns_ = [str(c) for c in df.columns]
        self.target_set_ = [c for c in self.target_columns if c in self.input_columns_]
        pass_cols = [c for c in self.input_columns_ if c not in self.target_set_]

        if not self.target_set_:
            self._ct = None
            self.output_columns_ = list(self.input_columns_)
            return self

        ct_transformers: List[Tuple[str, Any, List[str]]] = [("op", self.transformer, self.target_set_)]
        if pass_cols:
            ct_transformers.append(("pass", "passthrough", pass_cols))
        self._ct = ColumnTransformer(
            transformers=ct_transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self._ct.fit(df, y)

        op_fitted = self._ct.named_transformers_["op"]
        if hasattr(op_fitted, "get_feature_names_out"):
            try:
                op_names = [str(n) for n in op_fitted.get_feature_names_out(self.target_set_)]
            except TypeError:
                op_names = [str(n) for n in op_fitted.get_feature_names_out()]
        else:
            op_names = list(self.target_set_)

        used = set(pass_cols)
        dedup_op_names: List[str] = []
        for n in op_names:
            cand = n
            suffix_i = 2
            while cand in used or cand in dedup_op_names:
                cand = f"{n}__{suffix_i}"
                suffix_i += 1
            dedup_op_names.append(cand)

        self._op_raw_names_ = dedup_op_names
        self._pass_cols_ = pass_cols
        self._ct_raw_names_ = dedup_op_names + pass_cols

        # Reconstruct output ordering: replace target columns in place or append newly generated columns at end
        op_set = set(dedup_op_names)
        ordered: List[str] = []
        extra_cols = [n for n in dedup_op_names if n not in self.target_set_]
        inserted_extra = False
        for col in self.input_columns_:
            if col not in self.target_set_:
                ordered.append(col)
            elif col in op_set:
                ordered.append(col)
            else:
                # Expand prefixes (e.g. onehot dummies generated for categorical column `col`)
                matched = [n for n in dedup_op_names if n.startswith(f"{col}_") and n not in ordered]
                ordered.extend(matched)
                extra_cols = [n for n in extra_cols if n not in matched]
                inserted_extra = True
        for n in extra_cols:
            if n not in ordered:
                ordered.append(n)
        if not inserted_extra and len(ordered) == 0:
            ordered = list(dedup_op_names)
        self.output_columns_ = ordered
        self.n_features_in_ = len(self.input_columns_)
        return self

    def transform(self, X: Any) -> pd.DataFrame:  # noqa: N803
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.input_columns_)
        if self._ct is None:
            return df[self.output_columns_].copy()
        mat = self._ct.transform(df)
        out_df = pd.DataFrame(mat, index=df.index, columns=self._ct_raw_names_)
        # Preserve original numeric vs object dtypes cleanly
        for col in out_df.columns:
            if col in self._pass_cols_ and col in df.columns:
                out_df[col] = df[col].to_numpy()
            else:
                try:
                    out_df[col] = pd.to_numeric(out_df[col])
                except (ValueError, TypeError):
                    pass
        return out_df[self.output_columns_].copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_columns_, dtype=object)


def _count_df_missing(df: pd.DataFrame) -> int:
    return int(df.isna().sum().sum()) if len(df.columns) > 0 else 0


def _count_df_invalid(df: pd.DataFrame) -> int:
    if len(df.columns) == 0 or len(df) == 0:
        return 0
    total = 0
    num_cols, cat_cols, text_cols = split_feature_roles(df)
    role_map: Dict[str, str] = {}
    for c in num_cols:
        role_map[c] = "numeric"
    for c in cat_cols:
        role_map[c] = "categorical"
    for c in text_cols:
        role_map[c] = "text"
    for col in df.columns:
        cnt, _ = _count_invalid_values(df[col], role_map.get(str(col), "categorical"))
        total += cnt
    return int(total)


def _summarize_numeric_distributions(df: pd.DataFrame, max_cols: int = 12) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    for col in num_cols[:max_cols]:
        arr = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if arr.size == 0:
            continue
        stats[str(col)] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=0)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }
    return stats


def _compute_distribution_diff(
    before: Dict[str, Dict[str, float]],
    after: Dict[str, Dict[str, float]],
    changed_cols: List[str],
) -> Dict[str, Dict[str, Any]]:
    diffs: Dict[str, Dict[str, Any]] = {}
    for col in changed_cols:
        b = before.get(col)
        a = after.get(col)
        if a is None:
            continue
        if b is None:
            diffs[col] = {"mean_after": a["mean"], "std_after": a["std"]}
        elif b != a:
            diffs[col] = {
                "mean_before": b["mean"],
                "mean_after": a["mean"],
                "std_before": b["std"],
                "std_after": a["std"],
                "min_after": a["min"],
                "max_after": a["max"],
            }
    return diffs


def _count_affected_rows(df_before: pd.DataFrame, df_after: pd.DataFrame) -> int:
    if len(df_before) != len(df_after):
        return max(len(df_before), len(df_after))
    common = [c for c in df_before.columns if c in df_after.columns]
    if not common:
        return int(len(df_before))
    changed_mask = np.zeros(len(df_before), dtype=bool)
    for col in common:
        s1 = df_before[col]
        s2 = df_after[col]
        both_na = s1.isna().to_numpy() & s2.isna().to_numpy()
        eq = (s1.fillna("__NA__").astype(str).to_numpy() == s2.fillna("__NA__").astype(str).to_numpy()) | both_na
        changed_mask |= ~eq
    if set(df_after.columns) != set(df_before.columns):
        has_replaced_or_expanded = any(
            not col.endswith(("_missing", "_outlier")) for col in df_after.columns if col not in df_before.columns
        )
        if has_replaced_or_expanded:
            return int(len(df_after))
        # Flag newly added auxiliary indicator columns where non-zero
        for col in df_after.columns:
            if col not in df_before.columns and col.endswith(("_missing", "_outlier")):
                vals = pd.to_numeric(df_after[col], errors="coerce").fillna(0.0).to_numpy()
                changed_mask |= vals > 0.0
    return int(changed_mask.sum())


def _resolve_target_columns(
    step: PipelineStepSpec,
    df_cur: pd.DataFrame,
    cap_feature_types: List[str],
) -> List[str]:
    if step.operation == "group_aggregate_features":
        grp_col = (step.params or {}).get("group_column")
        val_cols = list((step.params or {}).get("value_columns") or [])
        if not grp_col or not val_cols:
            raise PreprocessingValidationError(
                "group_aggregate_features requires explicit 'group_column' and 'value_columns' params."
            )
        selected = [str(grp_col)] + [str(v) for v in val_cols if str(v) != str(grp_col)]
        missing_cols = [c for c in selected if c not in df_cur.columns]
        if missing_cols:
            raise PreprocessingValidationError(
                f"Step '{step.operation}' references missing column(s): {missing_cols}"
            )
        return selected

    if step.operation == "ratio_difference_features" and step.columns is None and (step.params or {}).get("pairs"):
        pair_cols: List[str] = []
        for pair in (step.params or {})["pairs"]:
            for col in pair:
                s_col = str(col)
                if s_col not in pair_cols:
                    pair_cols.append(s_col)
        missing_cols = [c for c in pair_cols if c not in df_cur.columns]
        if missing_cols:
            raise PreprocessingValidationError(
                f"Step '{step.operation}' references missing column(s): {missing_cols}"
            )
        return pair_cols

    num_cols, cat_cols, text_cols = split_feature_roles(df_cur)
    if step.columns is not None:
        missing_cols = [c for c in step.columns if c not in df_cur.columns]
        if missing_cols:
            raise PreprocessingValidationError(
                f"Step '{step.operation}' references missing column(s): {missing_cols}"
            )
        selected = list(step.columns)
    else:
        selected = []
        for col in df_cur.columns:
            if col in num_cols and "numeric" in cap_feature_types:
                selected.append(str(col))
            elif col in cat_cols and ("categorical" in cap_feature_types or "boolean" in cap_feature_types):
                selected.append(str(col))
            elif col in text_cols and "text" in cap_feature_types:
                selected.append(str(col))

    # Enforce strict column dtype compatibility cleanly
    if cap_feature_types == ["numeric"]:
        non_num = [c for c in selected if c not in num_cols]
        if non_num:
            raise PreprocessingValidationError(
                f"Operation '{step.operation}' requires numeric columns cleanly, got non-numeric: {non_num}"
            )
    elif set(cap_feature_types).issubset({"categorical", "boolean", "text"}):
        num_bad = [c for c in selected if c in num_cols]
        if num_bad:
            raise PreprocessingValidationError(
                f"Operation '{step.operation}' requires categorical/text columns cleanly, got numeric: {num_bad}"
            )
    return selected


_IMAGE_AUG_OPS = {
    "image_rotate",
    "image_translate",
    "image_scale",
    "image_flip",
    "image_crop_pad",
    "image_brightness_contrast",
    "image_gaussian_noise",
    "image_blur",
    "image_affine",
    "image_spatial_augment",
}


def _build_sampler_step(
    step: PipelineStepSpec,
    df_cur: pd.DataFrame,
    task_type: str,
    limits: ResourceLimitsConfig,
    random_seed: int,
) -> Any:
    op = step.operation
    p = dict(step.params or {})
    if op in (
        "random_oversample",
        "random_undersample",
        "smote",
        "smotenc",
        "borderline_smote",
        "adasyn",
    ):
        num_cols, _, _ = split_feature_roles(df_cur)
        inferred_cats = [c for c in df_cur.columns if c not in num_cols]
        return ImbalanceResamplerStep(
            strategy=op,
            task_type=task_type,
            sampling_ratio=p.get("sampling_ratio"),
            target_counts=p.get("target_counts"),
            k_neighbors=int(p.get("k_neighbors", 5)),
            categorical_columns=p.get("categorical_columns") or inferred_cats,
            max_augmentation_ratio=float(p.get("max_augmentation_ratio", limits.max_augmentation_ratio)),
            max_generated_samples=int(p.get("max_generated_samples", limits.max_generated_samples)),
            max_nn_cells=int(limits.max_nn_cells),
            borderline_kind=str(p.get("kind", "borderline-1")),
            random_state=random_seed,
        )
    if op in (
        "tabular_bootstrap",
        "tabular_noise_injection",
        "tabular_interpolation",
        "tabular_minority_synthetic",
    ):
        return TabularAugmenterSampler(
            method=op,
            task_type=task_type,
            noise_scale=float(p.get("noise_scale", 0.05)),
            sampling_ratio=p.get("sampling_ratio"),
            preserve_bounds=bool(p.get("preserve_bounds", True)),
            round_integers=bool(p.get("round_integers", True)),
            match_categorical=bool(p.get("match_categorical", True)),
            regression_label_policy=p.get("regression_label_policy"),
            justification=step.justification or p.get("justification"),
            max_augmentation_ratio=float(p.get("max_augmentation_ratio", limits.max_augmentation_ratio)),
            max_generated_samples=int(p.get("max_generated_samples", limits.max_generated_samples)),
            random_state=random_seed,
        )
    if op in _IMAGE_AUG_OPS:
        ops_list = p.get("operations") if op == "image_spatial_augment" else [{"operation": op, "params": p}]
        return ImageFeatureAugmenterSampler(
            operations=ops_list,
            task_type=task_type,
            label_preservation_policy=str(p.get("label_preservation_policy", "small_perturbation_only")),
            justification=step.justification or p.get("justification"),
            max_augmentation_ratio=float(p.get("max_augmentation_ratio", min(2.0, limits.max_augmentation_ratio))),
            max_generated_samples=int(p.get("max_generated_samples", limits.max_generated_samples)),
            random_state=random_seed,
        )
    raise PreprocessingValidationError(f"Unsupported sampler operation '{op}'.")


def _build_step_transformer(
    step: PipelineStepSpec,
    n_rows: int,
    random_seed: int,
    task_type: str = "classification",
    limits: Optional[ResourceLimitsConfig] = None,
) -> BaseEstimator:
    op = step.operation
    p = dict(step.params or {})
    res_limits = limits or ResourceLimitsConfig()
    if op == "invalid_value_clean":
        return InvalidValueCleaner(
            coerce_numeric=bool(p.get("coerce_numeric", True)),
            max_coerced_ratio=float(p.get("max_coerced_ratio", 0.95)),
        )
    if op == "type_correct":
        return TypeCorrectionTransformer(
            column_types=p.get("column_types"),
            strict_numeric_threshold=float(p.get("strict_numeric_threshold", 0.5)),
        )
    if op in ("mean_impute", "median_impute", "mode_impute", "constant_impute", "knn_impute"):
        strategy_map = {
            "mean_impute": "mean",
            "median_impute": "median",
            "mode_impute": "most_frequent",
            "constant_impute": "constant",
            "knn_impute": "knn",
        }
        return ValidatedNumericImputer(
            strategy=strategy_map[op],
            fill_value=p.get("fill_value"),
            n_neighbors=int(p.get("n_neighbors", 5)),
            add_indicator=bool(p.get("add_indicator", False)),
            max_knn_cells=int(res_limits.max_nn_cells),
        )
    if op == "missing_indicator":
        return MissingnessIndicatorTransformer(features=str(p.get("features", "missing-only")))
    if op == "categorical_standardize":
        return CategoricalStandardizer(
            case=str(p.get("case", "lower")),
            strip_whitespace=bool(p.get("strip_whitespace", True)),
        )
    if op == "constant_empty_remove":
        return ConstantAndEmptyFeatureRemover(
            drop_near_zero_variance=bool(p.get("drop_near_zero_variance", False)),
            dominant_threshold=float(p.get("dominant_threshold", 0.99)),
        )
    if op == "outlier_detect_flag":
        return OutlierHandler(
            method=str(p.get("method", "iqr")),
            mode="flag",
            threshold=p.get("threshold"),
            contamination=float(p.get("contamination", 0.05)),
            random_state=random_seed,
        )
    if op == "outlier_clip_winsorize":
        method = str(p.get("method", "iqr"))
        return OutlierHandler(
            method=method,
            mode="clip",
            threshold=p.get("threshold"),
            lower_quantile=float(p.get("lower_quantile", 0.01)),
            upper_quantile=float(p.get("upper_quantile", 0.99)),
            random_state=random_seed,
        )
    if op == "deduplicate_training":
        return _DuplicateNoOpStep()
    if op in (
        "numeric_identity",
        "standard_scale",
        "minmax_scale",
        "robust_scale",
        "maxabs_scale",
        "log_transform",
        "log1p_transform",
        "box_cox_transform",
        "yeo_johnson_transform",
        "quantile_transform",
    ):
        method_map = {
            "numeric_identity": "identity",
            "standard_scale": "standard",
            "minmax_scale": "minmax",
            "robust_scale": "robust",
            "maxabs_scale": "maxabs",
            "log_transform": "log",
            "log1p_transform": "log1p_abs" if bool(p.get("signed", False)) else "log1p",
            "box_cox_transform": "box_cox",
            "yeo_johnson_transform": "yeo_johnson",
            "quantile_transform": (
                "quantile_uniform" if p.get("output_distribution") == "uniform" else "quantile_normal"
            ),
        }
        return StrictNumericTransformer(
            method=method_map[op],
            n_quantiles=int(p.get("n_quantiles", min(1000, max(10, n_rows)))),
            random_state=random_seed,
        )
    if op == "categorical_missing_handle":
        from sklearn.impute import SimpleImputer

        strategy = str(p.get("strategy", "constant"))
        fill_val = str(p.get("fill_value", "__MISSING__")) if strategy == "constant" else None
        return SimpleImputer(strategy=strategy, fill_value=fill_val)
    if op == "rare_category_group":
        return RareCategoryGrouper(min_freq=float(p.get("min_freq", 0.02)))
    if op == "onehot_encode":
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            max_categories=int(p.get("max_categories", 50)),
            sparse_output=False,
        )
    if op == "ordinal_encode":
        ordered = p.get("ordered_categories")
        return ValidatedOrdinalEncoder(
            ordered_categories=ordered,
            allow_arbitrary_order=bool(step.justification),
        )
    if op == "frequency_encode":
        return FrequencyEncoder()
    if op == "polynomial_features":
        return PolynomialFeatureEngineer(
            degree=int(p.get("degree", 2)),
            interaction_only=bool(p.get("interaction_only", False)),
            max_input_cols=min(int(p.get("max_input_cols", res_limits.max_poly_features)), int(res_limits.max_poly_features)),
            max_output_cols=min(int(p.get("max_output_cols", 500)), int(res_limits.max_feature_dimensionality)),
        )
    if op == "pairwise_interactions":
        raw_pairs = p.get("pairs")
        pairs = [tuple(x) for x in raw_pairs] if raw_pairs else None
        return PairwiseInteractionTransformer(pairs=pairs, max_pairs=int(p.get("max_pairs", 30)))
    if op == "ratio_difference_features":
        raw_pairs = p.get("pairs")
        pairs = [tuple(x) for x in raw_pairs] if raw_pairs else None
        return RatioDifferenceTransformer(
            pairs=pairs,
            mode=str(p.get("mode", "both")),
            zero_policy=str(p.get("zero_policy", "reject")),
            eps=float(p.get("eps", 1e-6)),
            max_pairs=int(p.get("max_pairs", 15)),
        )
    if op == "datetime_extract":
        return DateTimeFeatureExtractor(components=p.get("components"))
    if op == "cyclical_encode":
        return CyclicalFeatureEncoder(
            period=float(p.get("period", 12.0)),
            drop_original=bool(p.get("drop_original", True)),
        )
    if op == "row_aggregate_features":
        return RowSummaryTransformer()
    if op == "group_aggregate_features":
        return TrainingGroupAggregateTransformer(
            group_column=str(p["group_column"]),
            value_columns=[str(c) for c in p["value_columns"]],
        )
    if op == "variance_threshold":
        return VarianceFeatureSelector(threshold=float(p.get("threshold", 0.0)))
    if op == "correlation_filter":
        return CollinearityFilter(threshold=float(p.get("threshold", 0.95)))
    if op == "select_kbest":
        return TaskValidatedSelectKBest(
            method=str(p.get("method", "mutual_info")),
            k=int(p.get("k", 20)),
            task_type=task_type,
            random_state=random_seed,
        )
    if op == "model_based_select":
        return ModelBasedFeatureSelector(
            task_type=task_type,
            estimator_type=str(p.get("estimator_type", "forest")),
            max_features=p.get("max_features"),
            threshold=str(p.get("threshold", "median")),
            random_state=random_seed,
        )
    if op == "rfe_select":
        return BoundedRFESelector(
            n_features_to_select=int(p.get("n_features_to_select", 10)),
            task_type=task_type,
            max_rfe_features=int(p.get("max_rfe_features", 60)),
            max_rfe_cells=min(int(p.get("max_rfe_cells", 300_000)), int(res_limits.max_nn_cells)),
            random_state=random_seed,
        )
    if op == "pca_reduce":
        return ExplainedVarianceReducer(
            method="pca",
            n_components=int(p.get("n_components", 8)),
            random_state=random_seed,
        )
    if op == "truncated_svd":
        return ExplainedVarianceReducer(
            method="svd",
            n_components=int(p.get("n_components", 8)),
            random_state=random_seed,
        )
    raise PreprocessingValidationError(f"Operation '{op}' cannot be constructed as a tabular transformer.")


def compute_pipeline_spec_hash(spec: PreprocessingPipelineSpec) -> str:
    """Compute a deterministic hash uniquely identifying a preprocessing specification."""
    payload = spec.model_dump()
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def compute_pipeline_complexity(
    spec: Optional[PreprocessingPipelineSpec] = None,
    preprocessing: Optional[Any] = None,
) -> int:
    """Compute a deterministic structural complexity score to break validation ties toward simpler pipelines."""
    heavy_ops = {
        "polynomial_features",
        "smote",
        "smotenc",
        "borderline_smote",
        "adasyn",
        "rfe_select",
        "pca_reduce",
        "truncated_svd",
        "knn_impute",
        "image_spatial_augment",
    }
    trivial_ops = {"invalid_value_clean", "numeric_identity"}
    if spec is not None:
        score = 0
        for step in spec.steps:
            if step.operation in trivial_ops:
                continue
            score += 2 if step.operation in heavy_ops else 1
        return score
    if preprocessing is not None:
        cfg = preprocessing.model_dump() if hasattr(preprocessing, "model_dump") else dict(preprocessing)
        score = 0
        if cfg.get("add_missing_indicators"):
            score += 1
        if cfg.get("drop_constant_nzv"):
            score += 1
        if cfg.get("collinearity_threshold") is not None:
            score += 1
        if cfg.get("numeric_transform") not in (None, "none", "identity"):
            score += 2 if cfg.get("numeric_transform") in ("yeo_johnson", "quantile_normal", "quantile_uniform") else 1
        if cfg.get("outlier_clip") not in (None, "none"):
            score += 1
        if cfg.get("feature_interactions") not in (None, "none"):
            score += 2 if cfg.get("feature_interactions") == "poly_degree2" else 1
        if cfg.get("feature_selection") not in (None, "none"):
            score += 2 if cfg.get("feature_selection") == "kbest_mi" else 1
        if cfg.get("pca_components") is not None:
            score += 2
        if cfg.get("class_weight") == "balanced":
            score += 1
        if cfg.get("augmentation") not in (None, "none"):
            score += 2
        if cfg.get("scale_numeric") and cfg.get("scaler") not in (None, "none"):
            score += 1
        return score
    return 0


class ComposablePreprocessingPipeline:
    """Validated, composable, rollback-safe sklearn & imblearn Pipeline builder with Phase 2/3 validation telemetry."""

    def __init__(
        self,
        spec: PreprocessingPipelineSpec,
        registry: Optional[PreprocessingCapabilityRegistry] = None,
        modality: str = "tabular",
    ) -> None:
        self.spec = spec
        self.registry = registry or default_capability_registry
        self.modality = modality
        self.fitted_pipeline_: Optional[Any] = None
        self.inference_pipeline_: Optional[Pipeline] = None
        self.feature_names_in_: List[str] = []
        self.feature_names_out_: List[str] = []
        self.class_weights_: Optional[Dict[str, float]] = None
        self.sample_weights_: Optional[np.ndarray] = None
        self.sample_lineage_: List[Dict[str, Any]] = []
        self.validation_report_: Optional[TransformationValidationReport] = None

    def build_estimator_pipeline(self, estimator: BaseEstimator) -> Any:
        """Return an unfitted/reusable imblearn (if resampling present) or sklearn Pipeline with final estimator."""
        if self.fitted_pipeline_ is None:
            raise RuntimeError("ComposablePreprocessingPipeline must be fitted before building estimator pipeline.")
        base_steps = list(self.fitted_pipeline_.steps)
        has_sampler = any(getattr(st, "_sampling_type", None) is not None for _, st in base_steps)
        if has_sampler:
            return ImblearnPipeline(steps=base_steps + [("model", estimator)])
        return Pipeline(steps=base_steps + [("model", estimator)])

    def validate_compatibility(self, X_train: pd.DataFrame) -> Dict[str, Any]:
        """Validate operation existence, modality, task compatibility, justifications, column types, and resource bounds."""
        sim_df = X_train.copy()
        scaled_cols: set = set()
        cat_encoded_cols: set = set()
        imputed_cols: set = set()
        task_type = self.spec.task_type or "classification"
        limits = self.spec.resource_limits

        if self.spec.image_config is not None and self.spec.image_config.grid_size > limits.max_image_resolution:
            raise PreprocessingValidationError(
                f"Image grid_size ({self.spec.image_config.grid_size}) exceeds max_image_resolution ({limits.max_image_resolution})."
            )

        for step in self.spec.steps:
            if not self.registry.has(step.operation):
                raise PreprocessingValidationError(f"Unknown preprocessing operation '{step.operation}'.")
            cap = self.registry.get(step.operation)
            if self.modality not in cap.supported_modalities:
                raise PreprocessingValidationError(
                    f"Operation '{step.operation}' is not supported for modality '{self.modality}'."
                )
            if (cap.destructive or cap.requires_justification) and not (step.justification and step.justification.strip()):
                if step.operation == "ordinal_encode" and (step.params or {}).get("ordered_categories"):
                    pass
                else:
                    raise PreprocessingValidationError(
                        f"Operation '{step.operation}' requires a documented non-empty 'justification' before execution."
                    )

            if task_type == "regression" and step.operation in (
                "class_weight",
                "sample_weight",
                "random_oversample",
                "random_undersample",
                "smote",
                "smotenc",
                "borderline_smote",
                "adasyn",
                "tabular_minority_synthetic",
                "image_spatial_augment",
            ):
                raise PreprocessingValidationError(
                    f"Classification strategy '{step.operation}' cannot be applied to regression targets."
                )

            if step.operation in _IMAGE_AUG_OPS:
                ops_list = (
                    (step.params or {}).get("operations", [])
                    if step.operation == "image_spatial_augment"
                    else [{"operation": step.operation, "params": dict(step.params or {})}]
                )
                validate_image_label_preservation(
                    ops_list,
                    label_preservation_policy=(step.params or {}).get("label_preservation_policy"),
                    justification=step.justification or (step.params or {}).get("justification"),
                )

            if step.operation == "outlier_clip_winsorize" and (step.params or {}).get("method") == "isolation_forest":
                raise PreprocessingValidationError(
                    "Compatibility error: 'isolation_forest' only supports 'outlier_detect_flag', not clipping."
                )

            if cap.category == "image" or step.operation == "image_feature_extract" or cap.operation_mode != "fitted_transform":
                if step.operation == "smote" or step.operation == "borderline_smote" or step.operation == "adasyn":
                    num_c, cat_c, txt_c = split_feature_roles(sim_df)
                    if cat_c or txt_c:
                        raise PreprocessingValidationError(
                            f"Compatibility error: '{step.operation}' requires encoded numeric features; encode {cat_c + txt_c} first or use 'smotenc'."
                        )
                continue

            target_cols = _resolve_target_columns(step, sim_df, cap.supported_feature_types)
            if step.operation == "missing_indicator" and any(c in imputed_cols for c in target_cols):
                overlap = sorted(c for c in target_cols if c in imputed_cols)
                raise PreprocessingValidationError(
                    f"Compatibility error: 'missing_indicator' must run BEFORE imputation clears missing entries on {overlap}."
                )

            if step.operation in ("standard_scale", "minmax_scale", "robust_scale", "maxabs_scale"):
                overlap = sorted(c for c in target_cols if c in scaled_cols)
                if overlap:
                    raise PreprocessingValidationError(
                        f"Compatibility error: multiple scalers stacked on column(s) {overlap}."
                    )
                scaled_cols.update(target_cols)

            if step.operation in ("onehot_encode", "ordinal_encode", "frequency_encode"):
                overlap = sorted(c for c in target_cols if c in cat_encoded_cols)
                if overlap:
                    raise PreprocessingValidationError(
                        f"Compatibility error: multiple categorical encoders stacked on column(s) {overlap}."
                    )
                cat_encoded_cols.update(target_cols)

            if step.operation in (
                "mean_impute",
                "median_impute",
                "mode_impute",
                "constant_impute",
                "knn_impute",
                "categorical_missing_handle",
            ):
                imputed_cols.update(target_cols)

            if step.operation in ("invalid_value_clean", "type_correct"):
                col_types_override = (step.params or {}).get("column_types") or {}
                for c in target_cols:
                    if c in col_types_override and col_types_override[c] == "numeric":
                        sim_df[c] = 0.0
                    elif step.operation == "invalid_value_clean":
                        parsed = pd.to_numeric(sim_df[c], errors="coerce")
                        if float(parsed.notna().mean()) >= 0.60:
                            sim_df[c] = 0.0
            elif step.operation in ("ordinal_encode", "frequency_encode", "onehot_encode", "cyclical_encode", "datetime_extract"):
                for c in target_cols:
                    sim_df[c] = 0.0
            elif step.operation == "pca_reduce":
                n_comp = int((step.params or {}).get("n_components", 8))
                for c in target_cols:
                    sim_df.drop(columns=[c], errors="ignore", inplace=True)
                for idx in range(min(n_comp, max(1, len(target_cols)))):
                    sim_df[f"pca_{idx}"] = 0.0
            elif step.operation == "truncated_svd":
                n_comp = int((step.params or {}).get("n_components", 8))
                for c in target_cols:
                    sim_df.drop(columns=[c], errors="ignore", inplace=True)
                for idx in range(min(n_comp, max(1, len(target_cols) - 1))):
                    sim_df[f"svd_{idx}"] = 0.0

        res = self.registry.estimate_pipeline_resources(self.spec, X_train)
        max_dim = min(int(limits.max_feature_dimensionality), MAX_EXPANDED_COLUMNS)
        if res["estimated_output_columns_upper"] > max_dim:
            raise PreprocessingValidationError(
                f"Pipeline output columns ({res['estimated_output_columns_upper']}) exceed bound {max_dim}."
            )
        max_bytes = min(int(limits.max_memory_mb), int(settings.max_preprocessed_mb)) * 1024 * 1024
        if res["estimated_memory_bytes"] > max_bytes:
            raise PreprocessingValidationError(
                f"Pipeline estimated memory ({res['estimated_memory_bytes']} bytes) exceeds {limits.max_memory_mb} MB."
            )
        return res

    def fit_transform_validated(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[Any] = None,
        *,
        dataset_id: Optional[str] = None,
        configuration_id: Optional[str] = None,
        is_baseline: bool = False,
        rollback_on_error: bool = False,
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], TransformationValidationReport]:
        """Fit pipeline strictly on training split, recording Phase 2/3 telemetry, lineage, and safe rollback."""
        if y_train is not None:
            assert_no_missing_target(y_train)

        resolved_task = self.spec.task_type or "classification"
        limits = self.spec.resource_limits
        res_estimate = self.validate_compatibility(X_train)
        spec_hash = compute_pipeline_spec_hash(self.spec)
        version_id = f"{self.spec.version}_{spec_hash[:8]}"

        X_cur = X_train.copy()
        y_cur = np.asarray(y_train) if y_train is not None else None
        self.feature_names_in_ = [str(c) for c in X_cur.columns]

        dup_audit = audit_training_duplicates_and_contradictions(X_cur, y_cur)
        total_missing_before = _count_df_missing(X_cur)
        total_invalid_before = _count_df_invalid(X_cur)
        init_dist_summary = analyze_class_distribution(y_cur) if (y_cur is not None and resolved_task == "classification") else None

        pipeline_steps: List[Tuple[str, Any]] = []
        inference_steps: List[Tuple[str, BaseEstimator]] = []
        step_reports: List[StepExecutionStats] = []
        image_ops_applied: List[Dict[str, Any]] = []
        has_sampler = False
        self.class_weights_ = None
        self.sample_weights_ = None
        sample_lineage: List[Dict[str, Any]] = [
            {"output_row_id": i, "source_row_id": i, "is_synthetic": False, "operation": "original", "seed": self.spec.random_seed}
            for i in range(len(X_cur))
        ]
        total_synth_violations = 0
        rolled_back = False
        rollback_reason: Optional[str] = None

        checkpoint_df = X_cur.copy()
        checkpoint_y = y_cur.copy() if y_cur is not None else None
        checkpoint_pipe: List[Tuple[str, Any]] = []
        checkpoint_inf: List[Tuple[str, BaseEstimator]] = []
        checkpoint_stats: List[StepExecutionStats] = []

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        t_total_start = time.perf_counter()
        cpu_total_start = time.process_time()
        try:
            exec_idx = 0
            for raw_idx, step in enumerate(self.spec.steps):
                cap = self.registry.get(step.operation)
                step_id = step.step_id or f"step_{raw_idx}_{step.operation}"

                if step.operation == "image_feature_extract" and any(str(c).startswith("grid_") and str(c)[5:].isdigit() for c in X_cur.columns):
                    checkpoint_df = X_cur.copy()
                    checkpoint_y = y_cur.copy() if y_cur is not None else None
                    checkpoint_pipe = list(pipeline_steps)
                    checkpoint_inf = list(inference_steps)
                    checkpoint_stats = list(step_reports)
                    t0 = time.perf_counter()
                    cpu0 = time.process_time()
                    mem_before = int(X_cur.memory_usage(deep=True).sum())
                    miss_before = _count_df_missing(X_cur)
                    inv_before = _count_df_invalid(X_cur)
                    cols_before = [str(c) for c in X_cur.columns]
                    shape_before = [int(X_cur.shape[0]), int(X_cur.shape[1])]
                    p = dict(step.params or {})
                    img_rep_est = ImageRepresentationTransformer(
                        include_pixels=bool(p.get("include_pixels", True)),
                        extract_hog=bool(p.get("extract_hog", True)),
                        extract_lbp=bool(p.get("extract_lbp", False)),
                        extract_edge_descriptors=bool(p.get("extract_edge_descriptors", False)),
                        extract_texture_stats=bool(p.get("extract_texture_stats", False)),
                        include_color_stats=bool(p.get("include_color_stats", True)),
                        hog_cells=int(p.get("hog_cells", 4)),
                        hog_bins=int(p.get("hog_bins", 8)),
                    )
                    X_next = img_rep_est.fit_transform(X_cur, y_cur)
                    pipeline_steps.append((f"{exec_idx}_{step.operation}", img_rep_est))
                    inference_steps.append((f"{exec_idx}_{step.operation}", img_rep_est))
                    exec_idx += 1
                    cols_after = [str(c) for c in X_next.columns]
                    step_reports.append(
                        StepExecutionStats(
                            step_id=step_id,
                            operation=step.operation,
                            category=cap.category,
                            operation_mode=cap.operation_mode,
                            parameters=p,
                            justification=step.justification,
                            input_shape=shape_before,
                            output_shape=[int(X_next.shape[0]), int(X_next.shape[1])],
                            samples_before=int(len(X_cur)),
                            samples_after=int(len(X_next)),
                            missing_before=miss_before,
                            missing_after=_count_df_missing(X_next),
                            invalid_before=inv_before,
                            invalid_after=_count_df_invalid(X_next),
                            affected_records=int(len(X_next)),
                            retained_features=cols_after,
                            removed_features=[c for c in cols_before if c not in cols_after],
                            modified_features=[],
                            added_features=[c for c in cols_after if c not in cols_before],
                            execution_time_seconds=round(time.perf_counter() - t0, 6),
                            cpu_time_seconds=round(time.process_time() - cpu0, 6),
                            memory_bytes_before=mem_before,
                            memory_bytes_after=int(X_next.memory_usage(deep=True).sum()),
                            peak_traced_memory_bytes=0,
                        )
                    )
                    image_ops_applied.append(
                        {"step_id": step_id, "operation": step.operation, "params": p}
                    )
                    X_cur = X_next
                    continue

                if cap.category == "image" or step.operation == "image_feature_extract":
                    image_ops_applied.append(
                        {"step_id": step_id, "operation": step.operation, "params": dict(step.params or {})}
                    )
                    continue

                if (time.process_time() - cpu_total_start) > float(limits.max_cpu_seconds):
                    raise PreprocessingValidationError(
                        f"CPU time budget ({limits.max_cpu_seconds}s) exceeded before step '{step.operation}'."
                    )

                checkpoint_df = X_cur.copy()
                checkpoint_y = y_cur.copy() if y_cur is not None else None
                checkpoint_pipe = list(pipeline_steps)
                checkpoint_inf = list(inference_steps)
                checkpoint_stats = list(step_reports)

                t0 = time.perf_counter()
                cpu0 = time.process_time()
                mem_before = int(X_cur.memory_usage(deep=True).sum())
                miss_before = _count_df_missing(X_cur)
                inv_before = _count_df_invalid(X_cur)
                dup_before = int(audit_training_duplicates_and_contradictions(X_cur, y_cur)["exact_duplicate_feature_rows"])
                cls_before = analyze_class_distribution(y_cur) if (y_cur is not None and resolved_task == "classification") else None
                dist_before = _summarize_numeric_distributions(X_cur)
                cols_before = [str(c) for c in X_cur.columns]
                shape_before = [int(X_cur.shape[0]), int(X_cur.shape[1])]
                if not was_tracing:
                    tracemalloc.reset_peak()

                step_violations = 0
                sel_criterion: Optional[str] = None
                exp_var_total: Optional[float] = None
                exp_var_list: Optional[List[float]] = None

                if cap.operation_mode == "diagnostic_only":
                    if y_cur is None:
                        raise PreprocessingValidationError(f"Operation '{step.operation}' requires training target y.")
                    cw_map, sw_arr = compute_imbalance_weights(y_cur, task_type=resolved_task, mode=step.operation)
                    if step.operation == "class_weight":
                        self.class_weights_ = cw_map
                    else:
                        self.sample_weights_ = sw_arr
                    X_next = X_cur.copy()
                    y_next = y_cur
                    modified: List[str] = []
                    step_lineage_desc = f"{step.operation} balanced={cw_map}"
                elif cap.operation_mode == "training_only_resampling":
                    if y_cur is None:
                        raise PreprocessingValidationError(f"Resampling/augmentation '{step.operation}' requires target y.")
                    sampler = _build_sampler_step(
                        step=step,
                        df_cur=X_cur,
                        task_type=resolved_task,
                        limits=limits,
                        random_seed=self.spec.random_seed,
                    )
                    X_next, y_next = sampler.fit_resample(X_cur, y_cur)
                    X_next = X_next if isinstance(X_next, pd.DataFrame) else pd.DataFrame(X_next, columns=cols_before)
                    X_next = X_next[cols_before].copy()
                    has_sampler = True
                    pipeline_steps.append((f"{exec_idx}_{step.operation}", sampler))
                    exec_idx += 1
                    sample_lineage = list(getattr(sampler, "lineage_", sample_lineage))
                    step_violations = int(getattr(sampler, "synthetic_constraint_violations_", 0))
                    total_synth_violations += step_violations
                    if self.sample_weights_ is not None:
                        _, self.sample_weights_ = compute_imbalance_weights(y_next, task_type=resolved_task, mode="sample_weight")
                    modified = list(cols_before)
                    step_lineage_desc = None
                elif step.operation == "deduplicate_training":
                    if y_cur is None:
                        raise PreprocessingValidationError("deduplicate_training requires y_train to detect duplicate/conflicting pairs.")
                    X_next, y_next, dedup_info = deduplicate_training_partition(
                        X_cur,
                        y_cur,
                        justification=step.justification or "",
                    )
                    dup_audit = dedup_info
                    est: BaseEstimator = _DuplicateNoOpStep().fit(X_cur, y_cur)
                    pipeline_steps.append((f"{exec_idx}_{step.operation}", est))
                    inference_steps.append((f"{exec_idx}_{step.operation}", est))
                    exec_idx += 1
                    modified = list(cols_before)
                    if self.sample_weights_ is not None and y_next is not None:
                        _, self.sample_weights_ = compute_imbalance_weights(y_next, task_type=resolved_task, mode="sample_weight")
                    step_lineage_desc = None
                else:
                    target_cols = _resolve_target_columns(step, X_cur, cap.supported_feature_types)
                    if not target_cols:
                        continue
                    op_est = _build_step_transformer(
                        step,
                        len(X_cur),
                        self.spec.random_seed,
                        task_type=resolved_task,
                        limits=limits,
                    )
                    est = OrderedColumnTransformerWrapper(transformer=op_est, target_columns=target_cols)
                    X_next = est.fit_transform(X_cur, y_cur)
                    y_next = y_cur
                    pipeline_steps.append((f"{exec_idx}_{step.operation}", est))
                    inference_steps.append((f"{exec_idx}_{step.operation}", est))
                    exec_idx += 1
                    inner_fitted = est._ct.named_transformers_["op"] if est._ct is not None else op_est
                    sel_criterion = getattr(inner_fitted, "selection_criterion_", None)
                    exp_var_total = getattr(inner_fitted, "explained_variance_ratio_", None)
                    exp_var_list = getattr(inner_fitted, "explained_variance_per_component_", None)
                    modified = list(target_cols)
                    step_lineage_desc = None

                # Structural validation: reject non-finite corruptions introduced by bad transforms
                if cap.category != "cleaning" and step.operation not in ("invalid_value_clean",):
                    new_inv = _count_df_invalid(X_next)
                    if new_inv > inv_before:
                        raise PreprocessingValidationError(
                            f"Step '{step.operation}' introduced {new_inv - inv_before} invalid/infinite value(s)."
                        )

                elapsed = round(time.perf_counter() - t0, 6)
                cpu_elapsed = round(time.process_time() - cpu0, 6)
                _, peak_bytes = tracemalloc.get_traced_memory()
                mem_after = int(X_next.memory_usage(deep=True).sum())
                miss_after = _count_df_missing(X_next)
                inv_after = _count_df_invalid(X_next)
                dup_after = int(audit_training_duplicates_and_contradictions(X_next, y_next)["exact_duplicate_feature_rows"])
                cls_after = analyze_class_distribution(y_next) if (y_next is not None and resolved_task == "classification") else None
                cols_after = [str(c) for c in X_next.columns]
                dist_after = _summarize_numeric_distributions(X_next)

                removed = [c for c in cols_before if c not in cols_after]
                added = [c for c in cols_after if c not in cols_before]
                affected_rows = (
                    abs(len(X_next) - len(X_cur))
                    if len(X_next) != len(X_cur)
                    else (0 if cap.operation_mode == "diagnostic_only" else _count_affected_rows(X_cur, X_next))
                )
                gen_n = max(0, int(len(X_next) - len(X_cur)))
                rem_n = max(0, int(len(X_cur) - len(X_next)))

                step_reports.append(
                    StepExecutionStats(
                        step_id=step_id,
                        operation=step.operation,
                        category=cap.category,
                        operation_mode=cap.operation_mode,
                        parameters=dict(step.params or {}),
                        justification=step.justification or step_lineage_desc,
                        input_shape=shape_before,
                        output_shape=[int(X_next.shape[0]), int(X_next.shape[1])],
                        samples_before=int(len(X_cur)),
                        samples_after=int(len(X_next)),
                        generated_samples=gen_n,
                        removed_samples=rem_n,
                        class_counts_before=cls_before["counts"] if cls_before else None,
                        class_counts_after=cls_after["counts"] if cls_after else None,
                        imbalance_ratio_before=cls_before["imbalance_ratio"] if cls_before else None,
                        imbalance_ratio_after=cls_after["imbalance_ratio"] if cls_after else None,
                        missing_before=miss_before,
                        missing_after=miss_after,
                        invalid_before=inv_before,
                        invalid_after=inv_after,
                        duplicates_before=dup_before,
                        duplicates_after=dup_after,
                        synthetic_constraint_violations=step_violations,
                        affected_records=affected_rows,
                        retained_features=cols_after,
                        removed_features=removed,
                        modified_features=modified,
                        added_features=added,
                        selection_criterion=sel_criterion,
                        explained_variance_ratio=exp_var_total,
                        explained_variance_per_component=exp_var_list,
                        distribution_changes=_compute_distribution_diff(dist_before, dist_after, modified + added),
                        execution_time_seconds=elapsed,
                        cpu_time_seconds=cpu_elapsed,
                        memory_bytes_before=mem_before,
                        memory_bytes_after=mem_after,
                        peak_traced_memory_bytes=int(peak_bytes),
                    )
                )
                X_cur = X_next
                y_cur = y_next
        except Exception as exc:
            if rollback_on_error:
                rolled_back = True
                rollback_reason = str(exc)
                X_cur = checkpoint_df
                y_cur = checkpoint_y
                pipeline_steps = checkpoint_pipe
                inference_steps = checkpoint_inf
                step_reports = checkpoint_stats
                has_sampler = any(getattr(st, "_sampling_type", None) is not None for _, st in pipeline_steps)
            else:
                if not was_tracing:
                    tracemalloc.stop()
                raise
        finally:
            if not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()

        total_time = round(time.perf_counter() - t_total_start, 6)
        total_cpu_time = round(time.process_time() - cpu_total_start, 6)

        if pipeline_steps:
            self.fitted_pipeline_ = ImblearnPipeline(steps=pipeline_steps) if has_sampler else Pipeline(steps=pipeline_steps)
        else:
            id_step = _DuplicateNoOpStep().fit(X_cur, y_cur)
            self.fitted_pipeline_ = Pipeline(steps=[("0_identity", id_step)])

        if inference_steps:
            self.inference_pipeline_ = Pipeline(steps=inference_steps)
        else:
            id_inf = _DuplicateNoOpStep().fit(X_train, y_train)
            self.inference_pipeline_ = Pipeline(steps=[("0_identity", id_inf)])

        self.feature_names_out_ = [str(c) for c in X_cur.columns]
        self.sample_lineage_ = sample_lineage
        final_dist_summary = analyze_class_distribution(y_cur) if (y_cur is not None and resolved_task == "classification") else None

        img_summary: Optional[Dict[str, Any]] = None
        if self.spec.image_config is not None or image_ops_applied:
            img_summary = {
                "image_config": self.spec.image_config.model_dump() if self.spec.image_config else None,
                "image_operations": image_ops_applied,
            }

        report = TransformationValidationReport(
            pipeline_version_id=version_id,
            spec_hash=spec_hash,
            dataset_id=dataset_id,
            configuration_id=configuration_id,
            analysis_scope="training_split_only",
            predictive_utility_evaluated=False,
            is_baseline=is_baseline,
            rolled_back=rolled_back,
            rollback_reason=rollback_reason,
            input_shape=[int(X_train.shape[0]), int(X_train.shape[1])],
            output_shape=[int(X_cur.shape[0]), int(X_cur.shape[1])],
            total_samples_before=int(len(X_train)),
            total_samples_after=int(len(X_cur)),
            generated_samples=max(0, int(len(X_cur) - len(X_train))),
            removed_samples=max(0, int(len(X_train) - len(X_cur))),
            class_counts_before=init_dist_summary["counts"] if init_dist_summary else None,
            class_counts_after=final_dist_summary["counts"] if final_dist_summary else None,
            imbalance_ratio_before=init_dist_summary["imbalance_ratio"] if init_dist_summary else None,
            imbalance_ratio_after=final_dist_summary["imbalance_ratio"] if final_dist_summary else None,
            synthetic_constraint_violations=total_synth_violations,
            sample_weights_applied=(self.sample_weights_ is not None or self.class_weights_ is not None),
            class_weights=self.class_weights_,
            sample_lineage_count=len(sample_lineage),
            sample_lineage_sample=sample_lineage[:20],
            feature_names_in=self.feature_names_in_,
            feature_names_out=self.feature_names_out_,
            total_missing_before=total_missing_before,
            total_missing_after=_count_df_missing(X_cur),
            total_invalid_before=total_invalid_before,
            total_invalid_after=_count_df_invalid(X_cur),
            total_execution_time_seconds=total_time,
            total_cpu_time_seconds=total_cpu_time,
            estimated_memory_bytes=res_estimate["estimated_memory_bytes"],
            resource_estimate=res_estimate,
            duplicate_and_contradiction_audit=dup_audit,
            image_preprocessing_summary=img_summary,
            steps=step_reports,
        )
        self.validation_report_ = report
        return X_cur, y_cur, report

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform validation, test, or serving DataFrame identically without refitting or resampling."""
        pipe = self.inference_pipeline_ if self.inference_pipeline_ is not None else self.fitted_pipeline_
        if pipe is None:
            raise RuntimeError("ComposablePreprocessingPipeline must be fitted before transform.")
        missing_in = [c for c in self.feature_names_in_ if c not in X.columns]
        if missing_in:
            raise PreprocessingValidationError(
                f"Inference input is missing expected feature(s): {missing_in}"
            )
        ordered_in = X[self.feature_names_in_].copy()
        out = pipe.transform(ordered_in)
        out_df = out if isinstance(out, pd.DataFrame) else pd.DataFrame(out, index=X.index, columns=self.feature_names_out_)
        return out_df[self.feature_names_out_].copy()


def build_minimal_baseline_spec(random_seed: int = 42) -> PreprocessingPipelineSpec:
    """Create the unmodified minimal reference pipeline specification for baseline anchoring."""
    return PreprocessingPipelineSpec(
        version="v0_baseline",
        name="Minimal Reference Baseline",
        steps=[
            PipelineStepSpec(
                step_id="baseline_invalid_clean",
                operation="invalid_value_clean",
                params={"coerce_numeric": True},
                justification="Sanitize non-finite values without altering valid baseline scale or distributions.",
            ),
        ],
        random_seed=random_seed,
    )


def build_evidence_driven_pipeline_spec(
    signal_diagnostics: Dict[str, Any],
    task_type: str,
    feature_columns: List[str],
    X_train: pd.DataFrame,
    random_seed: int = 42,
    *,
    version: str = "v_deterministic_dc",
    disable_cleaning: bool = False,
    disable_imbalance: bool = False,
    disable_engineering: bool = False,
    disable_selection: bool = False,
) -> PreprocessingPipelineSpec:
    """Construct a generic, deterministic data-centric PreprocessingPipelineSpec from training diagnostics."""
    sig = signal_diagnostics or {}
    steps: List[PipelineStepSpec] = []
    num_cols = list(X_train.select_dtypes(include=[np.number]).columns)
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    if not disable_cleaning:
        steps.append(
            PipelineStepSpec(
                operation="invalid_value_clean",
                params={"coerce_numeric": True},
                justification="Clean non-finite numeric values.",
            )
        )
        miss = sig.get("missingness_summary") or {}
        if int(miss.get("features_with_missing", 0) or 0) > 0:
            steps.append(
                PipelineStepSpec(
                    operation="missing_indicator",
                    params={},
                    justification="Preserve informative missingness flags before imputation.",
                )
            )
        if num_cols:
            steps.append(
                PipelineStepSpec(
                    operation="median_impute",
                    columns=num_cols,
                    params={},
                    justification="Impute numeric missing entries strictly inside folds.",
                )
            )
        if cat_cols:
            steps.append(
                PipelineStepSpec(
                    operation="categorical_missing_handle",
                    columns=cat_cols,
                    params={"strategy": "most_frequent"},
                    justification="Impute categorical missing values.",
                )
            )
            card = sig.get("cardinality_summary") or {}
            if int(card.get("high_cardinality_features", 0) or 0) > 0:
                steps.append(
                    PipelineStepSpec(
                        operation="frequency_encode",
                        columns=cat_cols,
                        params={},
                        justification="Encode high-cardinality categories compactly.",
                    )
                )
            else:
                steps.append(
                    PipelineStepSpec(
                        operation="onehot_encode",
                        columns=cat_cols,
                        params={},
                        justification="Encode nominal categories.",
                    )
                )
        if int(sig.get("constant_features", 0) or 0) > 0:
            steps.append(
                PipelineStepSpec(
                    operation="constant_empty_remove",
                    params={},
                    justification="Drop zero-variance constant features.",
                )
            )
        out_n = int(sig.get("outlier_numeric_features", 0) or 0)
        if out_n > 0 and num_cols:
            steps.append(
                PipelineStepSpec(
                    operation="outlier_clip_winsorize",
                    params={"method": "iqr"},
                    justification="Bound extreme outlier tails across active numeric columns.",
                )
            )
        if int(sig.get("skewed_numeric_features", 0) or 0) > 0 and 0 < len(num_cols) <= 25:
            steps.append(
                PipelineStepSpec(
                    operation="log1p_transform",
                    params={"signed": True},
                    justification="Reduce numeric skewness safely via signed log1p.",
                )
            )
        if out_n > 0 and num_cols:
            steps.append(
                PipelineStepSpec(
                    operation="robust_scale",
                    params={},
                    justification="Scale surviving numeric features robustly against outliers.",
                )
            )
        elif num_cols:
            steps.append(
                PipelineStepSpec(
                    operation="standard_scale",
                    params={},
                    justification="Standardize surviving numeric feature scales.",
                )
            )
    else:
        if num_cols:
            steps.append(
                PipelineStepSpec(
                    operation="median_impute",
                    params={},
                    justification="Minimal numeric imputation for comparability.",
                )
            )
        if cat_cols:
            steps.append(
                PipelineStepSpec(
                    operation="categorical_missing_handle",
                    columns=cat_cols,
                    params={"strategy": "constant"},
                    justification="Minimal cat fill.",
                )
            )
            steps.append(
                PipelineStepSpec(
                    operation="onehot_encode",
                    columns=cat_cols,
                    params={},
                    justification="Minimal one-hot encoding.",
                )
            )

    if (
        not disable_engineering
        and 2 <= len(num_cols) <= 8
        and int((sig.get("collinearity_summary") or {}).get("collinear_pair_count", 0) or 0) == 0
    ):
        steps.append(
            PipelineStepSpec(
                operation="row_aggregate_features",
                params={},
                justification="Add domain-agnostic row distribution summaries.",
            )
        )

    if not disable_selection and len(feature_columns) >= 16:
        k_val = max(6, min(20, len(feature_columns) // 2))
        steps.append(
            PipelineStepSpec(
                operation="select_kbest",
                params={"k": k_val, "method": "f_test"},
                justification="Prune irrelevant high-dimensional features.",
            )
        )

    cb = sig.get("class_balance") or {}
    if task_type == "classification" and bool(cb.get("is_imbalanced")) and not disable_imbalance:
        steps.append(
            PipelineStepSpec(
                operation="class_weight",
                params={"mode": "balanced"},
                justification="Counteract minority class imbalance via balanced weights.",
            )
        )

    if not steps:
        steps.append(
            PipelineStepSpec(
                operation="invalid_value_clean",
                params={"coerce_numeric": True},
                justification="Minimal sanitization.",
            )
        )
    return PreprocessingPipelineSpec(
        version=version,
        name="Evidence-Driven Deterministic Pipeline",
        task_type=task_type,
        random_seed=random_seed,
        steps=steps,
    )
