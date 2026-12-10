import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.schemas.dataset import (
    ColumnProfile,
    DataWarning,
    DatasetProfile,
    SplitStrategy,
    TaskRecommendation,
    TaskType,
)

MIN_ROWS = 10
MIN_COLUMNS = 2

ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^uuid$|^guid$|^row_?num$|^index$)", re.IGNORECASE)
TEMPORAL_NAME_PATTERN = re.compile(r"(timestamp|datetime|_date$|^date$|created_at|updated_at)", re.IGNORECASE)
SPLIT_NAME_PATTERN = re.compile(r"(^split$|^partition$|^fold$|^dataset_?split$|^usage$|^set$)", re.IGNORECASE)
GROUP_NAME_PATTERN = re.compile(
    r"(^group$|group_?id$|patient|subject|user_?id$|customer_?id$|client_?id$|session|cluster|batch|entity)",
    re.IGNORECASE,
)
LEAKAGE_NAME_PATTERN = re.compile(r"(leak|future|post_|after_|ground_truth)", re.IGNORECASE)
_TARGET_HINT_NAMES = ("target", "label", "class", "y", "outcome")
_SENTINEL_INVALID_TOKENS = {"", "na", "n/a", "nan", "null", "none", "?", "-", "--", "inf", "-inf", "missing", "unknown"}
_SPLIT_MARKER_VALUES = {"train", "tr", "training", "val", "valid", "validation", "dev", "test", "te", "eval", "publictest", "privatetest"}


def _count_invalid_values(series: pd.Series, inferred_type: str) -> Tuple[int, float]:
    """Detect invalid values such as +/-inf in numerics or sentinel/mixed corrupt tokens in strings."""
    n = max(len(series), 1)
    if inferred_type == "all_null":
        return 0, 0.0
    if inferred_type == "numeric":
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        bad = int(np.isinf(arr).sum())
        return bad, round(bad / n, 4)

    non_null = series.dropna()
    if non_null.empty:
        return 0, 0.0
    str_vals = non_null.astype(str).str.strip()
    lower_vals = str_vals.str.lower()
    sentinel_bad = int(lower_vals.isin(_SENTINEL_INVALID_TOKENS).sum())

    mixed_bad = 0
    if inferred_type == "categorical" and len(str_vals) >= 8:
        parsed = pd.to_numeric(str_vals, errors="coerce")
        finite_ratio = float(parsed.notna().mean())
        if 0.60 <= finite_ratio < 1.0:
            # Predominantly numeric column degraded to object/string by invalid non-numeric entries
            mixed_bad = int((parsed.isna() & ~lower_vals.isin(_SENTINEL_INVALID_TOKENS)).sum())

    total_bad = sentinel_bad + mixed_bad
    return total_bad, round(total_bad / n, 4)


def _detect_metadata_role(
    col_name: str,
    series: pd.Series,
    inferred_type: str,
    unique_ratio: float,
    num_rows: int,
) -> Optional[str]:
    """Classify metadata column roles (identifier, temporal, split_marker) cleanly."""
    non_null = series.dropna()
    if not non_null.empty and SPLIT_NAME_PATTERN.search(col_name):
        norm_vals = {str(v).strip().lower() for v in non_null.head(500).unique()}
        if norm_vals and norm_vals.issubset(_SPLIT_MARKER_VALUES) and len(norm_vals) >= 2:
            return "split_marker"
    if TEMPORAL_NAME_PATTERN.search(col_name):
        return "temporal"
    if inferred_type == "categorical" and len(non_null) >= 10:
        sample_str = non_null.astype(str).head(200)
        if sample_str.str.contains(r"[-/:T]", regex=True).mean() >= 0.7:
            parsed_dt = pd.to_datetime(sample_str, format="mixed", errors="coerce")
            if float(parsed_dt.notna().mean()) >= 0.80 and int(parsed_dt.nunique()) >= 3:
                return "temporal"
    if ID_NAME_PATTERN.search(col_name) or (num_rows >= 20 and unique_ratio >= 0.95 and inferred_type == "categorical"):
        return "identifier"
    return None


class DatasetValidationError(ValueError):
    """Raised when an uploaded dataset or configuration fails validation."""


def load_and_validate_csv(
    file_path: str,
    max_rows: int,
    max_columns: int,
) -> pd.DataFrame:
    """Load a CSV file and enforce structural and size limits."""
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise DatasetValidationError(f"Unable to parse CSV file: {exc}") from exc

    if df.empty or len(df) == 0:
        raise DatasetValidationError("CSV file contains no data rows.")

    if len(df) < MIN_ROWS:
        raise DatasetValidationError(f"Dataset must contain at least {MIN_ROWS} rows (got {len(df)}).")

    if len(df.columns) < MIN_COLUMNS:
        raise DatasetValidationError(
            f"Dataset must contain at least {MIN_COLUMNS} columns (1 feature and 1 target; got {len(df.columns)})."
        )

    if len(df) > max_rows:
        raise DatasetValidationError(f"Dataset exceeds maximum row limit of {max_rows} (got {len(df)}).")

    if len(df.columns) > max_columns:
        raise DatasetValidationError(f"Dataset exceeds maximum column limit of {max_columns} (got {len(df.columns)}).")

    # Check empty or duplicate column names
    col_names = [str(c).strip() for c in df.columns]
    if any(name == "" for name in col_names):
        raise DatasetValidationError("Dataset contains empty column names.")
    if len(set(col_names)) != len(col_names):
        raise DatasetValidationError("Dataset contains duplicate column names.")
    df.columns = col_names

    return df


def is_free_text_series(series: pd.Series, col_name: str = "") -> bool:
    """Detect free-text string columns structurally without matching pure pixel arrays or IDs."""
    if col_name and ID_NAME_PATTERN.search(col_name):
        return False
    non_null = series.dropna()
    if len(non_null) < 5:
        return False
    samples = non_null.head(200).astype(str).str.strip().tolist()
    if not samples:
        return False
    avg_len = sum(len(s) for s in samples) / len(samples)
    avg_tokens = sum(len(s.split()) for s in samples) / len(samples)
    alpha_frac = sum(1 for s in samples if any(ch.isalpha() for ch in s)) / len(samples)
    unique_ratio = float(non_null.nunique()) / max(len(non_null), 1)
    # Require alphabetical content so serialized pixel arrays ("12 45 255 ...") remain categorical
    # and trigger unsupported_image_representation warnings instead of TF-IDF text extraction.
    return alpha_frac >= 0.5 and avg_len >= 20.0 and (avg_tokens >= 3.0 or unique_ratio >= 0.5)


def _infer_column_type(series: pd.Series, col_name: str = "") -> str:
    if series.isna().all():
        return "all_null"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if is_free_text_series(series, col_name=col_name):
        return "text"
    return "categorical"


def _safe_float(val: Any) -> Optional[float]:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return float(val)


def _recommend_task(
    df: pd.DataFrame,
    columns: List[ColumnProfile],
    duplicate_rows: int,
    duplicate_feature_rows: int,
    modality_config: Optional[Dict[str, Any]] = None,
    group_candidates: Optional[List[str]] = None,
    time_candidates: Optional[List[str]] = None,
    split_candidates: Optional[List[str]] = None,
) -> Optional[TaskRecommendation]:
    """Identify likely target, learning task, primary metric, and split strategy without domain assumptions."""
    candidates = [
        c
        for c in columns
        if c.inferred_type not in ("all_null", "text")
        and c.unique_count >= 2
        and c.metadata_role is None
    ]
    if not candidates:
        candidates = [c for c in columns if c.inferred_type != "all_null" and c.unique_count >= 2]
    if not candidates:
        return None

    chosen = next((c for c in reversed(candidates) if c.name.lower() in _TARGET_HINT_NAMES), None)
    if chosen is None:
        chosen = candidates[-1]

    target_series = df[chosen.name].dropna()
    num_rows = max(len(df), 1)
    has_missing_target = chosen.missing_count > 0
    confidence: str = "medium" if not has_missing_target else "low"

    rec_group = next((c for c in (group_candidates or []) if c != chosen.name), None)
    rec_time = next((c for c in (time_candidates or []) if c != chosen.name), None)
    rec_split = next((c for c in (split_candidates or []) if c != chosen.name), None)
    has_zip_split = bool((modality_config or {}).get("has_predefined_split", False))

    is_discrete_numeric = False
    if chosen.inferred_type == "numeric" and len(target_series) > 0:
        vals = target_series.to_numpy(dtype=float)
        if np.all(np.isfinite(vals)) and np.all(np.isclose(vals, np.round(vals))):
            if 2 <= chosen.unique_count <= min(25, max(2, int(0.15 * num_rows))):
                is_discrete_numeric = True

    if chosen.inferred_type in ("boolean", "categorical") or is_discrete_numeric:
        task_type: TaskType = "classification"
        counts = target_series.value_counts()
        min_c = int(counts.min()) if not counts.empty else 0
        if has_zip_split:
            split_strategy: SplitStrategy = "predefined"
        elif min_c >= 4:
            split_strategy = (
                "duplicate_aware" if (duplicate_feature_rows > 0 or duplicate_rows > 0) else "stratified"
            )
        else:
            split_strategy = "random"
        metric = "f1"
        if chosen.name.lower() in _TARGET_HINT_NAMES or chosen.inferred_type == "boolean":
            confidence = "high" if not has_missing_target else "medium"
        reason = (
            f"Column '{chosen.name}' has {chosen.unique_count} discrete values ({chosen.inferred_type}); "
            f"recommended classification optimized with f1 and {split_strategy} splits."
        )
    else:
        task_type = "regression"
        stats = chosen.numeric_stats or {}
        skew = abs(float(stats.get("skewness") or 0.0))
        outlier_ratio = float(stats.get("iqr_outlier_ratio") or 0.0)
        metric = "mae" if (skew > 2.0 or outlier_ratio > 0.05) else "rmse"
        if has_zip_split:
            split_strategy = "predefined"
        elif rec_time is not None:
            split_strategy = "chronological"
        elif rec_group is not None:
            split_strategy = "group_aware"
        else:
            split_strategy = (
                "duplicate_aware" if (duplicate_feature_rows > 0 or duplicate_rows > 0) else "random"
            )
        if chosen.name.lower() in _TARGET_HINT_NAMES:
            confidence = "high" if not has_missing_target else "medium"
        reason = (
            f"Column '{chosen.name}' is continuous numeric ({chosen.unique_count} unique values); "
            f"recommended regression optimized with {metric} and {split_strategy} splits."
        )

    return TaskRecommendation(
        recommended_target=chosen.name,
        recommended_task_type=task_type,
        recommended_metric=metric,  # type: ignore[arg-type]
        recommended_split_strategy=split_strategy,
        recommended_group_column=rec_group,
        recommended_time_column=rec_time,
        recommended_split_column=rec_split,
        confidence=confidence,  # type: ignore[arg-type]
        reasoning=reason,
    )


MAX_COLLINEARITY_COLS = 60
MAX_COLLINEARITY_ROWS = 3000


def _classify_cardinality_tier(unique_count: int, unique_ratio: float, num_rows: int) -> str:
    if unique_count <= 2:
        return "binary"
    if num_rows >= 20 and unique_ratio >= 0.95:
        return "identifier_like"
    if unique_count > 50:
        return "high"
    if unique_count > 10:
        return "medium"
    return "low"


def _compute_bounded_collinearity(
    df: pd.DataFrame,
    numeric_cols: List[str],
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Compute bounded pairwise feature-feature correlations on top-variance numeric columns."""
    if len(numeric_cols) < 2 or len(df) < 5:
        return {
            "checked_numeric_columns": len(numeric_cols),
            "collinear_pair_count": 0,
            "max_abs_feature_correlation": 0.0,
            "top_collinear_pairs": [],
        }

    sub = df.sample(n=MAX_COLLINEARITY_ROWS, random_state=random_seed) if len(df) > MAX_COLLINEARITY_ROWS else df
    num_df = sub[numeric_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    stds = num_df.std(ddof=0).dropna()
    active_cols = [c for c in stds[stds > 1e-12].index.tolist()]
    if len(active_cols) < 2:
        return {
            "checked_numeric_columns": len(active_cols),
            "collinear_pair_count": 0,
            "max_abs_feature_correlation": 0.0,
            "top_collinear_pairs": [],
        }

    if len(active_cols) > MAX_COLLINEARITY_COLS:
        active_cols = stds[active_cols].sort_values(ascending=False).head(MAX_COLLINEARITY_COLS).index.tolist()

    filled = num_df[active_cols].fillna(num_df[active_cols].median()).to_numpy(dtype=np.float64)
    # Standardize columns and compute correlation dot product safely once
    col_means = np.mean(filled, axis=0)
    col_stds = np.std(filled, axis=0)
    valid = col_stds > 1e-12
    if int(valid.sum()) < 2:
        return {
            "checked_numeric_columns": int(valid.sum()),
            "collinear_pair_count": 0,
            "max_abs_feature_correlation": 0.0,
            "top_collinear_pairs": [],
        }
    active_cols = [col for col, keep in zip(active_cols, valid) if keep]
    normed = (filled[:, valid] - col_means[valid]) / col_stds[valid]
    corr_mat = np.abs((normed.T @ normed) / float(len(normed)))
    np.fill_diagonal(corr_mat, 0.0)

    upper_i, upper_j = np.triu_indices_from(corr_mat, k=1)
    pair_corrs = corr_mat[upper_i, upper_j]
    finite_mask = np.isfinite(pair_corrs)
    if not finite_mask.any():
        return {
            "checked_numeric_columns": len(active_cols),
            "collinear_pair_count": 0,
            "max_abs_feature_correlation": 0.0,
            "top_collinear_pairs": [],
        }

    high_idx = np.where(finite_mask & (pair_corrs >= 0.90))[0]
    exact_redundant_idx = np.where(finite_mask & (pair_corrs >= 0.9999))[0]
    max_corr = round(float(np.max(pair_corrs[finite_mask])), 4)
    top_pairs: List[Dict[str, Any]] = []
    if high_idx.size > 0:
        order = high_idx[np.argsort(-pair_corrs[high_idx])[:5]]
        for k in order:
            top_pairs.append(
                {
                    "col_a": str(active_cols[int(upper_i[k])]),
                    "col_b": str(active_cols[int(upper_j[k])]),
                    "abs_corr": round(float(pair_corrs[k]), 4),
                }
            )
    return {
        "checked_numeric_columns": len(active_cols),
        "collinear_pair_count": int(high_idx.size),
        "exact_redundant_pair_count": int(exact_redundant_idx.size),
        "max_abs_feature_correlation": max_corr,
        "top_collinear_pairs": top_pairs,
    }


def _build_eda_discrepancies(
    *,
    num_rows: int,
    duplicate_rows: int,
    duplicate_feature_rows: int,
    rows_with_missing_ratio: float,
    high_missing_cols: List[str],
    skewed_cols: List[str],
    outlier_heavy_cols: List[str],
    zero_inflated_cols: List[str],
    constant_cols: List[str],
    nzv_cols: List[str],
    high_card_cols: List[str],
    rare_cat_cols: List[str],
    id_cols: List[str],
    collinearity: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build prioritized data-scientist discrepancy findings and recommended corrective strategies."""
    discrepancies: List[Dict[str, Any]] = []
    if high_missing_cols:
        discrepancies.append(
            {
                "code": "high_missingness",
                "severity": "high",
                "count": len(high_missing_cols),
                "summary": f"{len(high_missing_cols)} column(s) exceed 50% missingness (rows with missing: {rows_with_missing_ratio * 100:.1f}%).",
                "suggested_strategy": "Enable fold-local missingness indicators alongside median/mode imputation or drop unusable columns.",
            }
        )
    elif rows_with_missing_ratio > 0:
        discrepancies.append(
            {
                "code": "missing_values_present",
                "severity": "medium",
                "count": 1,
                "summary": f"{rows_with_missing_ratio * 100:.1f}% of rows contain at least one missing entry.",
                "suggested_strategy": "Validate median vs. mean imputation and test add_missing_indicators in training folds.",
            }
        )
    if duplicate_feature_rows > 0 or duplicate_rows > 0:
        dup_n = max(duplicate_feature_rows, duplicate_rows)
        discrepancies.append(
            {
                "code": "duplicate_samples",
                "severity": "medium",
                "count": dup_n,
                "summary": f"Detected {duplicate_rows} exact duplicate row(s) and {duplicate_feature_rows} duplicate feature profile(s).",
                "suggested_strategy": "Use duplicate_aware splitting so identical profiles cannot straddle train/val/test partitions.",
            }
        )
    if collinearity.get("collinear_pair_count", 0) > 0:
        discrepancies.append(
            {
                "code": "high_collinearity",
                "severity": "medium",
                "count": int(collinearity["collinear_pair_count"]),
                "summary": f"Detected {collinearity['collinear_pair_count']} strongly collinear numeric pair(s) (max |r|={collinearity['max_abs_feature_correlation']}).",
                "suggested_strategy": "Test collinearity pruning, kbest selection, regularized linear models, or PCA.",
            }
        )
    if skewed_cols or outlier_heavy_cols:
        discrepancies.append(
            {
                "code": "skew_and_outliers",
                "severity": "medium",
                "count": len(set(skewed_cols) | set(outlier_heavy_cols)),
                "summary": f"{len(skewed_cols)} skewed and {len(outlier_heavy_cols)} outlier-heavy numeric feature(s) in {num_rows} rows.",
                "suggested_strategy": "Test robust scaling, fold-local IQR/quantile clipping, or Yeo-Johnson/log1p transforms.",
            }
        )
    if high_card_cols or rare_cat_cols:
        discrepancies.append(
            {
                "code": "categorical_cardinality_tail",
                "severity": "medium",
                "count": len(set(high_card_cols) | set(rare_cat_cols)),
                "summary": f"{len(high_card_cols)} high-cardinality (>50 unique) and {len(rare_cat_cols)} rare-category column(s).",
                "suggested_strategy": "Apply infrequent-category grouping, ordinal/capped one-hot encoding, or exclude ID-like text.",
            }
        )
    if constant_cols or nzv_cols or zero_inflated_cols:
        discrepancies.append(
            {
                "code": "low_information_sparsity",
                "severity": "low",
                "count": len(set(constant_cols) | set(nzv_cols) | set(zero_inflated_cols)),
                "summary": f"{len(constant_cols)} constant, {len(nzv_cols)} near-zero-variance, and {len(zero_inflated_cols)} zero-inflated column(s).",
                "suggested_strategy": "Prune zero/near-zero variance features during fold-local preprocessing.",
            }
        )
    if id_cols:
        discrepancies.append(
            {
                "code": "potential_identifiers",
                "severity": "medium",
                "count": len(id_cols),
                "summary": f"{len(id_cols)} column(s) appear to be unique identifiers.",
                "suggested_strategy": "Exclude identifier columns before fitting models to prevent spurious memorization.",
            }
        )
    return discrepancies


def profile_dataframe(
    df: pd.DataFrame,
    modality: str = "tabular",
    modality_config: Optional[Dict[str, Any]] = None,
) -> DatasetProfile:
    """Compute column-level statistics, comprehensive EDA diagnostics, and task recommendations."""
    num_rows, num_columns = df.shape
    duplicate_rows = int(df.duplicated().sum())
    feature_cols_guess = list(df.columns[:-1]) if num_columns >= 2 else list(df.columns)
    duplicate_feature_rows = int(df[feature_cols_guess].duplicated().sum()) if feature_cols_guess else 0
    rows_with_missing_ratio = round(float(df.isna().any(axis=1).mean()), 4)
    overall_missing_ratio = round(float(df.isna().sum().sum()) / max(num_rows * max(num_columns, 1), 1), 4)
    columns: List[ColumnProfile] = []
    warnings: List[DataWarning] = []

    if duplicate_rows > 0:
        warnings.append(
            DataWarning(
                code="duplicate_rows",
                severity="low",
                message=f"Dataset contains {duplicate_rows} duplicate rows; consider duplicate_aware splitting.",
            )
        )

    has_text_col = False
    numeric_cols: List[str] = []
    schema_counts: Dict[str, int] = {"numeric": 0, "categorical": 0, "boolean": 0, "text": 0, "all_null": 0}
    cols_with_missing: List[str] = []
    high_missing_cols: List[str] = []
    cols_with_invalid: List[str] = []
    total_invalid_values = 0
    skewed_cols: List[str] = []
    outlier_heavy_cols: List[str] = []
    zero_inflated_cols: List[str] = []
    constant_cols: List[str] = []
    nzv_cols: List[str] = []
    high_card_cols: List[str] = []
    rare_cat_cols: List[str] = []
    text_cols: List[str] = []
    id_cols: List[str] = []
    temporal_cols: List[str] = []
    split_cols: List[str] = []
    group_cols: List[str] = []

    for col in df.columns:
        series = df[col]
        inferred = _infer_column_type(series, col_name=col)
        schema_counts[inferred] = schema_counts.get(inferred, 0) + 1
        if inferred == "text":
            has_text_col = True
            text_cols.append(col)
        elif inferred == "numeric":
            numeric_cols.append(col)
        missing_count = int(series.isna().sum())
        missing_ratio = round(missing_count / num_rows, 4)
        if missing_count > 0:
            cols_with_missing.append(col)
        invalid_count, invalid_ratio = _count_invalid_values(series, inferred)
        if invalid_count > 0:
            cols_with_invalid.append(col)
            total_invalid_values += invalid_count
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        unique_ratio = round(unique_count / max(len(non_null), 1), 4)
        metadata_role = _detect_metadata_role(col, series, inferred, unique_ratio, num_rows)
        if metadata_role == "temporal":
            temporal_cols.append(col)
        elif metadata_role == "split_marker":
            split_cols.append(col)
        if GROUP_NAME_PATTERN.search(col) and 3 <= unique_count <= max(3, int(0.8 * num_rows)):
            group_cols.append(col)

        numeric_stats: Optional[Dict[str, Optional[float]]] = None
        top_values: Optional[List[Dict[str, Any]]] = None
        cardinality_tier: Optional[str] = None
        rare_category_count: Optional[int] = None

        if inferred == "numeric" and len(non_null) > 0:
            finite_vals = non_null[np.isfinite(non_null.to_numpy(dtype=float))]
            if len(finite_vals) > 0:
                q1 = float(finite_vals.quantile(0.25))
                q3 = float(finite_vals.quantile(0.75))
                iqr = q3 - q1
                outlier_ratio = (
                    float(((finite_vals < (q1 - 1.5 * iqr)) | (finite_vals > (q3 + 1.5 * iqr))).mean())
                    if iqr > 1e-12
                    else 0.0
                )
                skewness = _safe_float(finite_vals.skew()) if len(finite_vals) >= 3 and float(finite_vals.std(ddof=0)) > 0 else 0.0
                zero_ratio = round(float((finite_vals == 0).mean()), 4)
                numeric_stats = {
                    "min": _safe_float(finite_vals.min()),
                    "max": _safe_float(finite_vals.max()),
                    "mean": _safe_float(finite_vals.mean()),
                    "std": _safe_float(finite_vals.std(ddof=1)) if len(finite_vals) > 1 else 0.0,
                    "median": _safe_float(finite_vals.median()),
                    "skewness": round(skewness, 4) if skewness is not None else None,
                    "iqr_outlier_ratio": round(outlier_ratio, 4),
                    "zero_ratio": zero_ratio,
                }
                if skewness is not None and abs(skewness) > 2.0 and unique_count > 2:
                    skewed_cols.append(col)
                if outlier_ratio > 0.05:
                    outlier_heavy_cols.append(col)
                if zero_ratio >= 0.8 and unique_count > 1:
                    zero_inflated_cols.append(col)
                if unique_count > 1:
                    top_frac = float(finite_vals.value_counts(normalize=True).iloc[0])
                    if top_frac >= 0.99:
                        nzv_cols.append(col)
        elif inferred in ("categorical", "boolean", "text") and len(non_null) > 0:
            vc_all = non_null.astype(str).value_counts()
            top_values = [{"value": str(k)[:80], "count": int(v)} for k, v in vc_all.head(5).items()]
            if inferred in ("categorical", "boolean"):
                cardinality_tier = _classify_cardinality_tier(unique_count, unique_ratio, len(non_null))
                rare_thresh = max(2, int(0.01 * len(non_null)))
                rare_category_count = int((vc_all < rare_thresh).sum()) if unique_count > 2 else 0
                if unique_count > 50 and not (num_rows >= 20 and unique_ratio >= 0.95):
                    high_card_cols.append(col)
                if rare_category_count > 0:
                    rare_cat_cols.append(col)

        columns.append(
            ColumnProfile(
                name=col,
                dtype=str(series.dtype),
                inferred_type=inferred,
                missing_count=missing_count,
                missing_ratio=missing_ratio,
                invalid_count=invalid_count,
                invalid_ratio=invalid_ratio,
                unique_count=unique_count,
                unique_ratio=unique_ratio,
                numeric_stats=numeric_stats,
                top_values=top_values,
                cardinality_tier=cardinality_tier,  # type: ignore[arg-type]
                rare_category_count=rare_category_count,
                metadata_role=metadata_role,  # type: ignore[arg-type]
            )
        )

        # Quality & schema warnings
        if inferred == "all_null":
            warnings.append(
                DataWarning(
                    code="all_null_column",
                    severity="medium",
                    column=col,
                    message=f"Column '{col}' contains only missing values and should be excluded.",
                )
            )
        elif unique_count <= 1:
            constant_cols.append(col)
            warnings.append(
                DataWarning(
                    code="constant_column",
                    severity="low",
                    column=col,
                    message=f"Column '{col}' has only {unique_count} unique value(s).",
                )
            )

        if 0.5 < missing_ratio < 1.0:
            high_missing_cols.append(col)
            warnings.append(
                DataWarning(
                    code="high_missingness",
                    severity="medium",
                    column=col,
                    message=f"Column '{col}' has {missing_ratio * 100:.1f}% missing values.",
                )
            )

        if invalid_count > 0:
            warnings.append(
                DataWarning(
                    code="invalid_values_detected",
                    severity="medium",
                    column=col,
                    message=f"Column '{col}' contains {invalid_count} invalid value(s) (inf, sentinel missing strings, or mixed types).",
                )
            )

        if metadata_role == "identifier":
            id_cols.append(col)
            warnings.append(
                DataWarning(
                    code="potential_identifier",
                    severity="medium",
                    column=col,
                    message=f"Column '{col}' appears to be a unique identifier; consider excluding it.",
                )
            )

        if metadata_role == "temporal":
            warnings.append(
                DataWarning(
                    code="temporal_column_detected",
                    severity="medium",
                    column=col,
                    message=f"Column '{col}' appears temporal; consider chronological splitting or excluding timestamp leakage.",
                )
            )

        if metadata_role == "split_marker":
            warnings.append(
                DataWarning(
                    code="predefined_split_column_detected",
                    severity="low",
                    column=col,
                    message=f"Column '{col}' looks like a predefined split indicator ('train'/'val'/'test').",
                )
            )

    if high_card_cols:
        warnings.append(
            DataWarning(
                code="high_cardinality_categorical",
                severity="medium",
                column=high_card_cols[0] if len(high_card_cols) == 1 else None,
                message=(
                    f"{len(high_card_cols)} categorical column(s) exceed 50 unique values; "
                    "rare-category grouping or ordinal/frequency encoding is recommended."
                ),
            )
        )

    collinearity = _compute_bounded_collinearity(df, numeric_cols)
    if collinearity["collinear_pair_count"] > 0:
        warnings.append(
            DataWarning(
                code="high_collinearity",
                severity="medium",
                message=(
                    f"Detected {collinearity['collinear_pair_count']} strongly collinear numeric feature pair(s) "
                    f"(max |r|={collinearity['max_abs_feature_correlation']:.3f})."
                ),
            )
        )
    if skewed_cols:
        warnings.append(
            DataWarning(
                code="skewed_features",
                severity="low",
                message=f"{len(skewed_cols)} numeric column(s) exhibit strong skewness (|skew| > 2.0).",
            )
        )
    if outlier_heavy_cols:
        warnings.append(
            DataWarning(
                code="outlier_heavy_features",
                severity="medium",
                message=f"{len(outlier_heavy_cols)} numeric column(s) contain >5% IQR outliers.",
            )
        )
    if nzv_cols:
        warnings.append(
            DataWarning(
                code="near_zero_variance",
                severity="low",
                message=f"{len(nzv_cols)} numeric column(s) have near-zero variance (>=99% dominant value).",
            )
        )

    resolved_modality = "tabular_mixed_text" if (modality == "tabular" and has_text_col) else modality
    mod_cfg = dict(modality_config or {})
    recommendation = _recommend_task(
        df=df,
        columns=columns,
        duplicate_rows=duplicate_rows,
        duplicate_feature_rows=duplicate_feature_rows,
        modality_config=mod_cfg,
        group_candidates=group_cols,
        time_candidates=temporal_cols,
        split_candidates=split_cols,
    )
    eda_discrepancies = _build_eda_discrepancies(
        num_rows=num_rows,
        duplicate_rows=duplicate_rows,
        duplicate_feature_rows=duplicate_feature_rows,
        rows_with_missing_ratio=rows_with_missing_ratio,
        high_missing_cols=high_missing_cols,
        skewed_cols=skewed_cols,
        outlier_heavy_cols=outlier_heavy_cols,
        zero_inflated_cols=zero_inflated_cols,
        constant_cols=constant_cols,
        nzv_cols=nzv_cols,
        high_card_cols=high_card_cols,
        rare_cat_cols=rare_cat_cols,
        id_cols=id_cols,
        collinearity=collinearity,
    )
    if total_invalid_values > 0:
        eda_discrepancies.append(
            {
                "code": "invalid_values_detected",
                "severity": "medium",
                "count": total_invalid_values,
                "summary": f"Detected {total_invalid_values} invalid value(s) across {len(cols_with_invalid)} column(s) (+/-inf, sentinel missing strings, or mixed types).",
                "suggested_strategy": "Inspect malformed/sentinel entries and parse or convert them to proper missing representations in training folds.",
            }
        )
    image_analysis = mod_cfg.get("image_eda") if isinstance(mod_cfg.get("image_eda"), dict) else None
    eda_report: Dict[str, Any] = {
        "modality": resolved_modality,
        "schema_breakdown": schema_counts,
        "metadata_columns": {
            "identifier_columns": id_cols[:30],
            "temporal_columns": temporal_cols[:30],
            "split_marker_columns": split_cols[:30],
            "group_candidate_columns": group_cols[:30],
        },
        "missingness": {
            "overall_missing_ratio": overall_missing_ratio,
            "rows_with_missing_ratio": rows_with_missing_ratio,
            "columns_with_missing": cols_with_missing[:30],
            "high_missing_columns": high_missing_cols[:30],
        },
        "invalid_values": {
            "total_invalid_values": total_invalid_values,
            "columns_with_invalid_values": cols_with_invalid[:30],
        },
        "duplicates": {
            "exact_duplicate_rows": duplicate_rows,
            "duplicate_feature_rows": duplicate_feature_rows,
            "duplicate_row_ratio": round(duplicate_rows / max(num_rows, 1), 4),
        },
        "distributions": {
            "skewed_columns": skewed_cols[:30],
            "outlier_heavy_columns": outlier_heavy_cols[:30],
            "zero_inflated_columns": zero_inflated_cols[:30],
            "constant_columns": constant_cols[:30],
            "near_zero_variance_columns": nzv_cols[:30],
        },
        "cardinality": {
            "max_categorical_cardinality": max(
                (c.unique_count for c in columns if c.inferred_type in ("categorical", "boolean")),
                default=0,
            ),
            "high_cardinality_columns": high_card_cols[:30],
            "rare_category_columns": rare_cat_cols[:30],
            "text_columns": text_cols[:30],
            "identifier_columns": id_cols[:30],
        },
        "collinearity": collinearity,
        **({"image_analysis": image_analysis} if image_analysis is not None else {}),
        "discrepancies": eda_discrepancies,
    }
    return DatasetProfile(
        modality=resolved_modality,
        modality_config=mod_cfg,
        num_rows=num_rows,
        num_columns=num_columns,
        duplicate_rows=duplicate_rows,
        duplicate_feature_rows=duplicate_feature_rows,
        columns=columns,
        warnings=warnings,
        task_recommendation=recommendation,
        eda_report=eda_report,
    )


def validate_configuration(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    excluded_columns: List[str],
) -> List[str]:
    """Validate target/task/feature schema without computing target-dependent leakage on unsplit data."""
    if target_column not in df.columns:
        raise DatasetValidationError(f"Target column '{target_column}' not found in dataset.")

    unknown_excluded = [col for col in excluded_columns if col not in df.columns]
    if unknown_excluded:
        raise DatasetValidationError(f"Excluded columns not found in dataset: {unknown_excluded}")

    feature_columns = [col for col in df.columns if col != target_column and col not in excluded_columns]
    if not feature_columns:
        raise DatasetValidationError("At least one non-excluded feature column is required.")

    usable_features = [
        col for col in feature_columns if not df[col].isna().all() and df[col].dropna().nunique() > 1
    ]
    if not usable_features:
        raise DatasetValidationError("No usable non-constant, non-null feature columns remain after exclusions.")

    target = df[target_column]
    if target.isna().any():
        missing_n = int(target.isna().sum())
        raise DatasetValidationError(
            f"Target column '{target_column}' contains {missing_n} missing value(s). "
            "Clean or drop rows with missing target values before configuring."
        )

    if target.nunique() < 2:
        raise DatasetValidationError(
            f"Target column '{target_column}' must have at least 2 distinct values."
        )

    if task_type == "classification":
        num_classes = int(target.nunique())
        if pd.api.types.is_float_dtype(target) and num_classes > 20:
            raise DatasetValidationError(
                f"Target '{target_column}' has {num_classes} continuous float values; "
                "use 'regression' or discretize classes."
            )
        if num_classes > max(50, int(len(df) * 0.5)):
            raise DatasetValidationError(
                f"Target '{target_column}' has too many classes ({num_classes}) for reliable classification."
            )
        class_counts = target.value_counts()
        rare = class_counts[class_counts < 4]
        if not rare.empty:
            raise DatasetValidationError(
                "Classification target requires at least 4 samples per class to populate train (>=2), "
                f"validation (>=1), and test (>=1) splits. Rare classes: {rare.to_dict()}"
            )
    elif task_type == "regression":
        if pd.api.types.is_bool_dtype(target) or not pd.api.types.is_numeric_dtype(target):
            raise DatasetValidationError(
                f"Target column '{target_column}' must be numeric for regression (got {target.dtype})."
            )

    return feature_columns


def detect_training_leakage(
    df_train: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
) -> List[DataWarning]:
    """Detect suspected target leakage using ONLY the training split."""
    warnings: List[DataWarning] = []
    target = df_train[target_column]
    target_lower = target_column.lower()

    if pd.api.types.is_numeric_dtype(target) and not pd.api.types.is_bool_dtype(target):
        target_num = target.astype(float)
    else:
        target_num = pd.Series(pd.factorize(target)[0], index=target.index, dtype=float)

    for col in feature_columns:
        col_lower = col.lower()
        if target_lower in col_lower or LEAKAGE_NAME_PATTERN.search(col):
            warnings.append(
                DataWarning(
                    code="suspected_leakage_name",
                    severity="medium",
                    column=col,
                    message=f"Feature '{col}' name suggests potential target leakage.",
                )
            )

        series = df_train[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            valid_mask = series.notna()
            if valid_mask.sum() >= 10 and series[valid_mask].nunique() > 1:
                corr = abs(float(series[valid_mask].astype(float).corr(target_num[valid_mask])))
                if not np.isnan(corr) and corr >= 0.98:
                    warnings.append(
                        DataWarning(
                            code="suspected_leakage_correlation",
                            severity="high",
                            column=col,
                            message=(
                                f"Feature '{col}' has near-perfect correlation ({corr:.3f}) with target "
                                f"'{target_column}' on training data, indicating potential data leakage."
                            ),
                        )
                    )
        else:
            valid_mask = series.notna() & target.notna()
            n_valid = int(valid_mask.sum())
            if n_valid >= 10 and int(target[valid_mask].nunique()) >= 2:
                s_vals = series[valid_mask].astype(str)
                n_cat = int(s_vals.nunique())
                if 2 <= n_cat <= max(2, int(0.5 * n_valid)):
                    ct = pd.crosstab(s_vals, target[valid_mask])
                    purity = float(ct.max(axis=1).sum()) / float(n_valid)
                    baseline_majority = float(target[valid_mask].value_counts().iloc[0]) / float(n_valid)
                    if purity >= 0.98 and (purity - baseline_majority) >= 0.15:
                        warnings.append(
                            DataWarning(
                                code="suspected_leakage_categorical",
                                severity="high",
                                column=col,
                                message=(
                                    f"Categorical feature '{col}' predicts '{target_column}' with "
                                    f"{purity:.1%} conditional purity on training data, indicating potential leakage."
                                ),
                            )
                        )

        if ID_NAME_PATTERN.search(col):
            warnings.append(
                DataWarning(
                    code="identifier_included",
                    severity="medium",
                    column=col,
                    message=f"Feature '{col}' looks like an identifier and is not excluded.",
                )
            )

    return warnings


def validate_configuration_and_detect_leakage(
    df_train: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    excluded_columns: List[str],
) -> Tuple[List[str], List[DataWarning]]:
    """Validate configuration and detect leakage on training data."""
    feature_columns = validate_configuration(
        df=df_train,
        target_column=target_column,
        task_type=task_type,
        excluded_columns=excluded_columns,
    )
    warnings = detect_training_leakage(
        df_train=df_train,
        target_column=target_column,
        feature_columns=feature_columns,
    )
    return feature_columns, warnings
