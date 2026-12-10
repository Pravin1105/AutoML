import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, log_loss, pairwise_distances, precision_recall_fscore_support, r2_score
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from app.ml.metrics import compute_metrics, get_metric_direction
from app.ml.preprocessing import split_feature_roles, split_feature_types
from app.ml.profiler import (
    DatasetValidationError,
    _compute_bounded_collinearity,
    _count_invalid_values,
    detect_training_leakage,
)
from app.ml.splitter import compute_feature_hashes
from app.schemas.dataset import (
    DataQualityDiagnosis,
    DataQualityIssue,
    DatasetProfile,
    PrimaryMetric,
    TaskType,
)

_MAX_DIAGNOSTIC_ROWS = 5000
_IMAGE_PATH_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def _detect_unsupported_image_columns(X_train: pd.DataFrame, cat_cols: List[str]) -> int:
    """Count categorical/text columns that look like unparsed pixel arrays or image file paths."""
    n_rows = max(len(X_train), 1)
    detected = 0
    for col in cat_cols:
        nunique = int(X_train[col].nunique(dropna=True))
        if nunique <= 50 or (nunique / n_rows) <= 0.5:
            continue
        samples = [str(v).strip() for v in X_train[col].dropna().head(10).tolist()]
        is_image_like = False
        for s in samples:
            lower = s.lower()
            if lower.endswith(_IMAGE_PATH_EXTS):
                is_image_like = True
                break
            tokens = s.replace(",", " ").split()
            if len(tokens) >= 16:
                try:
                    float(tokens[0])
                    float(tokens[1])
                    float(tokens[-1])
                    is_image_like = True
                    break
                except ValueError:
                    pass
        if is_image_like:
            detected += 1
    return detected


def compute_predictive_signal_diagnostics(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    task_type: TaskType,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Compute sanitized training-only predictive signal, variance, missingness, and association diagnostics."""
    n_rows = len(X_train)
    n_cols = len(X_train.columns)
    num_cols, pure_cat_cols, text_cols = split_feature_roles(X_train)
    cat_cols = pure_cat_cols + text_cols

    # 1. Variance, near-zero-variance, skewness, outliers, and constant features
    constant_features = 0
    low_variance_features = 0
    near_zero_variance_features = 0
    skewed_numeric_features = 0
    outlier_numeric_features = 0
    for col in X_train.columns:
        nunique = int(X_train[col].nunique(dropna=True))
        if nunique <= 1:
            constant_features += 1
            low_variance_features += 1
        elif col in num_cols:
            vals = pd.to_numeric(X_train[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals) == 0 or float(vals.std(ddof=0)) < 1e-8:
                low_variance_features += 1
            else:
                if float(vals.value_counts(normalize=True).iloc[0]) >= 0.99:
                    near_zero_variance_features += 1
                if len(vals) >= 8:
                    skew_val = float(vals.skew())
                    if np.isfinite(skew_val) and abs(skew_val) > 2.0:
                        skewed_numeric_features += 1
                    q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
                    iqr = q3 - q1
                    if iqr > 1e-12:
                        out_ratio = float(((vals < (q1 - 1.5 * iqr)) | (vals > (q3 + 1.5 * iqr))).mean())
                        if out_ratio > 0.05:
                            outlier_numeric_features += 1

    usable_feature_count = max(0, n_cols - constant_features)

    # 2. Missingness
    safe_rows = max(n_rows, 1)
    safe_cols = max(n_cols, 1)
    missing_per_col = [float(X_train[c].isna().sum()) / safe_rows for c in X_train.columns]
    features_with_missing = sum(1 for r in missing_per_col if r > 0.0)
    high_missing_features = sum(1 for r in missing_per_col if r > 0.5)
    overall_missing_ratio = round(float(X_train.isna().sum().sum()) / (safe_rows * safe_cols), 4)
    max_missing_ratio = round(max(missing_per_col, default=0.0), 4)

    # 3. Cardinality & rare-category tail (detect high-cardinality / unparsed string columns or rare bins)
    cat_cardinalities = [int(X_train[c].nunique(dropna=True)) for c in cat_cols]
    max_cardinality = max(cat_cardinalities, default=0)
    high_cardinality_features = sum(1 for card in cat_cardinalities if card > 50)
    high_cardinality_unique_ratio_features = sum(
        1 for card in cat_cardinalities if card > 50 and (card / safe_rows) > 0.5
    )
    rare_category_features = 0
    for col in pure_cat_cols:
        non_null_cat = X_train[col].dropna()
        if len(non_null_cat) >= 10 and non_null_cat.nunique() > 2:
            rare_thresh = max(2, int(0.01 * len(non_null_cat)))
            if (non_null_cat.astype(str).value_counts() < rare_thresh).any():
                rare_category_features += 1
    unsupported_image_columns = _detect_unsupported_image_columns(X_train, cat_cols)

    # 4. Target distribution: class balance (classification) or skew/outlier profile (regression)
    class_balance: Optional[Dict[str, Any]] = None
    target_distribution: Optional[Dict[str, Any]] = None
    if task_type == "classification" and len(y_train) > 0:
        _, counts = np.unique(y_train, return_counts=True)
        min_count = int(counts.min())
        max_count = int(counts.max())
        num_cls = max(int(len(counts)), 1)
        imbalance_ratio = round(max_count / max(min_count, 1), 4)
        min_ratio = round(min_count / len(y_train), 4)
        expected_uniform = 1.0 / num_cls
        is_imbalanced = bool(imbalance_ratio >= 3.0 or min_ratio < (0.5 * expected_uniform))
        class_balance = {
            "num_classes": int(len(counts)),
            "min_class_ratio": min_ratio,
            "max_class_ratio": round(max_count / len(y_train), 4),
            "imbalance_ratio": imbalance_ratio,
            "is_imbalanced": is_imbalanced,
        }
    elif task_type == "regression" and len(y_train) > 0:
        y_arr = np.asarray(y_train, dtype=float)
        y_series = pd.Series(y_arr[np.isfinite(y_arr)])
        if len(y_series) >= 4:
            yq1, yq3 = float(y_series.quantile(0.25)), float(y_series.quantile(0.75))
            yiqr = yq3 - yq1
            y_out_ratio = (
                float(((y_series < (yq1 - 1.5 * yiqr)) | (y_series > (yq3 + 1.5 * yiqr))).mean())
                if yiqr > 1e-12
                else 0.0
            )
            y_skew = float(y_series.skew()) if float(y_series.std(ddof=0)) > 0 else 0.0
            y_skew = y_skew if np.isfinite(y_skew) else 0.0
            target_distribution = {
                "min": round(float(y_series.min()), 4),
                "max": round(float(y_series.max()), 4),
                "mean": round(float(y_series.mean()), 4),
                "std": round(float(y_series.std(ddof=1)) if len(y_series) > 1 else 0.0, 4),
                "median": round(float(y_series.median()), 4),
                "skewness": round(y_skew, 4),
                "iqr_outlier_ratio": round(y_out_ratio, 4),
                "zero_ratio": round(float((y_series == 0).mean()), 4),
                "is_skewed": bool(abs(y_skew) > 1.5),
                "has_heavy_outliers": bool(y_out_ratio > 0.05),
            }

    # 5. Subsample deterministically for fast MI & correlation diagnostics on training data only
    if n_rows > _MAX_DIAGNOSTIC_ROWS:
        rng = np.random.RandomState(random_seed)
        sample_idx = rng.choice(n_rows, size=_MAX_DIAGNOSTIC_ROWS, replace=False)
        X_sample = X_train.iloc[sample_idx].copy()
        y_sample = y_train[sample_idx]
    else:
        X_sample = X_train.copy()
        y_sample = y_train

    # Numeric feature-target Pearson correlations
    abs_corrs: List[float] = []
    if task_type == "regression":
        y_num = pd.Series(y_sample, dtype=float)
    else:
        y_num = pd.Series(y_sample, dtype=float)
    for col in num_cols:
        s = pd.to_numeric(X_sample[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() >= 3 and float(s.std(ddof=0)) > 1e-12 and float(y_num.std(ddof=0)) > 1e-12:
            corr = s.fillna(s.median()).corr(y_num)
            if pd.notna(corr) and np.isfinite(corr):
                abs_corrs.append(abs(float(corr)))

    max_abs_corr = round(max(abs_corrs, default=0.0), 4)
    mean_abs_corr = round(float(np.mean(abs_corrs)) if abs_corrs else 0.0, 4)
    high_corr_target_count = sum(1 for c in abs_corrs if c >= 0.98)

    collinearity_raw = _compute_bounded_collinearity(X_sample, num_cols, random_seed=random_seed)
    collinearity_summary = {
        "checked_numeric_columns": collinearity_raw["checked_numeric_columns"],
        "collinear_pair_count": collinearity_raw["collinear_pair_count"],
        "max_abs_feature_correlation": collinearity_raw["max_abs_feature_correlation"],
    }

    # Mutual information across numeric + ordinally encoded categorical features
    mi_scores: List[float] = []
    if usable_feature_count > 0 and len(X_sample) >= 5:
        encoded_parts: List[np.ndarray] = []
        discrete_mask: List[bool] = []

        if num_cols:
            num_df = X_sample[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            # Drop all-NaN numeric columns before imputing
            valid_num_cols = [c for c in num_cols if num_df[c].notna().any()]
            if valid_num_cols:
                num_imp = SimpleImputer(strategy="median").fit_transform(num_df[valid_num_cols])
                encoded_parts.append(num_imp)
                discrete_mask.extend([False] * len(valid_num_cols))

        if cat_cols:
            cat_df = X_sample[cat_cols].astype(object).where(X_sample[cat_cols].notna(), "__MISSING__")
            cat_enc = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ).fit_transform(cat_df.astype(str))
            encoded_parts.append(cat_enc)
            discrete_mask.extend([True] * len(cat_cols))

        if encoded_parts:
            X_enc = np.hstack(encoded_parts)
            try:
                if task_type == "classification":
                    raw_mi = mutual_info_classif(
                        X_enc,
                        y_sample,
                        discrete_features=discrete_mask,
                        random_state=random_seed,
                    )
                else:
                    raw_mi = mutual_info_regression(
                        X_enc,
                        y_sample,
                        discrete_features=discrete_mask,
                        random_state=random_seed,
                    )
                mi_scores = [float(v) for v in raw_mi if np.isfinite(v)]
            except Exception:
                mi_scores = []

    max_mi = round(max(mi_scores, default=0.0), 4)
    mean_mi = round(float(np.mean(mi_scores)) if mi_scores else 0.0, 4)
    nonzero_mi_features = sum(1 for v in mi_scores if v > 0.01)

    n_eff = max(int(len(X_sample)), 10)
    corr_noise_floor = min(0.25, max(0.08, 1.8 / math.sqrt(n_eff)))
    mi_noise_floor = min(0.14, max(0.03, 0.85 / math.sqrt(n_eff)))

    if max_mi >= max(0.14, 1.4 * mi_noise_floor) or max_abs_corr >= max(0.24, 1.4 * corr_noise_floor):
        signal_strength = "strong"
    elif max_mi >= mi_noise_floor or max_abs_corr >= corr_noise_floor:
        signal_strength = "moderate"
    else:
        signal_strength = "weak"

    warnings: List[str] = []
    if signal_strength == "weak":
        warnings.append("weak_predictive_signal")
    if high_cardinality_unique_ratio_features > 0:
        warnings.append("high_cardinality_unparsed_features")
    if unsupported_image_columns > 0:
        warnings.append("unsupported_image_representation")
    if constant_features > 0:
        warnings.append("constant_features_detected")
    if near_zero_variance_features > 0:
        warnings.append("near_zero_variance_features_detected")
    if high_missing_features > 0:
        warnings.append("high_missingness_detected")
    if class_balance and class_balance["is_imbalanced"]:
        warnings.append("class_imbalance_detected")
    if target_distribution and target_distribution["is_skewed"]:
        warnings.append("skewed_regression_target")
    if target_distribution and target_distribution["has_heavy_outliers"]:
        warnings.append("heavy_outlier_target")
    if collinearity_summary["collinear_pair_count"] > 0:
        warnings.append("high_feature_collinearity")
    if high_corr_target_count > 0:
        warnings.append("potential_target_leakage_signal")
    if skewed_numeric_features > 0:
        warnings.append("skewed_numeric_features")
    if outlier_numeric_features > 0:
        warnings.append("numeric_outliers_detected")
    if len(text_cols) > 0:
        warnings.append("free_text_features_detected")

    eda_diagnosis: List[Dict[str, Any]] = []
    if unsupported_image_columns > 0:
        eda_diagnosis.append({
            "issue": "unsupported_image_representation",
            "severity": "high",
            "evidence": f"{unsupported_image_columns} serialized image column(s)",
            "strategy": "Use proper modality image extraction rather than raw string encoding.",
            "recommended_actions": ["stop_or_exclude_raw_strings"],
        })
    if high_corr_target_count > 0:
        eda_diagnosis.append({
            "issue": "potential_target_leakage_signal",
            "severity": "high",
            "evidence": f"{high_corr_target_count} numeric feature(s) correlate >= 0.98 with training target",
            "strategy": "Inspect/exclude leaking post-outcome features before trusting high validation scores.",
            "recommended_actions": ["audit_generalization_gap", "verify_feature_exclusions"],
        })
    if features_with_missing > 0:
        eda_diagnosis.append({
            "issue": "missingness_present",
            "severity": "high" if high_missing_features > 0 else "medium",
            "evidence": f"{features_with_missing}/{n_cols} features have missing entries (max={max_missing_ratio:.2f})",
            "strategy": "Evaluate fold-local imputation + missingness indicators vs. median/mean baseline.",
            "recommended_actions": ["add_missing_indicators", "numeric_impute"],
        })
    if class_balance and class_balance["is_imbalanced"]:
        eda_diagnosis.append({
            "issue": "class_imbalance",
            "severity": "medium",
            "evidence": f"imbalance_ratio={class_balance['imbalance_ratio']}, min_ratio={class_balance['min_class_ratio']}",
            "strategy": "Address minority skew via class_weight='balanced' and training-only resampling.",
            "recommended_actions": ["class_weight_balanced", "train_fold_resampling"],
        })
    if skewed_numeric_features > 0 or outlier_numeric_features > 0:
        eda_diagnosis.append({
            "issue": "skew_or_outliers",
            "severity": "medium",
            "evidence": f"skewed={skewed_numeric_features}, outliers={outlier_numeric_features}",
            "strategy": "Test robust scaling, outlier clipping, or monotonic power/log transforms.",
            "recommended_actions": ["outlier_clip", "numeric_transform", "robust_scaler"],
        })
    if collinearity_summary["collinear_pair_count"] > 0:
        eda_diagnosis.append({
            "issue": "high_collinearity",
            "severity": "medium",
            "evidence": f"{collinearity_summary['collinear_pair_count']} collinear pairs (max |r|={collinearity_summary['max_abs_feature_correlation']})",
            "strategy": "Compare variance/collinearity filtering, feature selection, or PCA against raw baseline.",
            "recommended_actions": ["feature_selection", "pca_components"],
        })
    if high_cardinality_features > 0 or rare_category_features > 0:
        eda_diagnosis.append({
            "issue": "categorical_cardinality",
            "severity": "medium",
            "evidence": f"high_card={high_cardinality_features}, rare_cat={rare_category_features}, max_card={max_cardinality}",
            "strategy": "Group rare categories and benchmark ordinal/frequency encoding against one-hot.",
            "recommended_actions": ["categorical_encode", "rare_category_grouping"],
        })

    return {
        "num_rows": n_rows,
        "num_features": n_cols,
        "numeric_feature_count": len(num_cols),
        "categorical_feature_count": len(cat_cols),
        "text_feature_count": len(text_cols),
        "usable_feature_count": usable_feature_count,
        "constant_features": constant_features,
        "low_variance_features": low_variance_features,
        "near_zero_variance_features": near_zero_variance_features,
        "skewed_numeric_features": skewed_numeric_features,
        "outlier_numeric_features": outlier_numeric_features,
        "missingness_summary": {
            "features_with_missing": features_with_missing,
            "high_missing_features": high_missing_features,
            "overall_missing_ratio": overall_missing_ratio,
            "max_feature_missing_ratio": max_missing_ratio,
        },
        "cardinality_summary": {
            "max_categorical_cardinality": max_cardinality,
            "high_cardinality_features": high_cardinality_features,
            "high_cardinality_unique_ratio_features": high_cardinality_unique_ratio_features,
            "rare_category_features": rare_category_features,
            "unsupported_image_columns": unsupported_image_columns,
        },
        "class_balance": class_balance,
        "target_distribution": target_distribution,
        "collinearity_summary": collinearity_summary,
        "leakage_summary": {
            "potential_leakage_features": high_corr_target_count,
        },
        "mutual_information": {
            "max_mutual_info": max_mi,
            "mean_mutual_info": mean_mi,
            "nonzero_mi_features": nonzero_mi_features,
        },
        "feature_target_associations": {
            "max_abs_correlation": max_abs_corr,
            "mean_abs_correlation": mean_abs_corr,
        },
        "signal_strength": signal_strength,
        "warnings": warnings,
        "eda_diagnosis": eda_diagnosis,
    }


def validate_feature_and_target_readiness(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    task_type: TaskType,
    diagnostics: Dict[str, Any],
) -> None:
    """Validate that training features and target are viable before running models."""
    if X_train.shape[1] < 1 or diagnostics.get("usable_feature_count", 0) < 1:
        raise DatasetValidationError(
            "No usable non-constant features remain in the training split after feature selection."
        )
    if len(y_train) < 2:
        raise DatasetValidationError("Training split has insufficient target samples.")
    if task_type == "classification":
        if len(np.unique(y_train)) < 2:
            raise DatasetValidationError("Training target has fewer than 2 classes.")
    else:
        if float(np.std(y_train)) <= 0.0:
            raise DatasetValidationError("Regression training target has zero variance.")


def compute_baseline_improvement(
    candidate_score: float,
    baseline_score: float,
    primary_metric: PrimaryMetric,
) -> float:
    """Return signed improvement over the baseline (positive means better than baseline)."""
    direction = get_metric_direction(primary_metric)
    if direction == "maximize":
        return round(float(candidate_score) - float(baseline_score), 6)
    return round(float(baseline_score) - float(candidate_score), 6)


def prioritize_data_issues(
    signal_diagnostics: Optional[Dict[str, Any]],
    diagnosis_payload: Optional[Dict[str, Any]] = None,
    modality: str = "tabular",
) -> List[Dict[str, Any]]:
    """Rank dataset diagnosis issues by severity and map each to compatible registry operations."""
    from app.ml.capability_registry import default_capability_registry

    sev_rank = {"high": 3.0, "medium": 2.0, "low": 1.0}
    prioritized: List[Dict[str, Any]] = []
    seen_keys = set()

    if diagnosis_payload and isinstance(diagnosis_payload.get("findings"), list):
        parsed_diag = DataQualityDiagnosis.model_validate(diagnosis_payload)
        recs = default_capability_registry.recommend_for_diagnosis(parsed_diag, modality=modality)
        rec_by_issue = {r["issue"]: r.get("candidate_operations", []) for r in recs}
        for idx, f in enumerate(parsed_diag.findings):
            key = f.issue
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cand_ops = list(rec_by_issue.get(key, []))
            if not cand_ops:
                cand_ops = [
                    c.name
                    for c in default_capability_registry.list_capabilities(modality=modality)
                    if key in c.applicable_issues
                ][:6]
            ev_str = (
                ", ".join(f"{k}={v}" for k, v in f.evidence.items())
                if isinstance(f.evidence, dict)
                else str(f.evidence)
            )
            prioritized.append(
                {
                    "issue_id": f"issue_{idx}_{key}",
                    "issue": key,
                    "severity": f.severity,
                    "priority_score": round(sev_rank.get(f.severity, 1.0) + 0.05 * len(f.affected), 3),
                    "evidence": ev_str,
                    "affected_features": list(f.affected[:15]),
                    "candidate_operations": cand_ops[:8],
                    "status": "unresolved",
                }
            )

    sig = signal_diagnostics or {}
    fallback_checks = [
        ((sig.get("missingness_summary") or {}).get("features_with_missing", 0) > 0, "missing_values", "medium", "Training features contain missing values.", ["mean_impute", "median_impute", "missing_indicator"]),
        (bool((sig.get("class_balance") or {}).get("is_imbalanced")), "class_imbalance", "high", f"Imbalance ratio={(sig.get('class_balance') or {}).get('imbalance_ratio')}.", ["class_weight", "smote", "smotenc", "random_oversample"]),
        (int(sig.get("skewed_numeric_features", 0) or 0) > 0, "skewed_distributions", "medium", f"{sig.get('skewed_numeric_features')} skewed numeric feature(s) detected.", ["yeo_johnson_transform", "log1p_transform", "robust_scale"]),
        (int(sig.get("outlier_numeric_features", 0) or 0) > 0, "outliers_detected", "medium", f"{sig.get('outlier_numeric_features')} numeric feature(s) contain outliers.", ["robust_scale", "outlier_clip_winsorize", "outlier_detect_flag"]),
        (int((sig.get("collinearity_summary") or {}).get("high_collinear_pairs", 0) or 0) > 0, "high_collinearity", "low", "High feature collinearity detected in training split.", ["correlation_filter", "pca_reduce"]),
    ]
    for active, issue_key, sev, ev, ops in fallback_checks:
        if active and issue_key not in seen_keys:
            seen_keys.add(issue_key)
            prioritized.append(
                {
                    "issue_id": f"issue_{len(prioritized)}_{issue_key}",
                    "issue": issue_key,
                    "severity": sev,
                    "priority_score": sev_rank.get(sev, 1.0),
                    "evidence": ev,
                    "affected_features": [],
                    "candidate_operations": ops,
                    "status": "unresolved",
                }
            )

    prioritized.sort(key=lambda item: (-float(item["priority_score"]), str(item["issue"])))
    return prioritized


def diagnose_experiment_state(
    candidates: List[Dict[str, Any]],
    signal_diagnostics: Optional[Dict[str, Any]],
    primary_metric: PrimaryMetric,
    min_baseline_improvement: float = 0.005,
    raw_baseline_candidate: Optional[Dict[str, Any]] = None,
    rejected_operations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Diagnose underfitting, overfitting, class imbalance, representation gaps, and corrective hypotheses."""
    issues: List[str] = []
    recommendations: List[str] = []
    diagnostic_hypotheses: List[str] = []

    baseline = next((c for c in candidates if c.get("is_baseline")), None)
    non_baseline = [c for c in candidates if not c.get("is_baseline")]
    best_non_baseline = None
    best_improvement = 0.0

    direction = get_metric_direction(primary_metric)
    if baseline is not None and non_baseline:
        best_non_baseline = (
            max(non_baseline, key=lambda c: c["primary_val_score"])
            if direction == "maximize"
            else min(non_baseline, key=lambda c: c["primary_val_score"])
        )
        best_improvement = compute_baseline_improvement(
            best_non_baseline["primary_val_score"],
            baseline["primary_val_score"],
            primary_metric,
        )

    sig = signal_diagnostics or {}
    if sig.get("signal_strength") == "weak" or (non_baseline and best_improvement < min_baseline_improvement):
        if sig.get("signal_strength") == "weak":
            issues.append("weak_predictive_signal")
            diagnostic_hypotheses.append("weak_predictive_information")
            recommendations.append(
                "Training features show weak statistical association with the target (low mutual information/correlation). "
                "Explore engineered interactions/ratios or verify the target column."
            )
        if non_baseline and best_improvement < min_baseline_improvement:
            issues.append("underfitting_or_no_baseline_gain")
            diagnostic_hypotheses.append("underfitting")
            recommendations.append(
                f"Evaluated pipelines did not beat the naive baseline by the required gate ({min_baseline_improvement}). "
                "Revise feature representation or cleaning strategy before adding model complexity."
            )

    card = sig.get("cardinality_summary") or {}
    if card.get("unsupported_image_columns", 0) > 0:
        issues.append("unsupported_image_representation")
        diagnostic_hypotheses.append("poor_feature_representation")
        recommendations.append(
            "Detected unparsed image pixel strings or image file paths in a CSV column."
        )
    if card.get("high_cardinality_unique_ratio_features", 0) > 0:
        issues.append("high_cardinality_unparsed_features")
        diagnostic_hypotheses.append("poor_feature_representation")
        recommendations.append(
            "High-cardinality columns detected; consider frequency_encode, rare_category_group, or dropping identifier-like metadata."
        )

    miss = sig.get("missingness_summary") or {}
    if miss.get("high_missing_features", 0) > 0:
        issues.append("high_missingness")
        diagnostic_hypotheses.append("poor_feature_representation")
        recommendations.append(
            "Features with high missingness detected; evaluate missing_indicator + median/KNN imputation."
        )

    contra = sig.get("contradictory_samples") or {}
    if int(contra.get("contradictory_groups", 0) or 0) > 0:
        issues.append("label_contradictions")
        diagnostic_hypotheses.append("label_inconsistency")
        recommendations.append(
            f"Contradictory feature profiles with differing training labels detected ({contra.get('contradictory_groups')} groups)."
        )

    leak = sig.get("leakage_summary") or {}
    if leak.get("flagged_columns"):
        issues.append("potential_data_leakage_risk")
        diagnostic_hypotheses.append("potential_data_leakage")
        recommendations.append(
            f"Training features show near-deterministic correlation/association with target: {leak.get('flagged_columns')}."
        )

    cb = sig.get("class_balance") or {}
    if cb.get("is_imbalanced"):
        issues.append("class_imbalance")
        diagnostic_hypotheses.append("class_imbalance")
        recommendations.append(
            f"Target classes are imbalanced (imbalance ratio {cb.get('imbalance_ratio')}). "
            "Evaluate class_weight='balanced', SMOTENC/SMOTE, or controlled minority augmentation."
        )

    suggested_levers: List[Dict[str, Any]] = []
    if cb.get("is_imbalanced"):
        suggested_levers.append({"lever": "class_weight", "value": "balanced", "operation": "class_weight", "reason": "class_imbalance"})
        suggested_levers.append({"lever": "augmentation", "value": "minority_jitter", "operation": "smote", "reason": "class_imbalance"})
    if sig.get("skewed_numeric_features", 0) > 0:
        suggested_levers.append({"lever": "numeric_transform", "value": "yeo_johnson", "operation": "yeo_johnson_transform", "reason": "skewed_numeric_features"})
    if sig.get("outlier_numeric_features", 0) > 0:
        suggested_levers.append({"lever": "outlier_clip", "value": "iqr", "operation": "outlier_clip_winsorize", "reason": "numeric_outliers_detected"})
    if sig.get("text_feature_count", 0) > 0:
        suggested_levers.append({"lever": "text_encode", "value": "tfidf", "operation": "onehot_encode", "reason": "free_text_features_detected"})

    error_regime = "balanced"
    focus_cands: List[Dict[str, Any]] = []
    if best_non_baseline is not None:
        focus_cands.append(best_non_baseline)
    if non_baseline and non_baseline[-1] is not best_non_baseline:
        focus_cands.append(non_baseline[-1])

    latest_cand = non_baseline[-1] if non_baseline else None
    if latest_cand is not None and raw_baseline_candidate is not None:
        delta_raw = compute_baseline_improvement(
            float(latest_cand["primary_val_score"]),
            float(raw_baseline_candidate["primary_val_score"]),
            primary_metric,
        )
        steps_used = [
            str(s.get("operation"))
            for s in ((latest_cand.get("pipeline_spec") or {}).get("steps") or [])
        ]
        prep_used = latest_cand.get("preprocessing") or {}
        if delta_raw < -0.005:
            if any(op in ("pca_reduce", "truncated_svd", "select_kbest", "rfe_select") for op in steps_used) or prep_used.get("pca_components") is not None or prep_used.get("feature_selection") not in (None, "none"):
                diagnostic_hypotheses.append("excessive_dimensionality_reduction")
                recommendations.append("Dimensionality reduction degraded validation performance vs raw features; restore full features or loosen thresholds.")
            elif any(op in ("smote", "smotenc", "borderline_smote", "adasyn", "tabular_noise_injection", "image_spatial_augment", "image_rotate") for op in steps_used) or prep_used.get("augmentation") not in (None, "none"):
                diagnostic_hypotheses.append("ineffective_augmentation")
                recommendations.append("Training augmentation/resampling degraded validation score; reduce intensity/ratio or revert augmentation.")
            else:
                diagnostic_hypotheses.append("inappropriate_transformation")
                recommendations.append("Latest preprocessing transform degraded validation performance vs raw features; roll back and isolate transforms.")

    for c in focus_cands:
        cv_mean = float(c.get("cv_mean_score", 0.0))
        val_score = float(c.get("primary_val_score", 0.0))
        cv_std = float(c.get("cv_std_score", 0.0))
        err = c.get("error_analysis") or {}
        tv_gap = float(err.get("train_val_gap", 0.0) or 0.0)
        if abs(cv_mean - val_score) > 0.08 or cv_std > 0.08 or tv_gap > 0.12:
            if "overfitting_or_high_variance" not in issues:
                issues.append("overfitting_or_high_variance")
                if tv_gap > 0.12:
                    diagnostic_hypotheses.append("overfitting")
                if abs(cv_mean - val_score) > 0.08:
                    diagnostic_hypotheses.append("distribution_mismatch")
                error_regime = "high_variance"
                recommendations.append(
                    "Large train-to-validation or CV-to-validation gap detected; check noisy features, scaling/feature selection, or leakage."
                )
                suggested_levers.append({"lever": "tune_preprocessing", "value": True, "operation": "select_kbest", "reason": "overfitting_or_high_variance"})
        if float(err.get("missing_error_gap", 0.0)) >= 0.15 and "missingness_slice_gap" not in issues:
            issues.append("missingness_slice_gap")
            error_regime = "slice_missingness_gap"
            recommendations.append(
                "Validation errors concentrate in rows with missing values; enable add_missing_indicators=true / missing_indicator and compare imputation."
            )
            suggested_levers.append({"lever": "add_missing_indicators", "value": True, "operation": "missing_indicator", "reason": "missingness_slice_gap"})
        if float(err.get("outlier_error_gap", 0.0)) >= 0.15 and "outlier_slice_gap" not in issues:
            issues.append("outlier_slice_gap")
            error_regime = "slice_outlier_gap"
            recommendations.append(
                "Validation errors concentrate in extreme feature rows; enable outlier_clip='iqr' / outlier_clip_winsorize and scaler='robust'."
            )
            suggested_levers.append({"lever": "outlier_clip", "value": "iqr", "operation": "outlier_clip_winsorize", "reason": "outlier_slice_gap"})
        if float(err.get("high_target_error_ratio", 0.0)) >= 2.5 and "scale_heteroscedasticity" not in issues:
            issues.append("scale_heteroscedasticity")
            diagnostic_hypotheses.append("poor_feature_representation")
            error_regime = "heavy_tail_scale"
            recommendations.append(
                "Validation residuals spike on high-magnitude targets; test numeric_transform='log1p_abs' or 'yeo_johnson'."
            )
            suggested_levers.append({"lever": "numeric_transform", "value": "log1p_abs", "operation": "log1p_transform", "reason": "scale_heteroscedasticity"})
        if float(err.get("overconfident_error_rate", 0.0)) > 0.25 and "overconfident_errors" not in issues:
            issues.append("overconfident_errors")
            recommendations.append(
                "High rate of overconfident misclassifications detected; review scaling, calibration, or feature selection."
            )
            suggested_levers.append({"lever": "tune_candidate", "value": "svm", "operation": "variance_threshold", "reason": "overconfident_errors"})
        if float(err.get("recall_gap", 0.0)) > 0.20 and "minority_class_recall_gap" not in issues:
            issues.append("minority_class_recall_gap")
            if "class_imbalance" not in diagnostic_hypotheses:
                diagnostic_hypotheses.append("class_imbalance")
            if error_regime == "balanced":
                error_regime = "minority_recall_gap"
            recommendations.append(
                "Substantial recall gap across classes; investigate class_weight='balanced', SMOTENC/SMOTE, or controlled minority augmentation."
            )
            suggested_levers.append({"lever": "class_weight", "value": "balanced", "operation": "class_weight", "reason": "minority_class_recall_gap"})
            suggested_levers.append({"lever": "augmentation", "value": "minority_jitter", "operation": "tabular_minority_synthetic", "reason": "minority_class_recall_gap"})
        if float(err.get("outlier_error_ratio", 0.0)) > 0.03 and "heavy_tail_residuals" not in issues:
            issues.append("heavy_tail_residuals")
            if error_regime == "balanced":
                error_regime = "heavy_tail_scale"
            recommendations.append(
                "Heavy-tailed regression residuals detected; try outlier_clip='iqr', scaler='robust', or numeric_transform='yeo_johnson'."
            )
            suggested_levers.append({"lever": "outlier_clip", "value": "iqr", "operation": "robust_scale", "reason": "heavy_tail_residuals"})

    if "underfitting_or_no_baseline_gain" in issues and error_regime == "balanced":
        error_regime = "high_bias"

    rejected_ops = {str(r.get("operation")) for r in (rejected_operations or []) if r.get("operation")}
    corrective_suggestions = [
        item for item in suggested_levers if str(item.get("operation", "")) not in rejected_ops
    ]
    dedup_hyp = list(dict.fromkeys(diagnostic_hypotheses))

    return {
        "issues": issues,
        "summary_hypotheses": dedup_hyp,
        "error_regime": error_regime,
        "recommendations": recommendations,
        "suggested_levers": suggested_levers,
        "corrective_suggestions": corrective_suggestions,
        "best_improvement_over_baseline": round(best_improvement, 6),
        "meets_baseline_gate": bool(non_baseline and best_improvement >= min_baseline_improvement),
    }


def _compute_feature_slice_error_gaps(
    X_val: pd.DataFrame,
    sample_errors: np.ndarray,
) -> Dict[str, float]:
    """Measure missingness and numeric-outlier error concentration strictly on validation slices."""
    gaps: Dict[str, float] = {}
    if len(X_val) != len(sample_errors) or len(X_val) < 10:
        return gaps

    row_has_missing = X_val.isna().any(axis=1).to_numpy()
    if int(row_has_missing.sum()) >= 3 and int((~row_has_missing).sum()) >= 3:
        miss_err = float(np.mean(sample_errors[row_has_missing]))
        comp_err = float(np.mean(sample_errors[~row_has_missing]))
        scale = max(comp_err, 0.05)
        rel_gap = (miss_err - comp_err) / scale if np.max(sample_errors) > 1.0 else (miss_err - comp_err)
        gaps["missing_row_error_ratio"] = round(float(row_has_missing.mean()), 4)
        gaps["missing_error_gap"] = round(max(0.0, float(rel_gap)), 4)

    num_cols, _, _ = split_feature_roles(X_val)
    if num_cols:
        checked = num_cols[:40]
        num_df = X_val[checked].apply(pd.to_numeric, errors="coerce")
        med = num_df.median()
        mad = (num_df - med).abs().median()
        robust_scale = (1.4826 * mad).replace(0.0, np.nan)
        q1 = num_df.quantile(0.25)
        q3 = num_df.quantile(0.75)
        iqr = (q3 - q1).replace(0.0, np.nan)
        mad_outliers = (num_df - med).abs() > (4.5 * robust_scale)
        iqr_outliers = (num_df < (q1 - 2.0 * iqr)) | (num_df > (q3 + 2.0 * iqr))
        extreme_mask = (mad_outliers | iqr_outliers).any(axis=1).to_numpy()
        if int(extreme_mask.sum()) >= 3 and int((~extreme_mask).sum()) >= 3:
            out_err = float(np.mean(sample_errors[extreme_mask]))
            in_err = float(np.mean(sample_errors[~extreme_mask]))
            scale = max(in_err, 0.05)
            rel_out_gap = (out_err - in_err) / scale if np.max(sample_errors) > 1.0 else (out_err - in_err)
            gaps["outlier_row_error_ratio"] = round(float(extreme_mask.mean()), 4)
            gaps["outlier_error_gap"] = round(max(0.0, float(rel_out_gap)), 4)
    return gaps


def compute_validation_error_analysis(
    y_val: np.ndarray,
    y_pred: np.ndarray,
    task_type: TaskType,
    y_proba: Optional[np.ndarray] = None,
    X_val: Optional[pd.DataFrame] = None,
    train_metrics: Optional[Dict[str, Optional[float]]] = None,
    val_metrics: Optional[Dict[str, Optional[float]]] = None,
    primary_metric: Optional[PrimaryMetric] = None,
) -> Dict[str, Any]:
    """Compute rich sanitized validation error, confusion/residual, slice, and train-val gap analysis."""
    if len(y_val) == 0:
        return {}

    gap_info: Dict[str, Any] = {}
    if train_metrics and val_metrics and primary_metric:
        tr_v = train_metrics.get(primary_metric)
        va_v = val_metrics.get(primary_metric)
        if tr_v is not None and va_v is not None:
            gap_info["train_primary_score"] = round(float(tr_v), 6)
            gap_info["val_primary_score"] = round(float(va_v), 6)
            gap_info["train_val_gap"] = round(
                compute_baseline_improvement(float(tr_v), float(va_v), primary_metric), 6
            )

    if task_type == "classification":
        wrong_mask = (y_val != y_pred).astype(float)
        error_rate = round(float(np.mean(wrong_mask)), 4)
        classes = np.unique(np.concatenate([y_val, y_pred]))
        prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            y_val, y_pred, labels=classes, zero_division=0
        )
        per_class_metrics: Dict[str, Dict[str, Any]] = {}
        error_shares: List[float] = []
        total_wrong = max(int(wrong_mask.sum()), 1)
        minority_cls = None
        minority_support = None
        for idx, cls in enumerate(classes):
            cls_key = str(cls)
            sup = int(sup_arr[idx])
            per_class_metrics[cls_key] = {
                "precision": round(float(prec_arr[idx]), 4),
                "recall": round(float(rec_arr[idx]), 4),
                "f1": round(float(f1_arr[idx]), 4),
                "support": sup,
            }
            mask = y_val == cls
            if mask.any():
                error_shares.append(float(wrong_mask[mask].sum()) / total_wrong)
                if minority_support is None or sup < minority_support:
                    minority_support = sup
                    minority_cls = cls_key

        true_recalls = [per_class_metrics[str(c)]["recall"] for c in np.unique(y_val)]
        worst_recall = round(min(true_recalls, default=0.0), 4)
        mean_recall = round(float(np.mean(true_recalls)) if true_recalls else 0.0, 4)
        cm = confusion_matrix(y_val, y_pred, labels=classes)
        true_dist = {str(c): int(np.sum(y_val == c)) for c in classes}
        pred_dist = {str(c): int(np.sum(y_pred == c)) for c in classes}

        analysis: Dict[str, Any] = {
            **gap_info,
            "error_rate": error_rate,
            "worst_class_recall": worst_recall,
            "mean_class_recall": mean_recall,
            "recall_gap": round(max(0.0, mean_recall - worst_recall), 4),
            "worst_class_error_share": round(max(error_shares, default=0.0), 4),
            "macro_f1": round(float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "per_class_metrics": per_class_metrics,
            "confusion_matrix": {"labels": [str(c) for c in classes], "matrix": cm.tolist()},
            "true_class_distribution": true_dist,
            "predicted_class_distribution": pred_dist,
            "minority_class_recall": per_class_metrics[minority_cls]["recall"] if minority_cls else None,
            "minority_class_f1": per_class_metrics[minority_cls]["f1"] if minority_cls else None,
        }
        if y_proba is not None and len(y_proba) == len(y_val):
            try:
                max_probs = np.max(y_proba, axis=1)
                analysis["mean_confidence"] = round(float(np.mean(max_probs)), 4)
                overconf = float(np.mean((y_val != y_pred) & (max_probs >= 0.8)))
                analysis["overconfident_error_rate"] = round(overconf, 4)
                n_cls = y_proba.shape[1]
                ll = float(log_loss(y_val, y_proba, labels=list(range(n_cls))))
                if np.isfinite(ll):
                    analysis["log_loss"] = round(ll, 4)
            except Exception:
                pass
        if X_val is not None:
            analysis.update(_compute_feature_slice_error_gaps(X_val, wrong_mask))
        return analysis

    residuals = y_val.astype(float) - y_pred.astype(float)
    std = float(np.std(residuals))
    outlier_ratio = round(float(np.mean(np.abs(residuals) > (3.0 * std))) if std > 1e-12 else 0.0, 4)
    abs_err = np.abs(residuals)
    med_abs = max(float(np.median(abs_err)), 1e-6)
    abs_y = np.abs(y_val.astype(float))
    top_q = float(np.percentile(abs_y, 75))
    top_mask = abs_y >= top_q
    high_target_err_ratio = round(float(np.mean(abs_err[top_mask]) / med_abs) if top_mask.any() else 1.0, 4)
    res_skew = float(pd.Series(residuals).skew()) if len(residuals) >= 8 and std > 1e-12 else 0.0
    rmse_val = float(np.sqrt(np.mean(residuals ** 2)))
    r2_val = float(r2_score(y_val, y_pred)) if len(y_val) >= 2 and float(np.std(y_val)) > 1e-12 else 0.0

    # Residual range patterns across low/mid/high target terciles
    range_profile: Dict[str, float] = {}
    if len(y_val) >= 9:
        q33, q67 = np.percentile(y_val.astype(float), [33.3, 66.7])
        low_m = y_val <= q33
        mid_m = (y_val > q33) & (y_val <= q67)
        high_m = y_val > q67
        if low_m.any():
            range_profile["low_target_mae"] = round(float(np.mean(abs_err[low_m])), 4)
        if mid_m.any():
            range_profile["mid_target_mae"] = round(float(np.mean(abs_err[mid_m])), 4)
        if high_m.any():
            range_profile["high_target_mae"] = round(float(np.mean(abs_err[high_m])), 4)

    reg_analysis: Dict[str, Any] = {
        **gap_info,
        "mae": round(float(np.mean(abs_err)), 4),
        "rmse": round(rmse_val, 4),
        "r2": round(r2_val, 4),
        "max_abs_error": round(float(np.max(abs_err)), 4),
        "p90_abs_error": round(float(np.percentile(abs_err, 90)), 4),
        "residual_quantiles": {
            "p10": round(float(np.percentile(residuals, 10)), 4),
            "p50": round(float(np.percentile(residuals, 50)), 4),
            "p90": round(float(np.percentile(residuals, 90)), 4),
            "p99": round(float(np.percentile(abs_err, 99)), 4),
        },
        "residual_range_profile": range_profile,
        "outlier_error_ratio": outlier_ratio,
        "residual_skewness": round(res_skew if np.isfinite(res_skew) else 0.0, 4),
        "high_target_error_ratio": high_target_err_ratio,
    }
    if X_val is not None:
        reg_analysis.update(_compute_feature_slice_error_gaps(X_val, abs_err))
    return reg_analysis


def evaluate_generalization(
    X_refit: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    feature_columns: List[str],
    cv_mean_score: float,
    val_primary_score: float,
    test_metrics: Dict[str, Optional[float]],
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    n_classes: Optional[int],
) -> Dict[str, Any]:
    """Evaluate held-out generalization gaps, exact duplicate overlap, and nearest-neighbor proximity."""
    test_primary = test_metrics.get(primary_metric)
    direction = get_metric_direction(primary_metric)
    cv_to_val_drop = (
        round(float(cv_mean_score) - float(val_primary_score), 6)
        if direction == "maximize"
        else round(float(val_primary_score) - float(cv_mean_score), 6)
    )
    val_to_test_drop: Optional[float] = None
    if test_primary is not None and np.isfinite(test_primary):
        val_to_test_drop = (
            round(float(val_primary_score) - float(test_primary), 6)
            if direction == "maximize"
            else round(float(test_primary) - float(val_primary_score), 6)
        )

    refit_hashes = set(compute_feature_hashes(X_refit, feature_columns).tolist())
    test_hashes = compute_feature_hashes(X_test, feature_columns).tolist()
    overlap_mask = np.array([h in refit_hashes for h in test_hashes], dtype=bool)
    overlap_count = int(overlap_mask.sum())
    overlap_ratio = round(overlap_count / max(len(X_test), 1), 4)

    non_duplicate_test_metrics: Optional[Dict[str, Optional[float]]] = None
    unique_mask = ~overlap_mask
    if overlap_count > 0 and int(unique_mask.sum()) >= 2:
        y_u = y_test[unique_mask]
        yp_u = y_pred[unique_mask]
        yproba_u = y_proba[unique_mask] if y_proba is not None else None
        non_duplicate_test_metrics = compute_metrics(
            y_u,
            yp_u,
            task_type=task_type,
            y_proba=yproba_u,
            n_classes=n_classes,
        )

    nn_median: Optional[float] = None
    near_dup_ratio: Optional[float] = None
    num_cols, _, _ = split_feature_roles(X_refit)
    if num_cols and 1 <= len(X_test) <= 2000:
        ref_sample = X_refit[num_cols].iloc[: min(len(X_refit), 2000)].apply(pd.to_numeric, errors="coerce")
        tst_num = X_test[num_cols].apply(pd.to_numeric, errors="coerce")
        medians = ref_sample.median().fillna(0.0)
        stds = ref_sample.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        ref_z = ((ref_sample.fillna(medians) - medians) / stds).to_numpy(dtype=np.float32)
        tst_z = ((tst_num.fillna(medians) - medians) / stds).to_numpy(dtype=np.float32)
        if np.isfinite(ref_z).all() and np.isfinite(tst_z).all() and ref_z.shape[1] > 0:
            # Normalize by sqrt(n_features) so threshold is scale-invariant across dimensionality
            nn_dists = pairwise_distances(tst_z, ref_z).min(axis=1) / float(np.sqrt(ref_z.shape[1]))
            nn_median = round(float(np.median(nn_dists)), 4)
            near_dup_ratio = round(float((nn_dists < 0.15).mean()), 4)

    return {
        "cv_to_val_drop": cv_to_val_drop,
        "val_to_test_drop": val_to_test_drop,
        "exact_feature_overlap_count": overlap_count,
        "exact_feature_overlap_ratio": overlap_ratio,
        "nearest_neighbor_rms_distance": nn_median,
        "near_duplicate_ratio": near_dup_ratio,
        "non_duplicate_test_metrics": non_duplicate_test_metrics,
    }


def compute_contradictory_samples(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Any]:
    """Detect identical feature profiles mapped to conflicting target labels strictly on training data."""
    if len(X_train) == 0 or len(X_train.columns) == 0:
        return {
            "contradictory_groups": 0,
            "contradictory_rows": 0,
            "contradictory_ratio": 0.0,
            "examples": [],
        }

    feature_cols = list(X_train.columns)
    hashes = compute_feature_hashes(X_train, feature_cols)
    target_vals = y_train.astype(str).to_numpy()
    pair_df = pd.DataFrame({"_hash": hashes, "_target": target_vals})
    grouped = pair_df.groupby("_hash", sort=False)["_target"].agg(["count", "nunique"])
    conflicts = grouped[grouped["nunique"] > 1]

    contradictory_rows = int(conflicts["count"].sum()) if not conflicts.empty else 0
    contradictory_groups = int(len(conflicts))
    examples: List[Dict[str, Any]] = []
    if not conflicts.empty:
        for h_val in conflicts.sort_values("count", ascending=False).head(3).index.tolist():
            sub_targets = pair_df.loc[pair_df["_hash"] == h_val, "_target"]
            examples.append(
                {
                    "row_count": int(len(sub_targets)),
                    "distinct_targets": int(sub_targets.nunique()),
                    "labels": sorted(sub_targets.unique().tolist())[:5],
                }
            )

    return {
        "contradictory_groups": contradictory_groups,
        "contradictory_rows": contradictory_rows,
        "contradictory_ratio": round(contradictory_rows / max(len(X_train), 1), 4),
        "examples": examples,
    }


def compute_image_training_diversity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute class-wise visual feature diversity strictly on training image rows."""
    feature_cols = [
        c for c in X_train.columns if str(c).startswith(("grid_", "hog_", "edge_", "color_"))
    ]
    if not feature_cols:
        feature_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    if len(feature_cols) < 4 or len(X_train) < 4:
        return None

    rng = np.random.RandomState(random_seed)
    X_num = X_train[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    labels = y_train.astype(str).to_numpy()
    unique_classes = sorted(pd.unique(labels).tolist())[:50]

    class_diversity: Dict[str, float] = {}
    class_centroids: List[np.ndarray] = []
    for cls in unique_classes:
        cls_idx = np.where(labels == cls)[0]
        if len(cls_idx) == 0:
            continue
        if len(cls_idx) > 200:
            cls_idx = rng.choice(cls_idx, size=200, replace=False)
        mat = X_num.iloc[cls_idx].to_numpy(dtype=np.float32)
        centroid = np.mean(mat, axis=0)
        class_centroids.append(centroid)
        if len(mat) >= 2:
            rms_disp = float(np.sqrt(np.mean(np.var(mat, axis=0))))
            class_diversity[cls] = round(rms_disp, 4)

    if not class_diversity:
        return None

    low_diversity_classes = [cls for cls, val in class_diversity.items() if val < 0.05]
    centroid_min_dist: Optional[float] = None
    if len(class_centroids) >= 2:
        dists = pairwise_distances(np.vstack(class_centroids))
        np.fill_diagonal(dists, np.inf)
        min_d = float(np.min(dists))
        if np.isfinite(min_d):
            centroid_min_dist = round(min_d / float(np.sqrt(len(feature_cols))), 4)

    divs = list(class_diversity.values())
    return {
        "classes_analyzed": len(class_diversity),
        "mean_intra_class_diversity": round(float(np.mean(divs)), 4),
        "min_intra_class_diversity": round(float(np.min(divs)), 4),
        "low_diversity_classes": low_diversity_classes[:15],
        "min_centroid_rms_separation": centroid_min_dist,
        "class_diversity": class_diversity,
    }


def _collect_training_column_anomalies(
    X_train: pd.DataFrame,
    num_cols: List[str],
    pure_cat_cols: List[str],
    text_cols: List[str],
) -> Dict[str, Any]:
    """Scan training features for missing, invalid, distribution, and cardinality anomalies."""
    n_rows = max(len(X_train), 1)
    missing_cols: List[str] = []
    high_missing_cols: List[str] = []
    invalid_by_col: Dict[str, int] = {}
    constant_cols: List[str] = []
    nzv_cols: List[str] = []
    skewed_cols: List[str] = []
    outlier_cols: List[str] = []
    high_card_cols: List[str] = []
    rare_cat_cols: List[str] = []

    for col in X_train.columns:
        s = X_train[col]
        miss_ratio = float(s.isna().sum()) / n_rows
        if miss_ratio > 0:
            missing_cols.append(col)
        if miss_ratio > 0.5:
            high_missing_cols.append(col)

        role = "numeric" if col in num_cols else ("text" if col in text_cols else "categorical")
        invalid_n, _ = _count_invalid_values(s, role)
        if invalid_n > 0:
            invalid_by_col[col] = invalid_n

        nunique = int(s.nunique(dropna=True))
        if nunique <= 1:
            constant_cols.append(col)
        elif col in num_cols:
            vals = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals) > 0 and float(vals.value_counts(normalize=True).iloc[0]) >= 0.99:
                nzv_cols.append(col)
            if len(vals) >= 8 and float(vals.std(ddof=0)) > 1e-12:
                sk = float(vals.skew())
                if np.isfinite(sk) and abs(sk) > 2.0:
                    skewed_cols.append(col)
                q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
                iqr = q3 - q1
                if iqr > 1e-12 and float(((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).mean()) > 0.05:
                    outlier_cols.append(col)

    for col in pure_cat_cols + text_cols:
        non_null = X_train[col].dropna()
        if non_null.empty:
            continue
        card = int(non_null.nunique())
        if card > 50:
            high_card_cols.append(col)
        if col in pure_cat_cols and len(non_null) >= 10 and card > 2:
            rare_thresh = max(2, int(0.01 * len(non_null)))
            if (non_null.astype(str).value_counts() < rare_thresh).any():
                rare_cat_cols.append(col)

    return {
        "missing_cols": missing_cols,
        "high_missing_cols": high_missing_cols,
        "invalid_by_col": invalid_by_col,
        "total_invalid_values": int(sum(invalid_by_col.values())),
        "constant_cols": constant_cols,
        "nzv_cols": nzv_cols,
        "skewed_cols": skewed_cols,
        "outlier_cols": outlier_cols,
        "high_card_cols": high_card_cols,
        "rare_cat_cols": rare_cat_cols,
    }


def _append_image_diagnosis_findings(
    findings: List[DataQualityIssue],
    image_diagnostics: Dict[str, Any],
) -> None:
    """Append structured Phase 1 findings derived from image EDA and training-only class diversity."""
    integrity = image_diagnostics.get("integrity") or {}
    dims = image_diagnostics.get("dimensions") or {}
    photo = image_diagnostics.get("photometrics") or {}
    bg_fg = image_diagnostics.get("background_foreground") or {}
    sim = image_diagnostics.get("similarity") or {}
    diversity = image_diagnostics.get("training_class_diversity")

    corrupted_n = int(integrity.get("corrupted_image_count") or 0)
    if corrupted_n > 0:
        findings.append(
            DataQualityIssue(
                issue="corrupted_images",
                severity="high",
                evidence={
                    "corrupted_image_count": corrupted_n,
                    "corrupted_image_ratio": integrity.get("corrupted_image_ratio"),
                },
                affected=list(integrity.get("corrupted_examples") or [])[:10],
                impact="Unreadable or truncated image files cannot be decoded cleanly during training or inference.",
                recommended_strategies=[
                    "Exclude or repair unreadable archive files before model training.",
                    "Log rejected filenames for dataset curation.",
                ],
            )
        )

    blurry_n = int(photo.get("blurry_image_count") or 0)
    low_c_n = int(photo.get("low_contrast_image_count") or 0)
    dark_n = int(photo.get("dark_image_count") or 0)
    bright_n = int(photo.get("overexposed_image_count") or 0)
    if dims.get("variable_dimensions") or blurry_n > 0 or low_c_n > 0 or dark_n > 0 or bright_n > 0:
        findings.append(
            DataQualityIssue(
                issue="image_geometry_and_photometrics",
                severity="high" if (blurry_n > 0 or low_c_n > 0) else "medium",
                evidence={
                    "unique_dimensions_count": dims.get("unique_dimensions_count"),
                    "variable_aspect_ratios": dims.get("variable_aspect_ratios"),
                    "blurry_image_count": blurry_n,
                    "low_contrast_image_count": low_c_n,
                    "dark_image_count": dark_n,
                    "overexposed_image_count": bright_n,
                },
                affected=["image_archive"],
                impact="Inconsistent dimensions, blur, or lighting skew can degrade spatial and edge features.",
                recommended_strategies=[
                    "Apply aspect-ratio-preserving canonical resizing during preprocessing.",
                    "Normalize contrast/brightness and test photometric data augmentation on training folds.",
                ],
            )
        )

    if bg_fg.get("mixed_polarity_detected") or int(bg_fg.get("tiny_foreground_count") or 0) > 0 or int(bg_fg.get("border_noise_count") or 0) > 0:
        findings.append(
            DataQualityIssue(
                issue="image_foreground_background_mismatch",
                severity="high" if bg_fg.get("mixed_polarity_detected") else "medium",
                evidence={
                    "light_background_ratio": bg_fg.get("light_background_ratio"),
                    "mixed_polarity_detected": bg_fg.get("mixed_polarity_detected"),
                    "fg_area_ratio_mean": bg_fg.get("fg_area_ratio_mean"),
                    "tiny_foreground_count": bg_fg.get("tiny_foreground_count"),
                    "border_noise_count": bg_fg.get("border_noise_count"),
                },
                affected=["image_foreground_crop", "background_polarity"],
                impact="Mixed light/dark backgrounds and off-scale foregrounds cause severe domain shift and poor canvas alignment.",
                recommended_strategies=[
                    "Standardize foreground-background polarity relative to border statistics.",
                    "Tightly crop foreground bounding boxes and suppress border artifacts identically across train and serving.",
                ],
            )
        )

    exact_img_dups = int(sim.get("exact_duplicate_image_files") or 0)
    near_dups = int(sim.get("near_duplicate_grid_pairs_sampled") or 0)
    low_div_classes = list((diversity or {}).get("low_diversity_classes") or [])
    if exact_img_dups > 0 or near_dups > 0 or low_div_classes:
        findings.append(
            DataQualityIssue(
                issue="image_similarity_or_low_diversity",
                severity="high" if exact_img_dups > 0 else "medium",
                evidence={
                    "exact_duplicate_image_files": exact_img_dups,
                    "near_duplicate_grid_pairs_sampled": near_dups,
                    "mean_sampled_cosine_similarity": sim.get("mean_sampled_cosine_similarity"),
                    "min_intra_class_diversity": (diversity or {}).get("min_intra_class_diversity"),
                },
                affected=low_div_classes if low_div_classes else ["image_similarity"],
                impact="Repeated or near-identical images inflate split accuracy and cause overfitting to narrow visual templates.",
                recommended_strategies=[
                    "Enforce duplicate_aware or group_aware splitting so identical images stay in a single partition.",
                    "Apply diverse training-only spatial/photometric augmentations for low-diversity classes.",
                ],
            )
        )


def build_structured_data_diagnosis(
    df: pd.DataFrame,
    train_indices: Sequence[int],
    target_column: str,
    feature_columns: List[str],
    task_type: TaskType,
    profile: Optional[DatasetProfile] = None,
    group_column: Optional[str] = None,
    time_column: Optional[str] = None,
    split_column: Optional[str] = None,
    split_strategy: Optional[str] = None,
    dataset_id: Optional[str] = None,
    configuration_id: Optional[str] = None,
    random_seed: int = 42,
) -> DataQualityDiagnosis:
    """Construct structured Phase 1 diagnosis strictly isolating target-dependent checks to training rows."""
    train_idx = [int(i) for i in train_indices]
    df_train = df.iloc[train_idx].copy().reset_index(drop=True)
    X_train = df_train[feature_columns]
    y_series = df_train[target_column]

    if task_type == "classification":
        le = LabelEncoder()
        y_train = le.fit_transform(y_series.astype(str))
        raw_counts = y_series.astype(str).value_counts()
        class_counts = {str(k): int(v) for k, v in raw_counts.items()}
    else:
        y_train = pd.to_numeric(y_series, errors="coerce").to_numpy(dtype=float)
        class_counts = {}

    signal_diag = compute_predictive_signal_diagnostics(
        X_train,
        y_train,
        task_type=task_type,
        random_seed=random_seed,
    )
    leakage_warnings = detect_training_leakage(df_train, target_column, feature_columns)
    contradictory = compute_contradictory_samples(X_train, y_series)

    num_cols, pure_cat_cols, text_cols = split_feature_roles(X_train)
    anomalies = _collect_training_column_anomalies(X_train, num_cols, pure_cat_cols, text_cols)

    # Exact duplicate count inside training partition
    exact_row_dups = int(df_train.duplicated().sum()) if len(df_train) > 0 else 0
    feat_hashes = compute_feature_hashes(X_train, feature_columns) if feature_columns else np.array([], dtype=object)
    dup_feature_rows = int(len(feat_hashes) - len(pd.unique(feat_hashes))) if len(feat_hashes) > 0 else 0

    collinearity = _compute_bounded_collinearity(X_train, num_cols, random_seed=random_seed)

    # Target summaries (training-only)
    class_distribution: Optional[Dict[str, Any]] = None
    if task_type == "classification" and signal_diag.get("class_balance"):
        class_distribution = {
            **signal_diag["class_balance"],
            "class_counts": class_counts,
        }
    target_distribution = signal_diag.get("target_distribution")

    # Target-free schema/metadata & image EDA context from profile (if supplied)
    eda_rep = dict(profile.eda_report) if profile is not None else {}
    meta_cols = dict(eda_rep.get("metadata_columns") or {})
    active_set = set(feature_columns)
    unexcluded_ids = [c for c in meta_cols.get("identifier_columns", []) if c in active_set]
    unexcluded_temporal = [c for c in meta_cols.get("temporal_columns", []) if c in active_set and c != time_column]
    unexcluded_splits = [c for c in meta_cols.get("split_marker_columns", []) if c in active_set]

    modality = profile.modality if profile is not None else "tabular"
    image_diagnostics: Optional[Dict[str, Any]] = None
    raw_img_eda = eda_rep.get("image_analysis") or (
        profile.modality_config.get("image_eda") if profile is not None else None
    )
    if isinstance(raw_img_eda, dict):
        image_diagnostics = dict(raw_img_eda)
        if task_type == "classification":
            img_div = compute_image_training_diversity(X_train, y_series, random_seed=random_seed)
            if img_div is not None:
                image_diagnostics["training_class_diversity"] = img_div

    findings: List[DataQualityIssue] = []

    if class_distribution and class_distribution.get("is_imbalanced"):
        min_cls = min(class_counts, key=class_counts.get) if class_counts else "minority"
        findings.append(
            DataQualityIssue(
                issue="class_imbalance",
                severity="high" if float(class_distribution["imbalance_ratio"]) >= 5.0 else "medium",
                evidence={
                    "imbalance_ratio": class_distribution["imbalance_ratio"],
                    "min_class_ratio": class_distribution["min_class_ratio"],
                    "class_counts": class_counts,
                },
                affected=[min_cls],
                impact="Models may over-predict majority classes and achieve misleading accuracy while failing minority recall.",
                recommended_strategies=[
                    "Use stratified splits and optimize imbalance-aware metrics (F1/PR-AUC).",
                    "Apply class weights or training-fold resampling/augmentation.",
                ],
            )
        )

    if target_distribution and (target_distribution.get("is_skewed") or target_distribution.get("has_heavy_outliers")):
        findings.append(
            DataQualityIssue(
                issue="skewed_or_outlier_target",
                severity="medium",
                evidence=target_distribution,
                affected=[target_column],
                impact="Extreme target skew or outliers can dominate squared-error loss gradients.",
                recommended_strategies=[
                    "Evaluate MAE alongside RMSE/R2.",
                    "Test monotonic target transformation strictly inverted at inference.",
                ],
            )
        )

    if contradictory["contradictory_groups"] > 0:
        findings.append(
            DataQualityIssue(
                issue="contradictory_samples",
                severity="high",
                evidence={
                    "contradictory_groups": contradictory["contradictory_groups"],
                    "contradictory_rows": contradictory["contradictory_rows"],
                    "contradictory_ratio": contradictory["contradictory_ratio"],
                },
                affected=[target_column] + feature_columns[:5],
                impact="Identical feature vectors carry conflicting labels, placing an irreducible noise ceiling on validation accuracy.",
                recommended_strategies=[
                    "Audit missing distinguishing features or noisy labels in the conflicting groups.",
                    "Favor calibrated regularized learners over high-variance memorization.",
                ],
            )
        )

    if anomalies["missing_cols"]:
        findings.append(
            DataQualityIssue(
                issue="missing_values",
                severity="high" if anomalies["high_missing_cols"] else "medium",
                evidence=signal_diag["missingness_summary"],
                affected=(anomalies["high_missing_cols"] or anomalies["missing_cols"])[:15],
                impact="Unimputed missing values break standard estimators and informative missingness can carry signal.",
                recommended_strategies=[
                    "Impute inside CV folds and benchmark missingness indicator flags.",
                    "Consider pruning columns exceeding very high missing ratios.",
                ],
            )
        )

    if anomalies["total_invalid_values"] > 0:
        findings.append(
            DataQualityIssue(
                issue="invalid_values",
                severity="high" if anomalies["total_invalid_values"] > max(5, int(0.05 * len(df_train))) else "medium",
                evidence={
                    "total_invalid_values": anomalies["total_invalid_values"],
                    "invalid_by_column": anomalies["invalid_by_col"],
                },
                affected=list(anomalies["invalid_by_col"].keys())[:15],
                impact="Non-finite values (+/-inf), sentinel strings ('N/A', '?'), or mixed types corrupt scaling and parsing.",
                recommended_strategies=[
                    "Coerce sentinel tokens and infinities to structured missingness before fold-local imputation.",
                ],
            )
        )

    if dup_feature_rows > 0 or exact_row_dups > 0:
        findings.append(
            DataQualityIssue(
                issue="duplicate_samples",
                severity="high" if dup_feature_rows > int(0.05 * max(len(df_train), 1)) else "medium",
                evidence={
                    "training_exact_duplicate_rows": exact_row_dups,
                    "training_duplicate_feature_rows": dup_feature_rows,
                },
                affected=feature_columns[:10],
                impact="Duplicate records over-weight repeated examples and risk train-val leakage without duplicate-aware splitting.",
                recommended_strategies=[
                    "Use duplicate_aware or group_aware splitting across all partitions.",
                    "Compare deduplicated training vs. weighted training on deduplicated validation.",
                ],
            )
        )

    if anomalies["skewed_cols"] or anomalies["outlier_cols"]:
        findings.append(
            DataQualityIssue(
                issue="skew_and_outliers",
                severity="medium",
                evidence={
                    "skewed_feature_count": len(anomalies["skewed_cols"]),
                    "outlier_heavy_feature_count": len(anomalies["outlier_cols"]),
                },
                affected=sorted(set(anomalies["skewed_cols"]) | set(anomalies["outlier_cols"]))[:15],
                impact="Extreme skewness and outliers distort linear/distance models and standard scaling.",
                recommended_strategies=[
                    "Benchmark robust scaling, IQR outlier clipping, and Yeo-Johnson/log1p power transforms.",
                ],
            )
        )

    if anomalies["constant_cols"] or anomalies["nzv_cols"]:
        findings.append(
            DataQualityIssue(
                issue="low_variance_or_constant_features",
                severity="low",
                evidence={
                    "constant_count": len(anomalies["constant_cols"]),
                    "near_zero_variance_count": len(anomalies["nzv_cols"]),
                },
                affected=sorted(set(anomalies["constant_cols"]) | set(anomalies["nzv_cols"]))[:15],
                impact="Zero/near-zero variance features add dimensionality overhead without predictive signal.",
                recommended_strategies=[
                    "Drop zero-variance and near-zero-variance columns inside training folds.",
                ],
            )
        )

    if anomalies["high_card_cols"] or anomalies["rare_cat_cols"]:
        findings.append(
            DataQualityIssue(
                issue="categorical_cardinality_and_rare_levels",
                severity="medium",
                evidence=signal_diag["cardinality_summary"],
                affected=sorted(set(anomalies["high_card_cols"]) | set(anomalies["rare_cat_cols"]))[:15],
                impact="High-cardinality and rare categories cause feature explosion, sparsity, and overfitting.",
                recommended_strategies=[
                    "Group infrequent categories and prefer ordinal/frequency encoding over naive one-hot.",
                ],
            )
        )

    if collinearity["collinear_pair_count"] > 0 or collinearity.get("exact_redundant_pair_count", 0) > 0:
        findings.append(
            DataQualityIssue(
                issue="feature_collinearity_and_redundancy",
                severity="high" if collinearity.get("exact_redundant_pair_count", 0) > 0 else "medium",
                evidence=collinearity,
                affected=[
                    f"{p['col_a']} <-> {p['col_b']}" for p in collinearity.get("top_collinear_pairs", [])
                ] or feature_columns[:5],
                impact="Highly collinear or redundant columns destabilize linear coefficients and dilute tree feature splits.",
                recommended_strategies=[
                    "Drop exact redundant columns and benchmark supervised feature selection or PCA.",
                ],
            )
        )

    leakage_cols = sorted(
        {
            *(w.column for w in leakage_warnings if w.column),
            *unexcluded_ids,
            *unexcluded_temporal,
            *unexcluded_splits,
        }
    )
    if leakage_cols:
        findings.append(
            DataQualityIssue(
                issue="potential_leakage_or_metadata_columns",
                severity="high",
                evidence={
                    "leakage_warning_codes": sorted({w.code for w in leakage_warnings}),
                    "unexcluded_identifier_columns": unexcluded_ids,
                    "unexcluded_temporal_columns": unexcluded_temporal,
                    "unexcluded_split_markers": unexcluded_splits,
                },
                affected=leakage_cols[:15],
                impact="Included IDs, split markers, or target-leaking proxies allow spurious memorization that fails on unseen data.",
                recommended_strategies=[
                    "Exclude identifier, split-marker, and post-outcome proxy columns before model fitting.",
                    "Validate temporal columns with chronological splits rather than random row shuffling.",
                ],
            )
        )

    if signal_diag.get("signal_strength") == "weak":
        findings.append(
            DataQualityIssue(
                issue="weak_predictive_signal",
                severity="high",
                evidence={
                    **signal_diag["mutual_information"],
                    **signal_diag["feature_target_associations"],
                },
                affected=[target_column],
                impact="Minimal univariate/mutual-information signal suggests complex interactions, noise, or missing predictive features.",
                recommended_strategies=[
                    "Test interaction feature engineering and non-linear ensembles; inspect label quality.",
                ],
            )
        )

    if signal_diag["cardinality_summary"].get("unsupported_image_columns", 0) > 0:
        findings.append(
            DataQualityIssue(
                issue="unsupported_image_representation",
                severity="high",
                evidence={
                    "unsupported_image_columns": signal_diag["cardinality_summary"]["unsupported_image_columns"],
                },
                affected=text_cols[:10] + pure_cat_cols[:10],
                impact="Raw pixel strings or unparsed image paths in CSV tables lack structural extraction.",
                recommended_strategies=[
                    "Upload image datasets as class-structured ZIP archives so canonical image feature extraction applies.",
                ],
            )
        )

    if image_diagnostics is not None:
        _append_image_diagnosis_findings(findings, image_diagnostics)

    return DataQualityDiagnosis(
        dataset_id=dataset_id,
        configuration_id=configuration_id,
        modality=modality,
        task_type=task_type,
        target_column=target_column,
        analysis_scope="training_split_only",
        training_samples_analyzed=len(df_train),
        feature_count=len(feature_columns),
        test_set_isolated=True,
        class_distribution=class_distribution,
        target_distribution=target_distribution,
        contradictory_samples=contradictory,
        missing_and_invalid_summary={
            **signal_diag["missingness_summary"],
            "missing_columns_count": len(anomalies["missing_cols"]),
            "high_missing_columns": anomalies["high_missing_cols"][:20],
            "total_invalid_values": anomalies["total_invalid_values"],
            "invalid_by_column": anomalies["invalid_by_col"],
        },
        duplicates_summary={
            "exact_duplicate_rows": exact_row_dups,
            "duplicate_feature_rows": dup_feature_rows,
            "contradictory_groups": contradictory["contradictory_groups"],
        },
        correlation_and_redundancy=collinearity,
        predictive_relationships={
            "signal_strength": signal_diag["signal_strength"],
            "mutual_information": signal_diag["mutual_information"],
            "feature_target_associations": signal_diag["feature_target_associations"],
            "leakage_warnings": [w.model_dump() for w in leakage_warnings],
        },
        image_diagnostics=image_diagnostics,
        findings=findings,
    )
