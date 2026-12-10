"""Phase 5 reliability validation, dev-only probability calibration, regression uncertainty, and OOD screening."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from app.ml.metrics import compute_expected_calibration_error, compute_metrics
from app.schemas.dataset import PrimaryMetric, TaskType
from app.schemas.ml import ModelFamily, PreprocessingConfig
from app.schemas.preprocessing import PreprocessingPipelineSpec


def evaluate_classification_calibration(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    n_classes: int,
) -> Dict[str, Any]:
    """Summarize classification probability calibration strictly from predicted probabilities."""
    if y_proba is None or np.asarray(y_true).size == 0:
        return {"available": False, "ece": None, "brier_score": None, "log_loss": None}
    y_pred = np.argmax(y_proba, axis=1)
    metrics = compute_metrics(
        np.asarray(y_true),
        y_pred,
        task_type="classification",
        y_proba=y_proba,
        n_classes=n_classes,
    )
    confidences = np.max(np.asarray(y_proba, dtype=float), axis=1)
    ece = metrics.get("ece")
    return {
        "available": True,
        "ece": ece,
        "brier_score": metrics.get("brier_score"),
        "log_loss": metrics.get("log_loss"),
        "mean_confidence": round(float(np.mean(confidences)), 6),
        "accuracy": metrics.get("accuracy"),
        "miscalibrated": bool(ece is not None and ece >= 0.08),
    }


def select_and_fit_calibration_if_justified(
    val_proba_raw: Optional[np.ndarray],
    X_tr_feat: Any,
    y_tr_fit: np.ndarray,
    X_va_feat: Any,
    y_val: np.ndarray,
    base_estimator_factory: Callable[[], BaseEstimator],
    n_classes: int,
) -> Dict[str, Any]:
    """Evaluate strictly on dev (train/val) whether sigmoid or isotonic probability calibration helps.

    Never inspects held-out test data. Returns a calibration configuration dict whose
    ``method`` is one of ``"none"``, ``"sigmoid"``, or ``"isotonic"``.
    """
    if val_proba_raw is None:
        return {
            "enabled": False,
            "method": "none",
            "reason": "Estimator does not support predict_proba.",
            "dev_raw": {"available": False},
            "dev_calibrated": None,
        }

    raw_eval = evaluate_classification_calibration(y_val, val_proba_raw, n_classes=n_classes)

    _, counts = np.unique(y_tr_fit, return_counts=True)
    min_class_count = int(counts.min()) if counts.size else 0
    if min_class_count < 4 or len(y_val) < 12:
        return {
            "enabled": False,
            "method": "none",
            "reason": "Too few minority-class or validation samples for reliable dev calibration.",
            "dev_raw": raw_eval,
            "dev_calibrated": None,
        }

    candidate_methods: List[str] = ["sigmoid"]
    if len(y_tr_fit) >= 400 and min_class_count >= 15:
        candidate_methods.append("isotonic")

    raw_ece = raw_eval.get("ece")
    raw_brier = raw_eval.get("brier_score")
    raw_logloss = raw_eval.get("log_loss")
    raw_acc = float(raw_eval.get("accuracy") or 0.0)

    cv_splits = min(3, min_class_count)
    if cv_splits < 2:
        return {
            "enabled": False,
            "method": "none",
            "reason": "Insufficient samples per class for dev cross-validated calibration.",
            "dev_raw": raw_eval,
            "dev_calibrated": None,
        }

    best_choice: Optional[Dict[str, Any]] = None
    for method in candidate_methods:
        try:
            cal_est = _make_calibrated_estimator(base_estimator_factory(), method=method, cv=cv_splits)
            cal_est.fit(X_tr_feat, y_tr_fit)
            val_proba_cal = cal_est.predict_proba(X_va_feat)
            cal_eval = evaluate_classification_calibration(y_val, val_proba_cal, n_classes=n_classes)
        except Exception:
            continue

        cal_ece = cal_eval.get("ece")
        cal_brier = cal_eval.get("brier_score")
        cal_logloss = cal_eval.get("log_loss")
        cal_acc = float(cal_eval.get("accuracy") or 0.0)
        if cal_ece is None or raw_ece is None:
            continue
        ece_gain = float(raw_ece) - float(cal_ece)
        brier_gain = (float(raw_brier) - float(cal_brier)) if (raw_brier is not None and cal_brier is not None) else 0.0
        logloss_ok = True if (raw_logloss is None or cal_logloss is None) else (float(cal_logloss) <= float(raw_logloss) + 0.015)
        justified = (ece_gain >= 0.015 or brier_gain >= 0.005) and logloss_ok and (cal_acc >= raw_acc - 0.015)
        if justified:
            score_gain = ece_gain + brier_gain
            if best_choice is None or score_gain > best_choice["score_gain"]:
                best_choice = {
                    "enabled": True,
                    "method": method,
                    "cv_folds": cv_splits,
                    "score_gain": round(score_gain, 6),
                    "reason": f"Dev calibration ('{method}') improved ECE {raw_ece:.4f} -> {cal_ece:.4f}.",
                    "dev_raw": raw_eval,
                    "dev_calibrated": cal_eval,
                }

    if best_choice is not None:
        best_choice.pop("score_gain", None)
        return best_choice

    return {
        "enabled": False,
        "method": "none",
        "reason": "Base probabilities already calibrated or dev calibration did not improve Brier/ECE.",
        "dev_raw": raw_eval,
        "dev_calibrated": None,
    }


def _make_calibrated_estimator(estimator: BaseEstimator, method: str, cv: int) -> CalibratedClassifierCV:
    try:
        return CalibratedClassifierCV(estimator=estimator, method=method, cv=cv)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=estimator, method=method, cv=cv)  # type: ignore[call-arg]


def wrap_pipeline_with_calibration(
    pipeline: Pipeline,
    method: str,
    cv: int = 3,
) -> Pipeline:
    """Wrap the final estimator step of a Pipeline in CalibratedClassifierCV when enabled."""
    step_key = "model" if "model" in pipeline.named_steps else "estimator"
    if method not in ("sigmoid", "isotonic") or step_key not in pipeline.named_steps:
        return pipeline
    prep_steps = [(name, step) for name, step in pipeline.steps if name != step_key]
    cal_est = _make_calibrated_estimator(pipeline.named_steps[step_key], method=method, cv=max(2, int(cv)))
    return Pipeline(steps=[*prep_steps, (step_key, cal_est)])


def compute_regression_uncertainty_from_residuals(
    residuals: np.ndarray,
    y_train_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Derive empirical regression prediction intervals strictly from dev validation residuals."""
    res = np.asarray(residuals, dtype=float)
    res = res[np.isfinite(res)]
    if res.size < 8:
        return {"available": False, "reason": "Insufficient dev validation samples for empirical interval."}
    abs_res = np.abs(res)
    q10 = float(np.quantile(res, 0.10))
    q90 = float(np.quantile(res, 0.90))
    abs_q80 = float(np.quantile(abs_res, 0.80))
    abs_q90 = float(np.quantile(abs_res, 0.90))
    std_val = float(np.std(res))
    y_bounds: Dict[str, float] = {}
    if y_train_val is not None and np.asarray(y_train_val).size > 0:
        yv = np.asarray(y_train_val, dtype=float)
        y_bounds = {
            "y_min": round(float(np.min(yv)), 6),
            "y_max": round(float(np.max(yv)), 6),
            "y_std": round(float(np.std(yv)), 6),
        }
    return {
        "available": True,
        "nominal_coverage": 0.80,
        "sample_count": int(res.size),
        "residual_std": round(std_val, 6),
        "lower_offset": round(q10, 6),
        "upper_offset": round(q90, 6),
        "symmetric_half_width_80": round(abs_q80, 6),
        "symmetric_half_width_90": round(abs_q90, 6),
        "calibration_note": "Derived strictly from dev cross-validation/validation residuals; not guaranteed under strong distribution shift.",
        **y_bounds,
    }


def compute_training_distribution_signature(
    X_fit: pd.DataFrame,
    modality: str,
    feature_columns: List[str],
    max_distance_rows: int = 1500,
) -> Dict[str, Any]:
    """Capture training-only numeric/categorical distribution stats for standalone OOD checks."""
    sig_num: Dict[str, Dict[str, Any]] = {}
    sig_cat: Dict[str, Dict[str, Any]] = {}
    z_vectors: List[np.ndarray] = []

    sub = X_fit.iloc[: min(len(X_fit), max_distance_rows)]
    for col in feature_columns:
        if col not in X_fit.columns:
            continue
        series = X_fit[col]
        if pd.api.types.is_numeric_dtype(series):
            vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            q01, q05, q25, q50, q75, q95, q99 = [float(x) for x in np.quantile(vals, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])]
            iqr = q75 - q25
            sig_num[str(col)] = {
                "mean": round(mean_v, 6),
                "std": round(std_v, 6),
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
                "q01": round(q01, 6),
                "q05": round(q05, 6),
                "q50": round(q50, 6),
                "q95": round(q95, 6),
                "q99": round(q99, 6),
                "iqr_low": round(q25 - 3.0 * iqr, 6),
                "iqr_high": round(q75 + 3.0 * iqr, 6),
                "missing_rate": round(float(series.isna().mean()), 6),
            }
            if std_v > 1e-8 and len(z_vectors) < 64:
                s_vals = pd.to_numeric(sub[col], errors="coerce").fillna(mean_v).to_numpy(dtype=float)
                z_vectors.append((s_vals - mean_v) / std_v)
        else:
            non_null = series.dropna().astype(str)
            counts = non_null.value_counts().head(250)
            sig_cat[str(col)] = {
                "known_categories": [str(k) for k in counts.index.tolist()],
                "n_unique": int(non_null.nunique()),
                "missing_rate": round(float(series.isna().mean()), 6),
            }

    l2_p95: Optional[float] = None
    l2_p99: Optional[float] = None
    if z_vectors:
        z_mat = np.column_stack(z_vectors)
        rms_dist = np.sqrt(np.mean(z_mat ** 2, axis=1))
        l2_p95 = round(float(np.quantile(rms_dist, 0.95)), 6)
        l2_p99 = round(float(np.quantile(rms_dist, 0.99)), 6)

    return {
        "modality": modality,
        "n_rows": int(len(X_fit)),
        "n_features": int(len(feature_columns)),
        "numeric": sig_num,
        "categorical": sig_cat,
        "rms_z_p95": l2_p95,
        "rms_z_p99": l2_p99,
        "z_columns": [col for col in feature_columns if col in sig_num][:64],
    }


def evaluate_input_reliability(
    df_input: pd.DataFrame,
    bundle: Dict[str, Any],
    y_proba: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    confidence_threshold: float = 0.55,
) -> Dict[str, Any]:
    """Audit inference inputs and model confidence for schema, shift/OOD, and abstention guidance."""
    validation_warnings: List[str] = []
    reliability_warnings: List[str] = []
    stats = bundle.get("training_distribution_stats") or {}
    num_stats = stats.get("numeric") or {}
    cat_stats = stats.get("categorical") or {}
    feature_cols = list(bundle.get("feature_columns") or [])
    modality = str(bundle.get("modality") or "tabular")
    task_type = str(bundle.get("task_type") or "classification")

    n_rows = int(len(df_input))
    if n_rows == 0:
        return {
            "ood_detected": False,
            "invalid_input": True,
            "abstain_recommended": True,
            "confidence_status": "invalid_input",
            "validation_warnings": ["Empty inference payload."],
            "reliability_warnings": ["Abstain: empty input provided."],
            "unseen_categories": [],
            "extreme_numeric_features": [],
            "rms_z_distance": None,
            "max_confidence": None,
        }

    # 1. Invalid/non-finite numeric values & missing feature ratio
    missing_cells = int(df_input[feature_cols].isna().sum().sum()) if feature_cols else 0
    total_cells = max(n_rows * max(len(feature_cols), 1), 1)
    missing_ratio = missing_cells / total_cells
    all_missing_rows = int(df_input[feature_cols].isna().all(axis=1).sum()) if feature_cols else 0
    invalid_input = all_missing_rows > 0

    nonfinite_cols: List[str] = []
    extreme_num_cols: List[str] = []
    severe_ood_cols: List[str] = []
    for col, cstats in num_stats.items():
        if col not in df_input.columns:
            continue
        raw_series = df_input[col]
        coerced = pd.to_numeric(raw_series, errors="coerce")
        if raw_series.notna().any():
            non_numeric_vals = int((raw_series.notna() & coerced.isna()).sum())
            if non_numeric_vals > 0:
                invalid_input = True
                nonfinite_cols.append(col)
        arr = coerced.to_numpy(dtype=float)
        finite_mask = np.isfinite(arr)
        if np.any(~finite_mask & raw_series.notna().to_numpy()):
            invalid_input = True
            nonfinite_cols.append(col)
        finite_vals = arr[finite_mask]
        if finite_vals.size == 0:
            continue
        mean_v = float(cstats.get("mean", 0.0))
        std_v = float(cstats.get("std", 0.0))
        min_v = float(cstats.get("min", mean_v))
        max_v = float(cstats.get("max", mean_v))
        span = max(max_v - min_v, abs(std_v), 1e-6)
        q01 = float(cstats.get("q01", min_v))
        q99 = float(cstats.get("q99", max_v))
        if np.any((finite_vals < q01 - 0.5 * span) | (finite_vals > q99 + 0.5 * span)):
            extreme_num_cols.append(col)
        if std_v > 1e-8 and np.any(np.abs((finite_vals - mean_v) / std_v) > 5.0):
            severe_ood_cols.append(col)

    if nonfinite_cols:
        validation_warnings.append(
            f"Non-numeric or non-finite values detected in numeric column(s): {', '.join(sorted(set(nonfinite_cols))[:5])}."
        )
    if all_missing_rows > 0:
        validation_warnings.append(f"{all_missing_rows} input row(s) contain only missing feature values.")
    if missing_ratio >= 0.4:
        validation_warnings.append(f"High missingness in inference input ({missing_ratio:.0%} missing cells).")

    # 2. Unseen categorical levels
    unseen_categories: List[str] = []
    for col, cstats in cat_stats.items():
        if col not in df_input.columns:
            continue
        known = set(cstats.get("known_categories") or [])
        if not known:
            continue
        seen_vals = [str(v) for v in df_input[col].dropna().astype(str).unique().tolist()]
        unseen = [v for v in seen_vals if v not in known]
        if unseen:
            unseen_categories.append(f"{col}={unseen[0]}" if len(unseen) == 1 else f"{col}({len(unseen)} unseen)")
    if unseen_categories:
        reliability_warnings.append(
            f"Unseen categorical value(s) outside training vocabulary: {', '.join(unseen_categories[:5])}."
        )

    # 3. Multivariate standardized L2 excursion check
    rms_z_distance: Optional[float] = None
    z_cols = [c for c in (stats.get("z_columns") or []) if c in num_stats and c in df_input.columns]
    if z_cols:
        z_parts: List[np.ndarray] = []
        for col in z_cols:
            cstats = num_stats[col]
            std_v = float(cstats.get("std", 0.0))
            mean_v = float(cstats.get("mean", 0.0))
            if std_v > 1e-8:
                vals = pd.to_numeric(df_input[col], errors="coerce").fillna(mean_v).to_numpy(dtype=float)
                vals = np.where(np.isfinite(vals), vals, mean_v)
                z_parts.append((vals - mean_v) / std_v)
        if z_parts:
            z_mat = np.column_stack(z_parts)
            rms_z_distance = round(float(np.max(np.sqrt(np.mean(z_mat ** 2, axis=1)))), 4)

    ood_by_z = (
        rms_z_distance is not None
        and stats.get("rms_z_p99") is not None
        and rms_z_distance > max(float(stats["rms_z_p99"]) * 1.6, 3.0)
    )
    ood_by_cols = len(severe_ood_cols) >= max(2, int(math.ceil(max(len(num_stats), 1) * 0.25))) or len(extreme_num_cols) >= max(
        2, int(math.ceil(max(len(num_stats), 1) * 0.25))
    )
    # Image archive extracted features often have intensity-bounded grids; extreme contrast/grid excursion flags OOD
    if modality == "image_archive" and (len(severe_ood_cols) >= 3 or ood_by_z):
        ood_by_cols = True

    ood_detected = bool(ood_by_z or ood_by_cols or (len(unseen_categories) >= 2 and len(extreme_num_cols) >= 1))
    if ood_detected:
        detail_parts = []
        if extreme_num_cols or severe_ood_cols:
            cols_show = sorted(set(severe_ood_cols + extreme_num_cols))[:4]
            detail_parts.append(f"extreme feature values ({', '.join(cols_show)})")
        if ood_by_z:
            detail_parts.append(f"RMS standardized distance {rms_z_distance:.2f} > train p99")
        reliability_warnings.append("Input lies outside training feature distribution: " + "; ".join(detail_parts or ["distribution shift"]) + ".")

    # 4. Prediction confidence / uncertainty warnings
    max_conf: Optional[float] = None
    low_confidence = False
    if task_type == "classification" and y_proba is not None and np.asarray(y_proba).size > 0:
        probs = np.asarray(y_proba, dtype=float)
        sorted_p = np.sort(probs, axis=1)
        row_max = sorted_p[:, -1]
        max_conf = round(float(np.min(row_max)), 4)
        margin = float(np.min(sorted_p[:, -1] - sorted_p[:, -2])) if probs.shape[1] >= 2 else max_conf
        n_cls = max(int(probs.shape[1]), 2)
        eff_thresh = max(confidence_threshold, (1.0 / n_cls) + 0.12)
        if max_conf < eff_thresh or margin < 0.08:
            low_confidence = True
            reliability_warnings.append(
                f"Low prediction confidence (max probability={max_conf:.3f}, margin={margin:.3f}); treat prediction cautiously."
            )
    elif task_type == "regression" and y_pred is not None and np.asarray(y_pred).size > 0:
        reg_unc = bundle.get("regression_uncertainty") or {}
        if reg_unc.get("available") and reg_unc.get("y_min") is not None and reg_unc.get("y_max") is not None:
            ymin = float(reg_unc["y_min"])
            ymax = float(reg_unc["y_max"])
            yspan = max(ymax - ymin, float(reg_unc.get("residual_std", 1.0)), 1e-6)
            preds = np.asarray(y_pred, dtype=float)
            if np.any((preds < ymin - 0.5 * yspan) | (preds > ymax + 0.5 * yspan)):
                ood_detected = True
                reliability_warnings.append(
                    f"Regression prediction lies outside observed dev target range [{ymin:.3f}, {ymax:.3f}]."
                )

    abstain_recommended = bool(invalid_input or (ood_detected and (low_confidence or ood_by_z)) or missing_ratio >= 0.7)
    if invalid_input:
        confidence_status = "invalid_input"
    elif ood_detected:
        confidence_status = "out_of_distribution"
    elif low_confidence:
        confidence_status = "low"
    elif max_conf is not None and max_conf >= 0.80:
        confidence_status = "high"
    elif max_conf is not None or not reliability_warnings:
        confidence_status = "moderate"
    else:
        confidence_status = "low"

    return {
        "ood_detected": ood_detected,
        "invalid_input": invalid_input,
        "abstain_recommended": abstain_recommended,
        "confidence_status": confidence_status,
        "validation_warnings": validation_warnings,
        "reliability_warnings": reliability_warnings,
        "unseen_categories": unseen_categories,
        "extreme_numeric_features": sorted(set(extreme_num_cols + severe_ood_cols)),
        "rms_z_distance": rms_z_distance,
        "max_confidence": max_conf,
    }


def evaluate_perturbation_stability(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    task_type: TaskType,
    random_seed: int = 42,
    noise_scale: float = 0.02,
    max_samples: int = 150,
) -> Dict[str, Any]:
    """Measure prediction stability under tiny bounded numeric perturbation on dev validation rows only."""
    if len(X_val) == 0:
        return {"available": False, "stable": True, "reason": "Empty validation set."}
    sub = X_val.iloc[: min(len(X_val), max_samples)].copy()
    num_cols = [
        c
        for c in sub.columns
        if pd.api.types.is_numeric_dtype(sub[c]) and not pd.api.types.is_bool_dtype(sub[c])
    ]
    if not num_cols:
        return {"available": False, "stable": True, "reason": "No continuous numeric columns for perturbation test."}

    rng = np.random.default_rng(random_seed)
    noisy = sub.copy()
    perturbed_any = False
    for col in num_cols:
        vals = pd.to_numeric(sub[col], errors="coerce")
        uniq = vals.dropna().nunique()
        if uniq <= 2:
            # Do not inject continuous Gaussian noise into binary indicator flags
            continue
        std_v = float(vals.std(ddof=0) or 0.0)
        if std_v > 1e-8:
            delta = rng.normal(0.0, noise_scale * std_v, size=len(sub))
            noisy[col] = vals + delta
            perturbed_any = True

    if not perturbed_any:
        return {"available": False, "stable": True, "reason": "Only constant or binary numeric features present."}

    base_pred = np.asarray(pipeline.predict(sub))
    noisy_pred = np.asarray(pipeline.predict(noisy))
    if task_type == "classification":
        agreement = float(np.mean(base_pred == noisy_pred))
        mean_prob_shift: Optional[float] = None
        if hasattr(pipeline, "predict_proba"):
            try:
                p0 = np.asarray(pipeline.predict_proba(sub), dtype=float)
                p1 = np.asarray(pipeline.predict_proba(noisy), dtype=float)
                mean_prob_shift = round(float(np.mean(np.abs(p0 - p1))), 6)
            except Exception:
                mean_prob_shift = None
        stable = agreement >= 0.85
        return {
            "available": True,
            "noise_scale": noise_scale,
            "samples_evaluated": int(len(sub)),
            "prediction_agreement": round(agreement, 6),
            "mean_probability_shift": mean_prob_shift,
            "stable": stable,
            "warning": None if stable else f"Small {noise_scale:.0%} feature noise flipped {1.0 - agreement:.1%} of validation predictions.",
        }

    base_f = base_pred.astype(float)
    noisy_f = noisy_pred.astype(float)
    pred_std = float(np.std(base_f))
    mean_shift = float(np.mean(np.abs(base_f - noisy_f)))
    rel_shift = mean_shift / max(pred_std, 1e-6)
    stable = rel_shift <= 0.25
    return {
        "available": True,
        "noise_scale": noise_scale,
        "samples_evaluated": int(len(sub)),
        "mean_absolute_shift": round(mean_shift, 6),
        "normalized_shift": round(rel_shift, 6),
        "stable": stable,
        "warning": None if stable else f"Predictions shifted by {rel_shift:.2f}x target prediction std under {noise_scale:.0%} feature noise.",
    }


def audit_group_leakage_risk(
    feature_columns: List[str],
    group_column: Optional[str],
    data_profile: Optional[Dict[str, Any]],
    duplicate_report: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit group independence, exact/near-duplicate leakage, and identifier column exposure."""
    dup = duplicate_report or {}
    exact_dups = int(dup.get("exact_duplicate_rows", 0) or 0)
    contradictory = int(dup.get("contradictory_rows", 0) or 0)
    near_dups = int(dup.get("near_duplicate_pairs", dup.get("near_duplicate_count", 0)) or 0)
    split_overlap = int(dup.get("split_overlap_count", 0) or 0)

    profile = data_profile or {}
    leakage_suspects = list(profile.get("leakage_suspects") or profile.get("potential_leakage_columns") or [])
    id_cols_in_features: List[str] = []
    for item in leakage_suspects:
        col_name = item.get("column") if isinstance(item, dict) else str(item)
        if col_name in feature_columns:
            id_cols_in_features.append(col_name)

    high_near_dup_without_group = bool((near_dups > 0 or exact_dups > 0) and not group_column and split_overlap > 0)
    critical_leakage = bool(split_overlap > 0 or len(id_cols_in_features) > 0)
    warnings: List[str] = []
    if split_overlap > 0:
        warnings.append(f"Detected {split_overlap} duplicate/overlapping sample(s) across train/val/test partitions.")
    if id_cols_in_features:
        warnings.append(f"Suspected leakage/identifier column(s) included in active features: {', '.join(id_cols_in_features[:5])}.")
    if high_near_dup_without_group:
        warnings.append("Duplicate or near-duplicate samples present without an explicit group_column.")
    if contradictory > 0:
        warnings.append(f"Dataset contains {contradictory} contradictory-label sample(s).")

    return {
        "group_column": group_column,
        "group_aware_split_used": bool(group_column),
        "exact_duplicate_rows": exact_dups,
        "near_duplicate_count": near_dups,
        "contradictory_rows": contradictory,
        "split_overlap_count": split_overlap,
        "leakage_columns_in_features": id_cols_in_features,
        "critical_leakage_detected": critical_leakage,
        "warnings": warnings,
    }
