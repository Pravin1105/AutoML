from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from app.core.resources import ESTIMATOR_N_JOBS
from app.schemas.ml import ModelFamily


def _aggregate_feature_names(
    transformed_names: List[str],
    original_features: List[str],
) -> List[str]:
    """Map ColumnTransformer output feature names back to original input column names."""
    mapped: List[str] = []
    sorted_originals = sorted(original_features, key=len, reverse=True)
    for name in transformed_names:
        clean = name.split("__", 1)[-1]
        matched = clean
        for orig in sorted_originals:
            if clean == orig or clean.startswith(f"{orig}_"):
                matched = orig
                break
        mapped.append(matched)
    return mapped


def _unwrap_calibrated_estimator(estimator: Any) -> Any:
    """Return an underlying fitted estimator from CalibratedClassifierCV when single/uniform."""
    if isinstance(estimator, CalibratedClassifierCV):
        calibrated = getattr(estimator, "calibrated_classifiers_", None) or []
        if calibrated:
            inner = getattr(calibrated[0], "estimator", None) or getattr(calibrated[0], "base_estimator", None)
            if inner is not None:
                return inner
    return estimator


def _extract_shap_vectors(shap_values: Any) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
    """Normalize SHAP output across binary, multiclass, and regression return shapes."""
    if isinstance(shap_values, list):
        cls_arrays = [np.asarray(cls_arr, dtype=float) for cls_arr in shap_values]
        per_col = np.mean([np.mean(np.abs(a), axis=0) for a in cls_arrays], axis=0)
        per_class = [np.mean(np.abs(a), axis=0) for a in cls_arrays]
        return np.asarray(per_col, dtype=float), per_class
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        per_col = np.mean(np.abs(arr), axis=(0, 2))
        per_class = [np.mean(np.abs(arr[:, :, c]), axis=0) for c in range(arr.shape[2])]
        return np.asarray(per_col, dtype=float), per_class
    if arr.ndim == 2:
        return np.mean(np.abs(arr), axis=0), None
    return np.abs(arr).ravel(), None


def compute_shap_explanations(
    pipeline: Pipeline,
    model_family: ModelFamily,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    feature_columns: List[str],
    y_explain: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    max_samples: int = 100,
) -> Dict[str, Any]:
    """Compute feature-level mean |SHAP| importances with bounded permutation fallback."""
    if model_family == "dummy_baseline":
        return {
            "available": False,
            "reason": "SHAP explanations are not applicable to dummy baseline models.",
            "feature_importances": [],
        }

    try:
        step_key = "model" if "model" in pipeline.named_steps else "estimator"
        preprocessor = pipeline.named_steps["preprocessor"]
        raw_estimator = pipeline.named_steps[step_key]
        is_calibrated = isinstance(raw_estimator, CalibratedClassifierCV)
        estimator = _unwrap_calibrated_estimator(raw_estimator)

        bg_sample = X_background.iloc[: min(len(X_background), max_samples)]
        ex_sample = X_explain.iloc[: min(len(X_explain), max_samples)]

        Xt_bg = preprocessor.transform(bg_sample)
        Xt_ex = preprocessor.transform(ex_sample)

        try:
            transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]
        except Exception:
            transformed_names = [f"f_{i}" for i in range(Xt_ex.shape[1])]

        method_used: str
        per_class_raw: Optional[List[np.ndarray]] = None

        if model_family in ("decision_tree", "random_forest", "xgboost"):
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(Xt_ex)
            per_col, per_class_raw = _extract_shap_vectors(shap_values)
            method_used = "TreeExplainer" if not is_calibrated else "TreeExplainer (base estimator pre-calibration)"
        elif model_family in ("logistic_regression", "linear_regression", "ridge", "lasso"):
            explainer = shap.LinearExplainer(estimator, Xt_bg)
            shap_values = explainer.shap_values(Xt_ex)
            per_col, per_class_raw = _extract_shap_vectors(shap_values)
            method_used = "LinearExplainer" if not is_calibrated else "LinearExplainer (base estimator pre-calibration)"
        elif y_explain is not None and len(ex_sample) >= 5:
            # Bounded model-agnostic fallback for SVM / KNN on original input columns
            y_sub = np.asarray(y_explain)[: len(ex_sample)]
            perm = permutation_importance(
                pipeline,
                ex_sample,
                y_sub,
                n_repeats=5,
                random_state=42,
                n_jobs=ESTIMATOR_N_JOBS,
            )
            ranked_perm = sorted(
                [
                    {
                        "feature": str(col),
                        "mean_abs_shap": round(max(0.0, float(perm.importances_mean[idx])), 6),
                        "std": round(float(perm.importances_std[idx]), 6),
                    }
                    for idx, col in enumerate(ex_sample.columns)
                ],
                key=lambda item: item["mean_abs_shap"],
                reverse=True,
            )
            return {
                "available": True,
                "method": "PermutationImportance (model-agnostic fallback)",
                "feature_space": "original_features",
                "sample_size": len(ex_sample),
                "feature_importances": ranked_perm,
                "transformed_importances": [],
            }
        else:
            return {
                "available": False,
                "reason": f"Explanations require labeled evaluation rows or tree/linear model (got '{model_family}').",
                "feature_importances": [],
            }

        mapped_names = _aggregate_feature_names(transformed_names, feature_columns)
        aggregated: Dict[str, float] = {col: 0.0 for col in feature_columns}
        for feat_name, val in zip(mapped_names, per_col):
            aggregated[feat_name] = aggregated.get(feat_name, 0.0) + float(val)

        ranked = sorted(
            [{"feature": k, "mean_abs_shap": round(v, 6)} for k, v in aggregated.items()],
            key=lambda item: item["mean_abs_shap"],
            reverse=True,
        )
        transformed_ranked = sorted(
            [
                {"feature": str(t_name), "source_feature": str(orig_name), "mean_abs_shap": round(float(v), 6)}
                for t_name, orig_name, v in zip(transformed_names, mapped_names, per_col)
            ],
            key=lambda item: item["mean_abs_shap"],
            reverse=True,
        )[:25]

        class_specific: Optional[Dict[str, List[Dict[str, Any]]]] = None
        if per_class_raw is not None and len(per_class_raw) >= 2:
            class_specific = {}
            for c_idx, cls_vec in enumerate(per_class_raw[:10]):
                cls_lbl = class_names[c_idx] if class_names and c_idx < len(class_names) else f"class_{c_idx}"
                cls_agg: Dict[str, float] = {col: 0.0 for col in feature_columns}
                for feat_name, val in zip(mapped_names, cls_vec):
                    cls_agg[feat_name] = cls_agg.get(feat_name, 0.0) + float(val)
                class_specific[str(cls_lbl)] = sorted(
                    [{"feature": k, "mean_abs_shap": round(v, 6)} for k, v in cls_agg.items()],
                    key=lambda item: item["mean_abs_shap"],
                    reverse=True,
                )[:10]

        result: Dict[str, Any] = {
            "available": True,
            "method": method_used,
            "feature_space": "transformed_aggregated_to_original",
            "sample_size": len(ex_sample),
            "feature_importances": ranked,
            "transformed_importances": transformed_ranked,
        }
        if class_specific:
            result["class_importances"] = class_specific
        return result
    except Exception as exc:
        return {
            "available": False,
            "reason": f"Explanations unavailable: {exc}",
            "feature_importances": [],
        }


def compute_local_instance_explanation(
    pipeline: Pipeline,
    model_family: str,
    X_instance: pd.DataFrame,
    feature_columns: List[str],
    predicted_class_index: Optional[int] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute fast top local feature contributions for a single serving sample when supported."""
    if model_family in ("dummy_baseline", "svm", "knn") or len(X_instance) == 0:
        return {"available": False, "contributions": []}
    try:
        step_key = "model" if "model" in pipeline.named_steps else "estimator"
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = _unwrap_calibrated_estimator(pipeline.named_steps[step_key])
        Xt = preprocessor.transform(X_instance.iloc[:1])
        try:
            t_names = [str(n) for n in preprocessor.get_feature_names_out()]
        except Exception:
            t_names = [f"f_{i}" for i in range(Xt.shape[1])]
        mapped = _aggregate_feature_names(t_names, feature_columns)

        if model_family in ("decision_tree", "random_forest", "xgboost"):
            vals = shap.TreeExplainer(estimator).shap_values(Xt)
        elif model_family in ("logistic_regression", "linear_regression", "ridge", "lasso"):
            # Zero-centered background in transformed space matches standardized/linear contribution direction
            zeros_bg = np.zeros((1, Xt.shape[1]), dtype=float)
            vals = shap.LinearExplainer(estimator, zeros_bg).shap_values(Xt)
        else:
            return {"available": False, "contributions": []}

        if isinstance(vals, list):
            c_idx = predicted_class_index if predicted_class_index is not None and predicted_class_index < len(vals) else 0
            vec = np.asarray(vals[c_idx], dtype=float).ravel()
        else:
            arr = np.asarray(vals, dtype=float)
            if arr.ndim == 3:
                c_idx = predicted_class_index if predicted_class_index is not None and predicted_class_index < arr.shape[2] else 0
                vec = arr[0, :, c_idx].ravel()
            else:
                vec = arr.ravel()

        agg_signed: Dict[str, float] = {col: 0.0 for col in feature_columns}
        for orig_name, v in zip(mapped, vec):
            agg_signed[orig_name] = agg_signed.get(orig_name, 0.0) + float(v)

        top = sorted(
            [{"feature": k, "contribution": round(v, 6)} for k, v in agg_signed.items()],
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )[:top_k]
        return {"available": True, "contributions": top}
    except Exception:
        return {"available": False, "contributions": []}
