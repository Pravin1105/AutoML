import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from app.core.resources import ESTIMATOR_N_JOBS, limit_numerical_threads
from app.ml.candidates import create_estimator
from app.ml.diagnostics import evaluate_generalization
from app.ml.engine import _fit_estimator_core, fit_serving_pipeline_from_config
from app.ml.explain import compute_local_instance_explanation, compute_shap_explanations
from app.ml.metrics import (
    compute_metrics,
    compute_per_class_metrics,
    compute_regression_residual_summary,
)
from app.ml.modalities import default_modality_registry
from app.ml.pipeline_builder import ComposablePreprocessingPipeline
from app.ml.preprocessing import build_preprocessor
from app.ml.profiler import DatasetValidationError
from app.ml.reliability import (
    _make_calibrated_estimator,
    audit_group_leakage_risk,
    compute_regression_uncertainty_from_residuals,
    compute_training_distribution_signature,
    evaluate_classification_calibration,
    evaluate_input_reliability,
    evaluate_perturbation_stability,
    select_and_fit_calibration_if_justified,
)
from app.schemas.dataset import PrimaryMetric, TaskType
from app.schemas.ml import CandidateResult
from app.schemas.preprocessing import PreprocessingPipelineSpec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _runtime_library_versions() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


def _prepare_refit_targets(
    y_refit_raw: pd.Series,
    y_test_raw: pd.Series,
    task_type: TaskType,
) -> Tuple[np.ndarray, np.ndarray, Optional[LabelEncoder]]:
    if task_type == "classification":
        encoder = LabelEncoder()
        y_refit = encoder.fit_transform(y_refit_raw.to_numpy())
        y_test = encoder.transform(y_test_raw.to_numpy())
        return y_refit, y_test, encoder
    return y_refit_raw.to_numpy(dtype=float), y_test_raw.to_numpy(dtype=float), None


def load_standalone_model_bundle(bundle_path: Path) -> Dict[str, Any]:
    """Load a finalized model.joblib bundle independently with zero database or agent state."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle does not exist: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "feature_columns" not in bundle:
        raise ValueError("Invalid standalone model bundle: missing required 'pipeline' or 'feature_columns'.")
    return bundle


def _align_serving_dataframe(
    df_input: pd.DataFrame,
    feature_columns: List[str],
    input_schema: List[Dict[str, Any]],
) -> pd.DataFrame:
    missing = [col for col in feature_columns if col not in df_input.columns]
    if missing:
        raise ValueError(f"Input is missing required feature column(s): {', '.join(missing[:10])}")
    df_aligned = df_input[feature_columns].copy()
    schema_map = {str(item.get("name")): str(item.get("dtype", "numeric")) for item in input_schema}
    for col in feature_columns:
        dtype_kind = schema_map.get(col)
        if dtype_kind == "categorical":
            df_aligned[col] = df_aligned[col].where(df_aligned[col].isna(), df_aligned[col].astype(str))
        else:
            df_aligned[col] = pd.to_numeric(df_aligned[col], errors="coerce")
    return df_aligned


def predict_from_standalone_bundle(
    bundle: Dict[str, Any],
    df_input: pd.DataFrame,
    include_local_explanations: bool = False,
) -> Dict[str, Any]:
    """Execute unified inference strictly from the serialized model bundle without DB/LLM dependencies."""
    feature_columns = list(bundle["feature_columns"])
    input_schema = list(bundle.get("input_schema") or [])
    df_aligned = _align_serving_dataframe(df_input, feature_columns, input_schema)

    pipeline: Pipeline = bundle["pipeline"]
    label_encoder: Optional[LabelEncoder] = bundle.get("label_encoder")
    task_type = str(bundle["task_type"])
    model_family = str(bundle.get("model_family") or "unknown")

    with limit_numerical_threads(ESTIMATOR_N_JOBS):
        raw_preds = pipeline.predict(df_aligned)

        probabilities: Optional[List[Dict[str, float]]] = None
        proba_arr: Optional[np.ndarray] = None
        decision_scores: Optional[List[Dict[str, float]]] = None
        if task_type == "classification":
            if label_encoder is not None:
                decoded = label_encoder.inverse_transform(np.asarray(raw_preds, dtype=int))
                predictions: List[Any] = [v.item() if hasattr(v, "item") else v for v in decoded]
                class_labels = [str(c) for c in label_encoder.classes_]
            else:
                predictions = [v.item() if hasattr(v, "item") else v for v in raw_preds]
                class_labels = [str(c) for c in ((bundle.get("class_mapping") or {}).get("classes") or [])]

            if hasattr(pipeline, "predict_proba"):
                proba_arr = np.asarray(pipeline.predict_proba(df_aligned), dtype=float)
                if not class_labels or len(class_labels) != proba_arr.shape[1]:
                    class_labels = [str(i) for i in range(proba_arr.shape[1])]
                probabilities = [
                    {cls: round(float(prob), 6) for cls, prob in zip(class_labels, row_probs)}
                    for row_probs in proba_arr
                ]
            if hasattr(pipeline, "decision_function"):
                try:
                    raw_scores = np.asarray(pipeline.decision_function(df_aligned), dtype=float)
                    if raw_scores.ndim == 1:
                        two_cls = class_labels[:2] if len(class_labels) >= 2 else ["0", "1"]
                        decision_scores = [
                            {two_cls[0]: round(-float(s), 6), two_cls[1]: round(float(s), 6)}
                            for s in raw_scores
                        ]
                    elif raw_scores.ndim == 2:
                        lbls = class_labels if len(class_labels) == raw_scores.shape[1] else [str(i) for i in range(raw_scores.shape[1])]
                        decision_scores = [
                            {cls: round(float(sc), 6) for cls, sc in zip(lbls, row_scores)}
                            for row_scores in raw_scores
                        ]
                except Exception:
                    decision_scores = None
        else:
            predictions = [round(float(v), 6) for v in raw_preds]

    prediction_intervals: Optional[List[Dict[str, float]]] = None
    reg_unc = bundle.get("regression_uncertainty") or {}
    if task_type == "regression" and reg_unc.get("available"):
        low_off = float(reg_unc.get("lower_offset", 0.0))
        up_off = float(reg_unc.get("upper_offset", 0.0))
        prediction_intervals = [
            {
                "lower": round(float(pred) + low_off, 6),
                "upper": round(float(pred) + up_off, 6),
                "nominal_coverage": float(reg_unc.get("nominal_coverage", 0.80)),
            }
            for pred in predictions
        ]

    reliability = evaluate_input_reliability(
        df_input=df_aligned,
        bundle=bundle,
        y_proba=proba_arr,
        y_pred=np.asarray(raw_preds),
    )

    local_exp: Optional[Dict[str, Any]] = None
    if include_local_explanations and len(df_aligned) == 1:
        pred_cls_idx: Optional[int] = None
        if task_type == "classification" and proba_arr is not None:
            pred_cls_idx = int(np.argmax(proba_arr[0]))
        local_exp = compute_local_instance_explanation(
            pipeline=pipeline,
            model_family=model_family,
            X_instance=df_aligned,
            feature_columns=feature_columns,
            predicted_class_index=pred_cls_idx,
        )

    return {
        "predictions": predictions,
        "probabilities": probabilities,
        "decision_scores": decision_scores,
        "prediction_intervals": prediction_intervals,
        "reliability": reliability,
        "local_explanation": local_exp,
        "model_version": bundle.get("model_version"),
        "pipeline_version": bundle.get("pipeline_version"),
        "calibration_applied": bool((bundle.get("calibration_config") or {}).get("enabled", False)),
    }


def _to_dense_array(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=float)
    return np.asarray(matrix, dtype=float)


def _safe_feature_names_out(transformer: Any, n_cols: int) -> List[str]:
    try:
        if hasattr(transformer, "get_feature_names_out"):
            names = [str(n) for n in transformer.get_feature_names_out()]
            if len(names) == n_cols:
                return names
    except Exception:
        pass
    return [f"f_{i}" for i in range(n_cols)]


def run_training_serving_parity_check(
    bundle: Dict[str, Any],
    X_dev_sample: pd.DataFrame,
    model_path: Optional[Path] = None,
    reference_pipeline: Optional[Pipeline] = None,
    sample_image_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Validate mandatory training-serving parity before any model can be approved."""
    checks: Dict[str, Any] = {}
    blocking_reasons: List[str] = []
    warnings: List[str] = []

    if len(X_dev_sample) == 0:
        return {
            "passed": False,
            "checked_samples": 0,
            "blocking_reasons": ["Empty dev sample for training-serving parity check."],
            "warnings": [],
            "checks": {},
        }

    try:
        reloaded = load_standalone_model_bundle(model_path) if model_path is not None else bundle
        checks["standalone_bundle_load"] = True
    except Exception as exc:
        return {
            "passed": False,
            "checked_samples": 0,
            "blocking_reasons": [f"Standalone bundle load failed: {exc}"],
            "warnings": [],
            "checks": {"standalone_bundle_load": False},
        }

    feature_columns = list(reloaded["feature_columns"])
    input_schema = list(reloaded.get("input_schema") or [])
    X_sub = _align_serving_dataframe(X_dev_sample.iloc[: min(25, len(X_dev_sample))], feature_columns, input_schema)
    ref_pipe = reference_pipeline or bundle["pipeline"]
    srv_pipe = reloaded["pipeline"]
    task_type = str(reloaded["task_type"])
    label_encoder: Optional[LabelEncoder] = reloaded.get("label_encoder")

    # 1. Transformed feature matrix equivalence
    max_feature_diff = 0.0
    transformed_feature_count = 0
    try:
        X_ref_t = _to_dense_array(ref_pipe.named_steps["preprocessor"].transform(X_sub))
        X_srv_t = _to_dense_array(srv_pipe.named_steps["preprocessor"].transform(X_sub))
        if X_ref_t.shape != X_srv_t.shape:
            blocking_reasons.append(f"Transformed feature shape mismatch: train={X_ref_t.shape} vs serving={X_srv_t.shape}.")
        else:
            transformed_feature_count = int(X_srv_t.shape[1])
            max_feature_diff = float(np.max(np.abs(X_ref_t - X_srv_t))) if X_srv_t.size else 0.0
            if not np.allclose(X_ref_t, X_srv_t, atol=1e-5, rtol=1e-4, equal_nan=True):
                blocking_reasons.append(f"Transformed feature values diverged (max diff={max_feature_diff:.6g}).")
        checks["feature_transform_parity"] = len(blocking_reasons) == 0
    except Exception as exc:
        checks["feature_transform_parity"] = False
        blocking_reasons.append(f"Feature transform parity execution failed: {exc}")

    # 2. Direct vs Serialized Standalone Serving prediction parity
    label_match_rate = 1.0
    max_prob_diff = 0.0
    class_alignment_verified = True
    try:
        direct_raw = np.asarray(ref_pipe.predict(X_sub))
        srv_out = predict_from_standalone_bundle(reloaded, X_sub, include_local_explanations=False)
        srv_preds = srv_out["predictions"]

        if task_type == "classification":
            direct_decoded = (
                [v.item() if hasattr(v, "item") else v for v in label_encoder.inverse_transform(direct_raw.astype(int))]
                if label_encoder is not None
                else [v.item() if hasattr(v, "item") else v for v in direct_raw]
            )
            matches = [str(a) == str(b) for a, b in zip(direct_decoded, srv_preds)]
            label_match_rate = float(sum(matches) / max(len(matches), 1))
            if label_match_rate < 1.0:
                blocking_reasons.append(f"Prediction label parity mismatch ({label_match_rate:.1%} match rate).")

            class_mapping = reloaded.get("class_mapping") or {}
            expected_classes = [str(c) for c in (class_mapping.get("classes") or [])]
            if label_encoder is not None and [str(c) for c in label_encoder.classes_] != expected_classes:
                class_alignment_verified = False
                blocking_reasons.append("Saved class_mapping order does not match label_encoder.classes_.")

            if hasattr(ref_pipe, "predict_proba") and srv_out.get("probabilities"):
                direct_proba = np.asarray(ref_pipe.predict_proba(X_sub), dtype=float)
                srv_proba = np.asarray(
                    [[row[cls] for cls in expected_classes] for row in srv_out["probabilities"]],
                    dtype=float,
                )
                max_prob_diff = float(np.max(np.abs(direct_proba - srv_proba))) if direct_proba.size else 0.0
                if not np.allclose(direct_proba, srv_proba, atol=1e-4, rtol=1e-4):
                    blocking_reasons.append(f"Class probability parity mismatch (max diff={max_prob_diff:.6g}).")
        else:
            srv_arr = np.asarray(srv_preds, dtype=float)
            diff_reg = float(np.max(np.abs(direct_raw.astype(float) - srv_arr))) if srv_arr.size else 0.0
            max_prob_diff = diff_reg
            if not np.allclose(direct_raw.astype(float), srv_arr, atol=1e-4, rtol=1e-4):
                blocking_reasons.append(f"Regression prediction parity mismatch (max diff={diff_reg:.6g}).")
            label_match_rate = 1.0 if not blocking_reasons else 0.0
        checks["prediction_parity"] = label_match_rate == 1.0 and class_alignment_verified
    except Exception as exc:
        checks["prediction_parity"] = False
        class_alignment_verified = False
        blocking_reasons.append(f"Prediction parity verification failed: {exc}")

    # 3. Modality image adapter schema & optional image roundtrip parity
    modality = str(reloaded.get("modality") or "tabular")
    modality_cfg = dict(reloaded.get("modality_config") or {})
    if modality == "image_archive":
        has_grid = any(c == "grid_0" for c in feature_columns)
        if not has_grid:
            blocking_reasons.append("Image bundle is missing canonical grid features in input_schema.")
            checks["image_modality_parity"] = False
        elif sample_image_bytes is not None:
            try:
                adapter = default_modality_registry.get(modality)
                rec, _ = adapter.extract_inference_record(
                    sample_image_bytes,
                    modality_config=modality_cfg,
                    expected_columns=feature_columns,
                )
                img_out = predict_from_standalone_bundle(reloaded, pd.DataFrame([rec]))
                checks["image_modality_parity"] = bool(len(img_out["predictions"]) == 1)
            except Exception as exc:
                checks["image_modality_parity"] = False
                blocking_reasons.append(f"Image inference roundtrip parity failed: {exc}")
        else:
            checks["image_modality_parity"] = True
            warnings.append("Image adapter schema verified; no sample raw image bytes attached for pixel roundtrip.")

    return {
        "passed": len(blocking_reasons) == 0,
        "checked_samples": int(len(X_sub)),
        "max_feature_diff": round(max_feature_diff, 8),
        "max_prob_diff": round(max_prob_diff, 8),
        "label_match_rate": round(label_match_rate, 6),
        "class_alignment_verified": class_alignment_verified,
        "transformed_feature_count": transformed_feature_count,
        "checks": checks,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
    }


def _build_diagnostics(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    task_type: TaskType,
    label_encoder: Optional[LabelEncoder],
) -> Dict[str, Any]:
    if task_type == "classification":
        cm = confusion_matrix(y_test, y_pred)
        labels = (
            [str(c) for c in label_encoder.classes_]
            if label_encoder is not None
            else [str(i) for i in range(cm.shape[0])]
        )
        per_class = compute_per_class_metrics(y_test, y_pred, class_names=labels, n_classes=len(labels))
        return {
            "type": "confusion_matrix",
            "labels": labels,
            "matrix": cm.tolist(),
            "per_class_metrics": per_class,
        }

    residuals = y_test - y_pred
    sample_n = min(len(y_test), 200)
    res_summary = compute_regression_residual_summary(y_test, y_pred)
    return {
        "type": "residual_plot",
        "y_true_sample": [round(float(v), 6) for v in y_test[:sample_n]],
        "y_pred_sample": [round(float(v), 6) for v in y_pred[:sample_n]],
        "residuals_sample": [round(float(v), 6) for v in residuals[:sample_n]],
        "residual_mean": res_summary.get("residual_mean", round(float(np.mean(residuals)), 6)),
        "residual_std": res_summary.get("residual_std", round(float(np.std(residuals)), 6)),
        "residual_summary": res_summary,
    }


def _build_markdown_report(
    run_id: str,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    best_candidate: CandidateResult,
    test_metrics: Dict[str, Optional[float]],
    explanations: Dict[str, Any],
    train_val_rows: int,
    test_rows: int,
    random_seed: int,
    binary_positive_class: Optional[str] = None,
    generalization: Optional[Dict[str, Any]] = None,
    reliability: Optional[Dict[str, Any]] = None,
    per_class_metrics: Optional[List[Dict[str, Any]]] = None,
) -> str:
    lines = [
        f"# AutoML Final Report — Run `{run_id}`",
        "",
        "## Selected Configuration",
        f"- **Task**: {task_type}",
        f"- **Primary metric**: {primary_metric}",
        *(
            [f"- **Binary positive class (label 1)**: `{binary_positive_class}`"]
            if binary_positive_class is not None
            else []
        ),
        f"- **Selected model**: `{best_candidate.model_family}` (`{best_candidate.candidate_id}`)",
        f"- **Random seed**: {random_seed}",
        f"- **Refit rows (train + validation)**: {train_val_rows}",
        f"- **Held-out test rows**: {test_rows}",
        f"- **Hyperparameters**: `{json.dumps(best_candidate.hyperparameters)}`",
        "",
        "## Validation vs. Held-Out Test Metrics",
        f"- **Validation {primary_metric}**: {best_candidate.primary_val_score:.6f}",
        f"- **Held-out test {primary_metric}**: {test_metrics.get(primary_metric)}",
        "",
        "### Full Held-Out Test Metrics",
    ]
    for k, v in test_metrics.items():
        lines.append(f"- `{k}`: {v}")

    if per_class_metrics:
        lines.extend(["", "### Per-Class Held-Out Metrics", "| Class | Support | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: | ---: |"])
        for row in per_class_metrics:
            lines.append(f"| `{row['label']}` | {row['support']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |")

    if generalization:
        lines.extend(
            [
                "",
                "## Generalization Evaluation",
                f"- **CV-to-val drop**: {generalization.get('cv_to_val_drop')}",
                f"- **Val-to-test drop**: {generalization.get('val_to_test_drop')}",
                f"- **Train+Val / Test exact feature overlap**: {generalization.get('exact_feature_overlap_count')} "
                f"({float(generalization.get('exact_feature_overlap_ratio') or 0.0) * 100:.1f}%)",
                f"- **Nearest-neighbor RMS distance (median)**: {generalization.get('nearest_neighbor_rms_distance')}",
            ]
        )

    if reliability:
        parity = reliability.get("training_serving_parity") or {}
        lines.extend(
            [
                "",
                "## Reliability & Training-Serving Parity",
                f"- **Reliability passed**: {reliability.get('reliability_passed')}",
                f"- **Approval state**: `{reliability.get('approval_state')}`",
                f"- **Training-serving parity passed**: {parity.get('passed')} (checked {parity.get('checked_samples')} dev samples)",
            ]
        )
        for blocker in reliability.get("blocking_issues") or []:
            lines.append(f"- **Blocking issue**: {blocker}")

    lines.extend(["", "## Top Feature Explanations (SHAP)"])
    if explanations.get("available"):
        lines.append(f"- **Method**: {explanations.get('method')}")
        for item in explanations.get("feature_importances", [])[:10]:
            lines.append(f"- `{item['feature']}`: {item['mean_abs_shap']}")
    else:
        lines.append(f"- {explanations.get('reason', 'Unavailable')}")

    lines.extend(
        [
            "",
            "## Limitations",
            "- Held-out test evaluation was performed once after freezing the selected configuration.",
            "- Predictions require explicit user approval, reliability validation, and matching input feature schema.",
        ]
    )
    return "\n".join(lines)


def _export_processed_datasets(
    export_dir: Path,
    df: pd.DataFrame,
    train_indices: List[int],
    val_indices: List[int],
    test_indices: List[int],
    target_column: str,
    feature_columns: List[str],
    best_candidate: CandidateResult,
    resolved_spec: Optional[PreprocessingPipelineSpec],
    task_type: TaskType,
    random_seed: int,
    modality: str,
) -> Dict[str, str]:
    """Export transformed train/val/test CSVs strictly fit on train without leaking augmented samples into val/test."""
    export_dir.mkdir(parents=True, exist_ok=True)
    X_tr = df.iloc[train_indices][feature_columns]
    X_va = df.iloc[val_indices][feature_columns]
    X_te = df.iloc[test_indices][feature_columns]
    y_tr = df.iloc[train_indices][target_column].to_numpy()
    y_va = df.iloc[val_indices][target_column].to_numpy()
    y_te = df.iloc[test_indices][target_column].to_numpy()

    paths: Dict[str, str] = {}
    if resolved_spec is not None:
        builder = ComposablePreprocessingPipeline(spec=resolved_spec, modality=modality)
        X_tr_aug_mat, y_tr_aug, _ = builder.fit_transform_validated(X_tr, y_tr)
        inf_prep = builder.inference_pipeline_
        X_tr_orig_mat = inf_prep.transform(X_tr)
        X_va_mat = inf_prep.transform(X_va)
        X_te_mat = inf_prep.transform(X_te)
        feat_names = _safe_feature_names_out(inf_prep, _to_dense_array(X_tr_orig_mat).shape[1])
    else:
        prep = build_preprocessor(X_tr, best_candidate.preprocessing, task_type=task_type, random_seed=random_seed)
        X_tr_orig_mat = prep.fit_transform(X_tr, y_tr)
        X_va_mat = prep.transform(X_va)
        X_te_mat = prep.transform(X_te)
        X_tr_aug_mat, y_tr_aug = None, None
        feat_names = _safe_feature_names_out(prep, _to_dense_array(X_tr_orig_mat).shape[1])

    def _to_csv_frame(mat: Any, y_arr: np.ndarray, origin: str) -> pd.DataFrame:
        arr = _to_dense_array(mat)
        cols = feat_names if len(feat_names) == arr.shape[1] else [f"f_{i}" for i in range(arr.shape[1])]
        frame = pd.DataFrame(arr, columns=cols)
        frame[target_column] = y_arr
        frame["sample_origin"] = origin
        return frame

    tr_path = export_dir / "processed_train.csv"
    va_path = export_dir / "processed_val.csv"
    te_path = export_dir / "processed_test.csv"
    _to_csv_frame(X_tr_orig_mat, y_tr, "original").to_csv(tr_path, index=False)
    _to_csv_frame(X_va_mat, y_va, "original").to_csv(va_path, index=False)
    _to_csv_frame(X_te_mat, y_te, "original").to_csv(te_path, index=False)
    paths["processed_train_csv"] = str(tr_path)
    paths["processed_val_csv"] = str(va_path)
    paths["processed_test_csv"] = str(te_path)

    if X_tr_aug_mat is not None and y_tr_aug is not None and len(y_tr_aug) > len(y_tr):
        aug_arr = _to_dense_array(X_tr_aug_mat)
        # Keep augmented / resampled training matrix cleanly isolated from original splits
        aug_path = export_dir / "augmented_train.csv"
        origins = ["original"] * min(len(y_tr), len(y_tr_aug)) + ["augmented"] * max(0, len(y_tr_aug) - len(y_tr))
        cols = feat_names if len(feat_names) == aug_arr.shape[1] else [f"f_{i}" for i in range(aug_arr.shape[1])]
        aug_df = pd.DataFrame(aug_arr, columns=cols)
        aug_df[target_column] = y_tr_aug
        aug_df["sample_origin"] = origins[: len(aug_df)]
        aug_df.to_csv(aug_path, index=False)
        paths["augmented_train_csv"] = str(aug_path)

    return paths


def finalize_and_evaluate(
    run_id: str,
    best_candidate: CandidateResult,
    df: pd.DataFrame,
    train_indices: List[int],
    val_indices: List[int],
    test_indices: List[int],
    target_column: str,
    feature_columns: List[str],
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    random_seed: int,
    artifact_dir: Path,
    mlflow_tracking_uri: str = "",
    fit_counter: Optional[Dict[str, int]] = None,
    modality: str = "tabular",
    modality_config: Optional[Dict[str, Any]] = None,
    dataset_fingerprint: Optional[str] = None,
    group_column: Optional[str] = None,
    data_profile: Optional[Dict[str, Any]] = None,
    data_diagnosis: Optional[Dict[str, Any]] = None,
    duplicate_report: Optional[Dict[str, Any]] = None,
    transformation_history: Optional[List[Dict[str, Any]]] = None,
    resource_report: Optional[Dict[str, Any]] = None,
    beats_baseline_ok: bool = True,
    sample_image_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Freeze best config, validate dev calibration & stability, refit train+val, evaluate test once, verify parity, and export artifacts."""
    refit_indices = sorted(set(train_indices) | set(val_indices))
    X_train_dev = df.iloc[train_indices][feature_columns]
    X_val_dev = df.iloc[val_indices][feature_columns]
    X_refit = df.iloc[refit_indices][feature_columns]
    X_test = df.iloc[test_indices][feature_columns]

    y_train_dev, y_val_dev, _ = _prepare_refit_targets(
        df.iloc[train_indices][target_column],
        df.iloc[val_indices][target_column],
        task_type=task_type,
    )
    y_refit, y_test, label_encoder = _prepare_refit_targets(
        df.iloc[refit_indices][target_column],
        df.iloc[test_indices][target_column],
        task_type=task_type,
    )
    n_classes = len(label_encoder.classes_) if label_encoder is not None else 0

    resolved_spec = (
        PreprocessingPipelineSpec.model_validate(best_candidate.pipeline_spec)
        if best_candidate.pipeline_spec is not None
        else None
    )

    # 1. Strictly dev-only perturbation stability, calibration selection, and regression uncertainty BEFORE test evaluation
    cal_config: Dict[str, Any] = {"enabled": False, "method": "none", "reason": "Not applicable to regression."}
    regression_uncertainty: Dict[str, Any] = {"available": False}
    perturbation_stability: Dict[str, Any] = {"available": False, "stable": True}

    with limit_numerical_threads(ESTIMATOR_N_JOBS):
        dev_pipe, _ = fit_serving_pipeline_from_config(
            X_fit=X_train_dev,
            y_fit=y_train_dev,
            model_family=best_candidate.model_family,
            task_type=task_type,
            params=best_candidate.hyperparameters,
            preprocessing=best_candidate.preprocessing,
            random_seed=random_seed,
            pipeline_spec=resolved_spec,
            modality=modality,
            fit_counter=fit_counter,
        )
        perturbation_stability = evaluate_perturbation_stability(
            pipeline=dev_pipe,
            X_val=X_val_dev,
            task_type=task_type,
            random_seed=random_seed,
        )
        if task_type == "regression":
            dev_val_pred = dev_pipe.predict(X_val_dev)
            regression_uncertainty = compute_regression_uncertainty_from_residuals(
                residuals=y_val_dev - dev_val_pred,
                y_train_val=y_refit,
            )
        elif n_classes >= 2:
            val_proba_raw = dev_pipe.predict_proba(X_val_dev) if hasattr(dev_pipe, "predict_proba") else None
            if resolved_spec is not None:
                builder_dev = ComposablePreprocessingPipeline(spec=resolved_spec, modality=modality)
                X_tr_dev_feat, y_tr_dev_fit, _ = builder_dev.fit_transform_validated(X_train_dev, y_train_dev)
                X_va_dev_feat = builder_dev.inference_pipeline_.transform(X_val_dev)
                cw_dev = "balanced" if builder_dev.class_weights_ is not None else "none"
                y_tr_cal_fit = np.asarray(y_tr_dev_fit)
            else:
                prep_dev = dev_pipe.named_steps["preprocessor"]
                X_tr_dev_feat = prep_dev.transform(X_train_dev)
                X_va_dev_feat = prep_dev.transform(X_val_dev)
                cw_dev = best_candidate.preprocessing.class_weight
                y_tr_cal_fit = y_train_dev

            cal_config = select_and_fit_calibration_if_justified(
                val_proba_raw=val_proba_raw,
                X_tr_feat=X_tr_dev_feat,
                y_tr_fit=y_tr_cal_fit,
                X_va_feat=X_va_dev_feat,
                y_val=y_val_dev,
                base_estimator_factory=lambda: create_estimator(
                    best_candidate.model_family,
                    task_type,
                    best_candidate.hyperparameters,
                    random_seed,
                    class_weight=cw_dev,
                ),
                n_classes=n_classes,
            )

        # 2. Freeze config and refit once on train+val (training-only resampling/augmentation strictly confined inside refit)
        training_only_resampling: Dict[str, Any] = {
            "applied": False,
            "operations": [],
            "rows_before": int(len(X_refit)),
            "rows_after": int(len(X_refit)),
            "inference_disabled": True,
        }
        if resolved_spec is not None:
            builder = ComposablePreprocessingPipeline(spec=resolved_spec, modality=modality)
            X_refit_proc, y_refit_proc, _ = builder.fit_transform_validated(X_refit, y_refit)
            y_refit_arr = np.asarray(y_refit_proc)
            resolved_cw = "balanced" if builder.class_weights_ is not None else "none"
            resampling_ops = [
                s.operation
                for s in resolved_spec.steps
                if s.operation in ("random_oversample", "random_undersample", "smote", "smotenc", "borderline_smote", "adasyn", "tabular_jitter", "image_spatial_augment")
            ]
            training_only_resampling = {
                "applied": bool(resampling_ops) or int(len(y_refit_arr)) != int(len(X_refit)),
                "operations": resampling_ops,
                "rows_before": int(len(X_refit)),
                "rows_after": int(len(y_refit_arr)),
                "inference_disabled": True,
            }
            base_est = create_estimator(
                best_candidate.model_family,
                task_type,
                best_candidate.hyperparameters,
                random_seed,
                class_weight=resolved_cw,
            )
            if fit_counter is not None:
                fit_counter["attempted_fits"] = fit_counter.get("attempted_fits", 0) + 1
            if cal_config.get("enabled") and cal_config.get("method") in ("sigmoid", "isotonic"):
                cal_est = _make_calibrated_estimator(base_est, method=str(cal_config["method"]), cv=int(cal_config.get("cv_folds", 3)))
                cal_est.fit(X_refit_proc, y_refit_arr)
                pipeline = Pipeline([("preprocessor", builder.inference_pipeline_), ("model", cal_est)])
            else:
                _fit_estimator_core(
                    estimator=base_est,
                    X_proc=X_refit_proc,
                    y_proc=y_refit_arr,
                    model_family=best_candidate.model_family,
                    task_type=task_type,
                    class_weight_mode=resolved_cw,
                    sample_weights=builder.sample_weights_,
                )
                pipeline = Pipeline([("preprocessor", builder.inference_pipeline_), ("model", base_est)])
        else:
            if cal_config.get("enabled") and cal_config.get("method") in ("sigmoid", "isotonic"):
                prep = build_preprocessor(X_refit, best_candidate.preprocessing, task_type=task_type, random_seed=random_seed)
                base_est = create_estimator(
                    best_candidate.model_family,
                    task_type,
                    best_candidate.hyperparameters,
                    random_seed,
                    class_weight=best_candidate.preprocessing.class_weight,
                )
                cal_est = _make_calibrated_estimator(base_est, method=str(cal_config["method"]), cv=int(cal_config.get("cv_folds", 3)))
                pipeline = Pipeline([("preprocessor", prep), ("model", cal_est)])
                if fit_counter is not None:
                    fit_counter["attempted_fits"] = fit_counter.get("attempted_fits", 0) + 1
                pipeline.fit(X_refit, y_refit)
            else:
                pipeline, _ = fit_serving_pipeline_from_config(
                    X_fit=X_refit,
                    y_fit=y_refit,
                    model_family=best_candidate.model_family,
                    task_type=task_type,
                    params=best_candidate.hyperparameters,
                    preprocessing=best_candidate.preprocessing,
                    random_seed=random_seed,
                    pipeline_spec=None,
                    modality=modality,
                    fit_counter=fit_counter,
                )
            aug_name = getattr(best_candidate.preprocessing, "augmentation", "none")
            training_only_resampling["applied"] = aug_name != "none"
            if aug_name != "none":
                training_only_resampling["operations"] = [aug_name]

        # 3. Single held-out test evaluation
        y_pred = pipeline.predict(X_test)
        y_proba = (
            pipeline.predict_proba(X_test)
            if hasattr(pipeline, "predict_proba") and task_type == "classification"
            else None
        )

    eff_n_classes = n_classes if n_classes > 0 else None
    test_metrics = compute_metrics(
        y_test,
        y_pred,
        task_type=task_type,
        y_proba=y_proba,
        n_classes=eff_n_classes,
    )
    primary_test_val = test_metrics.get(primary_metric)
    if primary_test_val is None or not math.isfinite(primary_test_val):
        raise DatasetValidationError(
            f"Primary metric '{primary_metric}' is undefined on held-out test set."
        )

    diagnostics = _build_diagnostics(y_test, y_pred, task_type=task_type, label_encoder=label_encoder)
    generalization = evaluate_generalization(
        X_refit=X_refit,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        feature_columns=feature_columns,
        cv_mean_score=best_candidate.cv_mean_score,
        val_primary_score=best_candidate.primary_val_score,
        test_metrics=test_metrics,
        task_type=task_type,
        primary_metric=primary_metric,
        n_classes=eff_n_classes,
    )
    diagnostics["generalization"] = generalization
    diagnostics["calibration"] = {
        "config": cal_config,
        "test_calibration": evaluate_classification_calibration(y_test, y_proba, n_classes=n_classes)
        if task_type == "classification"
        else {"available": False},
    }
    diagnostics["regression_uncertainty"] = regression_uncertainty
    diagnostics["perturbation_stability"] = perturbation_stability

    class_names_list = [str(c) for c in label_encoder.classes_] if label_encoder is not None else None
    explanations = compute_shap_explanations(
        pipeline=pipeline,
        model_family=best_candidate.model_family,
        X_background=X_refit,
        X_explain=X_test,
        feature_columns=feature_columns,
        y_explain=y_test,
        class_names=class_names_list,
    )

    # 4. Save self-contained model bundle + standalone preprocessing bundle
    model_dir = artifact_dir / "models" / run_id
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    if model_path.exists():
        raise FileExistsError(f"Model artifact already exists for run '{run_id}'.")

    prep_artifact_path = model_dir / "fitted_preprocessing.joblib"
    input_schema = [
        {
            "name": col,
            "dtype": "numeric"
            if pd.api.types.is_numeric_dtype(X_refit[col]) and not pd.api.types.is_bool_dtype(X_refit[col])
            else "categorical",
        }
        for col in feature_columns
    ]
    lib_versions = _runtime_library_versions()
    class_mapping = (
        {
            "classes": [str(c) for c in label_encoder.classes_],
            "index_to_label": {str(i): str(c) for i, c in enumerate(label_encoder.classes_)},
            "label_to_index": {str(c): int(i) for i, c in enumerate(label_encoder.classes_)},
        }
        if label_encoder is not None
        else None
    )
    binary_pos_class = (
        str(label_encoder.classes_[1])
        if task_type == "classification" and label_encoder is not None and len(label_encoder.classes_) == 2
        else None
    )
    dist_stats = compute_training_distribution_signature(X_refit, modality=modality, feature_columns=feature_columns)
    model_version = f"model-{run_id[:8]}"
    pipeline_version = best_candidate.candidate_id
    dev_metrics = {
        "cv_mean_score": best_candidate.cv_mean_score,
        "cv_std_score": best_candidate.cv_std_score,
        "val_metrics": best_candidate.val_metrics,
        "primary_val_score": best_candidate.primary_val_score,
    }
    feature_eng_summary = {
        "pipeline_spec": resolved_spec.model_dump() if resolved_spec is not None else None,
        "legacy_preprocessing": best_candidate.preprocessing.model_dump(),
        "preprocessing_validation": best_candidate.preprocessing_validation,
    }

    bundle = {
        "bundle_version": "phase5_v1",
        "model_version": model_version,
        "pipeline_version": pipeline_version,
        "run_id": run_id,
        "dataset_fingerprint": dataset_fingerprint,
        "model_family": best_candidate.model_family,
        "task_type": task_type,
        "modality": modality,
        "modality_config": dict(modality_config or {}),
        "feature_columns": feature_columns,
        "input_schema": input_schema,
        "preprocessing_config": best_candidate.preprocessing.model_dump(),
        "pipeline_spec": resolved_spec.model_dump() if resolved_spec is not None else None,
        "feature_engineering_summary": feature_eng_summary,
        "target_transform": {"encoder": "LabelEncoder", "classes": class_mapping["classes"]} if class_mapping else None,
        "class_mapping": class_mapping,
        "binary_positive_class": binary_pos_class,
        "calibration_config": cal_config,
        "regression_uncertainty": regression_uncertainty,
        "random_seed": random_seed,
        "library_versions": lib_versions,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "per_class_metrics": diagnostics.get("per_class_metrics"),
        "training_distribution_stats": dist_stats,
        "training_only_resampling": training_only_resampling,
        "pipeline": pipeline,
        "label_encoder": label_encoder,
    }
    joblib.dump(bundle, model_path)
    model_sha256 = _sha256_file(model_path)

    joblib.dump(
        {
            "bundle_version": "phase5_prep_v1",
            "run_id": run_id,
            "pipeline_version": pipeline_version,
            "modality": modality,
            "modality_config": dict(modality_config or {}),
            "feature_columns": feature_columns,
            "input_schema": input_schema,
            "preprocessing_config": best_candidate.preprocessing.model_dump(),
            "pipeline_spec": resolved_spec.model_dump() if resolved_spec is not None else None,
            "preprocessor": pipeline.named_steps["preprocessor"],
            "training_only_resampling": training_only_resampling,
            "random_seed": random_seed,
            "library_versions": lib_versions,
        },
        prep_artifact_path,
    )

    # 5. Mandatory Training-Serving Parity Verification against reloaded disk bundle
    dev_sample = X_val_dev if len(X_val_dev) > 0 else X_refit
    parity_report = run_training_serving_parity_check(
        bundle=bundle,
        X_dev_sample=dev_sample,
        model_path=model_path,
        reference_pipeline=pipeline,
        sample_image_bytes=sample_image_bytes,
    )
    diagnostics["training_serving_parity"] = parity_report

    # 6. Reliability & Generalization Gate Assessment
    group_audit = audit_group_leakage_risk(
        feature_columns=feature_columns,
        group_column=group_column,
        data_profile=data_profile,
        duplicate_report=duplicate_report,
    )
    diagnostics["group_leakage_audit"] = group_audit

    blocking_issues: List[str] = []
    warnings: List[str] = list(group_audit.get("warnings") or [])
    if not parity_report["passed"]:
        blocking_issues.extend([f"Training-serving parity failure: {r}" for r in parity_report.get("blocking_reasons") or ["Parity failed."]])
    if group_audit.get("critical_leakage_detected"):
        blocking_issues.append("Critical split/identifier leakage detected across features or partitions.")
    if not beats_baseline_ok:
        blocking_issues.append("Selected model did not meaningfully outperform baseline.")
    if perturbation_stability.get("available") and not perturbation_stability.get("stable", True):
        warnings.append(str(perturbation_stability.get("warning") or "Elevated perturbation sensitivity detected."))
    if float(generalization.get("val_to_test_drop") or 0.0) > 0.12:
        warnings.append(f"Large validation-to-test generalization gap ({generalization.get('val_to_test_drop'):.4f}).")

    reliability_passed = len(blocking_issues) == 0
    if not beats_baseline_ok:
        approval_state = "no_satisfactory_model"
    elif reliability_passed:
        approval_state = "ready_for_approval"
    else:
        approval_state = "reliability_validation_failed"

    reliability_report = {
        "reliability_passed": reliability_passed,
        "approval_state": approval_state,
        "blocking_issues": blocking_issues,
        "warnings": warnings,
        "training_serving_parity": parity_report,
        "generalization": generalization,
        "calibration": diagnostics["calibration"],
        "regression_uncertainty": regression_uncertainty,
        "perturbation_stability": perturbation_stability,
        "group_leakage_audit": group_audit,
        "training_only_resampling": training_only_resampling,
    }
    diagnostics["reliability_validation"] = reliability_report
    diagnostics["approval_eligibility"] = {
        "eligible": reliability_passed,
        "approval_state": approval_state,
        "blocking_issues": blocking_issues,
        "warnings": warnings,
    }
    diagnostics["model_version"] = model_version
    diagnostics["pipeline_version"] = pipeline_version

    # 7. Save reports & structured exports
    report_dir = artifact_dir / "reports" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    export_dir = report_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    processed_paths = _export_processed_datasets(
        export_dir=export_dir,
        df=df,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        target_column=target_column,
        feature_columns=feature_columns,
        best_candidate=best_candidate,
        resolved_spec=resolved_spec,
        task_type=task_type,
        random_seed=random_seed,
        modality=modality,
    )

    reliability_path = report_dir / "reliability_report.json"
    reliability_path.write_text(json.dumps(reliability_report, indent=2, default=str), encoding="utf-8")

    resource_payload = dict(resource_report or {})
    resource_payload.setdefault("library_versions", lib_versions)
    resource_payload.setdefault("estimator_fits_total", int((fit_counter or {}).get("attempted_fits", 0)))
    resource_path = report_dir / "resource_report.json"
    resource_path.write_text(json.dumps(resource_payload, indent=2, default=str), encoding="utf-8")
    diagnostics["resource_report"] = resource_payload

    prep_cfg_path = export_dir / "preprocessing_config.json"
    prep_cfg_path.write_text(
        json.dumps(
            {
                "pipeline_version": pipeline_version,
                "legacy_preprocessing": best_candidate.preprocessing.model_dump(),
                "pipeline_spec": resolved_spec.model_dump() if resolved_spec is not None else None,
                "training_only_resampling": training_only_resampling,
                "calibration_config": cal_config,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    hist_path = export_dir / "transformation_history.json"
    hist_path.write_text(json.dumps(transformation_history or [], indent=2, default=str), encoding="utf-8")

    profile_path = export_dir / "data_profile.json"
    profile_path.write_text(json.dumps(data_profile or {}, indent=2, default=str), encoding="utf-8")

    diag_export_path = export_dir / "data_diagnosis.json"
    diag_export_path.write_text(json.dumps(data_diagnosis or {}, indent=2, default=str), encoding="utf-8")

    report_md_path = report_dir / "report.md"
    report_json_path = report_dir / "report.json"
    report_md = _build_markdown_report(
        run_id=run_id,
        task_type=task_type,
        primary_metric=primary_metric,
        best_candidate=best_candidate,
        test_metrics=test_metrics,
        explanations=explanations,
        train_val_rows=len(refit_indices),
        test_rows=len(test_indices),
        random_seed=random_seed,
        binary_positive_class=binary_pos_class,
        generalization=generalization,
        reliability=reliability_report,
        per_class_metrics=diagnostics.get("per_class_metrics"),
    )
    report_md_path.write_text(report_md, encoding="utf-8")

    export_paths: Dict[str, str] = {
        "model_bundle": str(model_path),
        "fitted_preprocessing": str(prep_artifact_path),
        "report_md": str(report_md_path),
        "report_json": str(report_json_path),
        "reliability_report": str(reliability_path),
        "resource_report": str(resource_path),
        "preprocessing_config_json": str(prep_cfg_path),
        "transformation_history_json": str(hist_path),
        "data_profile_json": str(profile_path),
        "data_diagnosis_json": str(diag_export_path),
        **processed_paths,
    }
    diagnostics["export_paths"] = export_paths

    report_payload = {
        "run_id": run_id,
        "model_version": model_version,
        "pipeline_version": pipeline_version,
        "dataset_fingerprint": dataset_fingerprint,
        "task_type": task_type,
        "primary_metric": primary_metric,
        "modality": modality,
        "modality_config": dict(modality_config or {}),
        "binary_positive_class": binary_pos_class,
        "selected_candidate": best_candidate.model_dump(),
        "test_metrics": test_metrics,
        "diagnostics": diagnostics,
        "generalization": generalization,
        "reliability": reliability_report,
        "explanations": explanations,
        "input_schema": input_schema,
        "random_seed": random_seed,
        "library_versions": lib_versions,
        "train_val_rows": len(refit_indices),
        "test_rows": len(test_indices),
        "export_paths": export_paths,
    }
    report_json_path.write_text(json.dumps(report_payload, indent=2, default=str), encoding="utf-8")

    # Track in local MLflow
    tracking_uri = mlflow_tracking_uri or (artifact_dir / "mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("automl-agent")
    with mlflow.start_run(run_name=f"run-{run_id[:8]}") as mlf_run:
        mlflow.log_params(
            {
                "run_id": run_id,
                "task_type": task_type,
                "primary_metric": primary_metric,
                "model_family": best_candidate.model_family,
                "calibration_method": str(cal_config.get("method", "none")),
                "random_seed": random_seed,
                **{f"hp_{k}": v for k, v in best_candidate.hyperparameters.items()},
            }
        )
        mlflow.log_metric(f"val_{primary_metric}", best_candidate.primary_val_score)
        for m_name, m_val in test_metrics.items():
            if m_val is not None:
                mlflow.log_metric(f"test_{m_name}", float(m_val))
        mlflow.log_artifact(str(report_md_path), artifact_path="reports")
        mlflow.log_artifact(str(report_json_path), artifact_path="reports")
        mlflow.log_artifact(str(reliability_path), artifact_path="reports")
        mlflow_run_id = mlf_run.info.run_id

    return {
        "model_version": model_version,
        "pipeline_version": pipeline_version,
        "test_metrics": test_metrics,
        "diagnostics": diagnostics,
        "generalization": generalization,
        "reliability_validation": reliability_report,
        "training_serving_parity": parity_report,
        "explanations": explanations,
        "input_schema": input_schema,
        "modality": modality,
        "modality_config": dict(modality_config or {}),
        "model_artifact_path": str(model_path),
        "model_sha256": model_sha256,
        "fitted_preprocessing_path": str(prep_artifact_path),
        "report_md_path": str(report_md_path),
        "report_json_path": str(report_json_path),
        "reliability_report_path": str(reliability_path),
        "resource_report_path": str(resource_path),
        "export_paths": export_paths,
        "mlflow_run_id": mlflow_run_id,
    }
