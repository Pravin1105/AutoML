import math
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss as sk_log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import label_binarize

from app.schemas.dataset import PrimaryMetric, TaskType

METRIC_DIRECTIONS: Dict[str, Literal["maximize", "minimize"]] = {
    "f1": "maximize",
    "macro_f1": "maximize",
    "weighted_f1": "maximize",
    "precision": "maximize",
    "recall": "maximize",
    "accuracy": "maximize",
    "roc_auc": "maximize",
    "pr_auc": "maximize",
    "brier_score": "minimize",
    "log_loss": "minimize",
    "ece": "minimize",
    "r2": "maximize",
    "mae": "minimize",
    "rmse": "minimize",
}


def get_metric_direction(metric: PrimaryMetric) -> Literal["maximize", "minimize"]:
    return METRIC_DIRECTIONS[metric]


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> Optional[float]:
    """Compute top-class Expected Calibration Error (ECE) on predicted probabilities."""
    arr_true = np.asarray(y_true)
    probs = np.asarray(y_proba, dtype=float)
    if arr_true.size == 0 or probs.ndim != 2 or probs.shape[0] != arr_true.size:
        return None
    confidences = np.max(probs, axis=1)
    pred_labels = np.argmax(probs, axis=1)
    correct = (pred_labels == arr_true).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(arr_true.size)
    for idx in range(n_bins):
        low, high = float(bin_edges[idx]), float(bin_edges[idx + 1])
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count > 0:
            ece += (count / total) * abs(float(np.mean(correct[in_bin])) - float(np.mean(confidences[in_bin])))
    return _finite_or_none(ece)


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[Sequence[Any]] = None,
    n_classes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return per-class precision, recall, F1, and support without class omission."""
    arr_true = np.asarray(y_true)
    arr_pred = np.asarray(y_pred)
    unique_observed = sorted(set(arr_true.tolist()) | set(arr_pred.tolist()))
    if n_classes is not None and n_classes > 0 and all(isinstance(v, (int, np.integer)) for v in unique_observed):
        labels = list(range(int(n_classes)))
    elif class_names is not None and len(class_names) > 0:
        labels = list(range(len(class_names))) if all(isinstance(v, (int, np.integer)) for v in unique_observed) else list(class_names)
    else:
        labels = unique_observed
    if not labels:
        return []
    precs = precision_score(arr_true, arr_pred, labels=labels, average=None, zero_division=0)
    recs = recall_score(arr_true, arr_pred, labels=labels, average=None, zero_division=0)
    f1s = f1_score(arr_true, arr_pred, labels=labels, average=None, zero_division=0)
    rows: List[Dict[str, Any]] = []
    for i, lbl in enumerate(labels):
        display_lbl = (
            str(class_names[int(lbl)])
            if class_names is not None and isinstance(lbl, (int, np.integer)) and 0 <= int(lbl) < len(class_names)
            else str(lbl)
        )
        rows.append(
            {
                "class_index": int(lbl) if isinstance(lbl, (int, np.integer)) else i,
                "label": display_lbl,
                "support": int(np.sum(arr_true == lbl)),
                "precision": round(float(precs[i]), 6),
                "recall": round(float(recs[i]), 6),
                "f1": round(float(f1s[i]), 6),
            }
        )
    return rows


def compute_regression_residual_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Summarize regression residual distribution and error slices across target terciles."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    res = yt - yp
    if yt.size == 0:
        return {}
    abs_res = np.abs(res)
    summary: Dict[str, Any] = {
        "residual_mean": round(float(np.mean(res)), 6),
        "residual_std": round(float(np.std(res)), 6),
        "residual_q05": round(float(np.quantile(res, 0.05)), 6),
        "residual_q50": round(float(np.quantile(res, 0.50)), 6),
        "residual_q95": round(float(np.quantile(res, 0.95)), 6),
        "abs_error_q90": round(float(np.quantile(abs_res, 0.90)), 6),
        "max_abs_error": round(float(np.max(abs_res)), 6),
        "tercile_mae": {},
    }
    if yt.size >= 9 and float(np.std(yt)) > 0:
        q33, q66 = np.quantile(yt, [1.0 / 3.0, 2.0 / 3.0])
        masks = {
            "low_target": yt <= q33,
            "mid_target": (yt > q33) & (yt <= q66),
            "high_target": yt > q66,
        }
        summary["tercile_mae"] = {
            name: round(float(np.mean(abs_res[mask])), 6)
            for name, mask in masks.items()
            if int(np.sum(mask)) > 0
        }
    return summary


def is_better_score(
    candidate_score: float,
    reference_score: float,
    metric: PrimaryMetric,
) -> bool:
    """Return True if candidate_score is strictly better than reference_score."""
    if get_metric_direction(metric) == "maximize":
        return candidate_score > reference_score
    return candidate_score < reference_score


def _finite_or_none(value: float) -> Optional[float]:
    val = float(value)
    return val if math.isfinite(val) else None


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: TaskType,
    y_proba: Optional[np.ndarray] = None,
    n_classes: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Compute evaluation metrics with explicit class averaging and finite-value checks.

    Binary classification positive-class semantics:
        Targets are encoded via ``sklearn.preprocessing.LabelEncoder`` fitted on the
        training split, which orders unique class labels lexicographically so
        ``classes_[0]`` maps to ``0`` (negative) and ``classes_[1]`` maps to ``1``
        (positive). Binary ``f1``, ``precision``, ``recall``, and ``roc_auc`` treat
        encoded label ``1`` (``classes_[1]``) as the positive class.
    """
    if task_type == "classification":
        unique_true = np.unique(y_true)
        effective_classes = n_classes if n_classes is not None else int(len(unique_true))

        if effective_classes <= 2:
            average = "binary"
            pos_label = 1
            if not set(unique_true.tolist()).issubset({0, 1}) or not set(np.unique(y_pred).tolist()).issubset({0, 1}):
                average = "weighted"
                f1_val = f1_score(y_true, y_pred, average=average, zero_division=0)
                prec_val = precision_score(y_true, y_pred, average=average, zero_division=0)
                rec_val = recall_score(y_true, y_pred, average=average, zero_division=0)
            else:
                f1_val = f1_score(y_true, y_pred, average="binary", pos_label=pos_label, zero_division=0)
                prec_val = precision_score(y_true, y_pred, average="binary", pos_label=pos_label, zero_division=0)
                rec_val = recall_score(y_true, y_pred, average="binary", pos_label=pos_label, zero_division=0)
        else:
            f1_val = f1_score(y_true, y_pred, average="weighted", zero_division=0)
            prec_val = precision_score(y_true, y_pred, average="weighted", zero_division=0)
            rec_val = recall_score(y_true, y_pred, average="weighted", zero_division=0)

        macro_f1_val = f1_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1_val = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics: Dict[str, Optional[float]] = {
            "f1": _finite_or_none(f1_val),
            "macro_f1": _finite_or_none(macro_f1_val),
            "weighted_f1": _finite_or_none(weighted_f1_val),
            "precision": _finite_or_none(prec_val),
            "recall": _finite_or_none(rec_val),
            "accuracy": _finite_or_none(accuracy_score(y_true, y_pred)),
            "roc_auc": None,
            "pr_auc": None,
            "brier_score": None,
            "log_loss": None,
            "ece": None,
        }
        if y_proba is not None and len(unique_true) >= 2:
            probs = np.clip(np.asarray(y_proba, dtype=float), 1e-15, 1.0 - 1e-15)
            row_sums = probs.sum(axis=1, keepdims=True)
            row_sums[row_sums <= 0.0] = 1.0
            probs = probs / row_sums
            try:
                if effective_classes == 2 and probs.shape[1] >= 2:
                    metrics["roc_auc"] = _finite_or_none(roc_auc_score(y_true, probs[:, 1]))
                    if set(unique_true.tolist()).issubset({0, 1}):
                        metrics["pr_auc"] = _finite_or_none(average_precision_score(y_true, probs[:, 1]))
                        metrics["brier_score"] = _finite_or_none(brier_score_loss(y_true, probs[:, 1]))
                elif effective_classes > 2 and probs.shape[1] == effective_classes:
                    labels_range = list(range(effective_classes))
                    metrics["roc_auc"] = _finite_or_none(
                        roc_auc_score(
                            y_true,
                            probs,
                            multi_class="ovr",
                            average="weighted",
                            labels=labels_range,
                        )
                    )
                    y_bin = label_binarize(y_true, classes=labels_range)
                    present_cols = np.sum(y_bin, axis=0) > 0
                    if int(np.sum(present_cols)) >= 2:
                        metrics["pr_auc"] = _finite_or_none(
                            average_precision_score(y_bin[:, present_cols], probs[:, present_cols], average="weighted")
                        )
                    metrics["brier_score"] = _finite_or_none(
                        float(np.mean(np.sum((probs - y_bin) ** 2, axis=1)))
                    )
            except ValueError:
                pass
            try:
                labels_arg = list(range(probs.shape[1])) if probs.shape[1] >= effective_classes else None
                metrics["log_loss"] = _finite_or_none(sk_log_loss(y_true, probs, labels=labels_arg))
            except ValueError:
                metrics["log_loss"] = None
            try:
                metrics["ece"] = compute_expected_calibration_error(y_true, probs)
            except ValueError:
                metrics["ece"] = None
        return metrics

    return {
        "mae": _finite_or_none(mean_absolute_error(y_true, y_pred)),
        "rmse": _finite_or_none(root_mean_squared_error(y_true, y_pred)),
        "r2": _finite_or_none(r2_score(y_true, y_pred)),
    }
