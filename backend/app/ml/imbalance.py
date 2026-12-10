import math
from typing import Any, Dict, List, Optional, Tuple, Union

from imblearn.base import BaseSampler
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, RandomOverSampler, SMOTE, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from app.ml.cleaners import MAX_KNN_IMPUTE_CELLS, PreprocessingValidationError, assert_no_missing_target

CLASSIFICATION_RESAMPLING_STRATEGIES = {
    "random_oversample",
    "random_undersample",
    "smote",
    "smotenc",
    "borderline_smote",
    "adasyn",
}


def analyze_class_distribution(y: Any) -> Dict[str, Any]:
    """Summarize per-class frequencies and imbalance ratio for classification labels."""
    series = pd.Series(y)
    vc = series.value_counts(sort=True)
    counts = {str(k): int(v) for k, v in vc.items()}
    if vc.empty:
        return {"counts": {}, "min_count": 0, "max_count": 0, "imbalance_ratio": 1.0}
    min_c = int(vc.min())
    max_c = int(vc.max())
    return {
        "counts": counts,
        "min_count": min_c,
        "max_count": max_c,
        "imbalance_ratio": round(max_c / max(min_c, 1), 4),
    }


def compute_imbalance_weights(
    y_train: Any,
    *,
    task_type: str = "classification",
    mode: str = "class_weight",
) -> Tuple[Optional[Dict[str, float]], np.ndarray]:
    """Compute balanced class weights or sample weights strictly for classification training data."""
    if task_type != "classification":
        raise PreprocessingValidationError(
            f"Imbalance weighting strategy '{mode}' is only valid for classification tasks (got '{task_type}')."
        )
    assert_no_missing_target(y_train)
    y_arr = np.asarray(y_train)
    classes = np.unique(y_arr)
    if len(classes) < 2:
        raise PreprocessingValidationError("At least 2 target classes are required to compute class weights.")
    cw_arr = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    class_weight_map = {str(c): round(float(w), 6) for c, w in zip(classes, cw_arr)}
    sw_arr = compute_sample_weight(class_weight="balanced", y=y_arr).astype(np.float64)
    return class_weight_map, sw_arr


def resolve_sampling_strategy(
    y: np.ndarray,
    *,
    sampling_ratio: Optional[float] = None,
    target_counts: Optional[Dict[Any, int]] = None,
    is_undersample: bool = False,
    max_augmentation_ratio: float = 3.0,
    max_generated_samples: int = 5000,
) -> Tuple[Union[str, Dict[Any, int]], Dict[Any, int]]:
    """Build bounded sampling target dictionary honoring partial sampling ratios cleanly."""
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise PreprocessingValidationError("Classification resampling requires at least 2 distinct classes.")

    orig_counts = {c: int(cnt) for c, cnt in zip(classes, counts)}
    majority_n = int(counts.max())
    minority_n = int(counts.min())

    if target_counts is not None:
        resolved: Dict[Any, int] = {}
        for cls_raw, req in target_counts.items():
            matched = next((c for c in classes if str(c) == str(cls_raw)), None)
            if matched is None:
                raise PreprocessingValidationError(f"Unknown target class '{cls_raw}' in target_counts.")
            if int(req) <= 0:
                raise PreprocessingValidationError("Target class sample count must be strictly positive.")
            resolved[matched] = int(req)
        for c in classes:
            resolved.setdefault(c, orig_counts[c])
        return resolved, orig_counts

    if is_undersample:
        ratio = float(sampling_ratio) if sampling_ratio is not None else 1.0
        if not (0.1 <= ratio <= 1.0):
            raise PreprocessingValidationError("sampling_ratio must be in [0.1, 1.0].")
        target_maj = max(minority_n, int(round(minority_n / ratio)))
        resolved_under = {c: min(orig_counts[c], target_maj) for c in classes}
        return resolved_under, orig_counts

    ratio = float(sampling_ratio) if sampling_ratio is not None else 1.0
    if not (0.1 <= ratio <= 1.0):
        raise PreprocessingValidationError("sampling_ratio must be in [0.1, 1.0].")

    desired_target = max(minority_n, int(round(majority_n * ratio)))
    budget_by_ratio = max(0, int(math.floor((float(max_augmentation_ratio) - 1.0) * len(y))))
    total_add_budget = min(int(max_generated_samples), budget_by_ratio)

    raw_adds: Dict[Any, int] = {}
    for c in classes:
        orig_n = orig_counts[c]
        if desired_target > orig_n and orig_n < majority_n:
            raw_adds[c] = desired_target - orig_n

    total_needed = sum(raw_adds.values())
    if total_needed > int(max_generated_samples):
        raise PreprocessingValidationError(
            f"Requested resampling generates {total_needed} sample(s), exceeding resource_limits.max_generated_samples ({max_generated_samples})."
        )
    if total_needed > total_add_budget and total_needed > 0:
        scale = total_add_budget / float(total_needed)
        resolved_over = {
            c: orig_counts[c] + (int(math.floor(raw_adds[c] * scale)) if c in raw_adds else 0)
            for c in classes
        }
    else:
        resolved_over = {c: orig_counts[c] + raw_adds.get(c, 0) for c in classes}
    return resolved_over, orig_counts


class ImbalanceResamplerStep(BaseSampler):
    """Training-only imbalanced-learn resampler supporting SMOTE/SMOTENC/Borderline/ADASYN/Random samplers with lineage."""

    _sampling_type = "bypass"

    def __init__(
        self,
        strategy: str = "smote",
        task_type: str = "classification",
        sampling_ratio: Optional[float] = None,
        target_counts: Optional[Dict[Any, int]] = None,
        k_neighbors: int = 5,
        categorical_columns: Optional[List[str]] = None,
        max_augmentation_ratio: float = 3.0,
        max_generated_samples: int = 5000,
        max_nn_cells: int = MAX_KNN_IMPUTE_CELLS,
        borderline_kind: str = "borderline-1",
        random_state: int = 42,
        sampling_strategy: Any = "auto",
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.strategy = strategy
        self.task_type = task_type
        self.sampling_ratio = sampling_ratio
        self.target_counts = target_counts
        self.k_neighbors = k_neighbors
        self.categorical_columns = categorical_columns
        self.max_augmentation_ratio = max_augmentation_ratio
        self.max_generated_samples = max_generated_samples
        self.max_nn_cells = max_nn_cells
        self.borderline_kind = borderline_kind
        self.random_state = random_state

    def fit(self, X: Any, y: Any):  # noqa: N803
        return self

    def fit_resample(self, X: Any, y: Any):  # noqa: N803
        return self._fit_resample(X, y)

    def _fit_resample(self, X: Any, y: Any):  # noqa: N803
        if self.task_type != "classification":
            raise PreprocessingValidationError(
                f"Resampling strategy '{self.strategy}' cannot be applied to '{self.task_type}' targets."
            )
        assert_no_missing_target(y)
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        n_orig = len(df)

        is_under = self.strategy == "random_undersample"
        strategy_dict, orig_counts = resolve_sampling_strategy(
            y_arr,
            sampling_ratio=self.sampling_ratio,
            target_counts=self.target_counts,
            is_undersample=is_under,
            max_augmentation_ratio=self.max_augmentation_ratio,
            max_generated_samples=self.max_generated_samples,
        )

        # Validate missingness, feature types, computational bounds, and nearest-neighbor requirements
        if df.isna().any().any():
            raise PreprocessingValidationError(
                f"Resampling '{self.strategy}' requires missing values to be imputed beforehand."
            )

        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        cat_cols = [c for c in df.columns if c not in num_cols]

        if self.strategy in ("smote", "borderline_smote", "adasyn"):
            if cat_cols:
                raise PreprocessingValidationError(
                    f"Resampling '{self.strategy}' requires all features to be numeric; encode categorical column(s) {cat_cols} or use 'smotenc'."
                )
            cells = int(len(df)) * max(int(df.shape[1]), 1)
            if cells > int(self.max_nn_cells):
                raise PreprocessingValidationError(
                    f"Nearest-neighbor resampling exceeds computational cell limit ({cells} > {self.max_nn_cells})."
                )
        elif self.strategy == "smotenc":
            explicit_cats = [c for c in (self.categorical_columns or cat_cols) if c in df.columns]
            if not explicit_cats:
                raise PreprocessingValidationError(
                    "SMOTENC requires at least one categorical feature; use SMOTE for purely numeric inputs."
                )
            if len(explicit_cats) == df.shape[1]:
                raise PreprocessingValidationError(
                    "SMOTENC requires at least one continuous numeric feature alongside categorical features."
                )
            cat_idx = [list(df.columns).index(c) for c in explicit_cats]
            cells = int(len(df)) * max(int(df.shape[1]), 1)
            if cells > int(self.max_nn_cells):
                raise PreprocessingValidationError(
                    f"SMOTENC exceeds computational cell limit ({cells} > {self.max_nn_cells})."
                )

        if self.strategy in ("smote", "smotenc", "borderline_smote", "adasyn"):
            oversampled_classes = [c for c, tgt_n in strategy_dict.items() if isinstance(strategy_dict, dict) and tgt_n > orig_counts[c]]
            for cls_val in oversampled_classes:
                if orig_counts[cls_val] < int(self.k_neighbors) + 1:
                    raise PreprocessingValidationError(
                        f"Class '{cls_val}' has {orig_counts[cls_val]} training sample(s), which is below minimum "
                        f"nearest-neighbor requirement (k_neighbors={self.k_neighbors} requires >= {int(self.k_neighbors) + 1})."
                    )

        # Build corresponding imbalanced-learn resampler
        if self.strategy == "random_oversample":
            sampler: Any = RandomOverSampler(sampling_strategy=strategy_dict, random_state=self.random_state)
        elif self.strategy == "random_undersample":
            sampler = RandomUnderSampler(sampling_strategy=strategy_dict, random_state=self.random_state)
        elif self.strategy == "smote":
            sampler = SMOTE(sampling_strategy=strategy_dict, k_neighbors=int(self.k_neighbors), random_state=self.random_state)
        elif self.strategy == "smotenc":
            sampler = SMOTENC(
                categorical_features=cat_idx,
                sampling_strategy=strategy_dict,
                k_neighbors=int(self.k_neighbors),
                random_state=self.random_state,
            )
        elif self.strategy == "borderline_smote":
            sampler = BorderlineSMOTE(
                sampling_strategy=strategy_dict,
                k_neighbors=int(self.k_neighbors),
                kind=self.borderline_kind,
                random_state=self.random_state,
            )
        elif self.strategy == "adasyn":
            sampler = ADASYN(
                sampling_strategy=strategy_dict,
                n_neighbors=int(self.k_neighbors),
                random_state=self.random_state,
            )
        else:
            raise PreprocessingValidationError(f"Unsupported resampling strategy '{self.strategy}'.")

        try:
            X_res, y_res = sampler.fit_resample(df, y_arr)
        except Exception as exc:
            raise PreprocessingValidationError(f"Resampling '{self.strategy}' failed: {exc}") from exc

        X_res_df = X_res if isinstance(X_res, pd.DataFrame) else pd.DataFrame(X_res, columns=df.columns)
        X_res_df = X_res_df[df.columns].reset_index(drop=True)
        y_res_arr = np.asarray(y_res)

        # Build complete source-sample lineage
        lineage: List[Dict[str, Any]] = []
        if hasattr(sampler, "sample_indices_"):
            idx_map = [int(i) for i in sampler.sample_indices_]
            for out_idx, src_idx in enumerate(idx_map):
                lineage.append(
                    {
                        "output_row_id": out_idx,
                        "source_row_id": src_idx,
                        "is_synthetic": False,
                        "operation": self.strategy,
                        "seed": self.random_state,
                    }
                )
        else:
            # First n_orig records preserve original training indices in imblearn oversamplers
            for out_idx in range(min(n_orig, len(X_res_df))):
                lineage.append(
                    {
                        "output_row_id": out_idx,
                        "source_row_id": out_idx,
                        "is_synthetic": False,
                        "operation": "original",
                        "seed": self.random_state,
                    }
                )
            if len(X_res_df) > n_orig:
                synth_cols = num_cols if num_cols else list(df.columns)
                orig_num = df[synth_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                synth_num = X_res_df.iloc[n_orig:][synth_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                # Map each synthetic row cleanly to nearest original row in same class
                cls_nn: Dict[Any, Tuple[np.ndarray, NearestNeighbors]] = {}
                for cls_val in np.unique(y_res_arr[n_orig:]):
                    orig_cls_idx = np.where(y_arr == cls_val)[0]
                    nn = NearestNeighbors(n_neighbors=1).fit(orig_num[orig_cls_idx])
                    cls_nn[cls_val] = (orig_cls_idx, nn)
                for offset in range(len(X_res_df) - n_orig):
                    out_idx = n_orig + offset
                    cls_val = y_res_arr[out_idx]
                    orig_cls_idx, nn = cls_nn[cls_val]
                    _, ind = nn.kneighbors(synth_num[offset : offset + 1])
                    anchor_idx = int(orig_cls_idx[int(ind[0, 0])])
                    lineage.append(
                        {
                            "output_row_id": out_idx,
                            "source_row_id": anchor_idx,
                            "is_synthetic": True,
                            "operation": self.strategy,
                            "seed": self.random_state,
                        }
                    )

        self.lineage_ = lineage
        self.synthetic_constraint_violations_ = 0
        return X_res_df, y_res_arr
