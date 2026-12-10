import math
from typing import Any, Dict, List, Optional, Tuple

from imblearn.base import BaseSampler
import numpy as np
import pandas as pd

from app.ml.cleaners import PreprocessingValidationError, assert_no_missing_target
from app.schemas.dataset import TaskType
from app.schemas.ml import ModelFamily, PreprocessingConfig

MAX_AUGMENTED_ADDED_ROWS = 5000


def _numeric_and_continuous_columns(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return all numeric feature columns and continuous (>2 unique) numeric columns."""
    num_cols: List[str] = []
    cont_cols: List[str] = []
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            num_cols.append(col)
            if int(series.nunique(dropna=True)) > 2:
                cont_cols.append(col)
    return num_cols, cont_cols


def _append_augmented_rows(
    X: pd.DataFrame,
    y: np.ndarray,
    extra_rows_df: pd.DataFrame,
    extra_y: np.ndarray,
) -> Tuple[pd.DataFrame, np.ndarray]:
    if extra_rows_df.empty or len(extra_y) == 0:
        return X, y
    extra_aligned = extra_rows_df.reindex(columns=X.columns).copy()
    for col in X.columns:
        try:
            if pd.api.types.is_float_dtype(X[col]):
                extra_aligned[col] = pd.to_numeric(extra_aligned[col], errors="coerce").astype(X[col].dtype)
        except Exception:
            pass
    X_out = pd.concat([X.reset_index(drop=True), extra_aligned.reset_index(drop=True)], ignore_index=True)
    y_out = np.concatenate([y, extra_y])
    return X_out, y_out


def _minority_target_counts(
    y: np.ndarray,
    max_total_add: int,
) -> List[Tuple[int, int]]:
    """Return (class_label, add_count) pairs bringing minority classes toward majority safely."""
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return []
    majority = int(counts.max())
    raw_needs = []
    for cls, cnt in zip(classes, counts):
        cap_cls = min(majority, int(cnt) * 4)
        need = max(0, cap_cls - int(cnt))
        if need > 0:
            raw_needs.append((int(cls), need))
    if not raw_needs:
        return []
    total_need = sum(need for _, need in raw_needs)
    if total_need <= max_total_add:
        return raw_needs
    scale = max_total_add / float(total_need)
    scaled = [(cls, max(1, int(math.floor(need * scale)))) for cls, need in raw_needs]
    return scaled


def _augment_minority_oversample(
    X: pd.DataFrame,
    y: np.ndarray,
    rng: np.random.RandomState,
    max_total_add: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    targets = _minority_target_counts(y, max_total_add=max_total_add)
    if not targets:
        return X, y
    picked: List[np.ndarray] = []
    extra_y_parts: List[np.ndarray] = []
    for cls, add_n in targets:
        cls_idx = np.where(y == cls)[0]
        if cls_idx.size == 0:
            continue
        chosen = rng.choice(cls_idx, size=add_n, replace=True)
        picked.append(chosen)
        extra_y_parts.append(np.full(add_n, cls, dtype=y.dtype))
    if not picked:
        return X, y
    idx_all = np.concatenate(picked)
    return _append_augmented_rows(X, y, X.iloc[idx_all].copy(), np.concatenate(extra_y_parts))


def _augment_minority_jitter(
    X: pd.DataFrame,
    y: np.ndarray,
    rng: np.random.RandomState,
    max_total_add: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Synthesize minority training samples via same-class neighbor interpolation + bounded jitter."""
    targets = _minority_target_counts(y, max_total_add=max_total_add)
    if not targets:
        return X, y
    num_cols, cont_cols = _numeric_and_continuous_columns(X)
    if not num_cols:
        return _augment_minority_oversample(X, y, rng=rng, max_total_add=max_total_add)

    num_df = X[num_cols].apply(pd.to_numeric, errors="coerce")
    meds = num_df.median().fillna(0.0)
    num_arr = num_df.fillna(meds).to_numpy(dtype=np.float64)
    col_stds = np.std(num_arr, axis=0)
    cont_mask = np.array([c in set(cont_cols) and col_stds[idx] > 1e-12 for idx, c in enumerate(num_cols)], dtype=bool)

    extra_rows_list: List[pd.DataFrame] = []
    extra_y_parts: List[np.ndarray] = []
    for cls, add_n in targets:
        cls_idx = np.where(y == cls)[0]
        if cls_idx.size == 0:
            continue
        anchors = rng.choice(cls_idx, size=add_n, replace=True)
        mates = rng.choice(cls_idx, size=add_n, replace=True)
        synth_df = X.iloc[anchors].copy().reset_index(drop=True)
        base_vals = num_arr[anchors]
        mate_vals = num_arr[mates]
        alpha = rng.uniform(0.1, 0.85, size=(add_n, 1))
        interp = base_vals + alpha * (mate_vals - base_vals)
        if cont_mask.any():
            noise = rng.normal(0.0, 0.02, size=(add_n, int(cont_mask.sum()))) * col_stds[cont_mask]
            interp[:, cont_mask] += noise
            for j_idx, col_name in enumerate(num_cols):
                if cont_mask[j_idx]:
                    synth_df[col_name] = interp[:, j_idx]
        extra_rows_list.append(synth_df)
        extra_y_parts.append(np.full(add_n, cls, dtype=y.dtype))

    if not extra_rows_list:
        return X, y
    return _append_augmented_rows(X, y, pd.concat(extra_rows_list, ignore_index=True), np.concatenate(extra_y_parts))


def _augment_gaussian_jitter(
    X: pd.DataFrame,
    y: np.ndarray,
    rng: np.random.RandomState,
    max_total_add: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate seed-reproducible noise-perturbed training copies for continuous features."""
    _, cont_cols = _numeric_and_continuous_columns(X)
    if not cont_cols or len(X) < 4:
        return X, y
    n_add = min(max_total_add, max(4, len(X) // 2))
    chosen = rng.choice(len(X), size=n_add, replace=True)
    synth_df = X.iloc[chosen].copy().reset_index(drop=True)
    num_df = synth_df[cont_cols].apply(pd.to_numeric, errors="coerce")
    full_std = X[cont_cols].apply(pd.to_numeric, errors="coerce").std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    vals = num_df.to_numpy(dtype=np.float64)
    noise = rng.normal(0.0, 0.05, size=vals.shape) * full_std[None, :]
    finite_mask = np.isfinite(vals)
    vals[finite_mask] = vals[finite_mask] + noise[finite_mask]
    for j, col_name in enumerate(cont_cols):
        synth_df[col_name] = vals[:, j]
    return _append_augmented_rows(X, y, synth_df, y[chosen])


def augment_image_spatial_batch(
    X: pd.DataFrame,
    y: np.ndarray,
    rng: np.random.RandomState,
    max_total_add: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Apply small border-safe shifts and brightness jitter on extracted grid_* image features."""
    grid_cols = sorted(
        [c for c in X.columns if str(c).startswith("grid_") and str(c)[5:].isdigit()],
        key=lambda c: int(str(c)[5:]),
    )
    if not grid_cols:
        return X, y
    grid_size = int(round(math.sqrt(len(grid_cols))))
    if grid_size * grid_size != len(grid_cols) or grid_size < 8 or len(X) < 4:
        return X, y

    classes, counts = np.unique(y, return_counts=True)
    targets = _minority_target_counts(y, max_total_add=max_total_add)
    if targets:
        picked = []
        extra_y_parts = []
        for cls, add_n in targets:
            cls_idx = np.where(y == cls)[0]
            if cls_idx.size == 0:
                continue
            picked.append(rng.choice(cls_idx, size=add_n, replace=True))
            extra_y_parts.append(np.full(add_n, cls, dtype=y.dtype))
        chosen = np.concatenate(picked) if picked else np.asarray([], dtype=int)
        extra_y = np.concatenate(extra_y_parts) if extra_y_parts else np.asarray([], dtype=y.dtype)
    else:
        n_add = min(max_total_add, max(4, len(X) // 2))
        chosen = rng.choice(len(X), size=n_add, replace=True)
        extra_y = y[chosen]

    if chosen.size == 0:
        return X, y

    synth_df = X.iloc[chosen].copy().reset_index(drop=True)
    grids = synth_df[grid_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    grids = grids.reshape(-1, grid_size, grid_size)

    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    out_grids = np.empty_like(grids)
    for i in range(len(grids)):
        g = grids[i]
        border_vals = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
        bg = float(np.median(border_vals))
        dy, dx = shifts[int(rng.randint(0, len(shifts)))]
        shifted = np.full((grid_size, grid_size), bg, dtype=np.float32)
        src_y0 = max(0, -dy)
        src_y1 = grid_size - max(0, dy)
        src_x0 = max(0, -dx)
        src_x1 = grid_size - max(0, dx)
        dst_y0 = max(0, dy)
        dst_y1 = grid_size - max(0, -dy)
        dst_x0 = max(0, dx)
        dst_x1 = grid_size - max(0, -dx)
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = g[src_y0:src_y1, src_x0:src_x1]
        gain = float(rng.uniform(0.92, 1.08))
        out_grids[i] = np.clip(bg + (shifted - bg) * gain, 0.0, 1.0)

    flat_grids = out_grids.reshape(len(grids), len(grid_cols))
    for j, col in enumerate(grid_cols):
        synth_df[col] = flat_grids[:, j]

    if "gray_mean" in synth_df.columns:
        synth_df["gray_mean"] = np.mean(flat_grids, axis=1)
    if "gray_std" in synth_df.columns:
        synth_df["gray_std"] = np.std(flat_grids, axis=1)
    if "gray_p10" in synth_df.columns:
        synth_df["gray_p10"] = np.percentile(flat_grids, 10, axis=1)
    if "gray_p50" in synth_df.columns:
        synth_df["gray_p50"] = np.percentile(flat_grids, 50, axis=1)
    if "gray_p90" in synth_df.columns:
        synth_df["gray_p90"] = np.percentile(flat_grids, 90, axis=1)

    return _append_augmented_rows(X, y, synth_df, extra_y)


def apply_training_augmentation(
    X_train_fold: pd.DataFrame,
    y_train_fold: np.ndarray,
    *,
    task_type: TaskType,
    preprocessing: PreprocessingConfig,
    model_family: Optional[ModelFamily] = None,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Apply seed-reproducible augmentation/resampling strictly to training-fold data."""
    aug = getattr(preprocessing, "augmentation", "none")
    if aug == "none" or model_family == "dummy_baseline" or len(X_train_fold) < 4:
        return X_train_fold, y_train_fold

    rng = np.random.RandomState(int(random_seed))
    max_add = min(MAX_AUGMENTED_ADDED_ROWS, max(4, int(1.5 * len(X_train_fold))))

    if aug == "minority_oversample":
        if task_type != "classification":
            return X_train_fold, y_train_fold
        return _augment_minority_oversample(X_train_fold, y_train_fold, rng=rng, max_total_add=max_add)

    if aug == "minority_jitter":
        if task_type != "classification":
            return X_train_fold, y_train_fold
        return _augment_minority_jitter(X_train_fold, y_train_fold, rng=rng, max_total_add=max_add)

    if aug == "gaussian_jitter":
        return _augment_gaussian_jitter(X_train_fold, y_train_fold, rng=rng, max_total_add=max_add)

    if aug == "image_spatial":
        if task_type != "classification":
            return X_train_fold, y_train_fold
        return augment_image_spatial_batch(X_train_fold, y_train_fold, rng=rng, max_total_add=max_add)

    return X_train_fold, y_train_fold


def validate_synthetic_constraints(
    X_orig: pd.DataFrame,
    X_synth: pd.DataFrame,
    *,
    preserve_bounds: bool = True,
) -> int:
    """Count domain constraint violations in generated rows (NaNs/Infs, unseen categories, range breaches)."""
    if X_synth.empty:
        return 0
    violations = 0
    for col in X_orig.columns:
        orig_s = X_orig[col]
        synth_s = X_synth[col]
        if pd.api.types.is_numeric_dtype(orig_s) and not pd.api.types.is_bool_dtype(orig_s):
            s_num = pd.to_numeric(synth_s, errors="coerce").to_numpy(dtype=float)
            orig_finite = pd.to_numeric(orig_s, errors="coerce").dropna().to_numpy(dtype=float)
            bad_nan_inf = int((~np.isfinite(s_num)).sum()) if not orig_s.isna().any() else int(np.isinf(s_num).sum())
            violations += bad_nan_inf
            if preserve_bounds and orig_finite.size > 0:
                cmin, cmax = float(np.min(orig_finite)), float(np.max(orig_finite))
                finite_s = s_num[np.isfinite(s_num)]
                violations += int(((finite_s < cmin - 1e-6) | (finite_s > cmax + 1e-6)).sum())
        else:
            allowed = set(orig_s.dropna().astype(str).unique().tolist())
            if allowed:
                synth_vals = synth_s.dropna().astype(str)
                violations += int((~synth_vals.isin(allowed)).sum())
    return violations


class TabularAugmenterSampler(BaseSampler):
    """Training-only imblearn sampler providing controlled bootstrap, noise, interpolation, and minority generation with lineage."""

    _sampling_type = "bypass"

    def __init__(
        self,
        method: str = "tabular_bootstrap",
        *,
        task_type: str = "classification",
        noise_scale: float = 0.05,
        sampling_ratio: Optional[float] = None,
        preserve_bounds: bool = True,
        round_integers: bool = True,
        match_categorical: bool = True,
        regression_label_policy: Optional[str] = None,
        justification: Optional[str] = None,
        max_augmentation_ratio: float = 3.0,
        max_generated_samples: int = MAX_AUGMENTED_ADDED_ROWS,
        random_state: int = 42,
        sampling_strategy: Any = "auto",
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.method = method
        self.task_type = task_type
        self.noise_scale = noise_scale
        self.sampling_ratio = sampling_ratio
        self.preserve_bounds = preserve_bounds
        self.round_integers = round_integers
        self.match_categorical = match_categorical
        self.regression_label_policy = regression_label_policy
        self.justification = justification
        self.max_augmentation_ratio = max_augmentation_ratio
        self.max_generated_samples = max_generated_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Any):  # noqa: N803
        return self

    def fit_resample(self, X: Any, y: Any):  # noqa: N803
        return self._fit_resample(X, y)

    def _fit_resample(self, X: Any, y: Any):  # noqa: N803
        assert_no_missing_target(y)
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        n_orig = len(df)
        if n_orig < 2:
            raise PreprocessingValidationError("Tabular augmentation requires at least 2 training samples.")

        if self.task_type == "regression":
            if self.method == "tabular_minority_synthetic":
                raise PreprocessingValidationError(
                    "Minority-class synthetic generation is only valid for classification targets."
                )
            if (
                self.regression_label_policy not in ("identity_clone", "local_interpolation")
                or not (self.justification and self.justification.strip())
            ):
                raise PreprocessingValidationError(
                    f"Tabular augmentation '{self.method}' on regression targets requires a justified "
                    "'regression_label_policy' ('identity_clone' or 'local_interpolation') and documented justification."
                )

        rng = np.random.RandomState(int(self.random_state))
        ratio_cap = max(0, int(math.floor((float(self.max_augmentation_ratio) - 1.0) * n_orig)))
        max_add = min(int(self.max_generated_samples), ratio_cap)
        lineage: List[Dict[str, Any]] = [
            {"output_row_id": i, "source_row_id": i, "is_synthetic": False, "operation": "original", "seed": self.random_state}
            for i in range(n_orig)
        ]
        if max_add == 0:
            self.lineage_ = lineage
            self.synthetic_constraint_violations_ = 0
            return df.reset_index(drop=True), y_arr

        num_cols, cont_cols = _numeric_and_continuous_columns(df)
        int_cols = [c for c in num_cols if pd.api.types.is_integer_dtype(df[c])]
        cat_cols = [c for c in df.columns if c not in num_cols]
        col_bounds: Dict[str, Tuple[float, float]] = {}
        for c in num_cols:
            vals = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy(dtype=float)
            if vals.size > 0:
                col_bounds[c] = (float(np.min(vals)), float(np.max(vals)))

        if self.method == "tabular_bootstrap":
            add_n = min(max_add, max(1, int(round(n_orig * (float(self.sampling_ratio or 1.0) * 0.5)))))
            chosen = rng.choice(n_orig, size=add_n, replace=True)
            synth_df = df.iloc[chosen].copy().reset_index(drop=True)
            extra_y = y_arr[chosen]
            for j, src_idx in enumerate(chosen):
                lineage.append(
                    {
                        "output_row_id": n_orig + j,
                        "source_row_id": int(src_idx),
                        "is_synthetic": True,
                        "operation": self.method,
                        "seed": self.random_state,
                    }
                )
        elif self.method == "tabular_noise_injection":
            add_n = min(max_add, max(1, int(round(n_orig * (float(self.sampling_ratio or 1.0) * 0.5)))))
            chosen = rng.choice(n_orig, size=add_n, replace=True)
            synth_df = df.iloc[chosen].copy().reset_index(drop=True)
            stds = df[cont_cols].apply(pd.to_numeric, errors="coerce").std(ddof=0).fillna(0.0).to_dict() if cont_cols else {}
            for col in cont_cols:
                s = pd.to_numeric(synth_df[col], errors="coerce").to_numpy(dtype=np.float64)
                noise = rng.normal(0.0, float(self.noise_scale) * max(float(stds.get(col, 0.0)), 0.0), size=add_n)
                mask = np.isfinite(s)
                s[mask] = s[mask] + noise[mask]
                if self.preserve_bounds and col in col_bounds:
                    s = np.clip(s, col_bounds[col][0], col_bounds[col][1])
                if self.round_integers and col in int_cols:
                    s = np.round(s).astype(np.int64)
                synth_df[col] = s
            extra_y = y_arr[chosen]
            for j, src_idx in enumerate(chosen):
                lineage.append(
                    {
                        "output_row_id": n_orig + j,
                        "source_row_id": int(src_idx),
                        "is_synthetic": True,
                        "operation": self.method,
                        "seed": self.random_state,
                    }
                )
        elif self.method in ("tabular_interpolation", "tabular_minority_synthetic"):
            if self.task_type == "classification":
                targets = _minority_target_counts(y_arr, max_total_add=max_add)
                if not targets and self.method == "tabular_interpolation":
                    classes = np.unique(y_arr)
                    per_c = max(1, min(max_add // max(len(classes), 1), n_orig // max(len(classes), 1)))
                    targets = [(c, per_c) for c in classes]
            else:
                targets = [("__REG__", min(max_add, max(2, n_orig // 2)))]

            synth_rows: List[pd.DataFrame] = []
            extra_y_list: List[np.ndarray] = []
            out_cursor = n_orig
            cat_sigs = (
                df[cat_cols].fillna("__NA__").astype(str).agg("|".join, axis=1).to_numpy()
                if (cat_cols and self.match_categorical)
                else np.array(["*"] * n_orig)
            )

            for cls_val, add_n in targets:
                cls_idx = np.arange(n_orig) if cls_val == "__REG__" else np.where(y_arr == cls_val)[0]
                if cls_idx.size == 0 or add_n <= 0:
                    continue
                anchors = rng.choice(cls_idx, size=add_n, replace=True)
                mates = np.empty(add_n, dtype=int)
                for k_i, a_idx in enumerate(anchors):
                    compat = cls_idx[cat_sigs[cls_idx] == cat_sigs[a_idx]] if self.match_categorical else cls_idx
                    pool = compat if compat.size > 0 else cls_idx
                    mates[k_i] = int(rng.choice(pool))

                block = df.iloc[anchors].copy().reset_index(drop=True)
                alpha = rng.uniform(0.1, 0.9, size=add_n)
                for col in cont_cols:
                    v1 = pd.to_numeric(df.iloc[anchors][col], errors="coerce").to_numpy(dtype=np.float64)
                    v2 = pd.to_numeric(df.iloc[mates][col], errors="coerce").to_numpy(dtype=np.float64)
                    both_fin = np.isfinite(v1) & np.isfinite(v2)
                    interp = v1.copy()
                    interp[both_fin] = v1[both_fin] + alpha[both_fin] * (v2[both_fin] - v1[both_fin])
                    if self.preserve_bounds and col in col_bounds:
                        interp = np.clip(interp, col_bounds[col][0], col_bounds[col][1])
                    if self.round_integers and col in int_cols:
                        interp = np.round(interp).astype(np.int64)
                    block[col] = interp

                if cls_val == "__REG__" and self.regression_label_policy == "local_interpolation":
                    y_block = y_arr[anchors].astype(float) + alpha * (y_arr[mates].astype(float) - y_arr[anchors].astype(float))
                else:
                    y_block = y_arr[anchors]

                synth_rows.append(block)
                extra_y_list.append(y_block)
                for j_i in range(add_n):
                    lineage.append(
                        {
                            "output_row_id": out_cursor + j_i,
                            "source_row_id": int(anchors[j_i]),
                            "mate_row_id": int(mates[j_i]),
                            "is_synthetic": True,
                            "operation": self.method,
                            "seed": self.random_state,
                        }
                    )
                out_cursor += add_n

            if not synth_rows:
                self.lineage_ = lineage
                self.synthetic_constraint_violations_ = 0
                return df.reset_index(drop=True), y_arr
            synth_df = pd.concat(synth_rows, ignore_index=True)
            extra_y = np.concatenate(extra_y_list)
        else:
            raise PreprocessingValidationError(f"Unsupported tabular augmentation method '{self.method}'.")

        violations = validate_synthetic_constraints(df, synth_df, preserve_bounds=self.preserve_bounds)
        if violations > 0:
            raise PreprocessingValidationError(
                f"Generated synthetic samples violated {violations} data constraint(s)."
            )

        X_out, y_out = _append_augmented_rows(df, y_arr, synth_df, extra_y)
        self.lineage_ = lineage
        self.synthetic_constraint_violations_ = violations
        return X_out, y_out

