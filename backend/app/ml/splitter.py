import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.ml.profiler import DatasetValidationError
from app.schemas.dataset import SplitStrategy, TaskType


def compute_feature_hashes(df: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
    """Compute canonical per-row hashes over feature columns for duplicate detection and grouping."""
    if not feature_columns:
        return np.arange(len(df), dtype=np.uint64)
    normalized = df[feature_columns].copy()
    for col in feature_columns:
        normalized[col] = normalized[col].where(normalized[col].notna(), "__MISSING__").astype(str)
    return pd.util.hash_pandas_object(normalized, index=False).to_numpy()


def count_exact_feature_duplicates(df: pd.DataFrame, feature_columns: List[str]) -> int:
    """Count rows that share an identical feature vector with an earlier row."""
    if not feature_columns:
        return 0
    hashes = compute_feature_hashes(df, feature_columns)
    return int(len(hashes) - len(np.unique(hashes)))


def _partition_grouped_rows(
    inverse: np.ndarray,
    n_groups: int,
    target: np.ndarray,
    task_type: TaskType,
    test_size: float,
    val_size: float,
    random_seed: int,
    strategy_label: str,
) -> Tuple[List[int], List[int], List[int]]:
    """Shared deterministic group allocator placing every group solely in train, val, or test."""
    n_total = len(inverse)
    if n_groups < 3:
        raise DatasetValidationError(
            f"{strategy_label} requires at least 3 distinct groups across train, val, and test (got {n_groups})."
        )

    group_indices: List[List[int]] = [[] for _ in range(n_groups)]
    for row_idx, g_idx in enumerate(inverse):
        group_indices[int(g_idx)].append(int(row_idx))

    rng = np.random.RandomState(random_seed)
    order = rng.permutation(n_groups)

    if task_type == "classification":
        group_labels = []
        for idxs in group_indices:
            vals = pd.Series(target[idxs]).value_counts()
            group_labels.append(vals.index[0])

        train_groups: List[int] = []
        val_groups: List[int] = []
        test_groups: List[int] = []
        train_ratio = 1.0 - test_size - val_size
        targets = {"train": train_ratio * n_total, "val": val_size * n_total, "test": test_size * n_total}
        counts = {"train": 0, "val": 0, "test": 0}

        unique_classes = sorted({lbl for lbl in group_labels}, key=lambda v: str(v))
        groups_by_class: Dict[object, List[int]] = {cls: [] for cls in unique_classes}
        for g_idx in order:
            groups_by_class[group_labels[g_idx]].append(int(g_idx))

        for cls in sorted(unique_classes, key=lambda c: len(groups_by_class[c])):
            cls_groups = groups_by_class[cls]
            if len(cls_groups) < 3:
                raise DatasetValidationError(
                    f"{strategy_label} cannot place class '{cls}' into all 3 partitions "
                    f"(only {len(cls_groups)} distinct group(s) available)."
                )
            test_g, val_g, train_g = cls_groups[0], cls_groups[1], cls_groups[2]
            test_groups.append(test_g)
            counts["test"] += len(group_indices[test_g])
            val_groups.append(val_g)
            counts["val"] += len(group_indices[val_g])
            train_groups.append(train_g)
            counts["train"] += len(group_indices[train_g])

            for g_idx in cls_groups[3:]:
                deficits = {
                    part: (targets[part] - counts[part]) / max(targets[part], 1.0)
                    for part in ("train", "val", "test")
                }
                best_part = max(deficits.items(), key=lambda kv: kv[1])[0]
                if best_part == "test":
                    test_groups.append(g_idx)
                elif best_part == "val":
                    val_groups.append(g_idx)
                else:
                    train_groups.append(g_idx)
                counts[best_part] += len(group_indices[g_idx])
    else:
        train_target = (1.0 - test_size - val_size) * n_total
        val_target = val_size * n_total
        test_target = test_size * n_total
        train_groups, val_groups, test_groups = [], [], []
        counts = {"train": 0, "val": 0, "test": 0}
        for part, g_idx in zip(("train", "val", "test"), order[:3]):
            g_int = int(g_idx)
            counts[part] += len(group_indices[g_int])
            if part == "train":
                train_groups.append(g_int)
            elif part == "val":
                val_groups.append(g_int)
            else:
                test_groups.append(g_int)
        for g_idx in order[3:]:
            g_int = int(g_idx)
            deficits = {
                "train": (train_target - counts["train"]) / max(train_target, 1.0),
                "val": (val_target - counts["val"]) / max(val_target, 1.0),
                "test": (test_target - counts["test"]) / max(test_target, 1.0),
            }
            best_part = max(deficits.items(), key=lambda kv: kv[1])[0]
            counts[best_part] += len(group_indices[g_int])
            if best_part == "train":
                train_groups.append(g_int)
            elif best_part == "val":
                val_groups.append(g_int)
            else:
                test_groups.append(g_int)

    train_idx = [r for g in train_groups for r in group_indices[g]]
    val_idx = [r for g in val_groups for r in group_indices[g]]
    test_idx = [r for g in test_groups for r in group_indices[g]]
    return train_idx, val_idx, test_idx


def _split_groups_duplicate_aware(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    task_type: TaskType,
    test_size: float,
    val_size: float,
    random_seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Assign identical feature rows to the same partition so duplicates never cross train/val/test."""
    hashes = compute_feature_hashes(df, feature_columns)
    unique_hashes, inverse = np.unique(hashes, return_inverse=True)
    return _partition_grouped_rows(
        inverse=inverse,
        n_groups=len(unique_hashes),
        target=df[target_column].to_numpy(),
        task_type=task_type,
        test_size=test_size,
        val_size=val_size,
        random_seed=random_seed,
        strategy_label="Duplicate-aware splitting",
    )


def _split_groups_by_column(
    df: pd.DataFrame,
    target_column: str,
    group_column: str,
    task_type: TaskType,
    test_size: float,
    val_size: float,
    random_seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Assign rows sharing a group identifier strictly to the same partition."""
    if group_column not in df.columns:
        raise DatasetValidationError(f"Group column '{group_column}' not found in dataset.")
    if df[group_column].isna().any():
        raise DatasetValidationError(f"Group column '{group_column}' contains missing values.")
    raw_groups = df[group_column].astype(str).to_numpy()
    unique_groups, inverse = np.unique(raw_groups, return_inverse=True)
    return _partition_grouped_rows(
        inverse=inverse,
        n_groups=len(unique_groups),
        target=df[target_column].to_numpy(),
        task_type=task_type,
        test_size=test_size,
        val_size=val_size,
        random_seed=random_seed,
        strategy_label=f"Group-aware splitting ('{group_column}')",
    )


def _split_chronological(
    df: pd.DataFrame,
    time_column: Optional[str],
    test_size: float,
    val_size: float,
) -> Tuple[List[int], List[int], List[int]]:
    """Sort deterministically by timestamp (or row index) and slice past -> val -> future test."""
    n_rows = len(df)
    if time_column is not None:
        if time_column not in df.columns:
            raise DatasetValidationError(f"Time column '{time_column}' not found in dataset.")
        series = df[time_column]
        if series.isna().any():
            raise DatasetValidationError(f"Time column '{time_column}' contains missing values.")
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            sort_keys = pd.to_numeric(series, errors="raise").to_numpy()
        else:
            try:
                parsed = pd.to_datetime(series, format="mixed", errors="raise")
            except Exception as exc:
                raise DatasetValidationError(f"Time column '{time_column}' could not be parsed chronologically: {exc}") from exc
            sort_keys = parsed.astype("int64").to_numpy()
        order = np.argsort(sort_keys, kind="mergesort")
    else:
        order = np.arange(n_rows)

    n_test = max(1, int(round(n_rows * test_size)))
    n_val = max(1, int(round(n_rows * val_size)))
    n_train = n_rows - n_val - n_test
    if n_train < 2:
        raise DatasetValidationError("Chronological split left fewer than 2 training rows.")

    # Do not split tied timestamps across train/val/test boundaries when time_column is provided
    if time_column is not None and len(np.unique(sort_keys)) >= 3:
        cut1 = n_train
        while cut1 > 2 and sort_keys[order[cut1]] == sort_keys[order[cut1 - 1]]:
            cut1 -= 1
        while cut1 < n_rows - 2 and sort_keys[order[cut1]] == sort_keys[order[cut1 - 1]]:
            cut1 += 1
        cut2 = max(cut1 + 1, n_train + n_val)
        while cut2 < n_rows - 1 and sort_keys[order[cut2]] == sort_keys[order[cut2 - 1]]:
            cut2 += 1
        if cut1 >= 2 and cut2 > cut1 and cut2 < n_rows:
            n_train = cut1
            n_val = cut2 - cut1

    train_idx = [int(i) for i in order[:n_train]]
    val_idx = [int(i) for i in order[n_train : n_train + n_val]]
    test_idx = [int(i) for i in order[n_train + n_val :]]
    return train_idx, val_idx, test_idx


def _split_predefined(
    df: pd.DataFrame,
    split_column: Optional[str],
    predefined_split_labels: Optional[List[str]],
) -> Tuple[List[int], List[int], List[int]]:
    """Resolve explicit train/val/test partitions from a column or ZIP folder structure."""
    alias_map = {
        "train": "train",
        "tr": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "dev": "val",
        "publictest": "val",
        "test": "test",
        "te": "test",
        "eval": "test",
        "privatetest": "test",
    }
    if split_column is not None:
        if split_column not in df.columns:
            raise DatasetValidationError(f"Predefined split column '{split_column}' not found in dataset.")
        raw_labels = df[split_column].astype(str).tolist()
    elif predefined_split_labels is not None:
        if len(predefined_split_labels) != len(df):
            raise DatasetValidationError("Predefined split label count does not match dataset row count.")
        raw_labels = predefined_split_labels
    else:
        raise DatasetValidationError("Predefined split strategy requires 'split_column' or image folder split markers.")

    buckets: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for idx, val in enumerate(raw_labels):
        norm = alias_map.get(str(val).strip().lower())
        if norm is None:
            raise DatasetValidationError(
                f"Unrecognized predefined split label '{val}'. Expected train/val/test equivalents."
            )
        buckets[norm].append(idx)

    if not buckets["train"] or not buckets["val"] or not buckets["test"]:
        raise DatasetValidationError(
            "Predefined split must produce non-empty train, validation, and test partitions "
            f"(got train={len(buckets['train'])}, val={len(buckets['val'])}, test={len(buckets['test'])})."
        )
    return buckets["train"], buckets["val"], buckets["test"]


def create_reproducible_splits(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    split_strategy: SplitStrategy,
    test_size: float,
    val_size: float,
    random_seed: int,
    feature_columns: Optional[List[str]] = None,
    group_column: Optional[str] = None,
    time_column: Optional[str] = None,
    split_column: Optional[str] = None,
    predefined_split_labels: Optional[List[str]] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """Create reproducible, disjoint train/validation/test row index splits."""
    if task_type == "regression" and split_strategy == "stratified":
        raise DatasetValidationError("Stratified split is only supported for classification tasks.")

    n_rows = len(df)
    target = df[target_column].to_numpy()
    feat_cols = feature_columns if feature_columns is not None else [c for c in df.columns if c != target_column]

    if split_strategy == "duplicate_aware":
        train_idx, val_idx, test_idx = _split_groups_duplicate_aware(
            df=df,
            target_column=target_column,
            feature_columns=feat_cols,
            task_type=task_type,
            test_size=test_size,
            val_size=val_size,
            random_seed=random_seed,
        )
    elif split_strategy == "group_aware":
        if not group_column:
            raise DatasetValidationError("Group-aware splitting requires 'group_column' to be specified.")
        train_idx, val_idx, test_idx = _split_groups_by_column(
            df=df,
            target_column=target_column,
            group_column=group_column,
            task_type=task_type,
            test_size=test_size,
            val_size=val_size,
            random_seed=random_seed,
        )
    elif split_strategy == "chronological":
        train_idx, val_idx, test_idx = _split_chronological(
            df=df,
            time_column=time_column,
            test_size=test_size,
            val_size=val_size,
        )
    elif split_strategy == "predefined":
        train_idx, val_idx, test_idx = _split_predefined(
            df=df,
            split_column=split_column,
            predefined_split_labels=predefined_split_labels,
        )
    else:
        indices = np.arange(n_rows)
        stratify_full = target if split_strategy == "stratified" else None

        if split_strategy == "stratified":
            class_counts = pd.Series(target).value_counts()
            too_small = class_counts[class_counts < 4]
            if not too_small.empty:
                raise DatasetValidationError(
                    "Stratified split requires at least 4 samples per class across train (>=2), val (>=1), "
                    f"and test (>=1). Classes with too few samples: {too_small.to_dict()}"
                )

        try:
            train_val_idx, test_idx = train_test_split(
                indices,
                test_size=test_size,
                random_state=random_seed,
                stratify=stratify_full,
            )
        except ValueError as exc:
            raise DatasetValidationError(f"Unable to create test split with strategy '{split_strategy}': {exc}") from exc

        relative_val_size = val_size / (1.0 - test_size)
        stratify_tv = target[train_val_idx] if split_strategy == "stratified" else None

        try:
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=relative_val_size,
                random_state=random_seed,
                stratify=stratify_tv,
            )
        except ValueError as exc:
            raise DatasetValidationError(
                f"Unable to create validation split with strategy '{split_strategy}': {exc}"
            ) from exc

    train_list = sorted(int(i) for i in train_idx)
    val_list = sorted(int(i) for i in val_idx)
    test_list = sorted(int(i) for i in test_idx)

    # Sanity invariants: disjoint, complete, and class coverage
    if set(train_list) & set(val_list) or set(train_list) & set(test_list) or set(val_list) & set(test_list):
        raise DatasetValidationError("Split invariant failed: partitions overlap.")
    if len(train_list) + len(val_list) + len(test_list) != n_rows:
        raise DatasetValidationError("Split invariant failed: row count mismatch.")
    if not train_list or not val_list or not test_list:
        raise DatasetValidationError("Split invariant failed: one or more partitions are empty.")

    if task_type == "classification":
        all_classes = set(pd.Series(target).unique().tolist())
        train_classes = set(pd.Series(target[train_list]).unique().tolist())
        val_classes = set(pd.Series(target[val_list]).unique().tolist())
        test_classes = set(pd.Series(target[test_list]).unique().tolist())
        if train_classes != all_classes or val_classes != all_classes or test_classes != all_classes:
            raise DatasetValidationError(
                "Classification split must include every class in train, validation, and test partitions. "
                "Use a stratified split or provide more samples per class."
            )
        train_counts = pd.Series(target[train_list]).value_counts()
        if (train_counts < 2).any():
            raise DatasetValidationError(
                "Each class in the training partition must have at least 2 samples for cross-validation."
            )

    return train_list, val_list, test_list


def save_split_artifact(
    artifact_dir: Path,
    dataset_id: str,
    config_id: str,
    split_strategy: SplitStrategy,
    random_seed: int,
    train_indices: List[int],
    val_indices: List[int],
    test_indices: List[int],
    group_column: Optional[str] = None,
    time_column: Optional[str] = None,
    split_column: Optional[str] = None,
) -> Path:
    """Persist split indices and partitioning metadata as a local JSON artifact."""
    splits_dir = artifact_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_path = splits_dir / f"{config_id}.json"

    payload: Dict[str, object] = {
        "dataset_id": dataset_id,
        "config_id": config_id,
        "split_strategy": split_strategy,
        "random_seed": random_seed,
        "group_column": group_column,
        "time_column": time_column,
        "split_column": split_column,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")
    return split_path
