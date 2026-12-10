import json
from pathlib import Path

import pandas as pd
import pytest

from app.ml.profiler import DatasetValidationError
from app.ml.splitter import create_reproducible_splits, save_split_artifact


def test_stratified_classification_splits_are_reproducible_and_disjoint() -> None:
    df = pd.DataFrame(
        {
            "x1": range(50),
            "target": [0] * 30 + [1] * 20,
        }
    )
    t1, v1, te1 = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="stratified",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    t2, v2, te2 = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="stratified",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )

    assert (t1, v1, te1) == (t2, v2, te2)
    assert len(t1) + len(v1) + len(te1) == 50
    assert set(t1).isdisjoint(v1)
    assert set(t1).isdisjoint(te1)
    assert set(v1).isdisjoint(te1)


def test_regression_rejects_stratified_split() -> None:
    df = pd.DataFrame({"x1": range(30), "target": [float(i) for i in range(30)]})
    with pytest.raises(DatasetValidationError, match="only supported for classification"):
        create_reproducible_splits(
            df=df,
            target_column="target",
            task_type="regression",
            split_strategy="stratified",
            test_size=0.2,
            val_size=0.2,
            random_seed=42,
        )


def test_stratified_split_rejects_rare_class() -> None:
    df = pd.DataFrame({"x1": range(20), "target": [0] * 17 + [1] * 3})
    with pytest.raises(DatasetValidationError, match="at least 4 samples per class"):
        create_reproducible_splits(
            df=df,
            target_column="target",
            task_type="classification",
            split_strategy="stratified",
            test_size=0.2,
            val_size=0.2,
            random_seed=42,
        )


def test_save_split_artifact_writes_json(tmp_path: Path) -> None:
    split_path = save_split_artifact(
        artifact_dir=tmp_path,
        dataset_id="ds-1",
        config_id="cfg-1",
        split_strategy="random",
        random_seed=42,
        train_indices=[0, 1, 2],
        val_indices=[3],
        test_indices=[4],
    )
    assert split_path.exists()
    data = json.loads(split_path.read_text(encoding="utf-8"))
    assert data["train_indices"] == [0, 1, 2]
    assert data["val_indices"] == [3]
    assert data["test_indices"] == [4]
