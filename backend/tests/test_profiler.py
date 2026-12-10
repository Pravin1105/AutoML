from pathlib import Path

import pandas as pd
import pytest

from app.ml.profiler import (
    DatasetValidationError,
    load_and_validate_csv,
    profile_dataframe,
    validate_configuration_and_detect_leakage,
)


def test_load_and_validate_csv_rejects_too_few_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "small.csv"
    csv_path.write_text("a,b\n1,0\n2,1\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="at least 10 rows"):
        load_and_validate_csv(str(csv_path), max_rows=1000, max_columns=50)


def test_load_and_validate_csv_rejects_single_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "one_col.csv"
    rows = "\n".join(str(i) for i in range(15))
    csv_path.write_text(f"a\n{rows}\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="at least 2 columns"):
        load_and_validate_csv(str(csv_path), max_rows=1000, max_columns=50)


def test_load_and_validate_csv_rejects_row_limit(tmp_path: Path) -> None:
    csv_path = tmp_path / "many_rows.csv"
    df = pd.DataFrame({"x": range(25), "y": [0, 1] * 12 + [0]})
    df.to_csv(csv_path, index=False)

    with pytest.raises(DatasetValidationError, match="maximum row limit"):
        load_and_validate_csv(str(csv_path), max_rows=20, max_columns=50)


def test_profile_dataframe_detects_warnings() -> None:
    df = pd.DataFrame(
        {
            "customer_id": [f"id_{i}" for i in range(25)],
            "constant_col": [1] * 25,
            "mostly_missing": [None] * 20 + [1.0] * 5,
            "feature_num": list(range(25)),
            "target": [0, 1] * 12 + [0],
        }
    )

    profile = profile_dataframe(df)
    assert profile.num_rows == 25
    assert profile.num_columns == 5
    codes = {w.code for w in profile.warnings}
    assert "potential_identifier" in codes
    assert "constant_column" in codes
    assert "high_missingness" in codes


def test_validate_configuration_detects_leakage() -> None:
    df = pd.DataFrame(
        {
            "x1": list(range(30)),
            "x_leak": [i * 2.0 for i in range(30)],
            "target": [float(i) for i in range(30)],
        }
    )
    features, warnings = validate_configuration_and_detect_leakage(
        df_train=df,
        target_column="target",
        task_type="regression",
        excluded_columns=[],
    )
    assert features == ["x1", "x_leak"]
    codes = {w.code for w in warnings}
    assert "suspected_leakage_correlation" in codes
    assert "suspected_leakage_name" in codes


def test_validate_configuration_rejects_missing_target_values() -> None:
    df = pd.DataFrame({"x1": range(15), "target": [1.0] * 14 + [None]})
    with pytest.raises(DatasetValidationError, match="missing value"):
        validate_configuration_and_detect_leakage(
            df_train=df,
            target_column="target",
            task_type="regression",
            excluded_columns=[],
        )


def test_validate_configuration_rejects_non_numeric_regression_target() -> None:
    df = pd.DataFrame({"x1": range(15), "target": ["a", "b", "c"] * 5})
    with pytest.raises(DatasetValidationError, match="must be numeric for regression"):
        validate_configuration_and_detect_leakage(
            df_train=df,
            target_column="target",
            task_type="regression",
            excluded_columns=[],
        )
