import numpy as np
import pandas as pd

from app.ml.preprocessing import build_preprocessor
from app.schemas.ml import PreprocessingConfig


def test_preprocessor_handles_missing_and_unseen_categories() -> None:
    X_train = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0],
            "cat": ["a", "b", None, "a"],
        }
    )
    X_val = pd.DataFrame(
        {
            "num": [np.nan, 10.0],
            "cat": ["unseen_cat", "b"],
        }
    )

    prep = build_preprocessor(X_train, PreprocessingConfig(numeric_impute="median", scale_numeric=True))
    Xt_train = prep.fit_transform(X_train)
    Xt_val = prep.transform(X_val)

    assert Xt_train.shape[0] == 4
    assert Xt_val.shape[0] == 2
    assert Xt_train.shape[1] == Xt_val.shape[1]
    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_val).any()


def test_preprocessor_fits_only_on_training_data_no_leakage() -> None:
    X_train = pd.DataFrame({"num": [0.0, 1.0, 2.0, 3.0]})
    X_val = pd.DataFrame({"num": [1_000_000.0, 2_000_000.0]})

    prep = build_preprocessor(X_train, PreprocessingConfig(numeric_impute="mean", scale_numeric=True))
    prep.fit(X_train)

    num_scaler = prep.named_transformers_["num"].named_steps["scaler"]
    assert np.isclose(num_scaler.mean_[0], 1.5)
    Xt_val = prep.transform(X_val)
    assert Xt_val[0, 0] > 100_000.0
