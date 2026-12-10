import numpy as np
import pandas as pd

from app.ml.engine import compare_candidates, run_deterministic_pipeline
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import CandidateResult, DeterministicRunConfig, PreprocessingConfig


def _make_classification_df(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = np.where(x1 > 0, "high", "low")
    target = np.where(x1 + 0.5 * x2 > 0.1, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "target": target})
    df.loc[0, "x1"] = np.nan
    return df


def _make_regression_df(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["A", "B", "C"], size=n)
    y = 3.5 * x1 - 2.0 * x2 + np.where(cat == "A", 1.5, 0.0) + rng.normal(scale=0.2, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y": y})


def test_deterministic_pipeline_classification_and_reproducibility() -> None:
    df = _make_classification_df()
    train_idx, val_idx, _ = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="stratified",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    cfg = DeterministicRunConfig(
        task_type="classification",
        primary_metric="f1",
        target_column="target",
        feature_columns=["x1", "x2", "cat"],
        cv_folds=3,
        tuning_trials_per_model=3,
        random_seed=42,
    )

    res1 = run_deterministic_pipeline(df=df, train_indices=train_idx, val_indices=val_idx, config=cfg)
    res2 = run_deterministic_pipeline(df=df, train_indices=train_idx, val_indices=val_idx, config=cfg)

    assert len(res1.leaderboard) == 5
    assert res1.beats_baseline is True
    assert res1.best_candidate.model_family != "dummy_baseline"
    assert [c.primary_val_score for c in res1.leaderboard] == [c.primary_val_score for c in res2.leaderboard]
    assert [c.hyperparameters for c in res1.leaderboard] == [c.hyperparameters for c in res2.leaderboard]


def test_deterministic_pipeline_regression_and_test_isolation() -> None:
    df = _make_regression_df()
    train_idx, val_idx, test_idx = create_reproducible_splits(
        df=df,
        target_column="y",
        task_type="regression",
        split_strategy="random",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    cfg = DeterministicRunConfig(
        task_type="regression",
        primary_metric="rmse",
        target_column="y",
        feature_columns=["x1", "x2", "cat"],
        cv_folds=3,
        tuning_trials_per_model=3,
        random_seed=42,
    )

    res_clean = run_deterministic_pipeline(df=df, train_indices=train_idx, val_indices=val_idx, config=cfg)

    # Corrupt held-out test rows to prove they are never touched during Phase 2 selection
    df_corrupted_test = df.copy()
    df_corrupted_test.loc[test_idx, "x1"] = 1e9
    df_corrupted_test.loc[test_idx, "y"] = -1e9
    res_corrupted = run_deterministic_pipeline(
        df=df_corrupted_test,
        train_indices=train_idx,
        val_indices=val_idx,
        config=cfg,
    )

    assert res_clean.metric_direction == "minimize"
    assert res_clean.beats_baseline is True
    assert res_clean.best_candidate.primary_val_score == res_corrupted.best_candidate.primary_val_score
    assert [c.primary_val_score for c in res_clean.leaderboard] == [
        c.primary_val_score for c in res_corrupted.leaderboard
    ]


def test_compare_candidates_respects_metric_direction() -> None:
    prep = PreprocessingConfig()
    c1 = CandidateResult(
        candidate_id="c1",
        model_family="ridge",
        preprocessing=prep,
        cv_mean_score=0.5,
        cv_std_score=0.05,
        val_metrics={"rmse": 0.5},
        primary_val_score=0.5,
        fit_time_seconds=0.1,
    )
    c2 = CandidateResult(
        candidate_id="c2",
        model_family="xgboost",
        preprocessing=prep,
        cv_mean_score=0.2,
        cv_std_score=0.02,
        val_metrics={"rmse": 0.2},
        primary_val_score=0.2,
        fit_time_seconds=0.2,
    )

    ranked_min = compare_candidates([c1, c2], primary_metric="rmse")
    assert ranked_min[0].candidate_id == "c2"

    ranked_max = compare_candidates([c1, c2], primary_metric="r2")
    assert ranked_max[0].candidate_id == "c1"
