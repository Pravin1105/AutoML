import numpy as np
import pandas as pd

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction
from app.agent.tools import ToolRegistry
from app.ml.diagnostics import compute_validation_error_analysis, diagnose_experiment_state
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget
from tests.test_agent_graph import ScriptedLLMProvider


def test_slice_error_analysis_detects_missingness_outlier_and_regression_regimes() -> None:
    X_val = pd.DataFrame(
        {
            "f1": [0.0, 0.1, 0.2, 0.3, 0.1, 0.2, 0.0, 0.1, 100.0, 120.0, 110.0, 130.0],
            "f2": [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, 1.5, 2.5, 1.0, 2.0, 1.5, 2.0],
        }
    )
    y_val = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1])
    # Suppose model gets all complete inlier rows right, misses all missing and extreme-outlier rows
    y_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    err = compute_validation_error_analysis(y_val, y_pred, task_type="classification", X_val=X_val)
    assert err["missing_error_gap"] >= 0.4
    assert err["outlier_error_gap"] >= 0.4
    assert err["worst_class_error_share"] == 1.0

    cands = [
        {"is_baseline": True, "primary_val_score": 0.3, "cv_mean_score": 0.3, "cv_std_score": 0.01},
        {
            "is_baseline": False,
            "model_family": "logistic_regression",
            "primary_val_score": 0.55,
            "cv_mean_score": 0.55,
            "cv_std_score": 0.02,
            "error_analysis": err,
        },
    ]
    diag = diagnose_experiment_state(cands, signal_diagnostics=None, primary_metric="f1")
    assert "missingness_slice_gap" in diag["issues"]
    assert "outlier_slice_gap" in diag["issues"]
    assert diag["error_regime"] in ("slice_missingness_gap", "slice_outlier_gap")
    levers = {l["lever"] for l in diag["suggested_levers"]}
    assert "add_missing_indicators" in levers
    assert "outlier_clip" in levers

    # Regression scale heteroscedasticity slice check
    y_reg = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 100.0, 120.0, 150.0, 200.0])
    y_reg_pred = np.array([1.1, 1.9, 2.1, 2.9, 3.1, 4.1, 5.1, 5.9, 40.0, 50.0, 60.0, 70.0])
    err_reg = compute_validation_error_analysis(y_reg, y_reg_pred, task_type="regression")
    assert err_reg["high_target_error_ratio"] >= 2.5
    diag_reg = diagnose_experiment_state(
        [
            {"is_baseline": True, "primary_val_score": 40.0, "cv_mean_score": 40.0, "cv_std_score": 1.0},
            {
                "is_baseline": False,
                "model_family": "ridge",
                "primary_val_score": 25.0,
                "cv_mean_score": 25.0,
                "cv_std_score": 1.0,
                "error_analysis": err_reg,
            },
        ],
        signal_diagnostics=None,
        primary_metric="mae",
    )
    assert "scale_heteroscedasticity" in diag_reg["issues"]
    assert diag_reg["error_regime"] == "heavy_tail_scale"


def test_corrective_data_fix_precedes_fixed_hpo_on_missingness_slice_errors() -> None:
    rng = np.random.RandomState(31)
    n = 200
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    # 20% missing rows in x_miss flip target to class 0, while complete rows follow x1 + 1.5*x2 > -0.3
    miss_mask = np.arange(n) % 5 == 0
    x_miss = np.round(rng.uniform(-0.2, 0.2, size=n), 1)
    x_miss[miss_mask] = np.nan
    y = np.where(miss_mask, 0, ((x1 + 1.5 * x2) > -0.3).astype(int))
    df = pd.DataFrame({"x_miss": x_miss, "x1": x1, "x2": x2, "target": y})
    t_idx, v_idx, _ = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    feats = ["x_miss", "x1", "x2"]
    X_tr, y_tr = df.iloc[t_idx][feats], df.iloc[t_idx]["target"].to_numpy()
    X_va, y_va = df.iloc[v_idx][feats], df.iloc[v_idx]["target"].to_numpy()

    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "classification", "f1", cv_folds=3, random_seed=42)
    events = []
    # Step 1 tries premature fixed HPO without addressing missingness slice gap -> blocked by data-centric gate!
    # Step 2 adds add_missing_indicators=True on logistic_regression probe -> resolves missingness slice errors!
    # Step 3 runs selective progressive HPO with fixed representation -> succeeds!
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="tune_candidate",
                model_family="logistic_regression",
                n_trials=3,
                tune_preprocessing=False,
                preprocessing=PreprocessingConfig(add_missing_indicators=False),
                rationale="Try fixed HPO before fixing missingness slice errors.",
            ),
            AgentAction(
                action="train_candidate",
                model_family="logistic_regression",
                preprocessing=PreprocessingConfig(add_missing_indicators=True),
                rationale="Address missingness slice gap with indicator feature.",
            ),
            AgentAction(
                action="tune_candidate",
                model_family="logistic_regression",
                n_trials=3,
                tune_preprocessing=False,
                preprocessing=PreprocessingConfig(add_missing_indicators=True),
                rationale="Selectively tune hyperparameters on fixed representation.",
            ),
            AgentAction(action="stop", stop_reason="Error-driven fix + selective HPO complete."),
        ]
    )
    graph = build_automl_graph(provider, tools, lambda ev, st, sm, pl: events.append((ev, st, sm, pl)), lambda: False)
    state = create_initial_agent_state(
        run_id="run-p5",
        objective="Handle informative missingness cleanly",
        task_type="classification",
        primary_metric="f1",
        num_rows=len(df),
        num_features=3,
        numeric_feature_count=3,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=10, max_tuning_trials=20, max_llm_calls=8, max_wall_clock_seconds=60),
        enable_pilot=True,
    )
    final = graph.invoke(state)
    assert final["status"] == "completed"
    failed_msgs = [sm for ev, _, sm, _ in events if ev == "tool_failed"]
    assert any("Data-centric gate" in m for m in failed_msgs)
    assert final["best_candidate"]["preprocessing"]["add_missing_indicators"] is True
    assert final["best_candidate"]["primary_val_score"] >= 0.92
    assert any(ev == "tool_completed" and st == "tuning" for ev, st, _, _ in events)
