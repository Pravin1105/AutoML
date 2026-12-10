from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction
from app.agent.tools import ToolRegistry
from app.core.config import Settings
from app.db.models import Dataset, DatasetConfiguration, Run
from app.db.session import Base, create_db_engine
from app.ml.diagnostics import (
    compute_predictive_signal_diagnostics,
    diagnose_experiment_state,
    validate_feature_and_target_readiness,
)
from app.ml.profiler import DatasetValidationError
from app.ml.splitter import create_reproducible_splits, save_split_artifact
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def test_signal_diagnostics_and_feature_validation() -> None:
    rng = np.random.RandomState(42)
    X_train = pd.DataFrame(
        {
            "const_col": [1.0] * 60,
            "strong_num": np.linspace(0.0, 10.0, 60),
            "pixel_str": [f"p_{i}" for i in range(60)],
            "sparse_col": [np.nan] * 45 + list(rng.randn(15)),
        }
    )
    y_train = np.array([0] * 45 + [1] * 15)

    diag = compute_predictive_signal_diagnostics(X_train, y_train, task_type="classification", random_seed=42)
    assert diag["constant_features"] == 1
    assert diag["usable_feature_count"] == 3
    assert diag["cardinality_summary"]["high_cardinality_unique_ratio_features"] == 1
    assert diag["missingness_summary"]["high_missing_features"] == 1
    assert diag["class_balance"]["is_imbalanced"] is True
    assert diag["mutual_information"]["max_mutual_info"] > 0.05
    assert diag["feature_target_associations"]["max_abs_correlation"] > 0.5
    assert diag["signal_strength"] == "strong"

    # Should pass validation when >= 1 usable feature exists
    validate_feature_and_target_readiness(X_train, y_train, "classification", diag)

    # All-constant features must fail fast before expensive training
    X_const = pd.DataFrame({"a": [1] * 20, "b": ["x"] * 20})
    diag_const = compute_predictive_signal_diagnostics(X_const, np.array([0, 1] * 10), "classification")
    with pytest.raises(DatasetValidationError, match="No usable non-constant features"):
        validate_feature_and_target_readiness(X_const, np.array([0, 1] * 10), "classification", diag_const)


def test_weak_signal_does_not_reject_dataset_and_gates_block_expensive_models() -> None:
    rng = np.random.RandomState(7)
    # Pure noise features with weak association — must NOT be rejected upfront, must run pilot
    X_train = pd.DataFrame({"n1": rng.randn(80), "n2": rng.randn(80)})
    y_train = np.array([0] * 60 + [1] * 20)
    X_val = pd.DataFrame({"n1": rng.randn(30), "n2": rng.randn(30)})
    y_val = np.array([0] * 22 + [1] * 8)

    signal_diag = compute_predictive_signal_diagnostics(X_train, y_train, "classification", random_seed=7)
    validate_feature_and_target_readiness(X_train, y_train, "classification", signal_diag)

    tools = ToolRegistry(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type="classification",
        primary_metric="accuracy",
        cv_folds=3,
        random_seed=7,
    )
    # Agent tries expensive xgboost before gate is passed -> blocked, then tries corrective linear retry -> fails gate -> early stop
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="xgboost", rationale="Try expensive model"),
            AgentAction(
                action="train_candidate",
                model_family="logistic_regression",
                preprocessing=PreprocessingConfig(scale_numeric=False),
                rationale="Corrective preprocessing retry",
            ),
        ]
    )
    events: List[str] = []
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda ev, _st, _s, _p: events.append(ev),
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="run-gate",
        objective="Predict noise",
        task_type="classification",
        primary_metric="f1",
        num_rows=110,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=8, max_tuning_trials=20, max_llm_calls=10, max_wall_clock_seconds=120),
        signal_diagnostics=signal_diag,
        enable_pilot=True,
        min_baseline_improvement=0.05,
        max_corrective_retries=1,
    )
    final = graph.invoke(state)

    assert final["status"] == "completed"
    assert final["outcome"] == "no_satisfactory_model"
    assert "No satisfactory model found" in (final["stop_reason"] or "")
    # Pilot ran dummy_baseline + logistic_regression + decision_tree (3), xgboost was blocked, 1 corrective retry ran
    trained_families = [c["model_family"] for c in final["candidate_results"]]
    assert trained_families[:3] == ["dummy_baseline", "logistic_regression", "decision_tree"]
    assert "xgboost" not in trained_families
    assert "tool_failed" in events


def test_productive_pilot_unlocks_tuning_and_stops_on_unproductive_plateau() -> None:
    rng = np.random.RandomState(42)
    x1 = np.linspace(-3.0, 3.0, 90)
    y_train = (x1 > 0.0).astype(int)
    X_train = pd.DataFrame({"x1": x1, "x2": rng.randn(90) * 0.1})
    xv = np.linspace(-2.5, 2.5, 30)
    y_val = (xv > 0.0).astype(int)
    X_val = pd.DataFrame({"x1": xv, "x2": rng.randn(30) * 0.1})

    tools = ToolRegistry(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type="classification",
        primary_metric="f1",
        cv_folds=3,
        random_seed=42,
    )
    # Pilot already achieves ~1.0 f1, so subsequent expensive models cannot improve by >= 0.05 -> early plateau stop
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="random_forest", rationale="Try RF"),
            AgentAction(action="tune_candidate", model_family="xgboost", n_trials=3, rationale="Tune XGB"),
            AgentAction(action="train_candidate", model_family="xgboost", rationale="Should not be reached"),
        ]
    )
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda _ev, _st, _s, _p: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="run-plateau",
        objective="Separable target",
        task_type="classification",
        primary_metric="f1",
        num_rows=120,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=10, max_tuning_trials=20, max_llm_calls=10, max_wall_clock_seconds=120),
        enable_pilot=True,
        min_baseline_improvement=0.05,
        max_unproductive_steps=2,
    )
    final = graph.invoke(state)

    assert final["status"] == "completed"
    assert final["outcome"] == "model_selected"
    assert "plateaued" in (final["stop_reason"] or "").lower()
    # Stopped after 2 unproductive steps instead of running the 3rd LLM action
    assert final["consumed_budget"]["llm_calls_used"] == 2


def test_worker_fer2013_like_dataset_returns_no_satisfactory_model_without_finalization(tmp_path: Path) -> None:
    rng = np.random.RandomState(123)
    n = 120
    df = pd.DataFrame(
        {
            "emotion": rng.choice([0, 1, 2, 3], size=n, p=[0.5, 0.2, 0.2, 0.1]),
            "pixels": [f"{i} {i % 7} {(i * 3) % 255}" for i in range(n)],
            "Usage": ["Training"] * 80 + ["PublicTest"] * 20 + ["PrivateTest"] * 20,
        }
    )

    db_path = tmp_path / "ra.db"
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    app_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        artifact_dir=art_dir,
        min_baseline_improvement=0.02,
        max_corrective_retries=0,
    )
    engine = create_db_engine(app_settings.database_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    csv_path = art_dir / "fer_like.csv"
    df.to_csv(csv_path, index=False)
    t_idx, v_idx, te_idx = create_reproducible_splits(df, "emotion", "classification", "stratified", 0.2, 0.2, 42)
    split_path = save_split_artifact(art_dir, "ds-fer", "cfg-fer", "stratified", 42, t_idx, v_idx, te_idx)

    with Session() as db:
        db.add(Dataset(id="ds-fer", name="fer_like.csv", file_path=str(csv_path), file_size_bytes=1000, num_rows=n, num_columns=3, profile_json={}))
        db.add(
            DatasetConfiguration(
                id="cfg-fer",
                dataset_id="ds-fer",
                target_column="emotion",
                task_type="classification",
                primary_metric="accuracy",
                excluded_columns=[],
                split_strategy="stratified",
                test_size=0.2,
                val_size=0.2,
                random_seed=42,
                train_rows=len(t_idx),
                val_rows=len(v_idx),
                test_rows=len(te_idx),
                splits_artifact_path=str(split_path),
                warnings_json=[],
            )
        )
        db.add(
            Run(
                id="run-fer",
                dataset_id="ds-fer",
                configuration_id="cfg-fer",
                objective="Predict emotion from unparsed pixel strings",
                status="queued",
                current_stage="queued",
                budget_json=RunBudget(max_candidates=8, max_tuning_trials=20, max_llm_calls=15, max_wall_clock_seconds=120).model_dump(),
                consumed_budget_json={"candidates_run": 0, "tuning_trials_used": 0, "llm_calls_used": 0, "elapsed_seconds": 0.0, "estimator_fits": 0},
                candidates_json=[],
                llm_usage_json={"calls": 0, "input_tokens": 0, "output_tokens": 0},
            )
        )
        db.commit()

    # Even with an LLM that would otherwise keep trying, max_corrective_retries=0 stops right after pilot
    provider = ScriptedLLMProvider([AgentAction(action="train_candidate", model_family="random_forest")])
    status = execute_run("run-fer", Session, app_settings, provider_override=provider, enable_pilot=True)
    assert status == "completed"

    with Session() as db:
        row = db.query(Run).filter(Run.id == "run-fer").first()
        assert row is not None
        assert row.status == "completed"
        assert "No satisfactory model found" in (row.stop_reason or "")
        assert row.test_metrics_json is None  # Held-out test not touched
        assert row.artifacts_json is None  # No deployable model bundle created
        assert row.diagnostics_json is not None
        assert row.diagnostics_json["outcome"] == "no_satisfactory_model"
        assert "high_cardinality_unparsed_features" in row.diagnostics_json["issues"]
        assert len(row.diagnostics_json["recommendations"]) >= 1
        assert row.consumed_budget_json["llm_calls_used"] == 0
        assert row.consumed_budget_json["candidates_run"] <= 3
