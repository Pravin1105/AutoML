import os
import signal
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction
from app.agent.tools import ToolRegistry, ToolValidationError
from app.core.config import Settings
from app.core.resources import (
    CV_N_JOBS,
    ESTIMATOR_N_JOBS,
    OPTUNA_N_JOBS,
    configure_single_thread_runtime_env,
    get_single_thread_env_overrides,
)
from app.db.models import Dataset, DatasetConfiguration, Run, RunEvent
from app.db.session import Base, create_db_engine
from app.ml.candidates import create_estimator
from app.ml.diagnostics import compute_predictive_signal_diagnostics
from app.ml.engine import (
    CPUBudgetExhaustedError,
    mark_cpu_signal_exceeded,
    reset_cpu_signal_flag,
    train_candidate,
)
from app.ml.splitter import create_reproducible_splits, save_split_artifact
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget
from app.worker import runner as worker_runner
from app.worker.runner import claim_run_atomically, run_isolated_job
from tests.test_agent_graph import ScriptedLLMProvider


def test_single_thread_parallelism_controls_and_balanced_multiclass_diagnostics() -> None:
    assert ESTIMATOR_N_JOBS == 1
    assert CV_N_JOBS == 1
    assert OPTUNA_N_JOBS == 1
    overrides = get_single_thread_env_overrides()
    assert overrides["OMP_NUM_THREADS"] == "1"
    assert overrides["OPENBLAS_NUM_THREADS"] == "1"
    assert overrides["VECLIB_MAXIMUM_THREADS"] == "1"
    configure_single_thread_runtime_env()
    assert os.environ["VECLIB_MAXIMUM_THREADS"] == "1"

    xgb = create_estimator("xgboost", "classification", {}, random_seed=42)
    rf = create_estimator("random_forest", "classification", {}, random_seed=42)
    assert xgb.get_params()["n_jobs"] == 1
    assert xgb.get_params()["nthread"] == 1
    assert rf.get_params()["n_jobs"] == 1

    # 10 perfectly balanced classes (10% each) must NOT trigger false imbalance warning
    rng = np.random.RandomState(42)
    X_bal = pd.DataFrame(rng.randn(200, 6), columns=[f"f{i}" for i in range(6)])
    y_bal = np.repeat(np.arange(10), 20)
    diag_bal = compute_predictive_signal_diagnostics(X_bal, y_bal, "classification", random_seed=42)
    assert diag_bal["class_balance"]["is_imbalanced"] is False
    assert "class_imbalance_detected" not in diag_bal["warnings"]


def test_expensive_transform_guard_prevents_unjustified_stacking() -> None:
    rng = np.random.RandomState(7)
    X_tr = pd.DataFrame(rng.randn(400, 120), columns=[f"x{i}" for i in range(120)])
    y_tr = np.array([0, 1] * 200)
    X_va = X_tr.iloc[:20]
    y_va = y_tr[:20]
    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "classification", "f1", cv_folds=3)

    # Stacking >=3 heavy transforms (yeo_johnson + kbest_mi + pca) must be blocked
    with pytest.raises(ToolValidationError, match="Transform guard"):
        tools.validate_expensive_transforms(
            "logistic_regression",
            PreprocessingConfig(
                numeric_transform="yeo_johnson",
                feature_selection="kbest_mi",
                select_k=40,
                pca_components=20,
            ),
        )

    # Combining SelectKBest + PCA simultaneously on wide tables must be blocked
    with pytest.raises(ToolValidationError, match="do not combine supervised SelectKBest and PCA"):
        tools.validate_expensive_transforms(
            "logistic_regression",
            PreprocessingConfig(feature_selection="kbest_f", select_k=40, pca_components=15),
        )

    # Monotonic yeo_johnson on wide tree model without PCA must be blocked
    with pytest.raises(ToolValidationError, match="monotonic and invariant"):
        tools.validate_expensive_transforms(
            "xgboost",
            PreprocessingConfig(numeric_transform="yeo_johnson", pca_components=None),
        )


def test_cost_estimation_progressive_trial_allocation_and_finalization_reserve() -> None:
    rng = np.random.RandomState(42)
    X_tr = pd.DataFrame({"x1": np.linspace(-2, 2, 60), "x2": rng.randn(60)})
    y_tr = (X_tr["x1"] > 0).astype(int).to_numpy()
    X_va = pd.DataFrame({"x1": np.linspace(-1.5, 1.5, 20), "x2": rng.randn(20)})
    y_va = (X_va["x1"] > 0).astype(int).to_numpy()
    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "classification", "f1", cv_folds=3)

    prior = [
        {
            "candidate_id": "cand_1_xgboost",
            "model_family": "xgboost",
            "n_trials": 1,
            "estimator_fits": 6,
            "fit_time_seconds": 8.0,
            "cpu_time_seconds": 8.0,
            "preprocessing": PreprocessingConfig().model_dump(),
        }
    ]
    est_wall, est_cpu = tools.estimate_trial_cost("xgboost", PreprocessingConfig(), prior_candidates=prior)
    assert est_wall >= 7.5 and est_cpu >= 7.5

    # Progressive allocation caps 20-trial burst on heavy ~8s/trial family down to <= 3 initial trials
    alloc, note = tools.allocate_progressive_trials(
        model_family="xgboost",
        requested_trials=20,
        remaining_trials_budget=40,
        est_wall_per_trial=est_wall,
        est_cpu_per_trial=est_cpu,
        wall_for_search=120.0,
        cpu_for_search=120.0,
        prior_candidates=prior,
        primary_metric="f1",
        best_val_score=0.994,
    )
    assert alloc == 3
    assert note is not None and "Progressive trial cap" in note

    # When search reserve cannot afford >=2 trials, return 0 rather than breaching finalization headroom
    alloc_zero, zero_note = tools.allocate_progressive_trials(
        model_family="xgboost",
        requested_trials=10,
        remaining_trials_budget=20,
        est_wall_per_trial=est_wall,
        est_cpu_per_trial=est_cpu,
        wall_for_search=12.0,
        cpu_for_search=12.0,
        prior_candidates=prior,
    )
    assert alloc_zero == 0
    assert zero_note is not None and "Insufficient remaining search budget" in zero_note


def test_cpu_budget_tracking_and_signal_flag_preserve_best_candidate() -> None:
    df = pd.DataFrame({"x1": np.arange(40, dtype=float), "y": [0, 1] * 20})
    tools = ToolRegistry(
        X_train=df.iloc[:24][["x1"]],
        y_train=df.iloc[:24]["y"].to_numpy(),
        X_val=df.iloc[24:][["x1"]],
        y_val=df.iloc[24:]["y"].to_numpy(),
        task_type="classification",
        primary_metric="f1",
        cv_folds=3,
    )

    # Normal train records cpu_time_seconds >= 0
    res = train_candidate("c0", tools.X_train, tools.y_train, tools.X_val, tools.y_val, "classification", "f1", "logistic_regression", cv_folds=3)
    assert res.cpu_time_seconds >= 0.0

    # Simulate SIGXCPU signal received mid-tuning inside _check_runtime_guards
    try:
        mark_cpu_signal_exceeded()
        with pytest.raises(CPUBudgetExhaustedError, match="SIGXCPU"):
            train_candidate("c_sig", tools.X_train, tools.y_train, tools.X_val, tools.y_val, "classification", "f1", "logistic_regression", cv_folds=3)
    finally:
        reset_cpu_signal_flag()

    # Inside LangGraph, exhausted CPU budget preserves completed baseline/best_candidate and marks budget_exhausted
    provider = ScriptedLLMProvider(
        [AgentAction(action="train_candidate", model_family="logistic_regression")]
    )
    graph = build_automl_graph(provider, tools, lambda *_a: None, lambda: False)
    state = create_initial_agent_state(
        "run-cpu-lim", "CPU check", "classification", "f1", 40, 1, 1, 0,
        RunBudget(max_wall_clock_seconds=60, max_cpu_seconds=10),
    )
    # Expire CPU search reserve after baseline while leaving wall budget plenty
    state["start_cpu_time"] = time.process_time() - 9.5
    final = graph.invoke(state)
    assert final["status"] == "budget_exhausted"
    assert final["best_candidate"] is not None
    assert final["consumed_budget"]["cpu_seconds"] >= 9.0


def test_run_isolated_job_handles_sigxcpu_and_recovers_best_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "sigxcpu.db"
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    settings = Settings(
        database_url=f"sqlite:///{db_path}",
        artifact_dir=art_dir,
        mlflow_tracking_uri=f"file://{tmp_path / 'mlruns'}",
    )
    engine = create_db_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    df = pd.DataFrame({"x1": np.linspace(0.0, 10.0, 40), "x2": np.arange(40, dtype=float), "target": [0, 1] * 20})
    csv_path = art_dir / "ds.csv"
    df.to_csv(csv_path, index=False)
    t_idx, v_idx, te_idx = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    split_path = save_split_artifact(art_dir, "ds-sx", "cfg-sx", "stratified", 42, t_idx, v_idx, te_idx)

    checkpoint_cand = {
        "candidate_id": "cand_1_logistic_regression",
        "model_family": "logistic_regression",
        "is_baseline": False,
        "preprocessing": PreprocessingConfig().model_dump(),
        "hyperparameters": {},
        "n_trials": 1,
        "cv_mean_score": 0.95,
        "cv_std_score": 0.02,
        "val_metrics": {"f1": 0.95, "accuracy": 0.95},
        "primary_val_score": 0.95,
        "fit_time_seconds": 0.1,
        "cpu_time_seconds": 0.1,
        "estimator_fits": 6,
    }

    # Case 1: Child terminated with -24 (SIGXCPU) AFTER checkpointing best_candidate -> recovers & finalizes
    with Session() as db:
        db.add(Dataset(id="ds-sx", name="ds.csv", file_path=str(csv_path), file_size_bytes=500, num_rows=40, num_columns=3, profile_json={"modality": "tabular", "modality_config": {}}))
        db.add(DatasetConfiguration(
            id="cfg-sx", dataset_id="ds-sx", target_column="target", task_type="classification",
            primary_metric="f1", excluded_columns=[], split_strategy="stratified",
            test_size=0.2, val_size=0.2, random_seed=42,
            train_rows=len(t_idx), val_rows=len(v_idx), test_rows=len(te_idx),
            splits_artifact_path=str(split_path), warnings_json=[],
        ))
        db.add(Run(
            id="run-sx-recover", dataset_id="ds-sx", configuration_id="cfg-sx",
            objective="Recover SIGXCPU", status="queued", current_stage="queued",
            budget_json=RunBudget(max_wall_clock_seconds=60).model_dump(),
            consumed_budget_json={}, candidates_json=[checkpoint_cand],
            best_candidate_json=checkpoint_cand, llm_usage_json={},
        ))
        db.add(Run(
            id="run-sx-empty", dataset_id="ds-sx", configuration_id="cfg-sx",
            objective="SIGXCPU before any candidate", status="queued", current_stage="queued",
            budget_json=RunBudget(max_wall_clock_seconds=60).model_dump(),
            consumed_budget_json={}, candidates_json=[],
            best_candidate_json=None, llm_usage_json={},
        ))
        db.commit()

    sigxcpu_exit = -int(getattr(signal, "SIGXCPU", 24))

    class FakeSigxcpuProc:
        def __init__(self, *args, **kwargs) -> None:
            self.exitcode = sigxcpu_exit
        def start(self) -> None:
            pass
        def is_alive(self) -> bool:
            return False
        def join(self, timeout=None) -> None:
            pass

    class FakeCtx:
        def Process(self, *args, **kwargs):
            return FakeSigxcpuProc()

    real_get_context = worker_runner.multiprocessing.get_context

    def fake_get_context(method=None):
        if method == "spawn":
            return FakeCtx()
        return real_get_context(method)

    monkeypatch.setattr(worker_runner.multiprocessing, "get_context", fake_get_context)

    assert claim_run_atomically("run-sx-recover", Session) is True
    st1 = run_isolated_job("run-sx-recover", Session, settings)
    assert st1 == "budget_exhausted"
    with Session() as db:
        r1 = db.query(Run).filter(Run.id == "run-sx-recover").first()
        assert r1 is not None
        assert r1.status == "budget_exhausted"
        assert "SIGXCPU" in (r1.stop_reason or "")
        assert r1.finalized_at is not None
        assert r1.test_metrics_json is not None
        assert Path(r1.artifacts_json["model_artifact_path"]).exists()

    assert claim_run_atomically("run-sx-empty", Session) is True
    st2 = run_isolated_job("run-sx-empty", Session, settings)
    assert st2 == "failed"
    with Session() as db:
        r2 = db.query(Run).filter(Run.id == "run-sx-empty").first()
        assert r2 is not None
        assert r2.status == "failed"
        assert "SIGXCPU" in (r2.error_message or "")
    engine.dispose()
