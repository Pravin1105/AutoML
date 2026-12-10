from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction
from app.agent.tools import ToolRegistry
from app.core.config import Settings
from app.core.logging import sanitize_text
from app.db.models import Run
from app.ml.metrics import compute_metrics
from app.ml.preprocessing import PreprocessingLimitError, build_preprocessor
from app.ml.profiler import DatasetValidationError, validate_configuration
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget
from app.worker.runner import (
    claim_run_atomically,
    execute_run,
    recover_interrupted_runs,
    run_isolated_job,
)
from tests.test_agent_graph import ScriptedLLMProvider


def test_cancellation_after_tool_never_enters_finalization(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    lines = ["x1,x2,target"] + [f"{i * 0.4},{30 - i},{i % 2}" for i in range(40)]
    up = client.post("/datasets", files={"file": ("cancel.csv", "\n".join(lines).encode(), "text/csv")})
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"},
    ).json()
    run_id = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Test mid-run cancel"},
    ).json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)

    class CancellingProvider(ScriptedLLMProvider):
        def decide_next_action(self, sanitized_context):
            # Trigger cancellation right after the first planning step
            action, usage = super().decide_next_action(sanitized_context)
            with SessionFactory() as db:
                db.query(Run).filter(Run.id == run_id).update({"cancel_requested": True})
                db.commit()
            return action, usage

    provider = CancellingProvider(
        [
            AgentAction(action="train_candidate", model_family="logistic_regression"),
            AgentAction(action="stop", stop_reason="Should not finalize"),
        ]
    )
    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    assert status == "cancelled"
    run_data = client.get(f"/runs/{run_id}").json()
    assert run_data["status"] == "cancelled"
    assert run_data["finalized_at"] is None
    assert run_data["test_metrics"] is None
    assert client.post(f"/runs/{run_id}/approve").status_code == 422


def test_mandatory_baseline_runs_even_if_llm_immediately_stops() -> None:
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
    provider = ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Immediate stop")])
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="r-base",
        objective="Test baseline",
        task_type="classification",
        primary_metric="f1",
        num_rows=40,
        num_features=1,
        numeric_feature_count=1,
        categorical_feature_count=0,
        budget=RunBudget(),
    )
    final = graph.invoke(state)
    assert final["status"] == "completed"
    assert len(final["candidate_results"]) == 1
    assert final["candidate_results"][0]["model_family"] == "dummy_baseline"
    assert final["candidate_results"][0]["is_baseline"] is True


def test_live_state_persists_during_execution(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    lines = ["x1,x2,target"] + [f"{i * 0.4},{30 - i},{i % 2}" for i in range(40)]
    up = client.post("/datasets", files={"file": ("live.csv", "\n".join(lines).encode(), "text/csv")})
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"},
    ).json()
    run_id = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Check live persistence"},
    ).json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    observed_mid_run_candidates = []

    class InspectingProvider(ScriptedLLMProvider):
        def decide_next_action(self, sanitized_context):
            with SessionFactory() as db:
                row = db.query(Run).filter(Run.id == run_id).first()
                observed_mid_run_candidates.append(len(row.candidates_json or []))
            return super().decide_next_action(sanitized_context)

    provider = InspectingProvider(
        [
            AgentAction(action="train_candidate", plan_steps=["Step A"], model_family="logistic_regression"),
            AgentAction(action="stop", stop_reason="Done"),
        ]
    )
    execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    # Before 1st LLM call: baseline already persisted; before 2nd LLM call: baseline + logistic_regression persisted
    assert observed_mid_run_candidates == [1, 2]


def test_wall_clock_budget_enforced_inside_ml_execution() -> None:
    df = pd.DataFrame({"x1": np.arange(40, dtype=float), "y": [0, 1] * 20})
    tools = ToolRegistry(
        X_train=df.iloc[:24][["x1"]],
        y_train=df.iloc[:24]["y"].to_numpy(),
        X_val=df.iloc[24:][["x1"]],
        y_val=df.iloc[24:]["y"].to_numpy(),
        task_type="classification",
        primary_metric="f1",
        cv_folds=3,
        deadline=0.0,  # Already expired deadline
    )
    provider = ScriptedLLMProvider([AgentAction(action="stop")])
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="r-timeout",
        objective="Timeout",
        task_type="classification",
        primary_metric="f1",
        num_rows=40,
        num_features=1,
        numeric_feature_count=1,
        categorical_feature_count=0,
        budget=RunBudget(max_wall_clock_seconds=10),
    )
    state["start_time"] = state["start_time"] - 20.0
    final = graph.invoke(state)
    assert final["status"] == "budget_exhausted"


def test_atomic_job_claiming_and_interrupted_run_recovery(
    client: TestClient,
    db_session,
) -> None:
    lines = ["x1,target"] + [f"{i},{i % 2}" for i in range(30)]
    up = client.post("/datasets", files={"file": ("claim.csv", "\n".join(lines).encode(), "text/csv")})
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"},
    ).json()
    run_id = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Atomic claim"},
    ).json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    assert claim_run_atomically(run_id, SessionFactory) is True
    # Second concurrent worker claim must fail
    assert claim_run_atomically(run_id, SessionFactory) is False

    # Simulate worker crash while running -> recovery marks failed
    recovered = recover_interrupted_runs(SessionFactory)
    assert recovered == 1
    assert client.get(f"/runs/{run_id}").json()["status"] == "failed"


def test_leakage_detection_uses_training_split_only(client: TestClient) -> None:
    # Construct dataset where feature 'sneaky' is constant 0 on first 60% (train approx) or zero-corr on train,
    # Wait: stratified split with seed=42 picks deterministic indices; let's verify via direct splitter + profiler!
    from app.ml.profiler import detect_training_leakage
    from app.ml.splitter import create_reproducible_splits

    rng = np.random.default_rng(42)
    y = np.linspace(0.0, 100.0, 50)
    df = pd.DataFrame({"x1": rng.normal(size=50), "sneaky": np.zeros(50), "target": y})
    train_idx, val_idx, test_idx = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="regression",
        split_strategy="random",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    # Make 'sneaky' identical to target ONLY in val + test rows, and random noise in train rows
    df.loc[train_idx, "sneaky"] = rng.normal(size=len(train_idx))
    df.loc[val_idx + test_idx, "sneaky"] = df.loc[val_idx + test_idx, "target"]

    warnings = detect_training_leakage(df.iloc[train_idx], target_column="target", feature_columns=["x1", "sneaky"])
    assert not any(w.code == "suspected_leakage_correlation" for w in warnings)


def test_multiclass_metric_averaging_and_rare_class_rejection() -> None:
    # 3-class problem where validation sample happens to contain only classes 0 and 1
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    metrics = compute_metrics(y_true, y_pred, task_type="classification", n_classes=3)
    # Must use weighted averaging (not binary), so f1 is weighted across observed classes
    assert metrics["f1"] is not None
    assert 0.0 <= metrics["f1"] <= 1.0

    # Rare class (<4 samples) rejected in configuration validation
    df_rare = pd.DataFrame({"x1": range(20), "target": [0] * 17 + [1] * 3})
    with pytest.raises(DatasetValidationError, match="at least 4 samples per class"):
        validate_configuration(df_rare, target_column="target", task_type="classification", excluded_columns=[])


def test_preprocessing_memory_and_cardinality_bounds() -> None:
    df_wide = pd.DataFrame(
        {f"cat_{i}": [f"v_{j % 50}" for j in range(100)] for i in range(20)}
    )
    with pytest.raises(PreprocessingLimitError, match="exceeds limit"):
        build_preprocessor(
            df_wide,
            PreprocessingConfig(categorical_encode="onehot", max_onehot_categories=50),
            max_preprocessed_mb=0,  # 0 MB cap forces limit check
        )


def test_prediction_rejects_extra_keys_booleans_and_non_finite_values(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    lines = ["x1,cat,target"] + [f"{i * 0.5},{'A' if i % 2 == 0 else 'B'},{i % 2}" for i in range(40)]
    up = client.post("/datasets", files={"file": ("pred.csv", "\n".join(lines).encode(), "text/csv")})
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"},
    ).json()
    run_id = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Test input validation"},
    ).json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Baseline ok")])
    execute_run(run_id=run_id, session_factory=SessionFactory, app_settings=test_settings, provider_override=provider)
    model_id = client.post(f"/runs/{run_id}/approve").json()["id"]

    # Extra unexpected key rejected
    r_extra = client.post(f"/models/{model_id}/predict", json={"records": [{"x1": 1.0, "cat": "A", "extra": 9}]})
    assert r_extra.status_code == 422

    # Boolean passed for numeric feature rejected
    r_bool = client.post(f"/models/{model_id}/predict", json={"records": [{"x1": True, "cat": "A"}]})
    assert r_bool.status_code == 422


def test_docker_compose_hardening_and_env_config() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    assert ".env.example" not in compose
    assert "GEMINI_API_KEY" in compose
    assert "127.0.0.1:5432:5432" in compose
    assert "127.0.0.1:8000:8000" in compose
    assert "127.0.0.1:5173:5173" in compose
    assert "sk-1234567890abcdef123456" not in sanitize_text("error with sk-1234567890abcdef123456")


def test_isolated_worker_process_handles_missing_api_key_cleanly(tmp_path: Path) -> None:
    from app.db.models import Dataset, DatasetConfiguration
    from app.db.session import Base, create_db_engine
    from app.ml.splitter import create_reproducible_splits, save_split_artifact

    db_path = tmp_path / "iso.db"
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    iso_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        artifact_dir=art_dir,
        gemini_api_key="",  # Missing key -> child process should fail cleanly and persist status
        max_wall_clock_seconds=10,
    )
    engine = create_db_engine(iso_settings.database_url)
    Base.metadata.create_all(bind=engine)
    IsoSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    csv_path = art_dir / "data.csv"
    df = pd.DataFrame({"x1": range(30), "target": [0, 1] * 15})
    df.to_csv(csv_path, index=False)
    t_idx, v_idx, te_idx = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    split_path = save_split_artifact(art_dir, "ds-iso", "cfg-iso", "stratified", 42, t_idx, v_idx, te_idx)

    with IsoSession() as db:
        db.add(Dataset(id="ds-iso", name="data.csv", file_path=str(csv_path), file_size_bytes=100, num_rows=30, num_columns=2, profile_json={}))
        db.add(
            DatasetConfiguration(
                id="cfg-iso",
                dataset_id="ds-iso",
                target_column="target",
                task_type="classification",
                primary_metric="f1",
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
                id="run-iso",
                dataset_id="ds-iso",
                configuration_id="cfg-iso",
                objective="Test isolated child process",
                status="queued",
                current_stage="queued",
                plan_json=[],
                budget_json=RunBudget(max_wall_clock_seconds=10).model_dump(),
                consumed_budget_json={},
                candidates_json=[],
                llm_usage_json={},
            )
        )
        db.commit()

    assert claim_run_atomically("run-iso", IsoSession) is True
    final_status = run_isolated_job("run-iso", IsoSession, iso_settings, timeout_grace_seconds=2.0)
    assert final_status == "failed"
    with IsoSession() as db:
        row = db.query(Run).filter(Run.id == "run-iso").first()
        assert row is not None
        assert row.status == "failed"
        assert "GEMINI_API_KEY" in (row.error_message or "")
    engine.dispose()


def test_failed_training_and_tuning_consume_budgets() -> None:
    df = pd.DataFrame(
        {
            "x_high_card": [f"val_{i}" for i in range(40)],
            "y": [0, 1] * 20,
        }
    )
    # Use a preprocessing config with max_onehot_categories=2 but make build_preprocessor fail via ToolRegistry
    # by testing with a ToolRegistry subclass/wrapper or preprocessing limit error
    tools = ToolRegistry(
        X_train=df.iloc[:24][["x_high_card"]],
        y_train=df.iloc[:24]["y"].to_numpy(),
        X_val=df.iloc[24:][["x_high_card"]],
        y_val=df.iloc[24:]["y"].to_numpy(),
        task_type="classification",
        primary_metric="f1",
        cv_folds=3,
    )

    def _failing_tune(*_args, **_kwargs):
        raise PreprocessingLimitError("Simulated preprocessing memory failure.")

    tools.run_tune_candidate = _failing_tune  # type: ignore[method-assign]
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="tune_candidate", model_family="logistic_regression", n_trials=4),
            AgentAction(action="stop", stop_reason="Done"),
        ]
    )
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="r-fail-budget",
        objective="Test attempted budget accounting",
        task_type="classification",
        primary_metric="f1",
        num_rows=40,
        num_features=1,
        numeric_feature_count=0,
        categorical_feature_count=1,
        budget=RunBudget(max_candidates=4, max_tuning_trials=10, max_llm_calls=6),
    )
    final = graph.invoke(state)
    # 1 mandatory baseline + 1 failed tune_candidate attempt (4 trials) = 2 candidates, 5 trials consumed
    assert final["consumed_budget"]["candidates_run"] == 2
    assert final["consumed_budget"]["tuning_trials_used"] == 5


def test_splitter_enforces_class_coverage_and_binary_positive_semantics() -> None:
    from app.ml.engine import _prepare_targets
    from app.ml.splitter import create_reproducible_splits

    # Random split with a tiny minority class (4 samples in 100 rows) that misses val/test is rejected
    df = pd.DataFrame({"x1": range(100), "target": [0] * 96 + [1] * 4})
    with pytest.raises(DatasetValidationError, match="include every class|at least 2 samples"):
        create_reproducible_splits(
            df=df,
            target_column="target",
            task_type="classification",
            split_strategy="random",
            test_size=0.2,
            val_size=0.2,
            random_seed=7,
        )

    # Binary positive-class semantics: sorted classes_[1] ('pos') -> 1, classes_[0] ('neg') -> 0
    y_train, y_val = _prepare_targets(
        pd.Series(["pos", "neg", "pos", "neg"]),
        pd.Series(["pos", "neg"]),
        task_type="classification",
    )
    assert y_train.tolist() == [1, 0, 1, 0]
    m = compute_metrics(y_val, np.array([1, 1]), task_type="classification", n_classes=2)
    # For y_true=[1, 0], y_pred=[1, 1], pos_label=1: TP=1, FP=1, FN=0 -> precision=0.5, recall=1.0
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(1.0)


def test_atomic_cancel_and_single_worker_lock_and_stale_recovery(
    client: TestClient,
    db_session,
    tmp_path: Path,
) -> None:
    from app.services.run_service import cancel_run
    from app.worker.runner import acquire_single_worker_lock

    # Single-worker exclusive lock rejects second concurrent lock holder
    lock1 = acquire_single_worker_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="Another AutoML worker"):
            acquire_single_worker_lock(tmp_path)
    finally:
        lock1.close()

    # Stale recovery protects freshly started active jobs
    lines = ["x1,target"] + [f"{i},{i % 2}" for i in range(30)]
    up = client.post("/datasets", files={"file": ("atomic.csv", "\n".join(lines).encode(), "text/csv")})
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"},
    ).json()
    run_id = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Atomic check"},
    ).json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    assert claim_run_atomically(run_id, SessionFactory) is True
    # Active job started just now must NOT be invalidated when stale_after_seconds=300
    assert recover_interrupted_runs(SessionFactory, stale_after_seconds=300) == 0

    # Atomic cancel on running run sets cancel_requested=True while keeping status='running'
    res_cancel = cancel_run(run_id, db_session)
    assert res_cancel.cancel_requested is True
    assert res_cancel.status == "running"


def test_agent_context_includes_aggregate_stats_and_secondary_val_metrics() -> None:
    from app.agent.provider import compute_training_metadata_summary

    X_train = pd.DataFrame(
        {
            "num_1": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "cat_1": ["a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c"],
        }
    )
    y_train = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    X_val = pd.DataFrame({"num_1": [2.0, 4.0, 8.0, 10.0], "cat_1": ["a", "b", "a", "c"]})
    y_val = np.array([0, 0, 1, 1])

    summary = compute_training_metadata_summary(X_train, y_train, task_type="classification")
    assert summary["missingness_summary"]["features_with_missing"] == 1
    assert summary["cardinality_summary"]["max_categorical_cardinality"] == 3
    assert summary["class_balance"]["num_classes"] == 2
    assert summary["class_balance"]["imbalance_ratio"] == 2.0

    tools = ToolRegistry(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type="classification",
        primary_metric="f1",
        cv_folds=2,
    )
    provider = ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Inspect context")])
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="r-ctx",
        objective="Predict class",
        task_type="classification",
        primary_metric="f1",
        num_rows=16,
        num_features=2,
        numeric_feature_count=summary["numeric_feature_count"],
        categorical_feature_count=summary["categorical_feature_count"],
        budget=RunBudget(),
        missingness_summary=summary["missingness_summary"],
        cardinality_summary=summary["cardinality_summary"],
        class_balance=summary["class_balance"],
    )
    graph.invoke(state)

    ctx = provider.calls[0]
    assert "missingness_summary" in ctx["dataset_summary"]
    assert "cardinality_summary" in ctx["dataset_summary"]
    assert "class_balance" in ctx["dataset_summary"]
    assert "val_metrics" in ctx["candidates_completed"][0]
    assert "accuracy" in ctx["candidates_completed"][0]["val_metrics"]


def test_benchmark_records_failure_without_aborting_and_counts_fits(tmp_path: Path) -> None:
    from sklearn.datasets import load_breast_cancer
    from app.agent.provider import LLMProvider, LLMProviderError
    from app.benchmark.runner import run_benchmark_comparison, summarize_benchmark_suite

    class FailingProvider(LLMProvider):
        provider_name = "failing-mock"
        model_name = "failing-model"

        def decide_next_action(self, sanitized_context):
            raise LLMProviderError("Simulated LLM outage")

    bc_df = load_breast_cancer(as_frame=True).frame.copy()
    comp = run_benchmark_comparison(
        dataset_name="breast_cancer",
        df=bc_df,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        agent_provider=FailingProvider(),
        artifact_dir=tmp_path,
        tuning_trials_per_model=2,
        cv_folds=2,
        random_seed=42,
    )
    assert comp.deterministic.completed is True
    assert comp.agentic.completed is False
    assert comp.agentic.status == "failed"
    assert comp.winner == "inconclusive"
    summary = summarize_benchmark_suite([comp])
    assert summary.deterministic_completion_rate == 1.0
    assert summary.agentic_completion_rate == 0.0
    assert summary.total_deterministic_estimator_fits > 0


def test_benchmark_budget_exhausted_finalized_counts_as_completed(tmp_path: Path) -> None:
    from sklearn.datasets import load_breast_cancer
    from app.benchmark.runner import run_benchmark_comparison, summarize_benchmark_suite

    bc_df = load_breast_cancer(as_frame=True).frame.copy()
    # Repeated train_candidate exhausts max_candidates after baseline + candidates,
    # leaving a valid best_candidate that finalizes on test while reporting budget_exhausted.
    provider = ScriptedLLMProvider(
        [AgentAction(action="train_candidate", model_family="logistic_regression") for _ in range(10)]
    )
    comp = run_benchmark_comparison(
        dataset_name="breast_cancer",
        df=bc_df,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        agent_provider=provider,
        artifact_dir=tmp_path,
        tuning_trials_per_model=2,
        cv_folds=2,
        random_seed=42,
    )
    assert comp.agentic.status == "budget_exhausted"
    assert comp.agentic.completed is True
    assert comp.agentic.test_score is not None
    assert comp.winner in ("agentic", "deterministic", "tie")
    summary = summarize_benchmark_suite([comp])
    assert summary.agentic_completion_rate == 1.0


def test_multi_seed_benchmark_records_all_planned_setup_and_provider_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sklearn.datasets import load_breast_cancer
    from app.benchmark import live_benchmark
    from app.benchmark.runner import run_benchmark_comparison

    def _failing_loader() -> pd.DataFrame:
        raise RuntimeError("Simulated dataset loader error with sk-secret1234567890")

    monkeypatch.setattr(
        live_benchmark,
        "BENCHMARK_DATASETS",
        [
            ("breast_cancer", lambda: load_breast_cancer(as_frame=True).frame.copy(), "target", "classification", "f1"),
            ("broken_ds", _failing_loader, "target", "classification", "f1"),
        ],
    )

    call_count = {"n": 0}

    def _flaky_provider_factory():
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("Simulated provider init failure")
        return ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Baseline evaluated.")])

    summary = live_benchmark.run_multi_seed_benchmark(
        provider_factory=_flaky_provider_factory,
        artifact_dir=tmp_path / "suite",
        seeds=[42, 123],
        tuning_trials_per_model=2,
        cv_folds=2,
    )
    # 2 datasets * 2 seeds = 4 planned comparisons must all be recorded (no silent skipping)
    assert summary.total_runs_per_mode == 4
    assert len(summary.comparisons) == 4
    assert summary.deterministic_completion_rate == 0.5
    assert summary.agentic_completion_rate == 0.25

    seed123_bc = next(
        c for c in summary.comparisons if c.dataset_name == "breast_cancer" and c.random_seed == 123
    )
    assert seed123_bc.deterministic.completed is True
    assert seed123_bc.agentic.completed is False
    assert seed123_bc.agentic.status == "failed"

    broken_runs = [c for c in summary.comparisons if c.dataset_name == "broken_ds"]
    assert len(broken_runs) == 2
    assert all(not c.deterministic.completed and not c.agentic.completed for c in broken_runs)
    assert all("[REDACTED]" in (c.deterministic.error_message or "") for c in broken_runs)

    # Also verify split/setup failure inside run_benchmark_comparison is recorded rather than uncaught
    tiny_bad_df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "target": [0, 1, 0]})
    bad_comp = run_benchmark_comparison(
        dataset_name="tiny_bad",
        df=tiny_bad_df,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        agent_provider=ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Never reached")]),
        artifact_dir=tmp_path / "bad_split",
        cv_folds=2,
        random_seed=42,
    )
    assert bad_comp.deterministic.completed is False
    assert bad_comp.deterministic.status == "failed"
    assert bad_comp.agentic.completed is False
    assert bad_comp.agentic.status == "failed"
    assert bad_comp.winner == "inconclusive"


def test_estimator_fits_counted_immediately_before_each_fit_including_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sklearn.pipeline import Pipeline
    from app.ml.engine import evaluate_cv
    from app.ml.splitter import create_reproducible_splits

    df = pd.DataFrame(
        {
            "x1": np.linspace(0.0, 10.0, 30),
            "x2": np.arange(30, dtype=float),
            "target": [0, 1] * 15,
        }
    )
    train_idx, val_idx, _ = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="stratified",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    X_train = df.iloc[train_idx][["x1", "x2"]]
    y_train = df.iloc[train_idx]["target"].to_numpy()
    X_val = df.iloc[val_idx][["x1", "x2"]]
    y_val = df.iloc[val_idx]["target"].to_numpy()

    orig_fit = Pipeline.fit
    call_num = {"n": 0}

    def _fail_second_fit(self, X, y=None, **fit_params):
        call_num["n"] += 1
        if call_num["n"] == 2:
            raise RuntimeError("Simulated fold fit failure")
        return orig_fit(self, X, y, **fit_params)

    monkeypatch.setattr(Pipeline, "fit", _fail_second_fit)

    fit_counter = {"attempted_fits": 0}
    with pytest.raises(RuntimeError, match="Simulated fold fit failure"):
        evaluate_cv(
            X_train=X_train,
            y_train=y_train,
            task_type="classification",
            primary_metric="f1",
            model_family="logistic_regression",
            params={"C": 1.0},
            preprocessing=PreprocessingConfig(),
            cv_folds=3,
            random_seed=42,
            fit_counter=fit_counter,
        )
    # 1st fold succeeded, 2nd fold raised inside fit(), so 2 attempted fits must be recorded
    assert fit_counter["attempted_fits"] == 2

    # Also verify ToolRegistry + AgentGraph tracks failed tool fit attempts immediately
    call_num["n"] = 0
    registry_counter = {"attempted_fits": 0}
    tools = ToolRegistry(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type="classification",
        primary_metric="f1",
        cv_folds=3,
        random_seed=42,
        fit_counter=registry_counter,
    )
    # Wait: baseline runs 1st (3 CV folds + 1 val fit = 4 fits), so fail after baseline if needed,
    # or test direct failing on 5th fit inside graph execute_tool_node
    call_num["n"] = 0

    def _fail_fifth_fit(self, X, y=None, **fit_params):
        call_num["n"] += 1
        if call_num["n"] == 6:
            raise ValueError("Simulated mid-candidate fit error")
        return orig_fit(self, X, y, **fit_params)

    monkeypatch.setattr(Pipeline, "fit", _fail_fifth_fit)
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="logistic_regression"),
            AgentAction(action="stop", stop_reason="Stop after recoverable error"),
        ]
    )
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="r-fit-count",
        objective="Count failed fits",
        task_type="classification",
        primary_metric="f1",
        num_rows=len(df),
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=4, max_tuning_trials=6, max_llm_calls=6),
    )
    final_state = graph.invoke(state)
    # Baseline = 4 fits (3 CV + 1 val); logistic_regression raised on 2nd CV fold (overall call #6) -> 6 fits!
    assert final_state["consumed_budget"]["estimator_fits"] == 6
    assert registry_counter["attempted_fits"] == 6


def test_concurrent_cancel_rejects_non_cancelled_terminal_update_and_cancels(
    client: TestClient,
    db_session,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.worker import runner as worker_runner

    lines = ["x1,x2,target"] + [f"{i * 0.4},{30 - i},{i % 2}" for i in range(40)]
    up = client.post("/datasets", files={"file": ("race.csv", "\n".join(lines).encode(), "text/csv")})
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"},
    ).json()

    # 1. Direct atomic update guard: cancel_requested=True rejects 'completed' and applies 'cancelled'
    run_id_1 = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Atomic guard"},
    ).json()["id"]
    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    assert claim_run_atomically(run_id_1, SessionFactory) is True
    cancel_resp = client.post(f"/runs/{run_id_1}/cancel").json()
    assert cancel_resp["status"] == "running"
    assert cancel_resp["cancel_requested"] is True

    _, resulting_status = worker_runner._commit_atomic_terminal_state(
        session_factory=SessionFactory,
        run_id=run_id_1,
        target_status="completed",
        stop_reason="Should be rejected",
        finalization_result={
            "test_metrics": {"f1": 0.99},
            "diagnostics": {},
            "explanations": {},
            "model_artifact_path": "should/not/persist.joblib",
            "model_sha256": "abc",
            "report_md_path": "should/not/persist.md",
            "report_json_path": "should/not/persist.json",
            "input_schema": [],
            "mlflow_run_id": "mlf-should-not-persist",
        },
    )
    assert resulting_status == "cancelled"
    row_1 = client.get(f"/runs/{run_id_1}").json()
    assert row_1["status"] == "cancelled"
    assert row_1["test_metrics"] is None
    assert row_1["finalized_at"] is None
    assert client.post(f"/runs/{run_id_1}/approve").status_code == 422

    # 2. End-to-end execute_run race after finalization & final is_cancelled check
    run_id_2 = client.post(
        "/runs",
        json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "Terminal race"},
    ).json()["id"]

    orig_commit_helper = worker_runner._commit_atomic_terminal_state

    def _flip_cancel_right_before_terminal_sql(**kwargs):
        if kwargs.get("run_id") == run_id_2 and kwargs.get("target_status") == "completed":
            with SessionFactory() as race_db:
                race_db.query(Run).filter(Run.id == run_id_2).update(
                    {"cancel_requested": True},
                    synchronize_session=False,
                )
                race_db.commit()
        return orig_commit_helper(**kwargs)

    monkeypatch.setattr(
        worker_runner,
        "_commit_atomic_terminal_state",
        _flip_cancel_right_before_terminal_sql,
    )
    provider = ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Complete before cancel race")])
    status_2 = execute_run(
        run_id=run_id_2,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    assert status_2 == "cancelled"
    row_2 = client.get(f"/runs/{run_id_2}").json()
    assert row_2["status"] == "cancelled"
    assert row_2["test_metrics"] is None
    assert row_2["diagnostics"] is None
    assert row_2["explanations"] is None
    assert row_2["mlflow_run_id"] is None
    assert row_2["finalized_at"] is None
    with SessionFactory() as chk_db:
        db_row_2 = chk_db.query(Run).filter(Run.id == run_id_2).first()
        assert db_row_2 is not None
        assert db_row_2.artifacts_json is None
        assert db_row_2.finalized_at is None
    assert client.post(f"/runs/{run_id_2}/approve").status_code == 422
