from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.agent.provider import AgentAction
from app.benchmark.runner import run_generalized_baseline_comparison
from app.core.config import Settings
from app.db.models import Dataset, DatasetConfiguration, Run
from app.db.session import Base, create_db_engine, get_db
from app.main import app
from app.ml.profiler import profile_dataframe
from app.ml.splitter import create_reproducible_splits, save_split_artifact
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def test_unified_training_and_serving_with_full_data_centric_pipeline(tmp_path: Path) -> None:
    db_path = tmp_path / "p6_e2e.db"
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    app_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        artifact_dir=art_dir,
        mlflow_tracking_uri=f"file://{tmp_path / 'mlruns'}",
    )
    engine = create_db_engine(app_settings.database_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    rng = np.random.RandomState(42)
    n = 150
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = x1 * 1.4 + rng.normal(0.0, 0.01, size=n)  # Collinear with x1
    x3 = rng.normal(0.0, 1.0, size=n)
    x_nzv = np.array([0.0] * (n - 1) + [10.0])  # NZV
    cats = [f"rare_{i}" if i < 20 else ("vip" if i % 4 == 0 else "std") for i in range(n)]
    score = x1 + 0.8 * x3 + np.where(pd.Series(cats) == "vip", 1.2, -0.5)
    y = np.where(score > 1.0, "positive", "negative")
    # Introduce controlled missingness in x1
    x1[np.arange(0, n, 10)] = np.nan

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x_nzv": x_nzv,
            "cat_tier": cats,
            "target": y,
        }
    )
    ds_dir = art_dir / "datasets" / "ds-p6"
    ds_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ds_dir / "raw.csv"
    df.to_csv(csv_path, index=False)

    prof = profile_dataframe(df)
    feats = ["x1", "x2", "x3", "x_nzv", "cat_tier"]
    t_idx, v_idx, te_idx = create_reproducible_splits(
        df, "target", "classification", "stratified", 0.2, 0.2, 42, feature_columns=feats
    )
    sp_path = save_split_artifact(art_dir, "ds-p6", "cfg-p6", "stratified", 42, t_idx, v_idx, te_idx)

    with Session() as db:
        db.add(
            Dataset(
                id="ds-p6",
                name="p6.csv",
                file_path=str(csv_path),
                file_size_bytes=csv_path.stat().st_size,
                num_rows=len(df),
                num_columns=len(df.columns),
                profile_json=prof.model_dump(),
            )
        )
        db.add(
            DatasetConfiguration(
                id="cfg-p6",
                dataset_id="ds-p6",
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
                splits_artifact_path=str(sp_path),
                warnings_json=[],
            )
        )
        db.add(
            Run(
                id="run-p6",
                dataset_id="ds-p6",
                configuration_id="cfg-p6",
                objective="Classify target with unified data-centric pipeline",
                status="queued",
                current_stage="queued",
                budget_json=RunBudget(max_candidates=6, max_tuning_trials=10, max_llm_calls=5).model_dump(),
                consumed_budget_json={},
                candidates_json=[],
                llm_usage_json={},
            )
        )
        db.commit()

    dc_prep = PreprocessingConfig(
        add_missing_indicators=True,
        drop_constant_nzv=True,
        collinearity_threshold=0.95,
        categorical_encode="frequency",
        rare_category_min_freq=0.05,
        feature_interactions="row_stats",
        scaler="robust",
        class_weight="balanced",
        augmentation="minority_jitter",
    )
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                model_family="logistic_regression",
                preprocessing=dc_prep,
                rationale="Apply full data-centric cleaning, frequency encoding, and minority_jitter.",
            ),
            AgentAction(action="stop", stop_reason="Data-centric pipeline validated."),
        ]
    )
    status = execute_run("run-p6", Session, app_settings, provider_override=provider, enable_pilot=False)
    assert status == "completed"

    def _override_db():
        with Session() as s:
            yield s

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        apr = client.post("/runs/run-p6/approve")
        assert apr.status_code == 200, apr.text
        model_id = apr.json()["id"]

        # Unseen sample containing missing value + completely new rare category
        sample = {"x1": None, "x2": 1.8, "x3": 1.4, "x_nzv": 0.0, "cat_tier": "UNSEEN_NEW_CAT"}
        pred_resp = client.post(f"/models/{model_id}/predict", json={"records": [sample]})
        assert pred_resp.status_code == 200, pred_resp.text
        body = pred_resp.json()

        with Session() as db:
            run_row = db.query(Run).filter(Run.id == "run-p6").first()
            bundle = joblib.load(run_row.artifacts_json["model_artifact_path"])

        sample_df = pd.DataFrame([sample])[feats]
        direct_idx = int(bundle["pipeline"].predict(sample_df)[0])
        direct_label = bundle["label_encoder"].inverse_transform([direct_idx])[0]
        direct_probs = bundle["pipeline"].predict_proba(sample_df)[0]
        classes = list(bundle["label_encoder"].classes_)
        assert body["predictions"][0] == str(direct_label)
        for cls_name, p_val in zip(classes, direct_probs):
            assert abs(body["probabilities"][0][str(cls_name)] - float(p_val)) < 1e-6
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_cross_domain_data_centric_benchmark_suites(tmp_path: Path) -> None:
    rng = np.random.RandomState(99)
    n = 160
    # Unseen skewed noisy collinear regression dataset
    xr1 = np.exp(rng.normal(0.0, 1.3, size=n))
    xr_dup = xr1 * 2.0 + rng.normal(0.0, 0.01, size=n)
    xr2 = rng.normal(0.0, 1.0, size=n)
    xr_nzv = np.array([1.0] * (n - 1) + [50.0])
    yr = 2.5 * np.log1p(xr1) + 0.8 * xr2 + rng.normal(0.0, 0.3, size=n)
    df_reg = pd.DataFrame({"xr1": xr1, "xr_dup": xr_dup, "xr2": xr2, "xr_nzv": xr_nzv, "target": yr})

    reg_comp = run_generalized_baseline_comparison(
        dataset_name="unseen_skew_collinear_reg",
        df=df_reg,
        target_column="target",
        task_type="regression",
        primary_metric="rmse",
        artifact_dir=tmp_path / "bench_reg",
        split_strategy="random",
        tuning_trials_per_model=2,
        cv_folds=3,
        random_seed=42,
        max_wall_clock_seconds=60,
    )
    assert reg_comp.generalized_adaptive.completed is True
    assert reg_comp.generalized_adaptive.test_score is not None

    # Unseen imbalanced high-cardinality classification dataset
    cats = ["hot_vip" if i % 6 == 0 else (f"tail_{i}" if i % 5 == 0 else "norm") for i in range(n)]
    xc1 = rng.normal(0.0, 1.0, size=n)
    xc2 = rng.normal(0.0, 1.0, size=n)
    yc = np.array([1 if (cats[i] == "hot_vip" and xc1[i] > -0.3) else 0 for i in range(n)])
    df_cls = pd.DataFrame({"cat": cats, "xc1": xc1, "xc2": xc2, "target": yc})

    cls_comp = run_generalized_baseline_comparison(
        dataset_name="unseen_imb_highcard_cls",
        df=df_cls,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        artifact_dir=tmp_path / "bench_cls",
        split_strategy="stratified",
        tuning_trials_per_model=2,
        cv_folds=3,
        random_seed=42,
        max_wall_clock_seconds=60,
    )
    assert cls_comp.generalized_adaptive.completed is True
    assert cls_comp.generalized_adaptive.test_score is not None
