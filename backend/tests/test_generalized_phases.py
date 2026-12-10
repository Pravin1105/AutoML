import io
import zipfile

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.ml.modalities import default_modality_registry
from app.ml.profiler import profile_dataframe
from app.ml.splitter import compute_feature_hashes, create_reproducible_splits


def _sample_rgb_png(color=(100, 140, 180)) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((24, 24, 3), color, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_e1_modality_registry_and_persisted_config(client: TestClient, test_settings: Settings) -> None:
    test_settings.max_columns = 500
    assert {"tabular", "image_archive"}.issubset(set(default_modality_registry.list_modalities()))

    # Tabular CSV with free-text column -> detects tabular_mixed_text and task recommendation
    rows = ["text_review,amount,label"]
    for i in range(20):
        txt = (
            f"This product exceeded every expectation on delivery day {i}"
            if i % 2 == 0
            else f"Terrible quality broken item arrived late number {i}"
        )
        rows.append(f'"{txt}",{10.0 + i},{i % 2}')
    csv_bytes = "\n".join(rows).encode("utf-8")

    csv_resp = client.post("/datasets", files={"file": ("reviews.csv", csv_bytes, "text/csv")})
    assert csv_resp.status_code == 201, csv_resp.text
    prof = csv_resp.json()["profile"]
    assert prof["modality"] == "tabular_mixed_text"
    assert prof["modality_config"]["text_columns"] == ["text_review"]
    col_types = {c["name"]: c["inferred_type"] for c in prof["columns"]}
    assert col_types["text_review"] == "text"
    assert col_types["amount"] == "numeric"
    rec = prof["task_recommendation"]
    assert rec is not None
    assert rec["recommended_target"] == "label"
    assert rec["recommended_task_type"] == "classification"

    # ZIP image archive -> detects image_archive and persists ImageFeatureConfig
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        for i in range(5):
            zf.writestr(f"alpha/a_{i}.png", _sample_rgb_png((220 - i * 5, 30, 30)))
            zf.writestr(f"beta/b_{i}.png", _sample_rgb_png((30, 30, 220 - i * 5)))

    zip_resp = client.post("/datasets", files={"file": ("imgs.zip", zbuf.getvalue(), "application/zip")})
    assert zip_resp.status_code == 201, zip_resp.text
    zprof = zip_resp.json()["profile"]
    assert zprof["modality"] == "image_archive"
    assert zprof["modality_config"]["grid_size"] == test_settings.image_grid_size
    assert zprof["modality_config"]["canonicalize_polarity"] is True


def test_e1_profiler_distribution_stats_and_regression_recommendation() -> None:
    rng = np.random.RandomState(42)
    vals = np.concatenate([rng.normal(0.0, 1.0, 35), np.array([40.0, 50.0, 60.0, 0.0, 0.0])])
    df = pd.DataFrame(
        {
            "x_skewed": vals,
            "cost": 3.0 * vals + rng.normal(0.0, 0.5, 40),
        }
    )
    prof = profile_dataframe(df)
    stats = prof.columns[0].numeric_stats
    assert stats is not None
    assert stats["skewness"] is not None and stats["skewness"] > 2.0
    assert stats["iqr_outlier_ratio"] is not None and stats["iqr_outlier_ratio"] > 0.0
    assert prof.task_recommendation is not None
    assert prof.task_recommendation.recommended_task_type == "regression"
    assert prof.task_recommendation.recommended_target == "cost"
    assert prof.task_recommendation.recommended_metric == "mae"


def test_e1_duplicate_aware_split_prevents_train_val_test_hash_overlap() -> None:
    # 12 distinct groups (each repeated 3 times = 36 rows), 2 balanced classes
    rows = []
    for g in range(12):
        cls = "pos" if g % 2 == 0 else "neg"
        for _ in range(3):
            rows.append({"f1": float(g), "f2": float(g * 2 + 1), "label": cls})
    df = pd.DataFrame(rows)
    feat_cols = ["f1", "f2"]

    t_idx, v_idx, te_idx = create_reproducible_splits(
        df=df,
        target_column="label",
        task_type="classification",
        split_strategy="duplicate_aware",
        test_size=0.25,
        val_size=0.25,
        random_seed=42,
        feature_columns=feat_cols,
    )
    hashes = compute_feature_hashes(df, feat_cols)
    h_tr = set(hashes[t_idx].tolist())
    h_va = set(hashes[v_idx].tolist())
    h_te = set(hashes[te_idx].tolist())

    assert h_tr.isdisjoint(h_va)
    assert h_tr.isdisjoint(h_te)
    assert h_va.isdisjoint(h_te)
    assert len(t_idx) + len(v_idx) + len(te_idx) == len(df)


def test_e2_adaptive_preprocessing_text_outliers_missing_indicators_and_joint_tuning() -> None:
    import pickle
    from app.agent.graph import build_automl_graph, create_initial_agent_state
    from app.agent.provider import AgentAction
    from app.agent.tools import ToolRegistry
    from app.ml.engine import train_candidate, tune_candidate
    from app.ml.preprocessing import build_preprocessor
    from app.schemas.ml import PreprocessingConfig
    from app.schemas.run import RunBudget
    from tests.test_agent_graph import ScriptedLLMProvider

    rng = np.random.RandomState(42)
    texts_tr = [
        ("excellent reliable fast sturdy quality item " + f"doc{i}")
        if i % 2 == 0
        else ("defective broken unusable poor disappointing junk " + f"doc{i}")
        for i in range(60)
    ]
    X_tr = pd.DataFrame(
        {
            "review_text": texts_tr,
            "num": [float(rng.randn()) if i % 5 != 0 else np.nan for i in range(60)],
        }
    )
    # Inject extreme outlier in training fold + extreme unseen outlier in val
    X_tr.loc[1, "num"] = 5000.0
    y_tr = np.array([1 if i % 2 == 0 else 0 for i in range(60)])

    X_va = pd.DataFrame(
        {
            "review_text": [
                "excellent fast sturdy item" if i % 2 == 0 else "defective broken poor item"
                for i in range(20)
            ],
            "num": [0.1 if i % 4 != 0 else np.nan for i in range(20)],
        }
    )
    X_va.loc[2, "num"] = 99999.0
    y_va = np.array([1 if i % 2 == 0 else 0 for i in range(20)])

    cfg_text = PreprocessingConfig(
        add_missing_indicators=True,
        outlier_clip="iqr",
        text_encode="tfidf",
        text_max_features=40,
        class_weight="balanced",
    )
    prep = build_preprocessor(X_tr, cfg_text, task_type="classification", random_seed=42)
    Xt_tr = prep.fit_transform(X_tr, y_tr)
    Xt_va = prep.transform(X_va)
    assert Xt_tr.shape[1] == Xt_va.shape[1]
    assert np.isfinite(Xt_tr).all() and np.isfinite(Xt_va).all()
    # Clipping must keep transformed val outlier finite and bounded near train range
    assert float(np.max(np.abs(Xt_va[:, 0]))) < 20.0
    unpickled = pickle.loads(pickle.dumps(prep))
    assert np.allclose(unpickled.transform(X_va), Xt_va)

    res_text = train_candidate(
        "logreg_text",
        X_tr,
        y_tr,
        X_va,
        y_va,
        "classification",
        "accuracy",
        "logistic_regression",
        params={"C": 2.0},
        preprocessing=cfg_text,
        cv_folds=3,
        random_seed=42,
    )
    assert res_text.primary_val_score >= 0.90

    # Joint preprocessing + hyperparameter optimization on imbalanced skewed tabular data
    n_imb = 90
    x1 = rng.exponential(scale=2.0, size=n_imb)
    y_imb = np.array([1 if (x1[i] > 3.5 and i % 3 == 0) else 0 for i in range(n_imb)])
    if (y_imb == 1).sum() < 8:
        y_imb[:10] = 1
    X_imb_tr = pd.DataFrame({"x1": x1, "x2": rng.randn(n_imb)})
    X_imb_va = pd.DataFrame({"x1": rng.exponential(scale=2.0, size=30), "x2": rng.randn(30)})
    y_imb_va = np.array([1] * 6 + [0] * 24)

    joint_res = tune_candidate(
        "joint_xgb",
        X_imb_tr,
        y_imb,
        X_imb_va,
        y_imb_va,
        "classification",
        "f1",
        "xgboost",
        n_trials=4,
        tune_preprocessing=True,
        cv_folds=3,
        random_seed=42,
    )
    assert joint_res.n_trials == 4
    assert joint_res.candidate_id == "joint_xgb"

    # Agent supports explicit hyperparameters on train_candidate + joint tune_candidate
    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "classification", "accuracy", cv_folds=3, random_seed=42)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                model_family="logistic_regression",
                hyperparameters={"C": 0.2},
            ),
            AgentAction(
                action="tune_candidate",
                model_family="svm",
                n_trials=3,
                tune_preprocessing=True,
            ),
            AgentAction(action="stop", stop_reason="Joint optimization verified."),
        ]
    )
    graph = build_automl_graph(provider, tools, lambda *a: None, lambda: False)
    state = create_initial_agent_state(
        "run-e2", "Classify reviews", "classification", "accuracy", 80, 2, 1, 1,
        RunBudget(max_candidates=8, max_tuning_trials=20, max_llm_calls=5),
        enable_pilot=True,
    )
    final = graph.invoke(state)
    assert final["status"] == "completed"
    cands = final["candidate_results"]
    assert any(c.get("hyperparameters", {}).get("C") == 0.2 for c in cands)
    assert any(str(c.get("candidate_id", "")).endswith("_joint_tuned") for c in cands)


def test_e3_error_diagnosis_generalization_audit_and_unified_bundle_modality(
    client: TestClient,
    db_session,
    test_settings: Settings,
    tmp_path,
) -> None:
    import joblib
    from PIL import ImageDraw
    from sqlalchemy.orm import sessionmaker
    from app.agent.provider import AgentAction
    from app.ml.diagnostics import compute_validation_error_analysis, diagnose_experiment_state
    from app.ml.finalizer import finalize_and_evaluate
    from app.ml.splitter import create_reproducible_splits
    from app.schemas.ml import CandidateResult, PreprocessingConfig
    from app.services.model_service import get_authorized_artifact_path
    from app.worker.runner import execute_run
    from tests.test_agent_graph import ScriptedLLMProvider

    # 1. Overconfident probability & recall gap diagnostics
    y_v = np.array([0, 0, 0, 0, 1, 1])
    y_p = np.array([0, 0, 0, 0, 0, 0])
    y_pr = np.array([[0.95, 0.05]] * 6)
    err = compute_validation_error_analysis(y_v, y_p, "classification", y_proba=y_pr)
    assert err["overconfident_error_rate"] > 0.25
    assert "log_loss" in err
    diag_state = diagnose_experiment_state(
        candidates=[
            {"is_baseline": True, "model_family": "dummy_baseline", "primary_val_score": 0.66, "cv_mean_score": 0.66, "cv_std_score": 0.0},
            {"is_baseline": False, "model_family": "logistic_regression", "primary_val_score": 0.70, "cv_mean_score": 0.85, "cv_std_score": 0.02, "error_analysis": err},
        ],
        signal_diagnostics={"signal_strength": "moderate", "skewed_numeric_features": 1, "class_balance": {"is_imbalanced": True, "imbalance_ratio": 4.0}},
        primary_metric="accuracy",
    )
    levers = {item["lever"] for item in diag_state["suggested_levers"]}
    assert "class_weight" in levers
    assert "numeric_transform" in levers
    assert "overconfident_errors" in diag_state["issues"]

    # 2. Generalization audit reports non_duplicate_test_metrics when test contains both duplicate and unique rows
    rows = []
    for i in range(60):
        val = float(i % 15) if i < 30 else float(100 + i)
        cls = 1 if (7 <= val <= 14) or val >= 145 else 0
        rows.append({"x1": val, "x2": val * 0.5, "label": cls})
    df_dup = pd.DataFrame(rows)
    t_idx, v_idx, te_idx = create_reproducible_splits(
        df_dup, "label", "classification", "stratified", 0.25, 0.2, 42
    )
    cand = CandidateResult(
        candidate_id="cand_dup",
        model_family="logistic_regression",
        preprocessing=PreprocessingConfig(),
        cv_mean_score=0.95,
        cv_std_score=0.02,
        val_metrics={"accuracy": 0.95},
        primary_val_score=0.95,
        fit_time_seconds=0.1,
    )
    fin = finalize_and_evaluate(
        run_id="run-e3-dup",
        best_candidate=cand,
        df=df_dup,
        train_indices=t_idx,
        val_indices=v_idx,
        test_indices=te_idx,
        target_column="label",
        feature_columns=["x1", "x2"],
        task_type="classification",
        primary_metric="accuracy",
        random_seed=42,
        artifact_dir=tmp_path / "e3_fin",
    )
    gen = fin["generalization"]
    assert gen["exact_feature_overlap_count"] > 0
    assert gen["non_duplicate_test_metrics"] is not None

    # 3. Unified persisted bundle modality & modality_config for image prediction
    test_settings.max_columns = 500
    def _shape(kind: str) -> bytes:
        im = Image.new("RGB", (48, 48), (12, 12, 12))
        d = ImageDraw.Draw(im)
        if kind == "box":
            d.rectangle((12, 12, 36, 36), outline=(240, 240, 240), width=4)
        else:
            d.line((10, 24, 38, 24), fill=(240, 240, 240), width=4)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        for i in range(6):
            zf.writestr(f"box/b_{i}.png", _shape("box"))
            zf.writestr(f"line/l_{i}.png", _shape("line"))

    up = client.post("/datasets", files={"file": ("e3_imgs.zip", zbuf.getvalue(), "application/zip")})
    assert up.status_code == 201
    ds_id = up.json()["id"]
    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "label", "task_type": "classification", "primary_metric": "f1", "test_size": 0.2, "val_size": 0.25, "random_seed": 42},
    ).json()
    run_id = client.post("/runs", json={"dataset_id": ds_id, "configuration_id": cfg["id"], "objective": "E3 unified parity"}).json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=ScriptedLLMProvider([
            AgentAction(action="train_candidate", model_family="logistic_regression"),
            AgentAction(action="stop", stop_reason="Done"),
        ]),
    )
    approved = client.post(f"/runs/{run_id}/approve").json()
    assert approved["modality"] == "image_archive"
    bundle = joblib.load(get_authorized_artifact_path(run_id, "model_bundle", db_session))
    assert bundle["modality"] == "image_archive"
    assert bundle["modality_config"]["grid_size"] == test_settings.image_grid_size

    pred_img = client.post(
        f"/models/{approved['id']}/predict-image",
        files={"file": ("q.png", _shape("box"), "image/png")},
    )
    assert pred_img.status_code == 200
    body = pred_img.json()
    assert body["preprocessed_image_data_url"].startswith("data:image/png;base64,")


def test_e4_cross_domain_generalized_benchmark(tmp_path) -> None:
    from PIL import ImageDraw
    from sklearn.datasets import load_wine, make_friedman1
    from app.benchmark.runner import run_generalized_baseline_comparison
    from app.ml.modalities import default_modality_registry

    settings = Settings()

    # 1. Multiclass tabular (wine)
    wine_df = load_wine(as_frame=True).frame.copy()
    c_wine = run_generalized_baseline_comparison(
        dataset_name="wine",
        df=wine_df,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        artifact_dir=tmp_path / "wine",
        tuning_trials_per_model=3,
        cv_folds=3,
        random_seed=42,
    )
    assert c_wine.conventional_ml.completed and c_wine.deterministic_automl.completed and c_wine.generalized_adaptive.completed
    assert c_wine.generalized_adaptive.tuning_trials_used <= c_wine.deterministic_automl.tuning_trials_used
    assert float(c_wine.generalized_adaptive.test_score or 0.0) >= 0.90

    # 2. Outlier-heavy regression
    rng = np.random.RandomState(42)
    Xf, yf = make_friedman1(n_samples=160, n_features=8, noise=0.5, random_state=42)
    Xf[:8, 0] += 50.0  # feature outliers
    df_reg = pd.DataFrame(Xf, columns=[f"f{i}" for i in range(8)])
    df_reg["target"] = yf
    c_reg = run_generalized_baseline_comparison(
        dataset_name="friedman_outliers",
        df=df_reg,
        target_column="target",
        task_type="regression",
        primary_metric="rmse",
        artifact_dir=tmp_path / "reg",
        tuning_trials_per_model=3,
        cv_folds=3,
        random_seed=42,
    )
    assert c_reg.generalized_adaptive.completed
    assert c_reg.generalized_adaptive.tuning_trials_used <= c_reg.deterministic_automl.tuning_trials_used

    # 3. Mixed text + tabular CSV
    txt_rows = []
    for i in range(60):
        txt = (
            f"verified premium service prompt delivery order {i}"
            if i % 2 == 0
            else f"broken damaged refund delay missing order {i}"
        )
        txt_rows.append({"notes": txt, "amount": float(i % 10), "target": i % 2})
    df_txt = pd.DataFrame(txt_rows)
    c_txt = run_generalized_baseline_comparison(
        dataset_name="mixed_text",
        df=df_txt,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        modality="tabular_mixed_text",
        artifact_dir=tmp_path / "txt",
        tuning_trials_per_model=3,
        cv_folds=3,
        random_seed=42,
    )
    assert float(c_txt.generalized_adaptive.test_score or 0.0) >= 0.90

    # 4. Mixed-polarity image archive via ImageArchiveModalityAdapter
    def _mk_polar_shape(kind: str, light_bg: bool) -> bytes:
        bg = (245, 245, 245) if light_bg else (15, 15, 15)
        fg = (20, 20, 20) if light_bg else (235, 235, 235)
        im = Image.new("RGB", (48, 48), bg)
        d = ImageDraw.Draw(im)
        if kind == "circle":
            d.ellipse((12, 12, 36, 36), outline=fg, width=4)
        else:
            d.line((10, 24, 38, 24), fill=fg, width=4)
        b = io.BytesIO()
        im.save(b, format="PNG")
        return b.getvalue()

    zip_path = tmp_path / "shapes_mix.zip"
    csv_out = tmp_path / "shapes_mix.csv"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for i in range(10):
            zf.writestr(f"circle/c_{i}.png", _mk_polar_shape("circle", light_bg=(i % 2 == 0)))
            zf.writestr(f"hbar/h_{i}.png", _mk_polar_shape("hbar", light_bg=(i % 2 == 0)))
    ingest = default_modality_registry.resolve_for_filename(zip_path.name).ingest(zip_path, csv_out, settings)
    c_img = run_generalized_baseline_comparison(
        dataset_name="mixed_polarity_images",
        df=ingest.df,
        target_column="label",
        task_type="classification",
        primary_metric="f1",
        modality=ingest.modality,
        modality_config=ingest.modality_config,
        artifact_dir=tmp_path / "img",
        tuning_trials_per_model=3,
        cv_folds=3,
        random_seed=42,
    )
    assert c_img.generalized_adaptive.completed
    assert float(c_img.generalized_adaptive.test_score or 0.0) >= 0.90
