"""Phase 5 verification tests: selective training, calibration, standalone serialization, parity, OOD, XAI, gates & exports."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.db.models import Dataset, DatasetConfiguration, Run
from app.db.session import Base, create_db_engine
from app.main import app
from app.ml.candidates import create_estimator, select_promising_model_families
from app.ml.engine import (
    compute_candidate_fingerprint,
    fit_serving_pipeline_from_config,
    run_phase5_selective_refinement,
    tune_candidate,
)
from app.ml.explain import compute_shap_explanations
from app.ml.finalizer import (
    finalize_and_evaluate,
    load_standalone_model_bundle,
    predict_from_standalone_bundle,
    run_training_serving_parity_check,
)
from app.schemas.ml import CandidateResult, PreprocessingConfig
from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec
from app.worker.runner import execute_run
from sqlalchemy.orm import sessionmaker


def _make_imbalanced_classification_df(n: int = 160, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_min = max(18, int(n * 0.18))
    n_maj = n - n_min
    x1 = np.concatenate([rng.normal(0.0, 1.0, n_maj), rng.normal(2.2, 0.9, n_min)])
    x2 = np.concatenate([rng.normal(0.0, 1.0, n_maj), rng.normal(1.8, 1.0, n_min)])
    cat = np.concatenate([rng.choice(["A", "B"], size=n_maj, p=[0.8, 0.2]), rng.choice(["B", "C"], size=n_min, p=[0.2, 0.8])])
    y = np.concatenate([np.zeros(n_maj, dtype=int), np.ones(n_min, dtype=int)])
    perm = rng.permutation(n)
    return pd.DataFrame({"x1": x1[perm], "x2": x2[perm], "cat": cat[perm], "target": y[perm]})


def _make_regression_df(n: int = 150, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x3 = rng.normal(0.0, 1.0, n)
    y = 3.5 * x1 - 2.0 * x2 + 0.05 * x3 + rng.normal(0.0, 0.4, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "target": y})


def _make_tiny_image_zip(zip_path: Path, n_per_class: int = 12) -> bytes:
    sample_png_bytes = b""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for cls_lbl, base_val in [("bright", 220), ("dark", 25)]:
            for idx in range(n_per_class):
                arr = np.full((16, 16, 3), base_val + (idx % 5), dtype=np.uint8)
                arr[4:12, 4:12, :] = 255 if cls_lbl == "bright" else 10
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                raw = buf.getvalue()
                if not sample_png_bytes:
                    sample_png_bytes = raw
                zf.writestr(f"dataset/{cls_lbl}/img_{idx}.png", raw)
    return sample_png_bytes


def test_selective_models_hpo_gating_and_linear_lasso(tmp_path: Path) -> None:
    df = _make_regression_df(n=120, seed=11)
    X_tr, y_tr = df[["x1", "x2", "x3"]].iloc[:80], df["target"].iloc[:80].to_numpy()
    X_va, y_va = df[["x1", "x2", "x3"]].iloc[80:], df["target"].iloc[80:].to_numpy()

    # linear_regression skips multi-trial sweep because search space is empty
    lin_res = tune_candidate(
        candidate_id="cand_lin",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        task_type="regression",
        primary_metric="r2",
        model_family="linear_regression",
        n_trials=6,
        cv_folds=3,
        random_seed=42,
    )
    assert lin_res.n_trials == 1
    assert lin_res.primary_val_score > 0.7

    lasso_res = tune_candidate(
        candidate_id="cand_lasso",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        task_type="regression",
        primary_metric="r2",
        model_family="lasso",
        n_trials=5,
        cv_folds=3,
        random_seed=42,
    )
    assert lasso_res.primary_val_score > 0.7

    # XAI supports linear_regression, lasso, decision_tree, and bounded permutation fallback for knn
    for fam in ("linear_regression", "lasso", "decision_tree", "knn"):
        pipe, _ = fit_serving_pipeline_from_config(
            X_fit=X_tr,
            y_fit=y_tr,
            model_family=fam,
            task_type="regression",
            params={},
            preprocessing=PreprocessingConfig(),
            random_seed=42,
        )
        xai = compute_shap_explanations(
            pipeline=pipe,
            model_family=fam,
            X_background=X_tr,
            X_explain=X_va,
            feature_columns=["x1", "x2", "x3"],
            y_explain=y_va,
        )
        assert xai["available"] is True
        assert len(xai["feature_importances"]) == 3

    # Selective refinement blocks HPO cleanly when unresolved critical defects exist
    dummy = CandidateResult(
        candidate_id="cand_0_dummy_baseline",
        model_family="dummy_baseline",
        is_baseline=True,
        preprocessing=PreprocessingConfig(),
        cv_mean_score=0.0,
        cv_std_score=0.01,
        val_metrics={"r2": 0.0},
        primary_val_score=0.0,
        fit_time_seconds=0.01,
    )
    raw_ridge = CandidateResult(
        candidate_id="cand_1_ridge",
        model_family="ridge",
        is_baseline=False,
        preprocessing=PreprocessingConfig(),
        pipeline_fingerprint=compute_candidate_fingerprint("ridge", PreprocessingConfig()),
        cv_mean_score=0.8,
        cv_std_score=0.02,
        val_metrics={"r2": 0.8},
        primary_val_score=0.8,
        fit_time_seconds=0.02,
    )
    refined = run_phase5_selective_refinement(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        task_type="regression",
        primary_metric="r2",
        candidates=[dummy.model_dump(), raw_ridge.model_dump()],
        raw_baseline=raw_ridge.model_dump(),
        has_unresolved_critical_defect=True,
        remaining_candidates=4,
        remaining_tuning_trials=8,
        cv_folds=3,
        max_families=2,
    )
    assert refined["hpo_ran"] is False
    assert "unresolved critical data defects" in (refined["hpo_skipped_reason"] or "").lower()
    fams_selected = select_promising_model_families("regression", n_rows=120, n_features=3, max_families=3)
    assert 2 <= len(fams_selected) <= 3


def test_imbalanced_calibration_standalone_bundle_and_export_separation(tmp_path: Path) -> None:
    df = _make_imbalanced_classification_df(n=180, seed=42)
    train_idx = list(range(0, 110))
    val_idx = list(range(110, 145))
    test_idx = list(range(145, 180))

    spec = PreprocessingPipelineSpec(
        version="v2",
        task_type="classification",
        random_seed=42,
        steps=[
            PipelineStepSpec(operation="median_impute", params={}),
            PipelineStepSpec(operation="standard_scale", params={}),
            PipelineStepSpec(operation="onehot_encode", params={}),
            PipelineStepSpec(operation="random_oversample", params={"sampling_strategy": 0.6}, justification="Address minority class imbalance"),
        ],
    )
    best_cand = CandidateResult(
        candidate_id="cand_rf_oversampled",
        model_family="random_forest",
        is_baseline=False,
        preprocessing=PreprocessingConfig(),
        pipeline_spec=spec.model_dump(),
        hyperparameters={"n_estimators": 40, "max_depth": 5},
        n_trials=1,
        cv_mean_score=0.82,
        cv_std_score=0.04,
        val_metrics={"f1": 0.82},
        primary_val_score=0.82,
        fit_time_seconds=0.1,
    )

    art_dir = tmp_path / "artifacts"
    fin = finalize_and_evaluate(
        run_id="run-imbal-1",
        best_candidate=best_cand,
        df=df,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        target_column="target",
        feature_columns=["x1", "x2", "cat"],
        task_type="classification",
        primary_metric="f1",
        random_seed=42,
        artifact_dir=art_dir,
        beats_baseline_ok=True,
    )

    # Rich Phase 5 metrics
    tm = fin["test_metrics"]
    for key in ("f1", "macro_f1", "weighted_f1", "pr_auc", "roc_auc", "brier_score", "log_loss", "ece"):
        assert key in tm and tm[key] is not None

    # Complete standalone model.joblib loading (zero DB/agent state)
    bundle = load_standalone_model_bundle(Path(fin["model_artifact_path"]))
    for req_key in (
        "bundle_version",
        "model_version",
        "pipeline_version",
        "library_versions",
        "random_seed",
        "class_mapping",
        "calibration_config",
        "training_distribution_stats",
        "training_only_resampling",
        "dev_metrics",
        "test_metrics",
        "per_class_metrics",
    ):
        assert req_key in bundle
    assert bundle["training_only_resampling"]["inference_disabled"] is True
    assert fin["training_serving_parity"]["passed"] is True
    assert fin["reliability_validation"]["approval_state"] == "ready_for_approval"

    # Standalone inference parity with direct pipeline + OOD checks
    X_check = df.iloc[val_idx[:5]][["x1", "x2", "cat"]]
    srv = predict_from_standalone_bundle(bundle, X_check, include_local_explanations=False)
    assert srv["reliability"]["ood_detected"] is False
    assert fin["training_serving_parity"]["label_match_rate"] == 1.0

    # Extreme OOD + unseen category flagged explicitly
    ood_row = pd.DataFrame([{"x1": 999.0, "x2": -888.0, "cat": "UNSEEN_LVL"}])
    ood_out = predict_from_standalone_bundle(bundle, ood_row, include_local_explanations=True)
    assert ood_out["reliability"]["ood_detected"] is True
    assert len(ood_out["reliability"]["reliability_warnings"]) >= 1
    assert len(ood_out["reliability"]["unseen_categories"]) == 1

    # Augmented training samples must NEVER leak into processed_val.csv or processed_test.csv
    exports = fin["export_paths"]
    proc_val = pd.read_csv(exports["processed_val_csv"])
    proc_test = pd.read_csv(exports["processed_test_csv"])
    assert len(proc_val) == len(val_idx)
    assert len(proc_test) == len(test_idx)
    assert set(proc_val["sample_origin"].unique()) == {"original"}
    assert set(proc_test["sample_origin"].unique()) == {"original"}
    if "augmented_train_csv" in exports:
        aug_tr = pd.read_csv(exports["augmented_train_csv"])
        assert len(aug_tr) > len(train_idx)


def test_api_approval_gate_parity_block_exports_ood_and_image_roundtrip(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase5.db"
    art_dir = tmp_path / "artifacts"
    cfg_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        artifact_dir=art_dir,
        max_wall_clock_seconds=120,
    )
    engine = create_db_engine(cfg_settings.database_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    from app.api.routes import datasets as ds_routes
    from app.api.routes import models as m_routes
    from app.api.routes import runs as r_routes
    from app.db.session import get_db

    def _override_db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setitem(app.dependency_overrides, get_db, _override_db)
    monkeypatch.setitem(app.dependency_overrides, ds_routes.get_app_settings, lambda: cfg_settings)
    monkeypatch.setitem(app.dependency_overrides, r_routes.get_app_settings, lambda: cfg_settings)
    client = TestClient(app)

    # 1. Regression upload + independent preprocessing export (no model approval required)
    df_reg = _make_regression_df(n=100, seed=9)
    reg_csv = df_reg.to_csv(index=False).encode("utf-8")
    ds_resp = client.post("/datasets", files={"file": ("reg.csv", reg_csv, "text/csv")})
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]
    cfg_resp = client.post(
        f"/datasets/{ds_id}/configure",
        json={"target_column": "target", "task_type": "regression", "primary_metric": "r2", "random_seed": 42},
    )
    assert cfg_resp.status_code == 201
    cfg_id = cfg_resp.json()["id"]

    # Export preprocessing independently without any model run or approval
    prep_apply = client.post(
        f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply",
        json={
            "version": "v1",
            "task_type": "regression",
            "random_seed": 42,
            "steps": [{"operation": "median_impute", "params": {}}, {"operation": "standard_scale", "params": {}}],
        },
    )
    assert prep_apply.status_code == 201
    vid = prep_apply.json()["version_id"]
    exp_prep = client.get(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/versions/{vid}/export?kind=joblib")
    assert exp_prep.status_code == 200
    assert len(exp_prep.content) > 100

    # Create & finalize regression run deterministically via Test helper
    run_create = client.post(
        "/runs",
        json={
            "dataset_id": ds_id,
            "configuration_id": cfg_id,
            "objective": "Predict regression target accurately",
            "budget": {"max_candidates": 6, "max_tuning_trials": 10, "max_llm_calls": 4, "max_wall_clock_seconds": 60},
        },
    )
    assert run_create.status_code == 201
    run_id = run_create.json()["id"]

    from app.agent.provider import AgentAction, LLMProvider

    class _RegProvider(LLMProvider):
        provider_name = "mock"
        model_name = "mock"

        def decide_next_action(self, sanitized_context: Dict[str, Any]):
            if len(sanitized_context.get("candidates_completed", [])) <= 3:
                return AgentAction(action="train_candidate", model_family="lasso"), {"input_tokens": 5, "output_tokens": 5}
            return AgentAction(action="stop", termination_category="objective_achieved", stop_reason="Lasso converged."), {"input_tokens": 5, "output_tokens": 5}

    st = execute_run(
        run_id,
        Session,
        cfg_settings,
        provider_override=_RegProvider(),
        enable_pilot=False,
        enable_phase5_refinement=False,
    )
    assert st == "completed"

    # All run exports work even BEFORE model approval
    for kind in (
        "report_md",
        "report_json",
        "model_bundle",
        "fitted_preprocessing",
        "reliability_report",
        "resource_report",
        "processed_train_csv",
        "processed_val_csv",
        "processed_test_csv",
        "transformation_history_json",
        "data_profile_json",
        "data_diagnosis_json",
    ):
        dl = client.get(f"/runs/{run_id}/artifacts?kind={kind}")
        assert dl.status_code == 200, f"Artifact {kind} failed with {dl.status_code}"

    # Verify RunResponse exposes Phase 5 fields + blocked parity simulation
    run_get = client.get(f"/runs/{run_id}").json()
    assert run_get["approval_state"] == "ready_for_approval"
    assert run_get["diagnostics"]["training_serving_parity"]["passed"] is True
    assert run_get["diagnostics"]["regression_uncertainty"]["available"] is True

    # Simulate parity failure -> approval MUST be blocked with HTTP 422!
    with Session() as db:
        row = db.query(Run).filter(Run.id == run_id).first()
        orig_diag = dict(row.diagnostics_json)
        bad_diag = dict(orig_diag)
        bad_diag["training_serving_parity"] = {"passed": False, "blocking_reasons": ["simulated drift"]}
        row.diagnostics_json = bad_diag
        db.commit()

    blocked_resp = client.post(f"/runs/{run_id}/approve")
    assert blocked_resp.status_code == 422
    assert "parity" in blocked_resp.json()["detail"].lower()

    # Restore valid diagnostics, approve, test API prediction + interval + OOD warning
    with Session() as db:
        row = db.query(Run).filter(Run.id == run_id).first()
        row.diagnostics_json = orig_diag
        db.commit()

    apr_resp = client.post(f"/runs/{run_id}/approve")
    assert apr_resp.status_code == 200
    model_id = apr_resp.json()["id"]
    assert apr_resp.json()["model_version"] == f"model-{run_id[:8]}"

    # Valid prediction
    pred_ok = client.post(f"/models/{model_id}/predict", json={"records": [{"x1": 0.5, "x2": -0.3, "x3": 0.1}]})
    assert pred_ok.status_code == 200
    pred_data = pred_ok.json()
    assert pred_data["ood_detected"] is False
    assert pred_data["prediction_intervals"] is not None
    assert pred_data["prediction_intervals"][0]["lower"] < pred_data["predictions"][0] < pred_data["prediction_intervals"][0]["upper"]

    # Extreme OOD prediction warns cleanly
    pred_ood = client.post(f"/models/{model_id}/predict", json={"records": [{"x1": 5000.0, "x2": -5000.0, "x3": 2000.0}]})
    assert pred_ood.status_code == 200
    assert pred_ood.json()["ood_detected"] is True
    assert len(pred_ood.json()["reliability_warnings"]) >= 1

    # 2. Image ZIP dataset parity & inference roundtrip + malformed image rejection
    zip_path = tmp_path / "imgs.zip"
    sample_png = _make_tiny_image_zip(zip_path, n_per_class=10)
    with zip_path.open("rb") as fh:
        img_ds = client.post("/datasets", files={"file": ("imgs.zip", fh.read(), "application/zip")})
    assert img_ds.status_code == 201
    img_ds_id = img_ds.json()["id"]
    img_cfg = client.post(
        f"/datasets/{img_ds_id}/configure",
        json={"target_column": "label", "task_type": "classification", "primary_metric": "f1", "random_seed": 42},
    )
    assert img_cfg.status_code == 201
    img_cfg_id = img_cfg.json()["id"]

    img_run_resp = client.post(
        "/runs",
        json={
            "dataset_id": img_ds_id,
            "configuration_id": img_cfg_id,
            "objective": "Classify bright vs dark synthetic images",
            "budget": {"max_candidates": 6, "max_tuning_trials": 8, "max_llm_calls": 4, "max_wall_clock_seconds": 60},
        },
    )
    img_run_id = img_run_resp.json()["id"]

    class _ImgProvider(LLMProvider):
        provider_name = "mock"
        model_name = "mock"

        def decide_next_action(self, sanitized_context: Dict[str, Any]):
            if len(sanitized_context.get("candidates_completed", [])) <= 3:
                return AgentAction(action="train_candidate", model_family="logistic_regression"), {"input_tokens": 5, "output_tokens": 5}
            return AgentAction(action="stop", termination_category="objective_achieved", stop_reason="Image classifier ready."), {"input_tokens": 5, "output_tokens": 5}

    st_img = execute_run(
        img_run_id,
        Session,
        cfg_settings,
        provider_override=_ImgProvider(),
        enable_pilot=False,
        enable_phase5_refinement=False,
    )
    assert st_img == "completed"
    img_run_info = client.get(f"/runs/{img_run_id}").json()
    assert img_run_info["diagnostics"]["training_serving_parity"]["passed"] is True
    assert img_run_info["diagnostics"]["training_serving_parity"]["checks"]["image_modality_parity"] is True

    img_model_id = client.post(f"/runs/{img_run_id}/approve").json()["id"]
    img_pred_api = client.post(f"/models/{img_model_id}/predict-image", files={"file": ("sample.png", sample_png, "image/png")})
    assert img_pred_api.status_code == 200
    assert img_pred_api.json()["preprocessed_image_data_url"].startswith("data:image/png;base64,")

    # Corrupted image bytes cleanly rejected with HTTP 422
    bad_img = client.post(f"/models/{img_model_id}/predict-image", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert bad_img.status_code == 422

    # Rejection endpoint blocks retroactive promotion cleanly
    img_run_2 = client.post(
        "/runs",
        json={
            "dataset_id": img_ds_id,
            "configuration_id": img_cfg_id,
            "objective": "Second test run for explicit reject flow",
            "budget": {"max_candidates": 4, "max_tuning_trials": 4, "max_llm_calls": 2, "max_wall_clock_seconds": 60},
        },
    ).json()["id"]
    execute_run(img_run_2, Session, cfg_settings, provider_override=_ImgProvider(), enable_pilot=False, enable_phase5_refinement=False)
    rej_resp = client.post(f"/runs/{img_run_2}/reject?reason=Insufficient+margin")
    assert rej_resp.status_code == 200
    assert rej_resp.json()["approval_state"] == "rejected"
    assert client.get(f"/runs/{img_run_2}").json()["approval_state"] == "rejected"
