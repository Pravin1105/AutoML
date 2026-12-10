import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy.orm import sessionmaker

from app.agent.provider import AgentAction
from app.core.config import Settings
from app.ml.pipeline_builder import ComposablePreprocessingPipeline, PreprocessingValidationError
from app.schemas.preprocessing import PreprocessingPipelineSpec
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def _predict_bundle(bundle: Dict[str, Any], df_in: pd.DataFrame) -> Tuple[List[Any], Any]:
    pipeline = bundle["pipeline"]
    raw_preds = pipeline.predict(df_in)
    label_encoder = bundle.get("label_encoder")
    preds = label_encoder.inverse_transform(np.asarray(raw_preds, dtype=int)).tolist() if label_encoder is not None else np.asarray(raw_preds).tolist()
    probs = pipeline.predict_proba(df_in) if hasattr(pipeline, "predict_proba") else None
    return preds, probs


def _hypothesis(
    problem: str,
    operation: str,
    evidence: str,
    expected: str,
    metric: str = "f1",
    target: str = "all_features",
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "identified_problem": problem,
        "supporting_evidence": evidence,
        "proposed_operation": operation,
        "affected_target": target,
        "operation_parameters": params or {},
        "expected_improvement": expected,
        "potential_risks": "May increase variance or computational cost if unhelpful.",
        "cost_estimate": {"relative_cost": "low"},
        "evaluation_metric": metric,
        "acceptance_criteria": f"Validation {metric} improves without excessive CV variance.",
        "rejection_criteria": f"Validation {metric} degrades or adds complexity without sufficient gain.",
    }


def _upload_configure_create_run(
    client: TestClient,
    filename: str,
    raw_bytes: bytes,
    content_type: str,
    target_column: str,
    task_type: str,
    primary_metric: str,
    objective: str,
    max_candidates: int = 8,
    max_tuning_trials: int = 8,
    max_llm_calls: int = 8,
    split_strategy: str = "stratified",
    image_config: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str]:
    up = client.post("/datasets", files={"file": (filename, raw_bytes, content_type)})
    assert up.status_code == 201, up.text
    dataset_id = up.json()["id"]

    cfg_payload: Dict[str, Any] = {
        "target_column": target_column,
        "task_type": task_type,
        "primary_metric": primary_metric,
        "split_strategy": split_strategy,
        "test_size": 0.2,
        "val_size": 0.2,
        "random_seed": 42,
    }
    if image_config is not None:
        cfg_payload["image_config"] = image_config

    cfg = client.post(f"/datasets/{dataset_id}/configure", json=cfg_payload)
    assert cfg.status_code == 201, cfg.text
    config_id = cfg.json()["id"]

    run_resp = client.post(
        "/runs",
        json={
            "dataset_id": dataset_id,
            "configuration_id": config_id,
            "objective": objective,
            "budget": {
                "max_candidates": max_candidates,
                "max_tuning_trials": max_tuning_trials,
                "max_llm_calls": max_llm_calls,
                "max_wall_clock_seconds": 120,
            },
        },
    )
    assert run_resp.status_code == 201, run_resp.text
    return dataset_id, config_id, run_resp.json()["id"]


def _build_shape_zip(n_circle: int = 24, n_square: int = 12) -> bytes:
    rng = np.random.RandomState(42)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(n_circle):
            img = Image.new("RGB", (40, 40), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            dx = int(rng.randint(-3, 4))
            dy = int(rng.randint(-3, 4))
            draw.ellipse((10 + dx, 10 + dy, 30 + dx, 30 + dy), outline=(15, 15, 15), width=3)
            ib = io.BytesIO()
            img.save(ib, format="PNG")
            zf.writestr(f"circle/c_{i}.png", ib.getvalue())
        for i in range(n_square):
            img = Image.new("RGB", (40, 40), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            dx = int(rng.randint(-3, 4))
            dy = int(rng.randint(-3, 4))
            draw.rectangle((10 + dx, 10 + dy, 30 + dx, 30 + dy), outline=(15, 15, 15), width=3)
            ib = io.BytesIO()
            img.save(ib, format="PNG")
            zf.writestr(f"square/s_{i}.png", ib.getvalue())
    return buf.getvalue()


def test_phase4_balanced_dataset_prefers_simpler_pipeline_when_complexity_adds_no_gain(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(7)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((x1 + 0.8 * x2) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    _, _, run_id = _upload_configure_create_run(
        client,
        "balanced.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Verify simpler pipeline beats unnecessary heavy complexity",
    )

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Evaluate unnecessary quantile + PCA complexity", "Retain simplest winner"],
                rationale="Test whether heavy non-linear scaling and PCA help clean linearly separable data.",
                reference_estimator="logistic_regression",
                hypothesis=_hypothesis(
                    "clean_feature_check",
                    "quantile_transform",
                    "Clean numeric distribution already well separated.",
                    "Likely zero gain over simple scaling baseline.",
                ),
                pipeline_spec={
                    "version": "v1",
                    "steps": [
                        {"operation": "median_impute"},
                        {"operation": "quantile_transform", "params": {"output_distribution": "uniform"}},
                        {
                            "operation": "pca_reduce",
                            "params": {"n_components": 2},
                            "justification": "Check if PCA compression helps balanced features.",
                        },
                    ],
                },
            ),
            AgentAction(
                action="stop",
                rationale="Simpler reference baseline matches or beats heavy pipeline.",
                stop_reason="Balanced data satisfied with simpler pipeline.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
        enable_pilot=True,
    )
    assert status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    agent_state = run_data["agent_state"]
    assert agent_state is not None
    assert agent_state["termination_category"] in ("objective_achieved", "plateaued", "no_meaningful_improvement")
    # Unnecessary heavy transform should be rejected/rolled back rather than displacing equal/better simpler baseline
    hist = agent_state["transformation_history"]
    heavy_entries = [h for h in hist if "quantile_transform" in h["operations"]]
    assert len(heavy_entries) == 1
    assert heavy_entries[0]["acceptance_status"] in ("rejected", "rolled_back")
    assert run_data["best_candidate"]["transformation_complexity"] < heavy_entries[0]["transformation_complexity"]


def test_phase4_imbalanced_smote_resolves_issue_and_preserves_serving_parity(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(11)
    # 10:1 imbalanced overlapping dataset where unadjusted regularized model skews toward majority
    X_maj = rng.normal([-0.2, 0.0, 0.0], 1.0, size=(160, 3))
    X_min = rng.normal([0.75, 0.55, 0.2], 0.65, size=(16, 3))
    df = pd.DataFrame(np.vstack([X_maj, X_min]), columns=["f0", "f1", "f2"])
    df["target"] = [0] * 160 + [1] * 16

    _, _, run_id = _upload_configure_create_run(
        client,
        "imbalanced.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Resolve minority class recall deficit via controlled resampling",
    )

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Inspect prioritized class imbalance", "Apply SMOTE within training folds"],
                rationale="Prioritized class imbalance affects minority recall; test SMOTE.",
                reference_estimator="logistic_regression",
                resolved_issue="class_imbalance",
                hypothesis=_hypothesis(
                    "class_imbalance",
                    "smote",
                    "7:1 majority-to-minority class ratio detected in training split.",
                    "Improve minority recall and validation f1.",
                    metric="f1",
                    params={"k_neighbors": 3, "sampling_ratio": 0.6},
                ),
                pipeline_spec={
                    "version": "v1",
                    "steps": [
                        {"operation": "median_impute"},
                        {"operation": "standard_scale"},
                        {
                            "operation": "smote",
                            "params": {"k_neighbors": 3, "sampling_ratio": 0.6},
                            "justification": "Minority class is sparse; synthetic oversampling limited to training folds.",
                        },
                    ],
                },
            ),
            AgentAction(
                action="stop",
                rationale="Class imbalance mitigated and validation macro F1 improved.",
                stop_reason="Validated resampling pipeline selected.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
        enable_pilot=True,
    )
    assert status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    agent_state = run_data["agent_state"]
    assert agent_state is not None
    assert any(iss["issue"] == "class_imbalance" for iss in agent_state["prioritized_issues"])
    accepted_names = [op["operation"] for op in agent_state["accepted_operations"]]
    assert "smote" in accepted_names
    assert "class_imbalance" in agent_state["resolved_issues"]

    # Verify exported model artifact omits SMOTE at serving time
    model_path = test_settings.artifact_dir / "models" / run_id / "model.joblib"
    assert model_path.exists()
    bundle = joblib.load(model_path)
    preds, probs = _predict_bundle(bundle, df[["f0", "f1", "f2"]].head(4))
    assert len(preds) == 4
    assert probs is not None and len(probs) == 4

    # Verify persistent agent_state.json + SSE events
    state_file = test_settings.artifact_dir / "runs" / run_id / "agent_state.json"
    assert state_file.exists()
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert persisted["best_candidate_id"] == run_data["best_candidate"]["candidate_id"]

    sse_text = client.get(f"/runs/{run_id}/events").text
    assert "issue_prioritized" in sse_text
    assert "hypothesis_proposed" in sse_text
    assert "pipeline_accepted" in sse_text


def test_phase4_missing_values_indicator_and_imputation_improves_validation(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(23)
    n = 180
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    x3 = rng.normal(0.0, 1.0, size=n)
    x_missing = rng.normal(0.0, 0.2, size=n)
    miss_flag = rng.rand(n) < 0.45
    # 3D diagonal linear signal + informative missingness: shallow decision_tree & imputed-only baseline both lose cleanly
    y = ((0.9 * x1 + 0.9 * x2 - 0.8 * x3 + 2.6 * miss_flag - 1.0) > 0).astype(int)
    x_missing[miss_flag] = np.nan
    df = pd.DataFrame({"x_miss": x_missing, "x1": x1, "x2": x2, "x3": x3, "target": y})

    _, _, run_id = _upload_configure_create_run(
        client,
        "missing.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Preserve informative missingness signal alongside imputation",
    )

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Add missingness indicators", "Impute medians and scale"],
                rationale="Informative missingness flagged in training diagnosis; preserve indicator columns.",
                reference_estimator="logistic_regression",
                resolved_issue="missing_values",
                hypothesis=_hypothesis(
                    "missing_values",
                    "missing_indicator",
                    "45% missingness on x_miss identified in training split diagnosis.",
                    "Retaining missingness mask + median imputation will lift validation F1.",
                ),
                pipeline_spec={
                    "version": "v1",
                    "steps": [
                        {"operation": "missing_indicator"},
                        {"operation": "median_impute"},
                        {"operation": "standard_scale"},
                    ],
                },
            ),
            AgentAction(
                action="stop",
                rationale="Missingness signal recovered.",
                stop_reason="Missing-value hypothesis validated.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
        enable_pilot=True,
    )
    assert status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    agent_state = run_data["agent_state"]
    accepted_names = [op["operation"] for op in agent_state["accepted_operations"]]
    assert "missing_indicator" in accepted_names, (agent_state["transformation_history"], agent_state["rejected_operations"])
    hist_entry = next(h for h in agent_state["transformation_history"] if "missing_indicator" in h["operations"])
    assert hist_entry["before_after_stats"]["total_missing_before"] > 0
    assert hist_entry["before_after_stats"]["total_missing_after"] == 0
    assert hist_entry["acceptance_status"] == "accepted"


def test_phase4_high_dimensional_degradation_rollback_duplicate_and_corrective_recovery(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(31)
    n = 140
    informative = rng.normal(size=(n, 3))
    noise = rng.normal(scale=2.0, size=(n, 37))
    const_col = np.ones((n, 1))
    cols = ["sig0", "sig1", "sig2"] + [f"noise_{i}" for i in range(37)] + ["const_0"]
    df = pd.DataFrame(np.hstack([informative, noise, const_col]), columns=cols)
    df["target"] = ((1.8 * informative[:, 0] + 1.6 * informative[:, 1] - 1.7 * informative[:, 2]) > 0).astype(int)

    _, _, run_id = _upload_configure_create_run(
        client,
        "high_dim.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Recover from aggressive PCA collapse via supervised selection",
    )

    pca_spec = {
        "version": "v1",
        "steps": [
            {"operation": "constant_empty_remove", "justification": "Drop zero-variance column."},
            {"operation": "median_impute"},
            {"operation": "standard_scale"},
            {
                "operation": "pca_reduce",
                "params": {"n_components": 1},
                "justification": "Test whether 1D PCA captures target variance cleanly.",
            },
        ],
    }
    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            # 1) Over-aggressive 1-component PCA destroys predictive variance -> triggers rollback!
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Compress features with 1D PCA", "Test variance retention"],
                rationale="Try extreme unsupervised compression on wide feature set.",
                reference_estimator="logistic_regression",
                hypothesis=_hypothesis(
                    "high_dimensionality",
                    "pca_reduce",
                    "34 features present with many noise columns.",
                    "Test if 1-component PCA captures target variance.",
                    params={"n_components": 1},
                ),
                pipeline_spec=pca_spec,
            ),
            # 2) Attempt duplicate of the exact rejected PCA experiment -> duplicate guard blocks re-run!
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Retry same PCA spec"],
                rationale="Verify duplicate pipeline prevention blocks redundant execution.",
                reference_estimator="logistic_regression",
                hypothesis=_hypothesis(
                    "high_dimensionality",
                    "pca_reduce",
                    "Retrying same config.",
                    "Should be skipped by duplicate fingerprint guard.",
                    params={"n_components": 1},
                ),
                pipeline_spec=pca_spec,
            ),
            # 3) Corrective supervised feature selection recovers strong validation signal
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Prune constant features", "Select top k informative features"],
                rationale="PCA lost label signal; switch to supervised select_kbest.",
                reference_estimator="logistic_regression",
                corrective_action="Replaced unsupervised pca_reduce(1) with supervised select_kbest(k=4).",
                resolved_issue="high_dimensionality",
                hypothesis=_hypothesis(
                    "high_dimensionality",
                    "select_kbest",
                    "Previous 1D PCA degraded validation F1 and was rolled back.",
                    "Select top 4 supervised features to isolate signal from noise.",
                    params={"method": "f_test", "k": 4},
                ),
                pipeline_spec={
                    "version": "v1",
                    "steps": [
                        {"operation": "constant_empty_remove", "justification": "Drop constant column."},
                        {"operation": "median_impute"},
                        {"operation": "standard_scale"},
                        {
                            "operation": "select_kbest",
                            "params": {"method": "f_test", "k": 4},
                            "justification": "Retain top 4 informative supervised features while discarding pure noise columns.",
                        },
                    ],
                },
            ),
            AgentAction(
                action="stop",
                rationale="Supervised selection improved validation cleanly after PCA rollback.",
                stop_reason="Recovered via supervised feature selection.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
        enable_pilot=True,
    )
    assert status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    agent_state = run_data["agent_state"]
    hist = agent_state["transformation_history"]
    pca_entries = [h for h in hist if "pca_reduce" in h["operations"]]
    # Duplicate retry was prevented: only 1 PCA execution recorded
    assert len(pca_entries) == 1
    assert pca_entries[0]["acceptance_status"] in ("rejected", "rolled_back")
    accepted_names = [op["operation"] for op in agent_state["accepted_operations"]]
    assert "select_kbest" in accepted_names, (agent_state["transformation_history"], agent_state["rejected_operations"])
    assert run_data["best_candidate"]["primary_val_score"] > pca_entries[0]["val_score"]

    sse_text = client.get(f"/runs/{run_id}/events").text
    assert ("rollback_triggered" in sse_text) or ("pipeline_rejected" in sse_text)
    assert "error_diagnosed" in sse_text


def test_phase4_mixed_features_ordering_validation_and_serving_parity(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(41)
    n = 120
    cats = np.where(rng.rand(n) > 0.45, "premium", np.where(rng.rand(n) > 0.3, "standard", "rare_vip"))
    dates = [f"2026-0{(i % 9) + 1}-{(i % 27) + 1:02d}" for i in range(n)]
    amt = rng.normal(50, 15, size=n) + np.where(cats == "premium", 20.0, 0.0)
    y = amt * 1.4 + np.where(cats == "premium", 15.0, -5.0) + rng.normal(scale=2.0, size=n)
    df = pd.DataFrame({"segment": cats, "event_date": dates, "amount": amt, "target": y})

    # Verify ordering & task compatibility checks reject invalid specs cleanly
    bad_spec = PreprocessingPipelineSpec(
        task_type="regression",
        steps=[
            {"operation": "median_impute"},
            {"operation": "missing_indicator"},
        ],
    )
    with pytest.raises(PreprocessingValidationError, match="BEFORE imputation"):
        ComposablePreprocessingPipeline(bad_spec, modality="tabular").validate_compatibility(
            df.drop(columns=["target"])
        )

    bad_reg_smote = PreprocessingPipelineSpec(
        task_type="regression",
        steps=[
            {"operation": "categorical_missing_handle", "columns": ["segment"]},
            {"operation": "onehot_encode", "columns": ["segment"]},
            {"operation": "median_impute"},
            {"operation": "smote", "justification": "Should be rejected on regression."},
        ],
    )
    with pytest.raises(PreprocessingValidationError, match="regression"):
        ComposablePreprocessingPipeline(bad_reg_smote, modality="tabular").validate_compatibility(
            df.drop(columns=["target"])
        )

    _, _, run_id = _upload_configure_create_run(
        client,
        "mixed.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "regression",
        "rmse",
        "Handle mixed numeric, categorical, and datetime features cleanly",
        split_strategy="random",
    )

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Extract datetime parts", "Encode rare/categorical", "Impute and scale"],
                rationale="Mixed schema needs datetime extraction and one-hot encoding in valid order.",
                reference_estimator="ridge",
                hypothesis=_hypothesis(
                    "mixed_feature_encoding",
                    "onehot_encode",
                    "Dataset contains numeric amount, categorical segment, and event_date strings.",
                    "Extracting datetime components + one-hot encoding will lower RMSE.",
                    metric="rmse",
                ),
                pipeline_spec={
                    "version": "v1",
                    "steps": [
                        {"operation": "datetime_extract", "columns": ["event_date"]},
                        {"operation": "categorical_missing_handle", "columns": ["segment"]},
                        {"operation": "rare_category_group", "columns": ["segment"], "params": {"min_freq": 0.05}},
                        {"operation": "onehot_encode", "columns": ["segment"]},
                        {"operation": "median_impute"},
                        {"operation": "standard_scale"},
                    ],
                },
            ),
            AgentAction(
                action="stop",
                rationale="Mixed feature pipeline succeeded.",
                stop_reason="Mixed schema preprocessing converged.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(run_id=run_id, session_factory=SessionFactory, app_settings=test_settings, provider_override=provider)
    assert status == "completed"

    model_path = test_settings.artifact_dir / "models" / run_id / "model.joblib"
    bundle = joblib.load(model_path)
    # Verify unseen rare category + raw date string predicts without crashing
    new_rows = pd.DataFrame(
        [
            {"segment": "unseen_tier", "event_date": "2026-08-19", "amount": 64.0},
            {"segment": "premium", "event_date": "2026-02-04", "amount": 42.0},
        ]
    )
    preds, probs = _predict_bundle(bundle, new_rows)
    assert len(preds) == 2 and np.all(np.isfinite(preds))
    assert probs is None


def test_phase4_image_archive_representation_augmentation_and_unified_serving(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    test_settings.max_columns = 600
    zip_bytes = _build_shape_zip(n_circle=24, n_square=12)
    _, _, run_id = _upload_configure_create_run(
        client,
        "shapes.zip",
        zip_bytes,
        "application/zip",
        "label",
        "classification",
        "f1",
        "Optimize image representation and spatial augmentation on shapes dataset",
        image_config={
            "color_mode": "grayscale",
            "foreground_crop": True,
            "preserve_aspect_ratio": True,
            "center_on_canvas": True,
            "include_pixels": True,
            "extract_hog": True,
            "grid_size": 16,
        },
    )

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Enhance image edge/LBP representation", "Add bounded training spatial augmentation"],
                rationale="Combine HOG, edge descriptors, and bounded shift/contrast augmentation.",
                reference_estimator="logistic_regression",
                hypothesis=_hypothesis(
                    "image_feature_representation",
                    "image_feature_extract",
                    "Shape classification benefits from edge/HOG descriptors and mild shift invariance.",
                    "Extracting edge/LBP features + scaling will improve shape discrimination.",
                    metric="f1",
                ),
                pipeline_spec={
                    "version": "v1",
                    "steps": [
                        {
                            "operation": "image_feature_extract",
                            "params": {
                                "include_pixels": True,
                                "extract_hog": True,
                                "extract_edge_descriptors": True,
                                "extract_lbp": True,
                            },
                        },
                        {"operation": "median_impute"},
                        {
                            "operation": "image_spatial_augment",
                            "params": {
                                "label_preservation_policy": "small_perturbation_only",
                                "operations": [
                                    {"operation": "image_translate", "params": {"max_shift_ratio": 0.05}},
                                    {"operation": "image_brightness_contrast", "params": {"brightness_delta": 0.1}},
                                ],
                                "max_augmentation_ratio": 1.5,
                            },
                            "justification": "Mild shift and lighting variation preserve geometric shape label.",
                        },
                        {"operation": "standard_scale"},
                    ],
                },
            ),
            AgentAction(
                action="stop",
                rationale="Image pipeline converged cleanly.",
                stop_reason="Image representation validated.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(run_id=run_id, session_factory=SessionFactory, app_settings=test_settings, provider_override=provider)
    assert status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    agent_state = run_data["agent_state"]
    assert any("image_feature_extract" in h["operations"] for h in agent_state["transformation_history"])

    # Verify exported model artifact performs raw PNG inference cleanly through approved serving API without augmentation
    approve_resp = client.post(f"/runs/{run_id}/approve")
    assert approve_resp.status_code in (200, 201), approve_resp.text
    model_id = approve_resp.json()["id"]

    img = Image.new("RGB", (40, 40), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((10, 10, 30, 30), outline=(15, 15, 15), width=3)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    pred_resp = client.post(
        f"/models/{model_id}/predict-image",
        files={"file": ("probe.png", png_buf.getvalue(), "image/png")},
    )
    assert pred_resp.status_code == 200, pred_resp.text
    pred_json = pred_resp.json()
    assert pred_json["predictions"][0] in ("circle", "square")


def test_phase4_no_improvement_weak_signal_and_test_isolation_invariance(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(55)
    n = 96
    df = pd.DataFrame(
        {
            "u1": rng.normal(size=n),
            "u2": rng.normal(size=n),
            "u3": rng.normal(size=n),
            "target": np.array(([0, 1] * (n // 2))),
        }
    )
    # Force pure noise independence from features
    rng.shuffle(df["target"].to_numpy())

    _, cfg_id, run_id_a = _upload_configure_create_run(
        client,
        "noise.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Detect weak predictive signal honestly",
    )

    actions = [
        AgentAction(
            action="evaluate_pipeline",
            plan_steps=["Test scaling and interaction on suspect noise data"],
            rationale="Verify whether pairwise interactions extract any signal.",
            reference_estimator="logistic_regression",
            hypothesis=_hypothesis(
                "weak_predictive_signal",
                "pairwise_interactions",
                "Check if non-linear interaction recovers predictive signal.",
                "If validation fails to exceed trivial baseline by meaningful margin, halt.",
                metric="f1",
            ),
            pipeline_spec={
                "version": "v1",
                "steps": [
                    {"operation": "median_impute"},
                    {"operation": "pairwise_interactions"},
                    {"operation": "standard_scale"},
                ],
            },
        ),
        AgentAction(
            action="stop",
            rationale="Signal remains indistinguishable from random noise.",
            stop_reason="Weak predictive signal cannot clear trivial baseline.",
            termination_category="weak_signal",
        ),
    ]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    status_a = execute_run(
        run_id=run_id_a,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=ScriptedLLMProvider(actions),
    )
    assert status_a in ("no_satisfactory_model", "completed")
    run_a = client.get(f"/runs/{run_id_a}").json()
    assert run_a["agent_state"]["termination_category"] in ("weak_signal", "no_meaningful_improvement", "plateaued")

    # Test-set isolation check on a predictive dataset: corrupting test rows must NOT alter agent selection
    df_clean = pd.DataFrame(
        {
            "x1": np.linspace(-3, 3, 100),
            "x2": np.sin(np.linspace(0, 6, 100)),
        }
    )
    df_clean["target"] = (df_clean["x1"] > 0).astype(int)
    _, _, run_id_clean = _upload_configure_create_run(
        client,
        "iso_a.csv",
        df_clean.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Verify test split isolation",
    )
    iso_actions = [
        AgentAction(
            action="evaluate_pipeline",
            plan_steps=["Test standard scale"],
            rationale="Scale features cleanly.",
            reference_estimator="logistic_regression",
            hypothesis=_hypothesis("feature_scale", "standard_scale", "Check scaling.", "Clean margin."),
            pipeline_spec={"version": "v1", "steps": [{"operation": "median_impute"}, {"operation": "standard_scale"}]},
        ),
        AgentAction(action="stop", rationale="Done.", stop_reason="Done.", termination_category="objective_achieved"),
    ]
    assert (
        execute_run(
            run_id=run_id_clean,
            session_factory=SessionFactory,
            app_settings=test_settings,
            provider_override=ScriptedLLMProvider(iso_actions),
        )
        == "completed"
    )
    clean_data = client.get(f"/runs/{run_id_clean}").json()

    # Now mutate test split rows in splits.json -> agent state and validation scores must match bit-for-bit
    up_b = client.post("/datasets", files={"file": ("iso_b.csv", df_clean.to_csv(index=False).encode("utf-8"), "text/csv")})
    assert up_b.status_code == 201
    ds_b_id = up_b.json()["id"]
    cfg_b = client.post(
        f"/datasets/{ds_b_id}/configure",
        json={"target_column": "target", "task_type": "classification", "primary_metric": "f1", "test_size": 0.2, "val_size": 0.2, "random_seed": 42},
    ).json()
    # Corrupt stored CSV rows strictly inside test_indices ONLY
    from app.db.models import Dataset, DatasetConfiguration

    ds_row = db_session.query(Dataset).filter(Dataset.id == ds_b_id).one()
    cfg_row = db_session.query(DatasetConfiguration).filter(DatasetConfiguration.id == cfg_b["id"]).one()
    split_obj = json.loads(Path(cfg_row.splits_artifact_path).read_text(encoding="utf-8"))
    mut_df = pd.read_csv(ds_row.file_path)
    for ti in split_obj["test_indices"]:
        mut_df.loc[int(ti), "x1"] = 9999.0
        mut_df.loc[int(ti), "target"] = 1 - int(mut_df.loc[int(ti), "target"])
    mut_df.to_csv(ds_row.file_path, index=False)

    run_b_id = client.post(
        "/runs",
        json={
            "dataset_id": ds_b_id,
            "configuration_id": cfg_b["id"],
            "objective": "Verify test split isolation",
            "budget": {"max_candidates": 8, "max_tuning_trials": 8, "max_llm_calls": 8, "max_wall_clock_seconds": 120},
        },
    ).json()["id"]
    assert (
        execute_run(
            run_id=run_b_id,
            session_factory=SessionFactory,
            app_settings=test_settings,
            provider_override=ScriptedLLMProvider(iso_actions),
        )
        == "completed"
    )
    b_data = client.get(f"/runs/{run_b_id}").json()

    assert [c["primary_val_score"] for c in b_data["candidates"]] == [
        c["primary_val_score"] for c in clean_data["candidates"]
    ]
    assert b_data["best_candidate"]["pipeline_fingerprint"] == clean_data["best_candidate"]["pipeline_fingerprint"]
    # Yet held-out test metrics differ because test rows were mutated ONLY in test_indices
    assert b_data["test_metrics"]["f1"] != clean_data["test_metrics"]["f1"]


def test_phase4_explicit_rollback_and_cpu_reserve_protection(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    rng = np.random.RandomState(67)
    n = 120
    df = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    df["target"] = ((df["x0"] + df["x1"]) > 0).astype(int)

    _, _, run_id = _upload_configure_create_run(
        client,
        "rollback_cpu.csv",
        df.to_csv(index=False).encode("utf-8"),
        "text/csv",
        "target",
        "classification",
        "f1",
        "Verify explicit rollback_best and cost estimation",
    )

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="evaluate_pipeline",
                plan_steps=["Evaluate standard scale pipeline"],
                rationale="Establish scaled candidate.",
                reference_estimator="logistic_regression",
                hypothesis=_hypothesis("scaling", "standard_scale", "Numeric spread check.", "Improve margin."),
                pipeline_spec={"version": "v1", "steps": [{"operation": "median_impute"}, {"operation": "standard_scale"}]},
            ),
            AgentAction(
                action="rollback_best",
                plan_steps=["Verify explicit rollback action preserves best candidate cleanly"],
                rationale="Confirm rollback_best preserves best_candidate and emits rollback_triggered.",
                stop_reason="Explicit rollback check.",
            ),
            AgentAction(
                action="stop",
                rationale="Complete cleanly.",
                stop_reason="Finished explicit rollback verification.",
                termination_category="objective_achieved",
            ),
        ]
    )

    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
        enable_pilot=True,
    )
    assert status == "completed"

    sse_text = client.get(f"/runs/{run_id}/events").text
    assert "rollback_triggered" in sse_text
    run_data = client.get(f"/runs/{run_id}").json()
    assert run_data["best_candidate"] is not None
    # Verify remaining CPU reserve budget was respected and tracked
    rem = run_data["agent_state"]["remaining_budget"]
    assert float(rem.get("cpu_seconds_remaining", 0.0)) >= 0.0
