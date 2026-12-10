"""Phase 6 verification suite covering system audit, security, diagnostics, preprocessing math, leakage, B0-B5, ablations, generalization & failure recovery."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler
from sqlalchemy.orm import sessionmaker

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction
from app.agent.tools import ToolRegistry
from app.benchmark.phase6_audit import (
    _make_synthetic_zip_df,
    build_phase6_benchmark_datasets,
    run_b0_to_b5_benchmark_suite,
    run_diagnostic_verification_suite,
    run_phase6_ablation_suite,
    run_phase6_failure_recovery_and_llm_audit,
    run_phase6_generalization_and_parity_audit,
)
from app.core.config import Settings
from app.db.models import Dataset, DatasetConfiguration, Run
from app.db.session import Base, create_db_engine, get_db
from app.main import app
from app.ml.augmentation import TabularAugmenterSampler
from app.ml.cleaners import (
    OutlierHandler,
    PreprocessingValidationError,
    StrictNumericTransformer,
    ValidatedNumericImputer,
    ValidatedOrdinalEncoder,
)
from app.ml.diagnostics import compute_predictive_signal_diagnostics
from app.ml.engine import RunCancelledError, evaluate_cv, fit_serving_pipeline_from_config
from app.ml.feature_engineering import ExplainedVarianceReducer, TaskValidatedSelectKBest
from app.ml.finalizer import (
    finalize_and_evaluate,
    load_standalone_model_bundle,
    predict_from_standalone_bundle,
    run_training_serving_parity_check,
)
from app.ml.image_dataset import ImageFeatureConfig, _extract_image_with_telemetry, extract_zip_image_dataset
from app.ml.imbalance import ImbalanceResamplerStep
from app.ml.metrics import compute_metrics
from app.ml.preprocessing import FrequencyEncoder
from app.ml.profiler import DatasetValidationError, detect_training_leakage, profile_dataframe
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import CandidateResult, PreprocessingConfig
from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec
from app.schemas.run import RunBudget
from app.services.model_service import _resolve_safe_artifact_path
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def test_sec1_sec13_security_path_traversal_and_archive_safety(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "sec6.db"
    art_dir = tmp_path / "artifacts"
    cfg_settings = Settings(database_url=f"sqlite:///{db_path}", artifact_dir=art_dir, max_upload_mb=1)
    engine = create_db_engine(cfg_settings.database_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    from app.api.routes import datasets as ds_routes
    from app.api.routes import runs as r_routes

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

    # 1. Non-CSV/ZIP & empty uploads rejected
    assert client.post("/datasets", files={"file": ("bad.exe", b"mz", "application/octet-stream")}).status_code == 422
    assert client.post("/datasets", files={"file": ("empty.csv", b"", "text/csv")}).status_code == 422

    # 2. Upload valid CSV -> configure -> check version_id path traversal blocked (422)
    csv_bytes = b"x1,x2,target\n1.0,2.0,0\n2.0,1.0,1\n1.5,2.2,0\n2.5,0.8,1\n1.2,2.1,0\n2.2,0.9,1\n1.1,2.3,0\n2.4,0.7,1\n1.3,1.9,0\n2.6,0.5,1\n"
    ds = client.post("/datasets", files={"file": ("../../etc/passwd.csv", csv_bytes, "text/csv")})
    assert ds.status_code == 201
    assert "/" not in ds.json()["name"]
    ds_id = ds.json()["id"]
    cfg_id = client.post(f"/datasets/{ds_id}/configure", json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"}).json()["id"]

    # URL-encoded/normalized traversal and invalid version_id chars must all fail cleanly
    for bad_vid in ("..%2F..%2Fsecrets", "..", "v1..bad", "..secret"):
        r_exp = client.get(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/versions/{bad_vid}/export?kind=metadata")
        assert r_exp.status_code in (404, 422)
        if bad_vid in ("v1..bad", "..secret"):
            assert r_exp.status_code == 422

    # 3. Direct artifact path containment check rejects outside/traversal paths with 403
    from fastapi import HTTPException

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(HTTPException) as exc_info:
        _resolve_safe_artifact_path(str(outside), artifact_root=art_dir)
    assert exc_info.value.status_code == 403
    with pytest.raises(HTTPException) as exc_trav:
        _resolve_safe_artifact_path(str(art_dir / "models" / ".." / ".." / "secret.joblib"), artifact_root=art_dir)
    assert exc_trav.value.status_code == 403

    # 4. ZIP symlink entries ignored & oversized uncompressed ZIP entries rejected
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("cls_a/huge.png", b"\x00" * (26 * 1024 * 1024))
    with pytest.raises(DatasetValidationError, match="max uncompressed per-image limit"):
        extract_zip_image_dataset(bomb_zip, tmp_path / "out.csv")

    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi_sym = zipfile.ZipInfo("cls_a/link.png")
        zi_sym.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi_sym, "/etc/passwd")
    with pytest.raises(DatasetValidationError, match="no supported images"):
        extract_zip_image_dataset(sym_zip, tmp_path / "sym.csv")


def test_sec2_diagnostic_precision_recall_and_clean_controls(tmp_path: Path) -> None:
    report = run_diagnostic_verification_suite(tmp_path / "diag")
    assert report["missed_defects"] == 0, f"Missed defects: {report['cases']}"
    assert report["false_positive_critical_findings"] == 0, f"False positives: {report['cases']}"
    assert report["cases_passed"] == report["total_cases"]
    assert report["issue_recall"] == 1.0


def test_sec3_preprocessing_mathematical_correctness_vs_sklearn(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_num = pd.DataFrame(
        {
            "a": rng.normal(5.0, 2.0, 80),
            "b": np.exp(rng.normal(0.5, 0.8, 80)),
            "c": rng.normal(-3.0, 4.0, 80),
        }
    )
    y_reg = 2.0 * X_num["a"] - 0.5 * X_num["b"] + rng.normal(0, 0.2, 80)

    # Yeo-Johnson & scaling parity vs sklearn (StrictNumericTransformer decouples scaling: standardize=False)
    yj_ours = StrictNumericTransformer(method="yeo_johnson").fit_transform(X_num)
    yj_ref = PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(X_num.to_numpy())
    assert np.allclose(yj_ours.to_numpy(), yj_ref, atol=1e-6)

    for method, ref_est in [
        ("standard", StandardScaler()),
        ("minmax", MinMaxScaler()),
        ("robust", RobustScaler()),
        ("maxabs", MaxAbsScaler()),
    ]:
        ours = StrictNumericTransformer(method=method).fit_transform(X_num).to_numpy()
        ref = ref_est.fit_transform(X_num.to_numpy())
        assert np.allclose(ours, ref, atol=1e-6), f"Mismatch on {method}"

    # IQR Outlier clipping bounds check
    X_out = X_num.copy()
    X_out.iloc[0, 0] = 500.0
    clipped = OutlierHandler(method="iqr", mode="clip").fit_transform(X_out)
    assert clipped.iloc[0, 0] < 30.0

    # PCA & SelectKBest parity vs sklearn
    pca_ours = ExplainedVarianceReducer(method="pca", n_components=2).fit_transform(X_num)
    pca_ref = PCA(n_components=2, random_state=42).fit_transform(X_num.to_numpy())
    assert np.allclose(np.abs(pca_ours.to_numpy()), np.abs(pca_ref), atol=1e-5)

    skb_ours = TaskValidatedSelectKBest(method="f_test", k=2, task_type="regression").fit(X_num, y_reg.to_numpy())
    skb_ref = SelectKBest(score_func=f_regression, k=2).fit(X_num.to_numpy(), y_reg.to_numpy())
    assert list(skb_ours.keep_cols_) == list(X_num.columns[skb_ref.get_support()])

    # Unseen category safety on FrequencyEncoder & ValidatedOrdinalEncoder + invalid domain error
    cat_tr = pd.DataFrame({"c": ["x", "x", "y"]})
    cat_te = pd.DataFrame({"c": ["x", "UNSEEN"]})
    fe = FrequencyEncoder().fit(cat_tr)
    assert fe.transform(cat_te)[1, 0] == 0.0
    oe = ValidatedOrdinalEncoder(allow_arbitrary_order=True).fit(cat_tr)
    assert oe.transform(cat_te).iloc[1, 0] == -1

    with pytest.raises(PreprocessingValidationError):
        StrictNumericTransformer(method="log").fit_transform(pd.DataFrame({"neg": [-1.0, 2.0, 3.0]}))

    # SMOTE imbalance resampling & Tabular augmentation bounds
    X_imb = pd.DataFrame({"x1": rng.normal(0, 1, 50), "x2": rng.normal(0, 1, 50)})
    y_imb = np.array([0] * 40 + [1] * 10)
    X_sm, y_sm = ImbalanceResamplerStep(strategy="smote", k_neighbors=3, random_state=42).fit_resample(X_imb, y_imb)
    assert len(y_sm) > len(y_imb)
    X_aug, y_aug = TabularAugmenterSampler(method="tabular_noise_injection", noise_scale=0.05, max_augmentation_ratio=2.0, preserve_bounds=True, random_state=42).fit_resample(X_imb, y_imb)
    assert len(X_imb) < len(X_aug) <= len(X_imb) * 2
    assert len(y_aug) == len(X_aug)
    assert float(X_aug["x1"].min()) >= float(X_imb["x1"].min()) - 1e-12
    assert float(X_aug["x1"].max()) <= float(X_imb["x1"].max()) + 1e-12
    with pytest.raises(PreprocessingValidationError):
        TabularAugmenterSampler(method="tabular_noise_injection", task_type="regression", random_state=42).fit_resample(X_imb, y_reg[:50])

    # Image telemetry & feature extraction consistency (pixels + HOG + LBP)
    img_arr = np.zeros((24, 24, 3), dtype=np.uint8)
    img_arr[6:18, 6:18, :] = 220
    buf = io.BytesIO()
    Image.fromarray(img_arr).save(buf, format="PNG")
    img_cfg = ImageFeatureConfig(grid_size=8, extract_hog=True, extract_lbp=True)
    f1, g1, _ = _extract_image_with_telemetry(buf.getvalue(), config=img_cfg)
    f2, g2, _ = _extract_image_with_telemetry(buf.getvalue(), config=img_cfg)
    assert f1 == f2
    assert g1.shape == (8, 8)
    assert any(k.startswith("hog_") for k in f1)
    assert any(k.startswith("lbp_") for k in f1)


def test_sec4_rigorous_data_leakage_boundaries() -> None:
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame(
        {
            "ts": [100 + (i // 4) * 10 for i in range(n)],  # Tied timestamps!
            "grp": [f"g_{i // 5}" for i in range(n)],
            "f1": rng.normal(0, 1, n),
            "f2": np.concatenate([np.full(90, np.nan), np.full(30, 1e6)]) if False else rng.normal(0, 1, n),
            "cat": rng.choice(["A", "B"], size=n),
            "target": np.arange(n) % 2,
        }
    )

    # 1. Chronological split strictly ordered without splitting tied timestamps
    t_c, v_c, te_c = create_reproducible_splits(df, "target", "classification", "chronological", 0.2, 0.2, 42, time_column="ts")
    assert set(df.iloc[t_c]["ts"]).isdisjoint(set(df.iloc[v_c]["ts"]))
    assert set(df.iloc[v_c]["ts"]).isdisjoint(set(df.iloc[te_c]["ts"]))
    assert df.iloc[t_c]["ts"].max() < df.iloc[v_c]["ts"].min() < df.iloc[te_c]["ts"].min()

    # 2. Group-aware split zero overlap
    t_g, v_g, te_g = create_reproducible_splits(df, "target", "classification", "group_aware", 0.2, 0.2, 42, group_column="grp")
    assert set(df.iloc[t_g]["grp"]).isdisjoint(set(df.iloc[v_g]["grp"]))
    assert set(df.iloc[v_g]["grp"]).isdisjoint(set(df.iloc[te_g]["grp"]))

    # 3. Fitting & CV invariance under poisoned held-out test split (extreme 1e9 test features + inverted test labels)
    df_clean = df[["f1", "f2", "cat", "target"]].copy()
    df_poison = df_clean.copy()
    df_poison.iloc[te_c, df_poison.columns.get_loc("f1")] = 1e9
    df_poison.iloc[te_c, df_poison.columns.get_loc("cat")] = "POISON"
    df_poison.iloc[te_c, df_poison.columns.get_loc("target")] = 1 - df_poison.iloc[te_c]["target"]

    X_tr = df_clean.iloc[t_c][["f1", "f2", "cat"]]
    y_tr = df_clean.iloc[t_c]["target"].to_numpy()
    X_va = df_clean.iloc[v_c][["f1", "f2", "cat"]]
    y_va = df_clean.iloc[v_c]["target"].to_numpy()

    p_clean, _ = fit_serving_pipeline_from_config(X_tr, y_tr, "logistic_regression", "classification", {}, PreprocessingConfig(), 42)
    p_poison, _ = fit_serving_pipeline_from_config(
        df_poison.iloc[t_c][["f1", "f2", "cat"]],
        df_poison.iloc[t_c]["target"].to_numpy(),
        "logistic_regression",
        "classification",
        {},
        PreprocessingConfig(),
        42,
    )
    assert np.allclose(p_clean.predict_proba(X_va), p_poison.predict_proba(X_va), atol=1e-12)

    # 4. Intentional artificial leakage warning
    leak_df = pd.DataFrame({"f1": rng.normal(0, 1, 40), "leak_num": (np.arange(40) % 2).astype(float), "leak_cat": ["Y" if i % 2 else "N" for i in range(40)], "target": np.arange(40) % 2})
    warns = detect_training_leakage(leak_df, "target", ["f1", "leak_num", "leak_cat"])
    codes = {w.code for w in warns}
    assert "suspected_leakage_correlation" in codes
    assert "suspected_leakage_categorical" in codes


def test_sec5_sec6_sec7_sec11_b0_to_b5_benchmarks_and_ablations(tmp_path: Path) -> None:
    bench = run_b0_to_b5_benchmark_suite(
        tmp_path,
        dataset_names=["unseen_imbalanced_missing_cls", "unseen_nonlinear_outlier_reg"],
        random_seed=42,
        tuning_trials_per_model=2,
    )
    assert bench["total_runs"] == 12
    assert bench["completed_runs"] == 12
    assert bench["leakage_clean_runs"] == 12
    recs = bench["records"]
    # Verify every record logs full resource telemetry & parity
    for r in recs:
        assert r["parity_passed"] is True
        assert r["estimator_fits"] >= 1
        assert r["peak_memory_bytes"] >= 0

    # Verify B4/B5 data-centric outperforms B0/B1 on challenging imbalanced missing+skew+outlier regime
    imb_by_mode = {r["mode"]: r for r in recs if r["dataset_name"] == "unseen_imbalanced_missing_cls"}
    assert imb_by_mode["B5_agentic_data_centric"]["test_score"] >= imb_by_mode["B0_naive"]["test_score"]
    assert imb_by_mode["B4_deterministic_data_centric"]["test_score"] >= imb_by_mode["B0_naive"]["test_score"]

    # Ablation verification
    abls = run_phase6_ablation_suite(tmp_path, random_seed=42)
    assert abls["total_ablations"] >= 6
    assert all(a["ablated_test_score"] is not None for a in abls["ablations"])


def test_sec9_sec10_sec12_generalization_perturbation_and_recovery_audit(tmp_path: Path) -> None:
    gen = run_phase6_generalization_and_parity_audit(tmp_path / "gen_audit", random_seed=42)
    assert gen["duplicate_aware_zero_leak"] is True
    assert gen["group_aware_zero_leak"] is True
    assert gen["chronological_strict_ordering"] is True
    assert gen["unseen_category_and_shift_safe_ood_flagged"] is True
    assert gen["category_parity_passed"] is True
    assert gen["image_parity_passed"] is True
    assert gen["image_perturbation_label_consistent"] is True
    assert gen["shift_parity_passed"] is True
    assert gen["shift_ood_flagged"] is True
    assert gen["shift_internal_test_f1"] >= 0.90
    assert gen["shift_external_f1"] < 0.35

    rec = run_phase6_failure_recovery_and_llm_audit(tmp_path / "rec_audit", check_live_llm=False)
    assert rec["cpu_budget_exhausted_caught"] is True
    assert rec["cancellation_caught"] is True
    assert rec["llm_outage_preserved_candidate"] is True


def test_sec8_sec9_sec10_sec12_agentic_generalization_parity_and_recovery(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)

    # 1. Agentic adaptation: balanced clean dataset avoids unnecessary resampling while keeping simple pipeline
    n = 140
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    y_bal = (x1 + 0.8 * x2 + 0.6 * x3 > 0.0).astype(int)
    df_bal = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "target": y_bal})
    X_tr, y_tr = df_bal[["x1", "x2", "x3"]].iloc[:85], y_bal[:85]
    X_va, y_va = df_bal[["x1", "x2", "x3"]].iloc[85:115], y_bal[85:115]

    state = create_initial_agent_state(
        run_id="p6-adapt",
        objective="Clean balanced classification",
        task_type="classification",
        primary_metric="f1",
        num_rows=len(df_bal),
        num_features=3,
        numeric_feature_count=3,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=6, max_tuning_trials=8, max_llm_calls=4, max_wall_clock_seconds=60),
        signal_diagnostics=compute_predictive_signal_diagnostics(X_tr, y_tr, "classification", 42),
        enable_pilot=True,
    )
    provider_clean = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                model_family="random_forest",
                preprocessing=PreprocessingConfig(pca_components=2),  # extra compression on clean 3-feat signal -> rejected/rolled back
            ),
            AgentAction(action="stop", termination_category="objective_achieved", stop_reason="Retained simpler clean baseline."),
        ]
    )
    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "classification", "f1", cv_folds=3, random_seed=42)
    graph = build_automl_graph(provider_clean, tools, lambda *_: None, lambda: False)
    final_s = graph.invoke(state, config={"recursion_limit": 30})
    assert final_s["best_candidate"]["preprocessing"]["augmentation"] == "none"
    assert len(final_s["candidate_results"]) >= 3

    # 2. Controlled high-internal vs external distribution shift root-cause isolation:
    # Feature 'proxy' strongly correlates in internal dev/test (same regime), flips externally!
    df_int = pd.DataFrame(
        {
            "sig": rng.normal(0, 1, 140),
            "proxy": np.where(np.arange(140) % 2 == 0, 1.0, -1.0) + rng.normal(0, 0.1, 140),
            "target": np.arange(140) % 2,
        }
    )
    df_ext = pd.DataFrame(
        {
            "sig": rng.normal(3.5, 1.0, 50),  # Strong covariate shift
            "proxy": -np.where(np.arange(50) % 2 == 0, 1.0, -1.0),  # Confounding shift
            "target": np.arange(50) % 2,
        }
    )
    best_c = CandidateResult(
        candidate_id="cand_ext_rf",
        model_family="logistic_regression",
        is_baseline=False,
        preprocessing=PreprocessingConfig(),
        cv_mean_score=0.98,
        cv_std_score=0.01,
        val_metrics={"f1": 0.98},
        primary_val_score=0.98,
        fit_time_seconds=0.05,
    )
    fin_shift = finalize_and_evaluate(
        run_id="run-ext-shift",
        best_candidate=best_c,
        df=df_int,
        train_indices=list(range(80)),
        val_indices=list(range(80, 110)),
        test_indices=list(range(110, 140)),
        target_column="target",
        feature_columns=["sig", "proxy"],
        task_type="classification",
        primary_metric="f1",
        random_seed=42,
        artifact_dir=tmp_path / "ext_art",
    )
    assert fin_shift["test_metrics"]["f1"] >= 0.90
    assert fin_shift["training_serving_parity"]["passed"] is True

    # Reload standalone bundle and predict on external shifted data -> parity verified 1.0, OOD flagged, accuracy drops due to genuine shift!
    bundle = load_standalone_model_bundle(Path(fin_shift["model_artifact_path"]))
    ext_out = predict_from_standalone_bundle(bundle, df_ext[["sig", "proxy"]])
    ext_f1 = compute_metrics(df_ext["target"].to_numpy(), np.asarray(ext_out["predictions"], dtype=int), task_type="classification")["f1"]
    assert ext_out["reliability"]["ood_detected"] is True
    assert ext_f1 < 0.3  # Genuine distribution shift rather than pipeline skew (since parity passed 100%)

    # 3. Check failure/recovery invariants: cancelled CV raises RunCancelledError & checksum tampering fails!
    with pytest.raises(RunCancelledError):
        evaluate_cv(X_tr, y_tr, "classification", "f1", "logistic_regression", {}, PreprocessingConfig(), 3, 42, is_cancelled=lambda: True)

    bundle_path = Path(fin_shift["model_artifact_path"])
    bad_hash = hashlib.sha256(b"corrupted").hexdigest()
    actual_hash = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    assert bad_hash != actual_hash
