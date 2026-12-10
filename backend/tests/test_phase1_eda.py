import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import UploadFile
from sqlalchemy.orm import sessionmaker

from app.agent.provider import build_sanitized_context
from app.core.config import Settings
from app.db.session import Base, create_db_engine
from app.ml.diagnostics import compute_predictive_signal_diagnostics
from app.ml.profiler import profile_dataframe
from app.ml.splitter import create_reproducible_splits
from app.schemas.dataset import DatasetConfigureRequest
from app.services import dataset_service


def test_profile_dataframe_eda_report_covers_all_facets() -> None:
    rng = np.random.RandomState(42)
    n = 120
    x_base = rng.normal(0.0, 1.0, size=n)
    x_collinear = x_base * 2.5 + rng.normal(0.0, 0.01, size=n)
    x_skew = rng.exponential(2.0, size=n) ** 3
    x_nzv = [0.0] * (n - 1) + [10.0]
    cats_high = [f"cat_{i % 65}" for i in range(n)]
    text_col = [f"patient notes observation index {i} showing mild baseline improvement" for i in range(n)]

    df = pd.DataFrame(
        {
            "x_base": x_base,
            "x_collinear": x_collinear,
            "x_skew": x_skew,
            "x_nzv": x_nzv,
            "cats_high": cats_high,
            "notes": text_col,
            "all_empty": [None] * n,
            "flag": [True, False] * (n // 2),
            "target": (x_base > 0).astype(int),
        }
    )
    # Inject exact duplicate row
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    profile = profile_dataframe(df)
    assert profile.modality == "tabular_mixed_text"
    eda = profile.eda_report
    assert eda["schema_breakdown"]["text"] == 1
    assert eda["schema_breakdown"]["all_null"] == 1
    assert eda["duplicates"]["exact_duplicate_rows"] >= 2
    assert eda["collinearity"]["collinear_pair_count"] >= 1
    assert eda["collinearity"]["max_abs_feature_correlation"] >= 0.98
    assert "cats_high" in eda["cardinality"]["high_cardinality_columns"]
    assert "x_skew" in eda["distributions"]["skewed_columns"]
    assert "x_nzv" in eda["distributions"]["near_zero_variance_columns"]

    col_map = {c.name: c for c in profile.columns}
    assert col_map["cats_high"].cardinality_tier == "high"
    assert col_map["cats_high"].rare_category_count and col_map["cats_high"].rare_category_count > 0
    assert col_map["flag"].cardinality_tier == "binary"

    discrepancy_codes = {d["code"] for d in eda["discrepancies"]}
    assert "high_collinearity" in discrepancy_codes
    assert "duplicate_samples" in discrepancy_codes
    assert "skew_and_outliers" in discrepancy_codes
    assert "categorical_cardinality_tail" in discrepancy_codes

    warn_codes = {w.code for w in profile.warnings}
    assert "high_collinearity" in warn_codes
    assert "high_cardinality_categorical" in warn_codes
    assert "near_zero_variance" in warn_codes


def test_training_eda_strictly_isolates_test_set_and_profiles_regression() -> None:
    rng = np.random.RandomState(11)
    n = 150
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = f1 * 3.0 + rng.normal(0.0, 0.01, size=n)
    f_nzv = np.array([1.0] * (n - 1) + [99.0])
    cats = [f"region_{i % 60}" for i in range(n)]
    y = np.exp(f1 * 1.4) + rng.normal(0.0, 0.2, size=n)
    y[-5:] = y[-5:] + 200.0

    df = pd.DataFrame({"f1": f1, "f2": f2, "f_nzv": f_nzv, "cat_col": cats, "target": y})
    train_idx, _, test_idx = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="regression",
        split_strategy="random",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    feats = ["f1", "f2", "f_nzv", "cat_col"]
    diag_clean = compute_predictive_signal_diagnostics(
        df.iloc[train_idx][feats],
        df.iloc[train_idx]["target"].to_numpy(dtype=float),
        task_type="regression",
        random_seed=42,
    )
    assert diag_clean["collinearity_summary"]["collinear_pair_count"] >= 1
    assert diag_clean["target_distribution"] is not None
    assert diag_clean["target_distribution"]["is_skewed"] is True
    assert diag_clean["cardinality_summary"]["high_cardinality_features"] == 1
    assert diag_clean["cardinality_summary"]["rare_category_features"] >= 1
    assert "skewed_regression_target" in diag_clean["warnings"]
    assert "high_feature_collinearity" in diag_clean["warnings"]
    assert len(diag_clean["eda_diagnosis"]) >= 2

    # Mutate held-out test rows violently and verify training EDA is bit-for-bit identical
    df_mutated = df.copy()
    df_mutated.iloc[test_idx, df_mutated.columns.get_loc("f1")] = 1e9
    df_mutated.iloc[test_idx, df_mutated.columns.get_loc("target")] = -1e9
    diag_after_test_edit = compute_predictive_signal_diagnostics(
        df_mutated.iloc[train_idx][feats],
        df_mutated.iloc[train_idx]["target"].to_numpy(dtype=float),
        task_type="regression",
        random_seed=42,
    )
    assert diag_after_test_edit == diag_clean

    ctx = build_sanitized_context(
        objective="Predict continuous score cleanly",
        task_type="regression",
        primary_metric="rmse",
        metric_direction="minimize",
        num_rows=len(df),
        num_features=len(feats),
        numeric_feature_count=3,
        categorical_feature_count=1,
        candidates=[],
        remaining_budget={"candidates_remaining": 5},
        signal_diagnostics=diag_clean,
    )
    sig_ctx = ctx["dataset_summary"]["signal_diagnostics"]
    assert sig_ctx["collinearity_summary"]["collinear_pair_count"] >= 1
    assert sig_ctx["target_distribution"]["is_skewed"] is True
    assert len(sig_ctx["eda_diagnosis"]) >= 2


def test_raw_dataset_file_remains_immutable_across_ingest_and_configure(tmp_path: Path) -> None:
    import asyncio

    db_path = tmp_path / "p1.db"
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    settings = Settings(database_url=f"sqlite:///{db_path}", artifact_dir=art_dir)
    engine = create_db_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    df = pd.DataFrame(
        {
            "x1": np.linspace(0.0, 10.0, 40),
            "x2": np.linspace(0.0, 20.0, 40),
            "target": [0, 1] * 20,
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()

    async def _upload() -> str:
        upload = UploadFile(filename="sample.csv", file=io.BytesIO(raw_bytes))
        with Session() as db:
            resp = await dataset_service.ingest_dataset(upload, db=db, app_settings=settings)
            assert resp.profile.eda_report["collinearity"]["collinear_pair_count"] == 1
            return resp.id

    ds_id = asyncio.run(_upload())
    saved_raw = art_dir / "datasets" / ds_id / "raw.csv"
    assert hashlib.sha256(saved_raw.read_bytes()).hexdigest() == expected_sha

    with Session() as db:
        cfg = dataset_service.configure_dataset(
            dataset_id=ds_id,
            payload=DatasetConfigureRequest(
                target_column="target",
                task_type="classification",
                primary_metric="f1",
                split_strategy="stratified",
            ),
            db=db,
            app_settings=settings,
        )
        assert cfg.train_rows + cfg.val_rows + cfg.test_rows == 40
        assert cfg.data_diagnosis is not None
        assert cfg.data_diagnosis.analysis_scope == "training_split_only"
        assert cfg.data_diagnosis.test_set_isolated is True
    assert hashlib.sha256(saved_raw.read_bytes()).hexdigest() == expected_sha
    engine.dispose()


def test_invalid_values_metadata_roles_and_contradictory_samples_diagnosis() -> None:
    from app.ml.diagnostics import build_structured_data_diagnosis

    n = 60
    df = pd.DataFrame(
        {
            "record_id": [f"rec_{i:04d}" for i in range(n)],
            "event_date": [f"2026-01-{(i % 28) + 1:02d}" for i in range(n)],
            "split": (["train"] * 36) + (["val"] * 12) + (["test"] * 12),
            "bad_num": [float("inf") if i < 4 else float(i % 7) for i in range(n)],
            "dirty_num_str": ["?" if i < 3 else ("N/A" if i == 4 else ("abc" if i == 5 else str(float(i % 5)))) for i in range(n)],
            "feat_a": [1.0 if i < 6 else float(i) for i in range(n)],
            "feat_b": [2.0 if i < 6 else float(i * 2) for i in range(n)],
            "target": ([0, 1] * 3) + [i % 2 for i in range(6, n)],
        }
    )

    profile = profile_dataframe(df)
    col_map = {c.name: c for c in profile.columns}
    assert col_map["record_id"].metadata_role == "identifier"
    assert col_map["event_date"].metadata_role == "temporal"
    assert col_map["split"].metadata_role == "split_marker"
    assert col_map["bad_num"].invalid_count == 4
    assert col_map["dirty_num_str"].invalid_count == 5
    assert profile.eda_report["invalid_values"]["total_invalid_values"] == 9
    assert "record_id" in profile.eda_report["metadata_columns"]["identifier_columns"]
    assert "event_date" in profile.eda_report["metadata_columns"]["temporal_columns"]
    assert "split" in profile.eda_report["metadata_columns"]["split_marker_columns"]
    assert profile.task_recommendation is not None
    assert profile.task_recommendation.recommended_split_column == "split"

    train_idx, _, test_idx = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="predefined",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
        split_column="split",
        feature_columns=["bad_num", "dirty_num_str", "feat_a", "feat_b"],
    )
    feats = ["record_id", "event_date", "bad_num", "dirty_num_str", "feat_a", "feat_b"]
    # Contradictory samples check using features excluding unique record_id/event_date
    feats_no_ids = ["bad_num", "dirty_num_str", "feat_a", "feat_b"]
    diag_clean = build_structured_data_diagnosis(
        df=df,
        train_indices=train_idx,
        target_column="target",
        feature_columns=feats_no_ids,
        task_type="classification",
        profile=profile,
        split_strategy="predefined",
        split_column="split",
        random_seed=42,
    )
    assert diag_clean.analysis_scope == "training_split_only"
    assert diag_clean.test_set_isolated is True
    assert diag_clean.training_samples_analyzed == len(train_idx)
    assert diag_clean.missing_and_invalid_summary["total_invalid_values"] >= 6

    # Also test exact contradictory profile detection with uniform rows carrying conflicting labels
    df_contra = pd.DataFrame(
        {
            "x1": [1.0] * 8 + list(np.linspace(2.0, 20.0, 32)),
            "x2": [5.0] * 8 + list(np.linspace(1.0, 10.0, 32)),
            "target": [0, 1] * 4 + [0 if i < 16 else 1 for i in range(32)],
        }
    )
    t_idx = list(range(24))
    te_idx = list(range(32, 40))
    d1 = build_structured_data_diagnosis(
        df=df_contra,
        train_indices=t_idx,
        target_column="target",
        feature_columns=["x1", "x2"],
        task_type="classification",
        random_seed=42,
    )
    assert d1.contradictory_samples["contradictory_groups"] >= 1
    assert d1.contradictory_samples["contradictory_rows"] >= 8
    issues_by_key = {f.issue: f for f in d1.findings}
    assert "contradictory_samples" in issues_by_key
    f_contra = issues_by_key["contradictory_samples"]
    assert f_contra.severity in ("high", "critical")
    assert f_contra.evidence["contradictory_rows"] >= 8
    assert len(f_contra.affected) >= 1
    assert f_contra.impact
    assert len(f_contra.recommended_strategies) >= 1

    # Violently corrupt test indices and test targets — training diagnosis must remain identical
    df_contra_mut = df_contra.copy()
    df_contra_mut.iloc[te_idx, df_contra_mut.columns.get_loc("x1")] = 999999.0
    df_contra_mut.iloc[te_idx, df_contra_mut.columns.get_loc("target")] = 1
    d2 = build_structured_data_diagnosis(
        df=df_contra_mut,
        train_indices=t_idx,
        target_column="target",
        feature_columns=["x1", "x2"],
        task_type="classification",
        random_seed=42,
    )
    assert d2.model_dump() == d1.model_dump()

    ctx_phase1 = build_sanitized_context(
        objective="Diagnose contradictory training profiles",
        task_type="classification",
        primary_metric="f1",
        metric_direction="maximize",
        num_rows=len(df_contra),
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        candidates=[],
        remaining_budget={"candidates_remaining": 5},
        signal_diagnostics={
            "signal_strength": "strong",
            "warnings": [],
            "eda_diagnosis": [],
            "contradictory_samples": d1.contradictory_samples,
            "missing_and_invalid_summary": d1.missing_and_invalid_summary,
            "structured_findings": [f.model_dump() for f in d1.findings],
        },
    )
    sig_p1 = ctx_phase1["dataset_summary"]["signal_diagnostics"]
    assert sig_p1["contradictory_samples"]["contradictory_groups"] >= 1
    assert len(sig_p1["structured_findings"]) >= 1


def test_group_aware_chronological_and_predefined_splits(client) -> None:
    n = 60
    df = pd.DataFrame(
        {
            "patient_id": [f"P{i // 3:02d}" for i in range(n)],
            "obs_time": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
            "x1": np.linspace(0.0, 10.0, n),
            "x2": np.sin(np.arange(n)),
            "target": [0 if (i // 3) % 2 == 0 else 1 for i in range(n)],
        }
    )

    # 1. Group-aware split invariants (disjoint groups + auto-exclude via service)
    tr_g, va_g, te_g = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="group_aware",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
        group_column="patient_id",
        feature_columns=["x1", "x2"],
    )
    assert set(df.iloc[tr_g]["patient_id"]).isdisjoint(set(df.iloc[va_g]["patient_id"]))
    assert set(df.iloc[tr_g]["patient_id"]).isdisjoint(set(df.iloc[te_g]["patient_id"]))
    assert set(df.iloc[va_g]["patient_id"]).isdisjoint(set(df.iloc[te_g]["patient_id"]))

    # 2. Chronological split invariants
    df_shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    tr_c, va_c, te_c = create_reproducible_splits(
        df=df_shuffled,
        target_column="target",
        task_type="regression",
        split_strategy="chronological",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
        time_column="obs_time",
        feature_columns=["x1", "x2"],
    )
    tr_ts = pd.to_datetime(df_shuffled.iloc[tr_c]["obs_time"])
    va_ts = pd.to_datetime(df_shuffled.iloc[va_c]["obs_time"])
    te_ts = pd.to_datetime(df_shuffled.iloc[te_c]["obs_time"])
    assert tr_ts.max() <= va_ts.min()
    assert va_ts.max() <= te_ts.min()

    # 3. API end-to-end configure & get retrieval persists group_column & data_diagnosis
    up = client.post(
        "/datasets",
        files={"file": ("patients.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 201, up.text
    ds = up.json()
    assert ds["profile"]["task_recommendation"]["recommended_group_column"] == "patient_id"

    cfg_resp = client.post(
        f"/datasets/{ds['id']}/configure",
        json={
            "target_column": "target",
            "task_type": "classification",
            "primary_metric": "f1",
            "excluded_columns": ["obs_time"],
            "split_strategy": "group_aware",
            "group_column": "patient_id",
            "test_size": 0.2,
            "val_size": 0.2,
            "random_seed": 42,
        },
    )
    assert cfg_resp.status_code == 201, cfg_resp.text
    cfg_json = cfg_resp.json()
    assert cfg_json["split_strategy"] == "group_aware"
    assert cfg_json["group_column"] == "patient_id"
    assert "patient_id" not in cfg_json["feature_columns"]
    assert cfg_json["data_diagnosis"]["analysis_scope"] == "training_split_only"
    assert cfg_json["data_diagnosis"]["test_set_isolated"] is True

    get_cfg = client.get(f"/datasets/{ds['id']}/configurations/{cfg_json['id']}")
    assert get_cfg.status_code == 200
    assert get_cfg.json()["group_column"] == "patient_id"
    assert get_cfg.json()["data_diagnosis"]["training_samples_analyzed"] == cfg_json["train_rows"]


def test_image_zip_eda_corrupted_mixed_polarity_and_predefined_splits(tmp_path: Path) -> None:
    import zipfile
    from PIL import Image, ImageDraw
    from app.ml.diagnostics import build_structured_data_diagnosis
    from app.ml.modalities import ImageArchiveModalityAdapter

    zip_path = tmp_path / "mixed_images.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for split_name, count in (("train", 4), ("val", 1), ("test", 1)):
            for cls_idx, cls_name in enumerate(("circle", "line")):
                for j in range(count):
                    dark_bg = (j % 2 == 1) and split_name == "train"
                    bg = 15 if dark_bg else 245
                    fg = 240 if dark_bg else 15
                    w, h = (40 + 4 * j, 36 + 2 * j) if cls_idx == 0 else (32, 44)
                    img = Image.new("RGB", (w, h), color=(bg, bg, bg))
                    draw = ImageDraw.Draw(img)
                    if cls_idx == 0:
                        draw.ellipse((8, 8, w - 8, h - 8), outline=(fg, fg, fg), width=3)
                    else:
                        draw.line((w // 2, 4, w // 2, h - 4), fill=(fg, fg, fg), width=3)
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    zf.writestr(f"root/{split_name}/{cls_name}/img_{j}.png", buf.getvalue())
                    if split_name == "train" and cls_name == "circle" and j == 0:
                        dup_bytes = buf.getvalue()
        # Add exact duplicate file + one corrupted file
        zf.writestr("root/train/circle/img_dup.png", dup_bytes)
        zf.writestr("root/train/line/broken.png", b"NOT_A_VALID_PNG_STREAM")

    adapter = ImageArchiveModalityAdapter()
    raw_csv = tmp_path / "raw.csv"
    ingest_res = adapter.ingest(zip_path, raw_csv, Settings())
    df, mod_cfg = ingest_res.df, ingest_res.modality_config
    assert mod_cfg["has_predefined_split"] is True
    img_eda = mod_cfg["image_eda"]
    assert img_eda["integrity"]["corrupted_image_count"] == 1
    assert img_eda["integrity"]["corrupted_examples"] == ["broken.png"]
    assert img_eda["dimensions"]["variable_dimensions"] is True
    assert img_eda["background_foreground"]["mixed_polarity_detected"] is True
    assert img_eda["similarity"]["exact_duplicate_image_files"] >= 1
    assert "photometrics" in img_eda and img_eda["photometrics"]["sharpness_mean"] > 0

    profile = profile_dataframe(df, modality="image_archive", modality_config=mod_cfg)
    assert profile.task_recommendation is not None
    assert profile.task_recommendation.recommended_split_strategy == "predefined"
    assert "image_analysis" in profile.eda_report

    meta_raw = json.loads((tmp_path / "image_meta.json").read_text(encoding="utf-8"))
    split_labels = [r["split"] for r in meta_raw["per_row"]]
    tr_idx, va_idx, te_idx = create_reproducible_splits(
        df=df,
        target_column="label",
        task_type="classification",
        split_strategy="predefined",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
        predefined_split_labels=split_labels,
    )
    assert len(va_idx) == 2
    assert len(te_idx) == 2

    feats = [c for c in df.columns if c != "label"]
    diag = build_structured_data_diagnosis(
        df=df,
        train_indices=tr_idx,
        target_column="label",
        feature_columns=feats,
        task_type="classification",
        profile=profile,
        split_strategy="predefined",
    )
    assert diag.image_diagnostics is not None
    assert diag.image_diagnostics["training_class_diversity"]["classes_analyzed"] == 2
    finding_issues = {f.issue for f in diag.findings}
    assert "corrupted_images" in finding_issues
    assert "image_foreground_background_mismatch" in finding_issues
    assert "image_similarity_or_low_diversity" in finding_issues
