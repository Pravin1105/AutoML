import io
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw
from sqlalchemy.orm import sessionmaker

from app.agent.tools import ToolRegistry, ToolValidationError
from app.core.config import Settings
from app.db.session import Base, create_db_engine
from app.ml.augmentation import apply_training_augmentation
from app.ml.engine import evaluate_cv, train_candidate
from app.ml.finalizer import finalize_and_evaluate
from app.ml.image_dataset import ImageFeatureConfig, extract_zip_image_dataset
from app.ml.modalities import default_modality_registry
from app.ml.splitter import create_reproducible_splits, save_split_artifact
from app.schemas.ml import PreprocessingConfig


def _build_imbalanced_shape_zip(zip_path: Path) -> None:
    rng = np.random.RandomState(42)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for idx in range(28):
            img = Image.new("RGB", (40, 40), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            dx = int(rng.randint(-3, 4))
            dy = int(rng.randint(-3, 4))
            draw.ellipse((10 + dx, 10 + dy, 30 + dx, 30 + dy), outline=(20, 20, 20), width=3)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            zf.writestr(f"circle/c_{idx}.png", buf.getvalue())
        for idx in range(8):
            img = Image.new("RGB", (40, 40), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            dx = int(rng.randint(-3, 4))
            dy = int(rng.randint(-3, 4))
            draw.rectangle((10 + dx, 10 + dy, 30 + dx, 30 + dy), outline=(20, 20, 20), width=3)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            zf.writestr(f"square/s_{idx}.png", buf.getvalue())


def test_training_only_augmentation_never_leaks_to_val_or_test(tmp_path: Path) -> None:
    rng = np.random.RandomState(42)
    # 5:1 imbalanced binary dataset
    X_maj = rng.normal(-1.2, 0.7, size=(75, 4))
    X_min = rng.normal(1.2, 0.7, size=(15, 4))
    X_all = np.vstack([X_maj, X_min])
    y_all = np.array([0] * 75 + [1] * 15)
    df = pd.DataFrame(X_all, columns=["f0", "f1", "f2", "f3"])
    df["target"] = y_all

    feats = ["f0", "f1", "f2", "f3"]
    train_idx, val_idx, test_idx = create_reproducible_splits(
        df, "target", "classification", "stratified", 0.2, 0.2, 42
    )
    X_train, y_train = df.iloc[train_idx][feats], df.iloc[train_idx]["target"].to_numpy()
    X_val, y_val = df.iloc[val_idx][feats], df.iloc[val_idx]["target"].to_numpy()

    # Minority oversample & minority jitter must be deterministic and expand only training copy
    cfg_jitter = PreprocessingConfig(augmentation="minority_jitter")
    X_a, y_a = apply_training_augmentation(X_train, y_train, task_type="classification", preprocessing=cfg_jitter, random_seed=42)
    X_b, y_b = apply_training_augmentation(X_train, y_train, task_type="classification", preprocessing=cfg_jitter, random_seed=42)
    assert len(X_a) > len(X_train)
    assert np.array_equal(y_a, y_b)
    pd.testing.assert_frame_equal(X_a, X_b)
    # Original X_train mutated check
    assert len(X_train) == len(train_idx)

    # Validation and test splits remain unmodified during CV, validation, finalization, and serving
    cand = train_candidate(
        candidate_id="cand_aug_lr",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type="classification",
        primary_metric="f1",
        model_family="logistic_regression",
        preprocessing=cfg_jitter,
        cv_folds=3,
        random_seed=42,
    )
    assert cand.primary_val_score >= 0.90

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    fin = finalize_and_evaluate(
        run_id="run-p3",
        best_candidate=cand,
        df=df,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        target_column="target",
        feature_columns=feats,
        task_type="classification",
        primary_metric="f1",
        random_seed=42,
        artifact_dir=art_dir,
        mlflow_tracking_uri=f"file://{tmp_path / 'mlruns'}",
    )
    assert fin["generalization"]["exact_feature_overlap_count"] == 0
    bundle = joblib.load(fin["model_artifact_path"])
    # Exported serving pipeline has only preprocessor + model (no training augmentation steps)
    assert [name for name, _ in bundle["pipeline"].steps] == ["preprocessor", "model"]
    single_pred = bundle["pipeline"].predict(df.iloc[test_idx[:1]][feats])
    assert len(single_pred) == 1


def test_modality_image_spatial_augmentation_and_guards(tmp_path: Path) -> None:
    zip_path = tmp_path / "imbalanced_shapes.zip"
    csv_path = tmp_path / "imbalanced_shapes.csv"
    _build_imbalanced_shape_zip(zip_path)
    df = extract_zip_image_dataset(zip_path, csv_path, config=ImageFeatureConfig(grid_size=12, extract_hog=True))
    feats = [c for c in df.columns if c != "label"]
    t_idx, v_idx, _ = create_reproducible_splits(df, "label", "classification", "stratified", 0.2, 0.2, 42)
    X_tr, y_tr = df.iloc[t_idx][feats], (df.iloc[t_idx]["label"] == "square").astype(int).to_numpy()
    X_va, y_va = df.iloc[v_idx][feats], (df.iloc[v_idx]["label"] == "square").astype(int).to_numpy()

    img_adapter = default_modality_registry.get("image_archive")
    assert "image_spatial" in img_adapter.supported_training_augmentations()
    X_aug, y_aug = img_adapter.augment_training_partition(
        X_tr, y_tr, task_type="classification", preprocessing=PreprocessingConfig(augmentation="image_spatial"), random_seed=42
    )
    assert len(X_aug) > len(X_tr)
    assert int((y_aug == 1).sum()) > int((y_tr == 1).sum())

    cv_mean, _ = evaluate_cv(
        X_train=X_tr,
        y_train=y_tr,
        task_type="classification",
        primary_metric="f1",
        model_family="logistic_regression",
        params={},
        preprocessing=PreprocessingConfig(augmentation="image_spatial"),
        cv_folds=3,
        random_seed=42,
    )
    assert cv_mean >= 0.85

    # Ensure regression / tabular guards prevent invalid augmentation combinations
    tools_reg = ToolRegistry(
        X_train=pd.DataFrame({"a": np.linspace(0, 10, 20), "b": np.arange(20, dtype=float)}),
        y_train=np.linspace(0, 5, 20),
        X_val=pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]}),
        y_val=np.array([1.0, 2.0]),
        task_type="regression",
        primary_metric="rmse",
    )
    with pytest.raises(ToolValidationError, match="only supported for classification"):
        tools_reg.validate_expensive_transforms("ridge", PreprocessingConfig(augmentation="minority_jitter"))
    tools_cls = ToolRegistry(
        X_train=pd.DataFrame({"a": np.linspace(0, 10, 20), "b": np.arange(20, dtype=float)}),
        y_train=np.array([0, 1] * 10),
        X_val=pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]}),
        y_val=np.array([0, 1]),
        task_type="classification",
        primary_metric="f1",
    )
    with pytest.raises(ToolValidationError, match="requires extracted 'grid_\\*'"):
        tools_cls.validate_expensive_transforms("logistic_regression", PreprocessingConfig(augmentation="image_spatial"))


def test_imbalance_handling_binary_multiclass_weights_resamplers_and_guards() -> None:
    from sklearn.linear_model import LogisticRegression

    from app.ml.cleaners import PreprocessingValidationError
    from app.ml.imbalance import analyze_class_distribution, compute_imbalance_weights
    from app.ml.pipeline_builder import ComposablePreprocessingPipeline
    from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec

    rng = np.random.RandomState(42)
    # 1. Binary imbalance (60:12 = 5.0 ratio) with realistic boundary overlap + partial ratio resampling + weights
    X_bin = pd.DataFrame(
        {
            "f0": np.concatenate([rng.normal(-0.5, 0.9, 60), rng.normal(0.6, 0.9, 12)]),
            "f1": np.concatenate([rng.normal(-0.4, 0.9, 60), rng.normal(0.5, 0.9, 12)]),
        }
    )
    y_bin = np.array([0] * 60 + [1] * 12)
    X_val = pd.DataFrame({"f0": [-1.1, 1.3, -0.5, 0.9], "f1": [-0.9, 1.1, -0.6, 0.8]})

    dist = analyze_class_distribution(y_bin)
    assert dist["imbalance_ratio"] == pytest.approx(5.0)
    cw_map, sw_arr = compute_imbalance_weights(y_bin, task_type="classification", mode="class_weight")
    assert cw_map["1"] > cw_map["0"]
    assert len(sw_arr) == len(y_bin)

    # Configurable partial ratio: bring minority up to 50% of majority (30 instead of 60)
    for strat in ("random_oversample", "smote", "borderline_smote", "adasyn"):
        pipe = ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v1",
                task_type="classification",
                steps=[
                    PipelineStepSpec(operation="standard_scale"),
                    PipelineStepSpec(operation=strat, params={"sampling_ratio": 0.5, "k_neighbors": 3}),
                ],
                random_seed=42,
            )
        )
        X_tr_out, y_tr_out, report = pipe.fit_transform_validated(X_bin, y_bin)
        assert len(X_tr_out) == len(y_tr_out) > len(X_bin)
        counts_after = pd.Series(y_tr_out).value_counts().to_dict()
        assert counts_after[0] == 60
        assert 25 <= counts_after[1] <= 35  # partial sampling around 0.5 ratio (not forced 60)
        assert report.imbalance_ratio_before == pytest.approx(5.0)
        assert report.imbalance_ratio_after is not None and report.imbalance_ratio_after < report.imbalance_ratio_before
        assert any(s.operation_mode == "training_only_resampling" for s in report.steps)
        assert report.sample_lineage_count == len(X_tr_out)

        # Verify imblearn Pipeline skips sampler cleanly during validation/serving inference!
        assert pipe.inference_pipeline_ is not None
        X_val_inf = pipe.inference_pipeline_.transform(X_val)
        assert len(X_val_inf) == len(X_val)
        est_pipe = pipe.build_estimator_pipeline(LogisticRegression(max_iter=200, random_state=42))
        est_pipe.fit(X_bin, y_bin)
        preds = est_pipe.predict(X_val)
        assert len(preds) == len(X_val)

    # random_undersample (destructive) requires justification
    with pytest.raises(PreprocessingValidationError, match="justification"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_bad_us",
                task_type="classification",
                steps=[PipelineStepSpec(operation="random_undersample")],
            )
        ).fit_transform_validated(X_bin, y_bin)

    us_pipe = ComposablePreprocessingPipeline(
        spec=PreprocessingPipelineSpec(
            version="v_us",
            task_type="classification",
            steps=[
                PipelineStepSpec(
                    operation="random_undersample",
                    params={"sampling_ratio": 0.5},
                    justification="Downsample majority 0 after validating minority signal stability.",
                )
            ],
            random_seed=42,
        )
    )
    X_us, y_us, rep_us = us_pipe.fit_transform_validated(X_bin, y_bin)
    assert len(X_us) == 36
    assert rep_us.steps[0].removed_samples == 36

    # class_weight & sample_weight without row resampling
    wt_pipe = ComposablePreprocessingPipeline(
        spec=PreprocessingPipelineSpec(
            version="v_wt",
            task_type="classification",
            steps=[
                PipelineStepSpec(operation="class_weight"),
                PipelineStepSpec(operation="sample_weight"),
            ],
            random_seed=42,
        )
    )
    X_wt, y_wt, rep_wt = wt_pipe.fit_transform_validated(X_bin, y_bin)
    assert len(X_wt) == len(X_bin)
    assert wt_pipe.class_weights_ is not None and wt_pipe.sample_weights_ is not None
    assert rep_wt.sample_weights_applied is True
    assert len(wt_pipe.sample_weights_) == len(y_wt)

    # 2. Multiclass + SMOTENC on mixed numeric + categorical features
    X_mix = pd.DataFrame(
        {
            "num0": np.concatenate([rng.normal(0.0, 0.5, 45), rng.normal(2.0, 0.5, 18), rng.normal(-2.0, 0.5, 10)]),
            "num1": np.concatenate([rng.normal(0.0, 0.5, 45), rng.normal(2.0, 0.5, 18), rng.normal(-2.0, 0.5, 10)]),
            "cat_group": np.array(["A"] * 45 + ["B"] * 18 + ["C"] * 10),
        }
    )
    y_multi = np.array(["maj"] * 45 + ["mid"] * 18 + ["min"] * 10)
    # Regular SMOTE rejects unencoded categorical features
    with pytest.raises(PreprocessingValidationError, match="smotenc"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_bad_smote",
                task_type="classification",
                steps=[PipelineStepSpec(operation="smote", params={"k_neighbors": 3})],
            )
        ).fit_transform_validated(X_mix, y_multi)

    smotenc_pipe = ComposablePreprocessingPipeline(
        spec=PreprocessingPipelineSpec(
            version="v_smotenc",
            task_type="classification",
            steps=[PipelineStepSpec(operation="smotenc", params={"k_neighbors": 3})],
            random_seed=42,
        )
    )
    X_snc, y_snc, _ = smotenc_pipe.fit_transform_validated(X_mix, y_multi)
    assert set(X_snc["cat_group"].unique()).issubset({"A", "B", "C"})
    assert pd.Series(y_snc).value_counts().min() == 45

    # k_neighbors + 1 minimum sample guard & regression guard
    X_tiny = pd.DataFrame({"f0": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "f1": [2.0] * 7})
    y_tiny = np.array([0, 0, 0, 0, 0, 1, 1])  # minority has only 2 samples (< k=5 + 1)
    with pytest.raises(PreprocessingValidationError, match="k_neighbors"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_tiny_k",
                task_type="classification",
                steps=[PipelineStepSpec(operation="smote", params={"k_neighbors": 5})],
            )
        ).fit_transform_validated(X_tiny, y_tiny)

    with pytest.raises(PreprocessingValidationError, match="regression targets"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_reg_smote",
                task_type="regression",
                steps=[PipelineStepSpec(operation="smote")],
            )
        ).fit_transform_validated(X_bin, np.linspace(0.0, 1.0, len(X_bin)))


def test_tabular_augmentation_methods_constraints_regression_and_lineage() -> None:
    from app.ml.cleaners import PreprocessingValidationError
    from app.ml.pipeline_builder import ComposablePreprocessingPipeline
    from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec

    rng = np.random.RandomState(42)
    X_tab = pd.DataFrame(
        {
            "age": np.concatenate([rng.randint(20, 60, 40), rng.randint(60, 80, 10)]).astype("int64"),
            "score": np.concatenate([rng.uniform(0.1, 0.5, 40), rng.uniform(0.6, 1.0, 10)]),
            "segment": np.array(["std"] * 40 + ["vip"] * 10),
        }
    )
    y_cls = np.array([0] * 40 + [1] * 10)

    for method in (
        "tabular_bootstrap",
        "tabular_noise_injection",
        "tabular_interpolation",
        "tabular_minority_synthetic",
    ):
        pipe = ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version=f"v_{method}",
                task_type="classification",
                steps=[
                    PipelineStepSpec(
                        operation=method,
                        params={"sampling_ratio": 0.5, "noise_scale": 0.05},
                    )
                ],
                random_seed=42,
            )
        )
        X_aug, y_aug, rep = pipe.fit_transform_validated(X_tab, y_cls)
        assert len(X_aug) == len(y_aug) > len(X_tab)
        assert pd.api.types.is_integer_dtype(X_aug["age"])
        assert float(X_aug["score"].min()) >= float(X_tab["score"].min()) - 1e-6
        assert float(X_aug["score"].max()) <= float(X_tab["score"].max()) + 1e-6
        assert set(X_aug["segment"].unique()).issubset({"std", "vip"})
        assert rep.steps[0].synthetic_constraint_violations == 0
        assert rep.sample_lineage_count == len(X_aug)
        synth_records = [r for r in pipe.sample_lineage_ if r["is_synthetic"] is True]
        assert len(synth_records) > 0
        assert all(r["source_row_id"] is not None for r in synth_records)

    # Regression noise injection requires explicit regression_label_policy + justification
    y_reg = np.linspace(10.0, 50.0, len(X_tab))
    with pytest.raises(PreprocessingValidationError, match="regression_label_policy"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_reg_no_policy",
                task_type="regression",
                steps=[PipelineStepSpec(operation="tabular_noise_injection")],
            )
        ).fit_transform_validated(X_tab, y_reg)

    pipe_reg = ComposablePreprocessingPipeline(
        spec=PreprocessingPipelineSpec(
            version="v_reg_ok",
            task_type="regression",
            steps=[
                PipelineStepSpec(
                    operation="tabular_noise_injection",
                    params={
                        "sampling_ratio": 0.25,
                        "noise_scale": 0.02,
                        "regression_label_policy": "identity_clone",
                    },
                    justification="Low-amplitude noise leaves continuous response invariant.",
                )
            ],
            random_seed=7,
        )
    )
    X_reg_aug, y_reg_aug, _ = pipe_reg.fit_transform_validated(X_tab, y_reg)
    assert len(X_reg_aug) == len(y_reg_aug) > len(X_tab)


def test_generic_image_augmentations_policy_guards_and_seven_representations_parity(tmp_path: Path) -> None:
    from app.ml.cleaners import PreprocessingValidationError
    from app.ml.image_augmentation import augment_image_buffer
    from app.ml.image_dataset import ImageFeatureConfig, apply_image_preprocessing
    from app.ml.modalities import default_modality_registry
    from app.ml.pipeline_builder import ComposablePreprocessingPipeline
    from app.schemas.preprocessing import (
        ImagePreprocessingSpec,
        PipelineStepSpec,
        PreprocessingPipelineSpec,
    )

    img = Image.new("RGB", (48, 48), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 14, 34, 34), fill=(30, 60, 120), outline=(10, 10, 10), width=2)
    raw_buf = io.BytesIO()
    img.save(raw_buf, format="PNG")
    raw_bytes = raw_buf.getvalue()

    # 1. Policy guard: horizontal flip or large rotation (>15 deg) requires domain_verified + justification
    with pytest.raises(PreprocessingValidationError, match="domain_verified"):
        augment_image_buffer(
            raw_bytes,
            operations=[{"operation": "image_flip", "params": {"horizontal": True}}],
            source_image_id="img_0",
            target_label="shape",
            label_preservation_policy="small_perturbation_only",
        )
    with pytest.raises(PreprocessingValidationError, match="domain_verified"):
        augment_image_buffer(
            raw_bytes,
            operations=[{"operation": "image_rotate", "params": {"max_degrees": 35.0}}],
            source_image_id="img_0",
            target_label="shape",
            label_preservation_policy="small_perturbation_only",
        )

    # All 9 generic augmentations execute reproducibly & track source lineage without altering source bytes
    all_ops = [
        {"operation": "image_rotate", "params": {"max_degrees": 25.0}},
        {"operation": "image_translate", "params": {"max_shift_ratio": 0.08}},
        {"operation": "image_scale", "params": {"scale_min": 0.9, "scale_max": 1.1}},
        {"operation": "image_flip", "params": {"horizontal": True, "vertical": False}},
        {"operation": "image_crop_pad", "params": {"crop_ratio": 0.12}},
        {"operation": "image_brightness_contrast", "params": {"brightness_delta": 0.15, "contrast_delta": 0.15}},
        {"operation": "image_gaussian_noise", "params": {"noise_sigma": 0.03}},
        {"operation": "image_blur", "params": {"max_radius": 0.6}},
        {"operation": "image_affine", "params": {"max_shear": 0.08}},
    ]
    out_a, lin_a = augment_image_buffer(
        raw_bytes,
        operations=all_ops,
        source_image_id="src_42",
        target_label="box",
        label_preservation_policy="domain_verified",
        justification="Symmetric box shapes remain label-invariant under geometric transforms.",
        random_seed=42,
    )
    out_b, lin_b = augment_image_buffer(
        raw_bytes,
        operations=all_ops,
        source_image_id="src_42",
        target_label="box",
        label_preservation_policy="domain_verified",
        justification="Symmetric box shapes remain label-invariant under geometric transforms.",
        random_seed=42,
    )
    assert out_a == out_b
    assert out_a != raw_bytes
    assert lin_a["source_image_id"] == "src_42"
    assert lin_a["source_hash"] != lin_a["augmented_hash"]
    assert len(lin_a["applied_operations"]) == 9

    # Pipeline execution of individual image_* op on extracted grid_* features
    zip_path = tmp_path / "shapes_aug.zip"
    csv_path = tmp_path / "shapes_aug.csv"
    _build_imbalanced_shape_zip(zip_path)
    df_img = extract_zip_image_dataset(zip_path, csv_path, config=ImageFeatureConfig(grid_size=8, extract_hog=True))
    feat_cols = [c for c in df_img.columns if c != "label"]
    pipe_img = ComposablePreprocessingPipeline(
        modality="image_archive",
        spec=PreprocessingPipelineSpec(
            version="v_img_rot",
            task_type="classification",
            steps=[
                PipelineStepSpec(
                    operation="image_rotate",
                    params={
                        "max_degrees": 10.0,
                        "label_preservation_policy": "small_perturbation_only",
                    },
                )
            ],
            random_seed=42,
        ),
    )
    X_aug_img, y_aug_img, rep_img = pipe_img.fit_transform_validated(df_img[feat_cols], df_img["label"])
    assert len(X_aug_img) == len(y_aug_img) > len(df_img)
    assert rep_img.steps[0].operation_mode == "training_only_resampling"

    # 2. All 7 configurable image feature representations + inference parity via ModalityRegistry
    img_adapter = default_modality_registry.get("image_archive")
    specs = [
        ("pixels_only", ImagePreprocessingSpec(grid_size=8, include_pixels=True, extract_hog=False, include_color_stats=False)),
        ("hog_only", ImagePreprocessingSpec(grid_size=8, include_pixels=False, extract_hog=True, include_color_stats=False)),
        ("lbp_only", ImagePreprocessingSpec(grid_size=8, include_pixels=False, extract_hog=False, include_color_stats=False, extract_lbp=True)),
        ("color_hist_only", ImagePreprocessingSpec(grid_size=8, include_pixels=False, extract_hog=False, include_color_stats=False, extract_color_hist=True, color_hist_bins=6)),
        ("edge_only", ImagePreprocessingSpec(grid_size=8, include_pixels=False, extract_hog=False, include_color_stats=False, extract_edge_descriptors=True)),
        ("texture_only", ImagePreprocessingSpec(grid_size=8, include_pixels=False, extract_hog=False, include_color_stats=False, extract_texture_stats=True)),
        ("combined_all", ImagePreprocessingSpec(grid_size=8, include_pixels=True, extract_hog=True, include_color_stats=True, extract_lbp=True, extract_color_hist=True, color_hist_bins=6, extract_edge_descriptors=True, extract_texture_stats=True)),
    ]
    for name, img_spec in specs:
        cfg = ImageFeatureConfig.from_image_spec(img_spec)
        _, _, tel = apply_image_preprocessing(raw_bytes, cfg)
        z_rep = tmp_path / f"{name}.zip"
        c_rep = tmp_path / f"{name}.csv"
        with zipfile.ZipFile(z_rep, "w") as zf:
            for c_idx in range(5):
                zf.writestr(f"a/a{c_idx}.png", raw_bytes)
                zf.writestr(f"b/b{c_idx}.png", raw_bytes)
        df_rep = extract_zip_image_dataset(z_rep, c_rep, config=cfg)
        train_feats = [c for c in df_rep.columns if c != "label"]
        inf_record, _ = img_adapter.extract_inference_record(
            raw_bytes,
            expected_columns=train_feats,
            modality_config=cfg.model_dump(),
        )
        assert list(inf_record.keys()) == train_feats
        assert len(tel["feature_names"]) == len(train_feats)
        if name == "pixels_only":
            assert all(c.startswith("grid_") for c in train_feats)
        elif name == "lbp_only":
            assert any(c.startswith("lbp_") for c in train_feats)
        elif name == "combined_all":
            assert any(c.startswith("grid_") for c in train_feats)
            assert any(c.startswith("hog_") for c in train_feats)
            assert any(c.startswith("lbp_") for c in train_feats)
            assert any(c.startswith("chist_") for c in train_feats)
            assert "edge_density" in train_feats and "tex_contrast" in train_feats


def test_feature_engineering_selection_reduction_and_unreduced_baseline() -> None:
    from app.ml.cleaners import PreprocessingValidationError
    from app.ml.pipeline_builder import ComposablePreprocessingPipeline, build_minimal_baseline_spec
    from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec

    rng = np.random.RandomState(42)
    n = 40
    df = pd.DataFrame(
        {
            "x1": rng.uniform(1.0, 10.0, n),
            "x2": rng.uniform(2.0, 8.0, n),
            "x_dup": np.zeros(n),  # constant -> variance_threshold removes it
            "x_corr": np.zeros(n),
            "x_miss": [np.nan if i % 4 == 0 else float(i) for i in range(n)],
            "denom": np.concatenate([[0.0], rng.uniform(1.0, 5.0, n - 1)]),
            "month": np.array([(i % 12) + 1 for i in range(n)], dtype=float),
            "event_ts": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
            "grp": np.array(["G1"] * 20 + ["G2"] * 20),
        }
    )
    df["x_corr"] = df["x1"] * 0.5  # lower-variance collinear copy of x1
    y = (df["x1"] + df["x2"] > 10.0).astype(int)

    # Zero-denominator safety guard
    with pytest.raises(PreprocessingValidationError, match="zero/near-zero"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_zero",
                task_type="classification",
                steps=[
                    PipelineStepSpec(
                        operation="ratio_difference_features",
                        params={"pairs": [["x1", "denom"]], "zero_policy": "reject"},
                    )
                ],
            )
        ).fit_transform_validated(df, y)

    # chi2 task & negative guards
    X_neg = pd.DataFrame({"a": [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    with pytest.raises(PreprocessingValidationError, match="non-negative"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_chi_neg",
                task_type="classification",
                steps=[
                    PipelineStepSpec(
                        operation="select_kbest",
                        params={"method": "chi2", "k": 1},
                        justification="Test chi2 precondition against negative inputs.",
                    )
                ],
            )
        ).fit_transform_validated(X_neg, np.array([0, 0, 0, 1, 1, 1]))
    with pytest.raises(PreprocessingValidationError, match="classification targets"):
        ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(
                version="v_chi_reg",
                task_type="regression",
                steps=[
                    PipelineStepSpec(
                        operation="select_kbest",
                        params={"method": "chi2", "k": 1},
                        justification="Verify chi2 rejects regression targets.",
                    )
                ],
            )
        ).fit_transform_validated(X_neg.abs(), np.linspace(0.0, 1.0, 6))

    # Full feature engineering + Phase 2 log1p reuse + group aggregates (no val/test leak!)
    X_tr, X_val = df.iloc[:30].copy(), df.iloc[30:].copy()
    X_val.loc[X_val.index[0], "grp"] = "UNSEEN_GRP"  # unseen group in validation
    y_tr = y.iloc[:30]

    fe_pipe = ComposablePreprocessingPipeline(
        spec=PreprocessingPipelineSpec(
            version="v_fe",
            task_type="classification",
            steps=[
                PipelineStepSpec(operation="missing_indicator", columns=["x_miss"]),
                PipelineStepSpec(operation="median_impute", columns=["x_miss"]),
                PipelineStepSpec(operation="datetime_extract", columns=["event_ts"]),
                PipelineStepSpec(operation="cyclical_encode", columns=["month"], params={"period": 12.0}),
                PipelineStepSpec(operation="group_aggregate_features", params={"group_column": "grp", "value_columns": ["x1"]}),
                PipelineStepSpec(
                    operation="variance_threshold",
                    columns=["x1", "x2", "x_dup", "x_corr"],
                    params={"threshold": 1e-4},
                    justification="Drop verified zero-variance columns.",
                ),
                PipelineStepSpec(
                    operation="correlation_filter",
                    columns=["x1", "x2", "x_corr"],
                    params={"threshold": 0.99},
                    justification="Remove strictly collinear duplicate signal x_corr.",
                ),
                PipelineStepSpec(operation="polynomial_features", columns=["x1", "x2"], params={"degree": 2}),
                PipelineStepSpec(operation="pairwise_interactions", columns=["x1", "x2"]),
                PipelineStepSpec(
                    operation="ratio_difference_features",
                    params={"pairs": [["x1", "x2"]], "zero_policy": "epsilon_clip"},
                ),
                PipelineStepSpec(operation="log1p_transform", columns=["x1"]),
                PipelineStepSpec(operation="row_aggregate_features", columns=["x1", "x2", "x_miss"]),
            ],
            random_seed=42,
        )
    )
    X_fe_tr, _, rep_fe = fe_pipe.fit_transform_validated(X_tr, y_tr)
    assert "x_miss_missing" in X_fe_tr.columns
    assert "event_ts_year" in X_fe_tr.columns
    assert "month_sin" in X_fe_tr.columns and "month_cos" in X_fe_tr.columns
    assert "x1_grp_mean" in X_fe_tr.columns
    assert "x_dup" not in X_fe_tr.columns
    assert "x_corr" not in X_fe_tr.columns
    assert "row_mean" in X_fe_tr.columns

    # Unseen group on val fills with training global mean without raising or leaking val stats
    assert fe_pipe.inference_pipeline_ is not None
    X_fe_val = fe_pipe.inference_pipeline_.transform(X_val)
    assert len(X_fe_val) == len(X_val)
    assert np.isfinite(pd.to_numeric(X_fe_val["x1_grp_mean"])).all()

    # Selection & dimensionality reduction ops + explained variance + minimal baseline preserved
    X_num = pd.DataFrame(rng.normal(0.0, 1.0, (36, 6)), columns=[f"f{i}" for i in range(6)])
    y_num = (X_num["f0"] + 0.5 * X_num["f1"] > 0.0).astype(int)

    for sel_step in [
        PipelineStepSpec(operation="select_kbest", params={"method": "mutual_info", "k": 3}, justification="Select top-k MI features."),
        PipelineStepSpec(operation="select_kbest", params={"method": "f_test", "k": 3}, justification="Select top-k ANOVA features."),
        PipelineStepSpec(operation="model_based_select", params={"estimator_type": "forest", "max_features": 3}, justification="Select forest-important features."),
        PipelineStepSpec(operation="rfe_select", params={"n_features_to_select": 3}, justification="Bounded RFE dimensionality comparison."),
    ]:
        sp = ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(version="v_sel", task_type="classification", steps=[sel_step], random_seed=42)
        )
        X_sel, _, rep_sel = sp.fit_transform_validated(X_num, y_num)
        assert X_sel.shape[1] <= 3
        assert rep_sel.steps[0].selection_criterion

    for red_step in [
        PipelineStepSpec(operation="pca_reduce", params={"n_components": 3}, justification="Evaluate orthogonal projection vs raw baseline."),
        PipelineStepSpec(operation="truncated_svd", params={"n_components": 3}, justification="Evaluate SVD subspace projection vs raw baseline."),
    ]:
        rp = ComposablePreprocessingPipeline(
            spec=PreprocessingPipelineSpec(version="v_red", task_type="classification", steps=[red_step], random_seed=42)
        )
        X_red, _, rep_red = rp.fit_transform_validated(X_num, y_num)
        assert X_red.shape == (36, 3)
        ev = rep_red.steps[0].explained_variance_ratio
        assert ev is not None and 0.0 < ev <= 1.0

    # Minimal unreduced baseline remains runnable alongside reduced versions
    base_pipe = ComposablePreprocessingPipeline(spec=build_minimal_baseline_spec(random_seed=42))
    X_base, _, _ = base_pipe.fit_transform_validated(X_num, y_num)
    assert list(X_base.columns) == list(X_num.columns)


def test_phase3_api_capabilities_versioning_lineage_resource_limits_and_caching(client, test_settings: Settings) -> None:
    rng = np.random.RandomState(42)
    rows = 48
    df = pd.DataFrame(
        {
            "x1": np.concatenate([rng.normal(-1.0, 0.5, 36), rng.normal(1.5, 0.5, 12)]),
            "x2": np.concatenate([rng.normal(0.0, 0.5, 36), rng.normal(2.0, 0.5, 12)]),
            "cat": ["A"] * 24 + ["B"] * 12 + ["C"] * 12,
            "target": [0] * 36 + [1] * 12,
        }
    )
    up = client.post("/datasets", files={"file": ("p3_api.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")})
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]
    raw_csv_path = test_settings.artifact_dir / "datasets" / ds_id / "raw.csv"
    raw_before = raw_csv_path.read_text(encoding="utf-8")

    cfg = client.post(
        f"/datasets/{ds_id}/configure",
        json={
            "target_column": "target",
            "task_type": "classification",
            "primary_metric": "f1",
            "split_strategy": "stratified",
            "random_seed": 42,
        },
    )
    assert cfg.status_code == 201, cfg.text
    cfg_id = cfg.json()["id"]

    caps_res = client.get(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/capabilities")
    assert caps_res.status_code == 200, caps_res.text
    caps = caps_res.json()["capabilities"]
    modes_by_name = {c["name"]: c["operation_mode"] for c in caps}
    assert modes_by_name["standard_scale"] == "fitted_transform"
    assert modes_by_name["smote"] == "training_only_resampling"
    assert modes_by_name["class_weight"] == "diagnostic_only"

    spec_payload = {
        "version": "v_p3",
        "steps": [
            {"operation": "onehot_encode", "columns": ["cat"]},
            {"operation": "standard_scale", "columns": ["x1", "x2"]},
            {"operation": "polynomial_features", "columns": ["x1", "x2"], "params": {"degree": 2}},
            {"operation": "smote", "params": {"sampling_ratio": 0.6, "k_neighbors": 3}},
            {
                "operation": "pca_reduce",
                "params": {"n_components": 3},
                "justification": "Compress polynomial expansion into orthogonal components.",
            },
        ],
        "random_seed": 42,
    }
    ap1 = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply", json=spec_payload)
    assert ap1.status_code == 201, ap1.text
    j1 = ap1.json()
    vr1 = j1["validation_report"]
    assert vr1["analysis_scope"] == "training_split_only"
    assert any(s["operation_mode"] == "training_only_resampling" for s in vr1["steps"])
    assert vr1["sample_lineage_count"] > vr1["input_shape"][0]
    assert vr1["imbalance_ratio_after"] < vr1["imbalance_ratio_before"]
    assert vr1["cache_key_fingerprint"]
    assert raw_csv_path.read_text(encoding="utf-8") == raw_before

    # Verify lineage endpoint & persisted joblib artifacts
    lin_res = client.get(
        f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/versions/{j1['version_id']}/lineage"
    )
    assert lin_res.status_code == 200, lin_res.text
    assert lin_res.json()["record_count"] == vr1["sample_lineage_count"]
    bundle = joblib.load(j1["artifact_path"])
    assert "inference_pipeline" in bundle and bundle["inference_pipeline"] is not None

    # Identical dataset+split+params+seed hits cache
    ap2 = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply", json=spec_payload)
    assert ap2.status_code == 201
    assert ap2.json()["validation_report"]["cache_hit"] is True

    # Different random_seed misses cache & records distinct fingerprint
    spec_seed2 = {**spec_payload, "random_seed": 99}
    ap_seed = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply", json=spec_seed2)
    assert ap_seed.status_code == 201
    assert ap_seed.json()["validation_report"]["cache_hit"] is False
    assert ap_seed.json()["validation_report"]["cache_key_fingerprint"] != vr1["cache_key_fingerprint"]

    # Resource bounds prevent excessive augmentation / explosion cleanly (HTTP 422)
    bounded_bad = {
        "version": "v_too_big",
        "steps": [
            {"operation": "onehot_encode", "columns": ["cat"]},
            {"operation": "smote", "params": {"sampling_ratio": 1.0, "k_neighbors": 3}},
        ],
        "resource_limits": {"max_generated_samples": 2},
        "random_seed": 42,
    }
    ap_bad = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply", json=bounded_bad)
    assert ap_bad.status_code == 422
