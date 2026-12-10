from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction
from app.agent.tools import ToolRegistry
from app.ml.engine import train_candidate
from app.ml.preprocessing import (
    CollinearityFilter,
    FrequencyEncoder,
    NearZeroVarianceFilter,
    RareCategoryGrouper,
    RowSummaryTransformer,
    build_preprocessor,
)
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import PreprocessingConfig, raw_representation_config
from app.schemas.run import RunBudget
from tests.test_agent_graph import ScriptedLLMProvider


def test_fold_local_nzv_collinearity_frequency_rare_and_row_stats_joblib(tmp_path: Path) -> None:
    rng = np.random.RandomState(7)
    n = 120
    x_main = rng.normal(0.0, 1.0, size=n)
    x_dup = x_main * 1.5 + rng.normal(0.0, 0.005, size=n)
    x_other = rng.normal(0.0, 1.0, size=n)
    x_nzv = np.array([5.0] * (n - 1) + [99.0])
    cats = [f"rare_{i}" if i < 20 else f"common_{i % 3}" for i in range(n)]
    y = ((x_main + 0.5 * x_other + np.where(pd.Series(cats).str.startswith("common_0"), 0.8, -0.4)) > 0).astype(int)

    df = pd.DataFrame(
        {
            "x_main": x_main,
            "x_dup": x_dup,
            "x_other": x_other,
            "x_nzv": x_nzv,
            "cat_col": cats,
            "target": y,
        }
    )
    feats = ["x_main", "x_dup", "x_other", "x_nzv", "cat_col"]
    train_idx, val_idx, _ = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    X_train, y_train = df.iloc[train_idx][feats], df.iloc[train_idx]["target"].to_numpy()
    X_val = df.iloc[val_idx][feats]

    # Unseen category in validation must encode cleanly to 0.0 / __RARE__ without error
    X_val_unseen = X_val.copy()
    X_val_unseen.iloc[0, X_val_unseen.columns.get_loc("cat_col")] = "BRAND_NEW_TEST_ONLY_CAT"

    cfg = PreprocessingConfig(
        drop_constant_nzv=True,
        collinearity_threshold=0.95,
        categorical_encode="frequency",
        rare_category_min_freq=0.05,
        feature_interactions="row_stats",
        scale_numeric=True,
        scaler="robust",
    )
    prep = build_preprocessor(X_train, cfg, task_type="classification", random_seed=42)
    Z_train = prep.fit_transform(X_train, y_train)
    Z_val = prep.transform(X_val_unseen)
    assert Z_train.shape[1] == Z_val.shape[1]
    assert np.all(np.isfinite(Z_val))

    # Numeric branch should have dropped x_nzv and x_dup (keeping x_main, x_other -> < 3 cols so row_stats disables cleanly;
    # or check >=3 non-collinear cols separately)
    bundle_path = tmp_path / "prep.joblib"
    joblib.dump(prep, bundle_path)
    loaded = joblib.load(bundle_path)
    Z_val_loaded = loaded.transform(X_val_unseen)
    assert np.allclose(Z_val, Z_val_loaded)


def test_row_stats_rare_grouper_frequency_and_collinearity_transformers_isolated() -> None:
    nzv = NearZeroVarianceFilter().fit(np.array([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0], [1.0, 8.0]]))
    out_nzv = nzv.transform(np.array([[99.0, 10.0]]))
    assert out_nzv.shape == (1, 1)
    assert out_nzv[0, 0] == 10.0

    X_col = np.column_stack([np.linspace(0, 10, 40), np.linspace(0, 20, 40), np.sin(np.arange(40))])
    cf = CollinearityFilter(threshold=0.95).fit(X_col)
    # Must drop the second linearly redundant column while retaining 2 independent signals
    assert cf.transform(X_col).shape == (40, 2)

    rg = RareCategoryGrouper(min_freq=0.2).fit(np.array([["a"], ["a"], ["a"], ["a"], ["rare_only_one"]]))
    transformed_cats = rg.transform(np.array([["a"], ["unseen_test"]]))
    assert transformed_cats.ravel().tolist() == ["a", "__RARE__"]

    fe = FrequencyEncoder().fit(np.array([["common"], ["common"], ["common"], ["other"]]))
    encoded = fe.transform(np.array([["common"], ["unseen_val"]]))
    assert encoded.ravel().tolist() == [0.75, 0.0]

    rs = RowSummaryTransformer().fit(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    out_rs = rs.transform(np.array([[1.0, 2.0, 6.0]]))
    assert out_rs.shape == (1, 7)
    assert list(rs.get_feature_names_out(["a", "b", "c"])) == ["a", "b", "c", "row_mean", "row_std", "row_min", "row_max"]


def test_high_cardinality_frequency_encoding_and_raw_baseline_lock() -> None:
    rng = np.random.RandomState(23)
    n = 200
    # Target correlates strongly with frequent categories + numeric sum while noisy rare tail exists
    cats = ["tier_top" if i % 4 == 0 else ("tier_mid" if i % 4 in (1, 2) else f"rare_{i}") for i in range(n)]
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = x1 + rng.normal(0.0, 0.5, size=n)
    x3 = rng.normal(0.0, 1.0, size=n)
    y = np.array([1 if (c == "tier_top" or (c == "tier_mid" and x1[idx] > 0)) else 0 for idx, c in enumerate(cats)])
    df = pd.DataFrame({"cat": cats, "x1": x1, "x2": x2, "x3": x3, "target": y})
    train_idx, val_idx, _ = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    feats = ["cat", "x1", "x2", "x3"]
    X_train, y_train = df.iloc[train_idx][feats], df.iloc[train_idx]["target"].to_numpy()
    X_val, y_val = df.iloc[val_idx][feats], df.iloc[val_idx]["target"].to_numpy()

    res_freq = train_candidate(
        candidate_id="cand_freq_rowstats",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type="classification",
        primary_metric="f1",
        model_family="logistic_regression",
        params={},
        preprocessing=PreprocessingConfig(
            categorical_encode="frequency",
            rare_category_min_freq=0.05,
            feature_interactions="row_stats",
            drop_constant_nzv=True,
        ),
        cv_folds=3,
        random_seed=42,
    )
    assert res_freq.primary_val_score >= 0.70

    # Verify raw_representation_config + graph raw_baseline lock via enable_pilot=True
    tools = ToolRegistry(X_train, y_train, X_val, y_val, "classification", "f1", cv_folds=3, random_seed=42)
    provider = ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Raw baseline verified.")])
    graph = build_automl_graph(provider, tools, lambda *_a: None, lambda: False)
    state = create_initial_agent_state(
        run_id="run-p2",
        objective="Lock raw baseline before engineering",
        task_type="classification",
        primary_metric="f1",
        num_rows=len(df),
        num_features=len(feats),
        numeric_feature_count=3,
        categorical_feature_count=1,
        budget=RunBudget(max_candidates=6, max_tuning_trials=10, max_llm_calls=4, max_wall_clock_seconds=60),
        enable_pilot=True,
    )
    final = graph.invoke(state)
    raw_base = final.get("raw_baseline_candidate")
    assert raw_base is not None
    assert raw_base["model_family"] == "decision_tree"
    assert raw_base["preprocessing"] == raw_representation_config().model_dump()
    assert provider.calls[0]["raw_baseline"]["preprocessing"] == raw_representation_config().model_dump()


def test_cleaners_preconditions_outliers_and_target_protection() -> None:
    import pytest
    from app.ml.cleaners import (
        CategoricalStandardizer,
        ConstantAndEmptyFeatureRemover,
        InvalidValueCleaner,
        OutlierHandler,
        PreprocessingValidationError,
        StrictNumericTransformer,
        TypeCorrectionTransformer,
        ValidatedNumericImputer,
        ValidatedOrdinalEncoder,
        assert_no_missing_target,
        deduplicate_training_partition,
    )

    # 1. Never impute missing target labels
    with pytest.raises(PreprocessingValidationError, match="never be imputed"):
        assert_no_missing_target(pd.Series([0, 1, np.nan, 0]))

    # 2. Invalid values, type correction, categorical standardization, constant/empty drop
    df_dirty = pd.DataFrame(
        {
            "num_dirty": ["1.0", "2.0", "?", "N/A", "5.0", "10.0"],
            "bool_col": ["True", "false", "1", "0", "yes", "no"],
            "cat_messy": ["  Hello   World ", "hello world", "N/A", "Rare_1", "  FOO ", "foo"],
            "const_col": [7.0] * 6,
            "empty_col": [np.nan] * 6,
        }
    )
    df_cleaned = InvalidValueCleaner().fit_transform(df_dirty)
    assert df_cleaned["num_dirty"].isna().sum() == 2
    assert df_cleaned["cat_messy"].isna().sum() == 1

    df_typed = TypeCorrectionTransformer().fit_transform(df_cleaned)
    assert np.allclose(df_typed["bool_col"].to_numpy(), [1.0, 0.0, 1.0, 0.0, 1.0, 0.0])

    df_cat = CategoricalStandardizer(case="lower").fit_transform(df_typed[["cat_messy"]])
    assert df_cat["cat_messy"].dropna().tolist() == ["hello world", "hello world", "rare_1", "foo", "foo"]

    df_nonempty = ConstantAndEmptyFeatureRemover().fit_transform(df_typed)
    assert "const_col" not in df_nonempty.columns
    assert "empty_col" not in df_nonempty.columns

    # 3. Mean, median, mode, constant, KNN imputation
    X_imp_tr = pd.DataFrame({"a": [1.0, 2.0, np.nan, 10.0, 11.0, 12.0], "b": [1.0, 2.0, 3.0, 10.0, 11.0, np.nan]})
    for strat in ("mean", "median", "mode", "constant", "knn"):
        imp = ValidatedNumericImputer(strategy=strat, n_neighbors=2, add_indicator=True).fit(X_imp_tr)
        out = imp.transform(pd.DataFrame({"a": [np.nan], "b": [2.0]}))
        assert not out.isna().any().any()
        assert "a_missing" in out.columns

    # 4. Outlier detection (IQR, Z-score, Isolation Forest) & compatibility guard
    X_out = pd.DataFrame({"x": [10.0, 11.0, 9.5, 10.5, 10.2, 9.8, 10.1, 100.0]})
    z_clip = OutlierHandler(method="zscore", mode="clip", threshold=2.0).fit_transform(X_out)
    assert float(z_clip["x"].max()) < 100.0
    iso_flag = OutlierHandler(method="isolation_forest", mode="flag", contamination=0.15, random_state=42).fit_transform(X_out)
    assert "isolation_forest_outlier" in iso_flag.columns
    with pytest.raises(PreprocessingValidationError, match="only supports mode='flag'"):
        OutlierHandler(method="isolation_forest", mode="clip").fit(X_out)

    # 5. Numerical transform preconditions (log, box_cox, log1p, yeo_johnson, quantile, maxabs)
    with pytest.raises(PreprocessingValidationError, match="strictly positive"):
        StrictNumericTransformer(method="log").fit(pd.DataFrame({"x": [0.0, 1.0, 2.0]}))
    with pytest.raises(PreprocessingValidationError, match="strictly positive"):
        StrictNumericTransformer(method="box_cox").fit(pd.DataFrame({"x": [-1.0, 2.0, 3.0]}))
    with pytest.raises(PreprocessingValidationError, match="non-negative"):
        StrictNumericTransformer(method="log1p").fit(pd.DataFrame({"x": [-2.0, 1.0, 3.0]}))

    X_pos = pd.DataFrame({"x": np.linspace(1.0, 50.0, 25)})
    for m in ("identity", "standard", "minmax", "robust", "maxabs", "log", "log1p", "log1p_abs", "box_cox", "yeo_johnson", "quantile_normal", "quantile_uniform"):
        tr = StrictNumericTransformer(method=m, random_state=42).fit(X_pos)
        res = tr.transform(X_pos)
        assert res.shape == (25, 1)
        assert np.all(np.isfinite(res.to_numpy()))

    # 6. Ordinal encoding requires explicit ordering evidence or justification
    with pytest.raises(PreprocessingValidationError, match="ordered_categories"):
        ValidatedOrdinalEncoder(allow_arbitrary_order=False).fit(pd.DataFrame({"grade": ["low", "high"]}))
    enc_ord = ValidatedOrdinalEncoder(ordered_categories={"grade": ["low", "mid", "high"]}).fit(
        pd.DataFrame({"grade": ["high", "low", "mid"]})
    )
    assert enc_ord.transform(pd.DataFrame({"grade": ["low", "high", "unseen"]}))["grade"].tolist() == [0.0, 2.0, -1.0]

    # 7. Training deduplication requires justification and checks contradictory groups
    X_dup = pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": ["x", "x", "y"]})
    y_dup = np.array([0, 0, 1])
    with pytest.raises(PreprocessingValidationError, match="justification"):
        deduplicate_training_partition(X_dup, y_dup, justification="")
    Xc, yc, aud = deduplicate_training_partition(X_dup, y_dup, justification="Drop identical repeat rows cleanly.")
    assert len(Xc) == 2 and len(yc) == 2 and aud["rows_dropped"] == 1


def test_feature_specific_transforms_capability_registry_and_composable_pipeline(tmp_path: Path) -> None:
    import pytest
    from app.ml.capability_registry import default_capability_registry
    from app.ml.cleaners import PreprocessingValidationError
    from app.ml.diagnostics import build_structured_data_diagnosis
    from app.ml.pipeline_builder import ComposablePreprocessingPipeline
    from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec

    rng = np.random.RandomState(42)
    n = 48
    df = pd.DataFrame(
        {
            "skew_pos": np.exp(rng.normal(0.0, 1.0, size=n)) + 1.0,
            "signed_num": rng.normal(0.0, 5.0, size=n),
            "grade": ["low", "mid", "high"] * (n // 3),
            "city": ["NYC", "LA", "CHI", "BOS"] * (n // 4),
            "target": [i % 2 for i in range(n)],
        }
    )
    # Inject some missing & inf values cleanly
    df.loc[0, "skew_pos"] = np.inf
    df.loc[1, "signed_num"] = np.nan
    tr_idx, va_idx, te_idx = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    feats = ["skew_pos", "signed_num", "grade", "city"]

    # Build feature-specific PreprocessingConfig via build_preprocessor
    cfg_fs = PreprocessingConfig(
        feature_transforms={
            "skew_pos": {"numeric_transform": "box_cox", "scaler": "minmax"},
            "signed_num": {"numeric_transform": "yeo_johnson", "scaler": "robust"},
            "city": {"categorical_encode": "frequency"},
        }
    )
    prep_fs = build_preprocessor(df.iloc[tr_idx][feats], cfg_fs, task_type="classification", random_seed=42)
    Z_tr = prep_fs.fit_transform(df.iloc[tr_idx][feats], df.iloc[tr_idx]["target"].to_numpy())
    Z_va = prep_fs.transform(df.iloc[va_idx][feats])
    assert Z_tr.shape[1] == Z_va.shape[1] and np.all(np.isfinite(Z_va))

    # Connect Phase 1 structured diagnosis to Registry cleanly
    diag = build_structured_data_diagnosis(df, tr_idx, "target", feats, "classification", random_seed=42)
    recs = default_capability_registry.recommend_for_diagnosis(diag, modality="tabular")
    assert any(r["issue"] in ("missing_values", "invalid_values", "skew_and_outliers") for r in recs)

    # Reject invalid combinations deterministically: missing_indicator after median_impute
    bad_spec_order = PreprocessingPipelineSpec(
        version="v_bad1",
        steps=[
            PipelineStepSpec(operation="invalid_value_clean"),
            PipelineStepSpec(operation="median_impute"),
            PipelineStepSpec(operation="missing_indicator"),
        ],
    )
    with pytest.raises(PreprocessingValidationError, match="BEFORE imputation"):
        ComposablePreprocessingPipeline(bad_spec_order).validate_compatibility(df.iloc[tr_idx][feats])

    # Reject destructive step without justification
    bad_spec_justify = PreprocessingPipelineSpec(
        version="v_bad2",
        steps=[PipelineStepSpec(operation="outlier_clip_winsorize", columns=["signed_num"])],
    )
    with pytest.raises(PreprocessingValidationError, match="justification"):
        ComposablePreprocessingPipeline(bad_spec_justify).validate_compatibility(df.iloc[tr_idx][feats])

    # Reject multiple scalers stacked on identical columns
    bad_spec_double_scale = PreprocessingPipelineSpec(
        version="v_bad3",
        steps=[
            PipelineStepSpec(operation="invalid_value_clean"),
            PipelineStepSpec(operation="median_impute"),
            PipelineStepSpec(operation="standard_scale", columns=["signed_num"]),
            PipelineStepSpec(operation="minmax_scale", columns=["signed_num"]),
        ],
    )
    with pytest.raises(PreprocessingValidationError, match="multiple scalers"):
        ComposablePreprocessingPipeline(bad_spec_double_scale).validate_compatibility(df.iloc[tr_idx][feats])

    # Valid feature-specific composable pipeline preserving feature order + telemetry + joblib roundtrip
    good_spec = PreprocessingPipelineSpec(
        version="v_good",
        steps=[
            PipelineStepSpec(operation="invalid_value_clean"),
            PipelineStepSpec(operation="missing_indicator", columns=["skew_pos", "signed_num"]),
            PipelineStepSpec(operation="median_impute", columns=["skew_pos", "signed_num"]),
            PipelineStepSpec(operation="box_cox_transform", columns=["skew_pos"]),
            PipelineStepSpec(operation="yeo_johnson_transform", columns=["signed_num"]),
            PipelineStepSpec(operation="standard_scale", columns=["skew_pos", "signed_num"]),
            PipelineStepSpec(
                operation="ordinal_encode",
                columns=["grade"],
                params={"ordered_categories": {"grade": ["low", "mid", "high"]}},
            ),
            PipelineStepSpec(operation="frequency_encode", columns=["city"]),
        ],
        random_seed=42,
    )
    builder = ComposablePreprocessingPipeline(good_spec)
    X_tr_df = df.iloc[tr_idx][feats].copy()
    raw_before_sha = df.iloc[tr_idx][feats].to_csv(index=False)
    Xt_tr, _, report = builder.fit_transform_validated(X_tr_df, df.iloc[tr_idx]["target"].to_numpy())
    # Original input frame untouched & strict training-only telemetry verified
    assert df.iloc[tr_idx][feats].to_csv(index=False) == raw_before_sha
    assert report.analysis_scope == "training_split_only"
    assert report.predictive_utility_evaluated is False
    assert report.total_missing_before == 1 and report.total_missing_after == 0
    assert report.total_invalid_before == 1 and report.total_invalid_after == 0
    assert len(report.steps) == 8
    # Preserves relative column ordering: skew_pos, signed_num, grade, city_freq, indicators
    assert list(Xt_tr.columns[:4]) == ["skew_pos", "signed_num", "grade", "city_freq"]

    # Mutate held-out test rows in full DataFrame and confirm train fit is bit-for-bit invariant
    df_mut = df.copy()
    df_mut.iloc[te_idx, df_mut.columns.get_loc("skew_pos")] = 99999.0
    builder_mut = ComposablePreprocessingPipeline(good_spec)
    Xt_tr_mut, _, report_mut = builder_mut.fit_transform_validated(
        df_mut.iloc[tr_idx][feats].copy(),
        df_mut.iloc[tr_idx]["target"].to_numpy(),
    )
    assert np.allclose(Xt_tr.to_numpy(dtype=float), Xt_tr_mut.to_numpy(dtype=float))
    assert report_mut.total_missing_after == report.total_missing_after == 0

    # Joblib serialization reproduces identical unseen validation/test outputs
    saved = tmp_path / "composable.joblib"
    joblib.dump(builder, saved)
    reloaded = joblib.load(saved)
    X_val_unseen = df.iloc[va_idx][feats].copy()
    X_val_unseen.iloc[0, X_val_unseen.columns.get_loc("city")] = "UNSEEN_CITY"
    out_orig = builder.transform(X_val_unseen)
    out_loaded = reloaded.transform(X_val_unseen)
    assert list(out_orig.columns) == list(out_loaded.columns) == list(Xt_tr.columns)
    assert np.allclose(out_orig.to_numpy(dtype=float), out_loaded.to_numpy(dtype=float))

    # Rollback on runtime failure recovers safely to last valid checkpoint
    df_neg = df.copy()
    df_neg.loc[df.index[tr_idx[0]], "signed_num"] = -99.0
    rollback_spec = PreprocessingPipelineSpec(
        version="v_rb",
        steps=[
            PipelineStepSpec(operation="invalid_value_clean"),
            PipelineStepSpec(operation="median_impute", columns=["skew_pos", "signed_num"]),
            PipelineStepSpec(operation="box_cox_transform", columns=["signed_num"]),
        ],
    )
    rb_builder = ComposablePreprocessingPipeline(rollback_spec)
    _, _, rb_report = rb_builder.fit_transform_validated(df_neg.iloc[tr_idx][feats], rollback_on_error=True)
    assert rb_report.rolled_back is True
    assert "strictly positive" in (rb_report.rollback_reason or "")
    assert len(rb_report.steps) == 2


def test_generic_image_preprocessing_and_phase2_api_caching_rollback(client) -> None:
    import io
    from PIL import Image, ImageDraw
    from app.ml.image_dataset import ImageFeatureConfig, apply_image_preprocessing
    from app.ml.modalities import default_modality_registry
    from app.schemas.preprocessing import ImagePreprocessingSpec

    # 1. Generic image operations + unified serving parity
    img = Image.new("RGB", (64, 32), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 6, 48, 24), fill=(50, 70, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    spec_img = ImagePreprocessingSpec(
        color_mode="grayscale",
        normalize_intensity=True,
        preserve_aspect_ratio=True,
        grid_size=16,
        separate_foreground_background=True,
        foreground_crop=True,
        center_on_canvas=True,
        padding_ratio=0.12,
        contrast_enhancement="autocontrast",
        noise_reduction="median_filter",
    )
    img_cfg = ImageFeatureConfig.from_image_spec(spec_img)
    png_out, grid_out, tel = apply_image_preprocessing(img_bytes, img_cfg)
    assert len(png_out) > 20
    assert grid_out.shape == (16, 16)
    assert 0.0 <= float(grid_out.min()) and float(grid_out.max()) <= 1.0
    assert tel["feature_count"] > 256

    # ModalityAdapter inference extraction reproduces exact same preprocessed intensity stats
    feats_serving, prev_url = default_modality_registry.get("image_archive").extract_inference_record(
        img_bytes,
        modality_config=img_cfg.model_dump(),
    )
    assert prev_url and prev_url.startswith("data:image/png;base64,")
    assert np.isclose(feats_serving["grid_0"], float(round(float(grid_out.ravel()[0]), 6)))

    # 2. Versioned API: capabilities -> apply -> cached hit -> list versions -> rollback
    rng = np.random.RandomState(5)
    n = 40
    df = pd.DataFrame(
        {
            "x1": [float("inf") if i == 0 else float(v) for i, v in enumerate(rng.normal(10.0, 2.0, size=n))],
            "x2": [np.nan if i in (2, 4) else float(v) for i, v in enumerate(rng.normal(0.0, 1.0, size=n))],
            "cat": ["a", "b", "c", "rare_one" if n == 0 else "a"] * 10,
            "target": [i % 2 for i in range(n)],
        }
    )
    up = client.post("/datasets", files={"file": ("p2.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")})
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    cfg_resp = client.post(
        f"/datasets/{ds_id}/configure",
        json={
            "target_column": "target",
            "task_type": "classification",
            "primary_metric": "f1",
            "split_strategy": "stratified",
            "test_size": 0.2,
            "val_size": 0.2,
            "random_seed": 42,
        },
    )
    assert cfg_resp.status_code == 201, cfg_resp.text
    cfg_id = cfg_resp.json()["id"]

    caps_resp = client.get(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/capabilities")
    assert caps_resp.status_code == 200, caps_resp.text
    caps_json = caps_resp.json()
    cap_names = {c["name"] for c in caps_json["capabilities"]}
    assert {"knn_impute", "box_cox_transform", "maxabs_scale", "rare_category_group"}.issubset(cap_names)
    assert "image_contrast_enhance" not in cap_names
    from app.ml.capability_registry import default_capability_registry

    img_cap_names = {c.name for c in default_capability_registry.list_capabilities(modality="image_archive")}
    assert {"image_color_convert", "image_contrast_enhance", "image_noise_reduce", "image_center_pad"}.issubset(img_cap_names)

    # Incompatible spec rejected with 422
    bad_apply = client.post(
        f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply",
        json={"version": "v_invalid", "steps": [{"operation": "outlier_clip_winsorize", "columns": ["x1"]}]},
    )
    assert bad_apply.status_code == 422

    # Valid spec executes cleanly & caches on repeat call
    spec_payload = {
        "version": "v1",
        "steps": [
            {"operation": "invalid_value_clean"},
            {"operation": "missing_indicator", "columns": ["x2"]},
            {"operation": "median_impute", "columns": ["x1", "x2"]},
            {"operation": "standard_scale", "columns": ["x1", "x2"]},
            {"operation": "onehot_encode", "columns": ["cat"]},
        ],
        "random_seed": 42,
    }
    first_apply = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply", json=spec_payload)
    assert first_apply.status_code == 201, first_apply.text
    first_json = first_apply.json()
    assert first_json["validation_report"]["cache_hit"] is False
    assert first_json["validation_report"]["total_missing_after"] == 0
    assert first_json["validation_report"]["total_invalid_after"] == 0

    second_apply = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/apply", json=spec_payload)
    assert second_apply.status_code == 201
    assert second_apply.json()["validation_report"]["cache_hit"] is True

    versions_resp = client.get(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/versions")
    assert versions_resp.status_code == 200
    versions_list = versions_resp.json()
    assert any(v["is_baseline"] and v["version_id"] == "v0_baseline" for v in versions_list)
    assert any(v["is_active"] and v["version_id"] == first_json["version_id"] for v in versions_list)

    rb_resp = client.post(f"/datasets/{ds_id}/configurations/{cfg_id}/preprocessing/rollback")
    assert rb_resp.status_code == 200
    assert rb_resp.json()["version_id"] == "v0_baseline"
    assert rb_resp.json()["validation_report"]["rolled_back"] is True
