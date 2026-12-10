import io
import zipfile
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy.orm import sessionmaker

from app.agent.provider import AgentAction
from app.core.config import Settings
from app.ml.engine import train_candidate
from app.ml.image_dataset import (
    ImageFeatureConfig,
    encode_preprocessed_preview_data_url,
    extract_image_and_features,
    extract_image_features,
    extract_zip_image_dataset,
)
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import PreprocessingConfig
from app.worker.runner import execute_run
from sklearn.preprocessing import LabelEncoder
from tests.test_agent_graph import ScriptedLLMProvider


def _make_png_bytes(rgb: Tuple[int, int, int]) -> bytes:
    arr = np.full((24, 24, 3), rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_shape_png(shape: str, offset_x: int, offset_y: int, size: int) -> bytes:
    img = Image.new("RGB", (48, 48), (15, 15, 15))
    draw = ImageDraw.Draw(img)
    x0, y0 = 6 + offset_x, 6 + offset_y
    x1, y1 = x0 + size, y0 + size
    if shape == "circle":
        draw.ellipse((x0, y0, x1, y1), outline=(235, 235, 235), width=3)
    elif shape == "cross":
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        draw.line((x0, my, x1, my), fill=(235, 235, 235), width=3)
        draw.line((mx, y0, mx, y1), fill=(235, 235, 235), width=3)
    elif shape == "hbar":
        my = (y0 + y1) // 2
        draw.rectangle((x0, my - 3, x1, my + 3), fill=(235, 235, 235))
    else:  # vbar
        mx = (x0 + x1) // 2
        draw.rectangle((mx - 3, y0, mx + 3, y1), fill=(235, 235, 235))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_image_zip(cats: int = 8, dogs: int = 8, wrap_root: bool = True) -> bytes:
    buf = io.BytesIO()
    prefix = "animals/" if wrap_root else ""
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("__MACOSX/._ignore", b"junk")
        for i in range(cats):
            zf.writestr(f"{prefix}cats/cat_{i}.png", _make_png_bytes((220 - i * 3, 40, 40)))
        for i in range(dogs):
            zf.writestr(f"{prefix}dogs/dog_{i}.png", _make_png_bytes((30, 50, 220 - i * 3)))
    return buf.getvalue()


def test_default_upload_limit_is_1gb() -> None:
    s = Settings()
    assert s.max_upload_mb == 1024
    assert s.max_upload_bytes == 1024 * 1024 * 1024


def test_extract_image_features_configurable_hog_and_pixel_features() -> None:
    feats = extract_image_features(_make_png_bytes((200, 100, 50)))
    assert len(feats) == 398  # 14 stats + 256 grid + 128 HOG
    assert "r_mean" in feats and "grid_255" in feats and "hog_127" in feats
    assert feats["r_mean"] > feats["b_mean"]

    feats_no_hog = extract_image_features(
        _make_png_bytes((200, 100, 50)),
        config=ImageFeatureConfig(extract_hog=False),
    )
    assert len(feats_no_hog) == 270


def test_shifted_scaled_shapes_predictive_performance_with_crop_center_hog(tmp_path) -> None:
    buf = io.BytesIO()
    rng = np.random.RandomState(42)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cls in ("circle", "cross", "hbar", "vbar"):
            for i in range(16):
                ox = int(rng.randint(0, 14))
                oy = int(rng.randint(0, 14))
                sz = int(rng.randint(14, 24))
                zf.writestr(f"{cls}/{cls}_{i}.png", _make_shape_png(cls, ox, oy, sz))

    zip_path = tmp_path / "shapes.zip"
    csv_path = tmp_path / "shapes.csv"
    zip_path.write_bytes(buf.getvalue())
    df = extract_zip_image_dataset(zip_path, csv_path)
    t_idx, v_idx, _ = create_reproducible_splits(df, "label", "classification", "stratified", 0.2, 0.2, 42)
    feat_cols = [c for c in df.columns if c != "label"]
    le = LabelEncoder().fit(df.iloc[t_idx]["label"])
    y_tr = le.transform(df.iloc[t_idx]["label"])
    y_val = le.transform(df.iloc[v_idx]["label"])

    res = train_candidate(
        "svm_shapes",
        df.iloc[t_idx][feat_cols],
        y_tr,
        df.iloc[v_idx][feat_cols],
        y_val,
        "classification",
        "f1",
        "svm",
        params={"C": 5.0, "kernel": "rbf"},
        preprocessing=PreprocessingConfig(scaler="standard"),
        cv_folds=3,
        random_seed=42,
    )
    assert res.val_metrics["accuracy"] is not None
    assert float(res.val_metrics["accuracy"]) >= 0.85


def test_upload_zip_image_dataset_and_predict_image(client: TestClient, test_settings: Settings) -> None:
    test_settings.max_columns = 500
    zip_bytes = _build_image_zip(cats=8, dogs=8, wrap_root=True)
    resp = client.post(
        "/datasets",
        files={"file": ("animals.zip", zip_bytes, "application/zip")},
    )
    assert resp.status_code == 201, resp.text
    ds = resp.json()
    assert ds["num_rows"] == 16
    assert ds["num_columns"] == 399  # 398 features + label
    col_names = [c["name"] for c in ds["profile"]["columns"]]
    assert col_names[-1] == "label"
    assert "r_mean" in col_names and "grid_0" in col_names and "hog_0" in col_names

    cfg_resp = client.post(
        f"/datasets/{ds['id']}/configure",
        json={
            "target_column": "label",
            "task_type": "classification",
            "primary_metric": "f1",
            "split_strategy": "stratified",
            "test_size": 0.25,
            "val_size": 0.25,
            "random_seed": 42,
        },
    )
    assert cfg_resp.status_code == 201, cfg_resp.text


def test_reject_invalid_or_flat_zip(client: TestClient) -> None:
    bad_resp = client.post(
        "/datasets",
        files={"file": ("broken.zip", b"not a zip", "application/zip")},
    )
    assert bad_resp.status_code == 422

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(8):
            zf.writestr(f"img_{i}.png", _make_png_bytes((100, 100, 100)))
    flat_resp = client.post(
        "/datasets",
        files={"file": ("flat.zip", buf.getvalue(), "application/zip")},
    )
    assert flat_resp.status_code == 422

    small_zip = _build_image_zip(cats=3, dogs=5, wrap_root=False)
    small_resp = client.post(
        "/datasets",
        files={"file": ("small.zip", small_zip, "application/zip")},
    )
    assert small_resp.status_code == 422


def _make_dotted_light_canvas_shape(shape: str) -> bytes:
    """Create a dark-on-light canvas screenshot containing 2x2 grid dots every 20px and shifted shape."""
    w, h = 160, 160
    img = Image.new("RGB", (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    for y in range(10, h, 20):
        for x in range(10, w, 20):
            draw.rectangle((x, y, x + 1, y + 1), fill=(190, 190, 190))

    x0, y0, x1, y1 = 55, 45, 115, 105
    if shape == "circle":
        draw.ellipse((x0, y0, x1, y1), outline=(15, 15, 15), width=9)
    elif shape == "cross":
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        draw.line((x0, my, x1, my), fill=(15, 15, 15), width=9)
        draw.line((mx, y0, mx, y1), fill=(15, 15, 15), width=9)
    elif shape == "hbar":
        my = (y0 + y1) // 2
        draw.rectangle((x0, my - 9, x1, my + 9), fill=(15, 15, 15))
    else:
        mx = (x0 + x1) // 2
        draw.rectangle((mx - 9, y0, mx + 9, y1), fill=(15, 15, 15))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_polarity_canonicalization_and_grid_dot_exclusion() -> None:
    # Uniform bright solid patch without foreground dark strokes should NOT flip RGB polarity
    solid_light = _extract_solid = extract_image_features(_make_png_bytes((240, 200, 150)))
    assert _extract_solid["r_mean"] > _extract_solid["b_mean"]

    for shape in ("circle", "cross", "hbar", "vbar"):
        dark_bg_feats, dark_grid = extract_image_and_features(_make_shape_png(shape, 4, 6, 22))
        light_dotted_feats, light_grid = extract_image_and_features(_make_dotted_light_canvas_shape(shape))

        # Grid dots & white canvas polarity must be normalized to dark background (~0.0)
        assert float(light_grid[0, 0]) < 0.05
        assert float(light_grid[-1, -1]) < 0.05
        corr = float(np.corrcoef(dark_grid.ravel(), light_grid.ravel())[0, 1])
        assert corr > 0.85, f"Low polarity/grid-dot parity for {shape}: corr={corr}"
        assert len(dark_bg_feats) == len(light_dotted_feats) == 398


def test_end_to_end_image_prediction_parity(client: TestClient, db_session, test_settings: Settings) -> None:
    test_settings.max_columns = 500
    buf = io.BytesIO()
    rng = np.random.RandomState(123)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cls in ("circle", "hbar", "vbar"):
            for i in range(16):
                ox = int(rng.randint(0, 12))
                oy = int(rng.randint(0, 12))
                sz = int(rng.randint(16, 24))
                zf.writestr(f"{cls}/{cls}_{i}.png", _make_shape_png(cls, ox, oy, sz))

    upload_resp = client.post(
        "/datasets",
        files={"file": ("shapes_parity.zip", buf.getvalue(), "application/zip")},
    )
    assert upload_resp.status_code == 201, upload_resp.text
    ds = upload_resp.json()

    cfg_resp = client.post(
        f"/datasets/{ds['id']}/configure",
        json={
            "target_column": "label",
            "task_type": "classification",
            "primary_metric": "f1",
            "split_strategy": "stratified",
            "test_size": 0.2,
            "val_size": 0.25,
            "random_seed": 42,
        },
    )
    assert cfg_resp.status_code == 201, cfg_resp.text
    config_id = cfg_resp.json()["id"]

    run_resp = client.post(
        "/runs",
        json={"dataset_id": ds["id"], "configuration_id": config_id, "objective": "parity test"},
    )
    assert run_resp.status_code == 201, run_resp.text
    run_id = run_resp.json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", plan_steps=["Baseline", "SVM", "LogReg"], model_family="dummy_baseline"),
            AgentAction(
                action="train_candidate",
                model_family="svm",
                preprocessing=PreprocessingConfig(scaler="standard"),
                hyperparameters={"C": 5.0, "kernel": "rbf"},
            ),
            AgentAction(action="stop", stop_reason="Parity test ready."),
        ]
    )
    final_status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    assert final_status == "completed"

    approve_resp = client.post(f"/runs/{run_id}/approve")
    assert approve_resp.status_code == 200, approve_resp.text
    approved = approve_resp.json()
    model_id = approved["id"]
    expected_cols = [f["name"] for f in approved["input_schema"]]

    # Locate persisted model bundle via service path so we can assert direct == tabular API == image API
    from app.services.model_service import get_authorized_artifact_path

    artifact_path = get_authorized_artifact_path(run_id=run_id, kind="model_bundle", db=db_session)
    bundle = joblib.load(artifact_path)
    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]

    img_cfg = ImageFeatureConfig.from_app_settings(test_settings)
    for cls in ("circle", "hbar", "vbar"):
        for sample_bytes in (_make_shape_png(cls, 5, 5, 20), _make_dotted_light_canvas_shape(cls)):
            feats, grid_gray = extract_image_and_features(sample_bytes, config=img_cfg)
            df_direct = pd.DataFrame([{col: feats[col] for col in expected_cols}], columns=expected_cols)
            direct_pred = str(label_encoder.inverse_transform(pipeline.predict(df_direct))[0])

            tabular_resp = client.post(f"/models/{model_id}/predict", json={"records": [feats]})
            assert tabular_resp.status_code == 200, tabular_resp.text
            tab_json = tabular_resp.json()

            image_resp = client.post(
                f"/models/{model_id}/predict-image",
                files={"file": (f"{cls}.png", sample_bytes, "image/png")},
            )
            assert image_resp.status_code == 200, image_resp.text
            img_json = image_resp.json()

            assert img_json["predictions"][0] == direct_pred == tab_json["predictions"][0] == cls
            assert img_json["preprocessed_image_data_url"] == encode_preprocessed_preview_data_url(grid_gray)
            if tab_json.get("probabilities") is not None:
                assert img_json["probabilities"] == tab_json["probabilities"]
            if tab_json.get("decision_scores") is not None:
                assert img_json["decision_scores"] == tab_json["decision_scores"]
