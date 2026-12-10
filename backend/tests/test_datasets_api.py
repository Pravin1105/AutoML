from fastapi.testclient import TestClient


def _make_classification_csv() -> bytes:
    lines = ["id,num_feature,cat_feature,target"]
    for i in range(40):
        target = 1 if i % 2 == 0 else 0
        cat = "A" if i % 3 == 0 else "B"
        lines.append(f"row_{i},{i * 1.5},{cat},{target}")
    return "\n".join(lines).encode("utf-8")


def _make_regression_csv() -> bytes:
    lines = ["x1,x2,y"]
    for i in range(40):
        lines.append(f"{i},{i * 0.5},{i * 3.0 + 1.0}")
    return "\n".join(lines).encode("utf-8")


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_upload_profile_and_configure_classification(client: TestClient) -> None:
    upload_resp = client.post(
        "/datasets",
        files={"file": ("churn.csv", _make_classification_csv(), "text/csv")},
    )
    assert upload_resp.status_code == 201, upload_resp.text
    dataset = upload_resp.json()
    assert dataset["name"] == "churn.csv"
    assert dataset["num_rows"] == 40
    assert dataset["num_columns"] == 4
    assert len(dataset["profile"]["columns"]) == 4

    list_resp = client.get("/datasets")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    get_resp = client.get(f"/datasets/{dataset['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == dataset["id"]

    cfg_resp = client.post(
        f"/datasets/{dataset['id']}/configure",
        json={
            "target_column": "target",
            "task_type": "classification",
            "primary_metric": "f1",
            "excluded_columns": ["id"],
            "test_size": 0.2,
            "val_size": 0.2,
            "random_seed": 42,
        },
    )
    assert cfg_resp.status_code == 201, cfg_resp.text
    cfg = cfg_resp.json()
    assert cfg["split_strategy"] == "stratified"
    assert cfg["feature_columns"] == ["num_feature", "cat_feature"]
    assert cfg["train_rows"] + cfg["val_rows"] + cfg["test_rows"] == 40
    assert cfg["test_rows"] == 8
    assert cfg["val_rows"] == 8
    assert cfg["train_rows"] == 24

    get_cfg_resp = client.get(f"/datasets/{dataset['id']}/configurations/{cfg['id']}")
    assert get_cfg_resp.status_code == 200
    assert get_cfg_resp.json()["id"] == cfg["id"]


def test_upload_and_configure_regression_with_leakage_warning(client: TestClient) -> None:
    upload_resp = client.post(
        "/datasets",
        files={"file": ("prices.csv", _make_regression_csv(), "text/csv")},
    )
    assert upload_resp.status_code == 201
    dataset_id = upload_resp.json()["id"]

    cfg_resp = client.post(
        f"/datasets/{dataset_id}/configure",
        json={
            "target_column": "y",
            "task_type": "regression",
            "primary_metric": "rmse",
            "excluded_columns": [],
        },
    )
    assert cfg_resp.status_code == 201, cfg_resp.text
    cfg = cfg_resp.json()
    assert cfg["split_strategy"] == "random"
    warning_codes = {w["code"] for w in cfg["warnings"]}
    assert "suspected_leakage_correlation" in warning_codes


def test_reject_non_csv_upload(client: TestClient) -> None:
    resp = client.post(
        "/datasets",
        files={"file": ("data.txt", b"a,b\n1,2\n", "text/plain")},
    )
    assert resp.status_code == 422


def test_reject_incompatible_task_and_metric(client: TestClient) -> None:
    upload_resp = client.post(
        "/datasets",
        files={"file": ("prices.csv", _make_regression_csv(), "text/csv")},
    )
    dataset_id = upload_resp.json()["id"]

    cfg_resp = client.post(
        f"/datasets/{dataset_id}/configure",
        json={
            "target_column": "y",
            "task_type": "regression",
            "primary_metric": "f1",
        },
    )
    assert cfg_resp.status_code == 422


def test_dataset_not_found_returns_404(client: TestClient) -> None:
    resp = client.get("/datasets/nonexistent-id")
    assert resp.status_code == 404
