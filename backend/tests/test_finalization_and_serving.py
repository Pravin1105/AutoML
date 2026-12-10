from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.agent.provider import AgentAction
from app.core.config import Settings
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def _setup_classification_run(client: TestClient) -> str:
    lines = ["x1,x2,cat,target"]
    for i in range(60):
        cat = "A" if i % 2 == 0 else "B"
        target = "yes" if (i > 30 or cat == "A") and i % 5 != 0 else "no"
        lines.append(f"{i * 0.3},{(60 - i) * 0.2},{cat},{target}")
    csv_bytes = "\n".join(lines).encode("utf-8")

    up = client.post("/datasets", files={"file": ("churn.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["id"]

    cfg = client.post(
        f"/datasets/{dataset_id}/configure",
        json={
            "target_column": "target",
            "task_type": "classification",
            "primary_metric": "f1",
            "test_size": 0.2,
            "val_size": 0.2,
            "random_seed": 42,
        },
    )
    assert cfg.status_code == 201
    config_id = cfg.json()["id"]

    run_resp = client.post(
        "/runs",
        json={
            "dataset_id": dataset_id,
            "configuration_id": config_id,
            "objective": "Predict churn",
        },
    )
    assert run_resp.status_code == 201
    return run_resp.json()["id"]


def test_finalization_shap_mlflow_approval_and_prediction(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    run_id = _setup_classification_run(client)

    # Cannot approve before finalization
    pre_approve = client.post(f"/runs/{run_id}/approve")
    assert pre_approve.status_code == 422

    # Execute run via worker with mocked LLM selecting random_forest
    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                plan_steps=["Train baseline", "Train random forest"],
                model_family="dummy_baseline",
            ),
            AgentAction(
                action="train_candidate",
                model_family="random_forest",
            ),
            AgentAction(action="stop", stop_reason="Best model ready."),
        ]
    )
    status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    assert status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    assert run_data["finalized_at"] is not None
    assert run_data["test_metrics"] is not None
    assert "f1" in run_data["test_metrics"]
    assert run_data["diagnostics"]["type"] == "confusion_matrix"
    assert run_data["explanations"]["available"] is True
    assert len(run_data["explanations"]["feature_importances"]) == 3
    assert run_data["mlflow_run_id"] is not None
    assert run_data["approved_model_id"] is None

    # Download report artifacts
    report_md = client.get(f"/runs/{run_id}/artifacts?kind=report_md")
    assert report_md.status_code == 200
    assert "AutoML Final Report" in report_md.text

    report_json = client.get(f"/runs/{run_id}/artifacts?kind=report_json")
    assert report_json.status_code == 200
    assert report_json.json()["run_id"] == run_id

    # Approve model
    approve_resp = client.post(f"/runs/{run_id}/approve")
    assert approve_resp.status_code == 200, approve_resp.text
    approved = approve_resp.json()
    model_id = approved["id"]
    assert len(approved["input_schema"]) == 3

    # List approved models
    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    assert len(models_resp.json()) == 1

    # Predict with valid payload
    pred_resp = client.post(
        f"/models/{model_id}/predict",
        json={"records": [{"x1": 10.0, "x2": 2.0, "cat": "A"}]},
    )
    assert pred_resp.status_code == 200, pred_resp.text
    pred_data = pred_resp.json()
    assert len(pred_data["predictions"]) == 1
    assert pred_data["predictions"][0] in ("yes", "no")
    assert len(pred_data["probabilities"]) == 1

    # Reject invalid input schema (missing feature)
    bad_pred = client.post(
        f"/models/{model_id}/predict",
        json={"records": [{"x1": 10.0}]},
    )
    assert bad_pred.status_code == 422

    # Reject invalid numeric type
    bad_type = client.post(
        f"/models/{model_id}/predict",
        json={"records": [{"x1": "not-a-number", "x2": 2.0, "cat": "A"}]},
    )
    assert bad_type.status_code == 422


def test_unapproved_model_prediction_rejected_and_integrity_checked(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    resp = client.post(
        "/models/nonexistent-model/predict",
        json={"records": [{"x1": 1.0}]},
    )
    assert resp.status_code == 404

    # Create, finalize, approve, then tamper with model artifact -> 500 integrity failure
    run_id = _setup_classification_run(client)
    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="logistic_regression"),
            AgentAction(action="stop", stop_reason="Done."),
        ]
    )
    execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    model_id = client.post(f"/runs/{run_id}/approve").json()["id"]

    model_path = test_settings.artifact_dir / "models" / run_id / "model.joblib"
    Path(model_path).write_bytes(b"tampered")

    tampered_resp = client.post(
        f"/models/{model_id}/predict",
        json={"records": [{"x1": 1.0, "x2": 2.0, "cat": "A"}]},
    )
    assert tampered_resp.status_code == 500
    assert "integrity" in tampered_resp.json()["detail"].lower()
