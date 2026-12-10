from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.agent.provider import AgentAction
from app.core.config import Settings
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def test_e2e_regression_workflow_from_upload_to_prediction(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    lines = ["f1,f2,cat,target"]
    for i in range(60):
        cat = "X" if i % 2 == 0 else "Y"
        y = 2.5 * (i * 0.1) - 1.2 * ((60 - i) * 0.1) + (3.0 if cat == "X" else 0.0)
        lines.append(f"{i * 0.1:.3f},{(60 - i) * 0.1:.3f},{cat},{y:.3f}")
    csv_bytes = "\n".join(lines).encode("utf-8")

    up = client.post("/datasets", files={"file": ("housing.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["id"]

    cfg = client.post(
        f"/datasets/{dataset_id}/configure",
        json={
            "target_column": "target",
            "task_type": "regression",
            "primary_metric": "rmse",
            "test_size": 0.2,
            "val_size": 0.2,
            "random_seed": 42,
        },
    )
    assert cfg.status_code == 201
    config_id = cfg.json()["id"]
    assert cfg.json()["split_strategy"] == "random"

    run_resp = client.post(
        "/runs",
        json={
            "dataset_id": dataset_id,
            "configuration_id": config_id,
            "objective": "Minimize RMSE on regression target",
        },
    )
    assert run_resp.status_code == 201
    run_id = run_resp.json()["id"]

    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", plan_steps=["Baseline", "Ridge", "XGBoost"], model_family="dummy_baseline"),
            AgentAction(action="train_candidate", model_family="ridge"),
            AgentAction(action="tune_candidate", model_family="xgboost", n_trials=3),
            AgentAction(action="stop", stop_reason="Regression tuning complete."),
        ]
    )
    final_status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    assert final_status == "completed"

    run_data = client.get(f"/runs/{run_id}").json()
    assert run_data["finalized_at"] is not None
    assert run_data["diagnostics"]["type"] == "residual_plot"
    assert run_data["explanations"]["available"] is True
    assert "rmse" in run_data["test_metrics"]

    approved = client.post(f"/runs/{run_id}/approve").json()
    pred = client.post(
        f"/models/{approved['id']}/predict",
        json={"records": [{"f1": 1.5, "f2": 2.0, "cat": "X"}]},
    )
    assert pred.status_code == 200
    assert isinstance(pred.json()["predictions"][0], float)
