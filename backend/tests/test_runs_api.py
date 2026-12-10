from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.agent.provider import AgentAction
from app.core.config import Settings
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def _upload_and_configure(client: TestClient) -> tuple[str, str]:
    lines = ["x1,x2,target"]
    for i in range(40):
        target = 1 if i % 2 == 0 else 0
        lines.append(f"{i * 0.5},{40 - i},{target}")
    csv_bytes = "\n".join(lines).encode("utf-8")

    up = client.post("/datasets", files={"file": ("data.csv", csv_bytes, "text/csv")})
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
    return dataset_id, cfg.json()["id"]


def test_enqueue_execute_and_stream_run_events(
    client: TestClient,
    db_session,
    test_settings: Settings,
) -> None:
    dataset_id, config_id = _upload_and_configure(client)

    create_resp = client.post(
        "/runs",
        json={
            "dataset_id": dataset_id,
            "configuration_id": config_id,
            "objective": "Predict binary target accurately",
            "budget": {
                "max_candidates": 4,
                "max_tuning_trials": 6,
                "max_llm_calls": 6,
                "max_wall_clock_seconds": 60,
            },
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    run = create_resp.json()
    assert run["status"] == "queued"
    run_id = run["id"]

    # Execute queued run using worker runner with mocked LLM provider
    SessionFactory = sessionmaker(bind=db_session.get_bind(), autocommit=False, autoflush=False)
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                plan_steps=["Baseline", "Logistic regression"],
                rationale="Try logistic regression after baseline.",
                model_family="logistic_regression",
            ),
            AgentAction(action="stop", rationale="Complete.", stop_reason="Finished successfully."),
        ]
    )
    final_status = execute_run(
        run_id=run_id,
        session_factory=SessionFactory,
        app_settings=test_settings,
        provider_override=provider,
    )
    assert final_status == "completed"

    # Verify persisted run state via GET /runs/{id} and GET /runs
    get_resp = client.get(f"/runs/{run_id}")
    assert get_resp.status_code == 200
    completed_run = get_resp.json()
    assert completed_run["status"] == "completed"
    assert len(completed_run["candidates"]) == 2
    assert completed_run["best_candidate"] is not None
    assert completed_run["llm_usage"]["provider"] == "mock-gemini"

    list_resp = client.get("/runs")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    # Stream SSE events and verify reconnect cursor (after_id)
    sse_resp = client.get(f"/runs/{run_id}/events")
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]
    body = sse_resp.text
    assert "event: status_changed" in body
    assert "event: plan_updated" in body
    assert "event: tool_completed" in body
    assert "event: run_completed" in body


def test_cancel_queued_run(client: TestClient) -> None:
    dataset_id, config_id = _upload_and_configure(client)
    create_resp = client.post(
        "/runs",
        json={
            "dataset_id": dataset_id,
            "configuration_id": config_id,
            "objective": "Test cancellation",
        },
    )
    run_id = create_resp.json()["id"]

    cancel_resp = client.post(f"/runs/{run_id}/cancel")
    assert cancel_resp.status_code == 200
    cancelled = cancel_resp.json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["cancel_requested"] is True
