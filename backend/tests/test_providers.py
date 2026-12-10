import json
import socket
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pandas as pd
import pytest

from sqlalchemy.orm import sessionmaker

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import (
    AgentAction,
    AnthropicProvider,
    GroqProvider,
    LLMProvider,
    LLMProviderError,
    OpenAIProvider,
    _execute_with_backoff,
    create_llm_provider,
    get_provider_statuses,
    save_llm_key,
)
from app.agent.tools import ToolRegistry
from app.core.config import Settings
from app.core.logging import sanitize_text
from app.db.models import Run, RunEvent
from app.ml.splitter import create_reproducible_splits
from app.schemas.run import RunBudget
from app.worker.runner import execute_run
from tests.test_agent_graph import ScriptedLLMProvider


def _mock_httpx_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_openai_and_groq_providers_parse_structured_action() -> None:
    action_json = json.dumps(
        {
            "action": "train_candidate",
            "plan_steps": ["Train logistic regression"],
            "rationale": "Strong linear baseline",
            "model_family": "logistic_regression",
        }
    )
    mock_resp = _mock_httpx_response(
        {
            "choices": [{"message": {"content": action_json}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 35},
        }
    )

    with patch("app.agent.provider.httpx.Client") as mock_client_cls:
        client_inst = mock_client_cls.return_value.__enter__.return_value
        client_inst.post.return_value = mock_resp

        openai_p = OpenAIProvider(api_key="sk-test-openai-key-1234567890", model_name="gpt-4o-mini")
        action, usage = openai_p.decide_next_action({"task_type": "classification"})
        assert action.action == "train_candidate"
        assert action.model_family == "logistic_regression"
        assert usage == {"input_tokens": 120, "output_tokens": 35}
        assert client_inst.post.call_args[0][0] == "https://api.openai.com/v1/chat/completions"

        groq_p = GroqProvider(api_key="gsk_test_groq_key_1234567890", model_name="llama-3.3-70b-versatile")
        action_g, usage_g = groq_p.decide_next_action({"task_type": "classification"})
        assert action_g.action == "train_candidate"
        assert usage_g == {"input_tokens": 120, "output_tokens": 35}
        assert client_inst.post.call_args[0][0] == "https://api.groq.com/openai/v1/chat/completions"


def test_anthropic_provider_parses_fenced_json_and_headers() -> None:
    fenced = '```json\n{"action": "stop", "stop_reason": "Converged", "plan_steps": []}\n```'
    mock_resp = _mock_httpx_response(
        {
            "content": [{"type": "text", "text": fenced}],
            "usage": {"input_tokens": 210, "output_tokens": 25},
        }
    )

    with patch("app.agent.provider.httpx.Client") as mock_client_cls:
        client_inst = mock_client_cls.return_value.__enter__.return_value
        client_inst.post.return_value = mock_resp

        anthropic_p = AnthropicProvider(api_key="sk-ant-test-key-1234567890")
        action, usage = anthropic_p.decide_next_action({"task_type": "regression"})
        assert action.action == "stop"
        assert action.stop_reason == "Converged"
        assert usage == {"input_tokens": 210, "output_tokens": 25}
        call_kwargs = client_inst.post.call_args.kwargs
        assert call_kwargs["headers"]["x-api-key"] == "sk-ant-test-key-1234567890"
        assert call_kwargs["headers"]["anthropic-version"] == "2023-06-01"


def test_create_llm_provider_and_saved_keys(tmp_path: Path) -> None:
    app_settings = Settings(artifact_dir=tmp_path, llm_provider="groq")
    with pytest.raises(LLMProviderError, match="GROQ_API_KEY"):
        create_llm_provider(app_settings)

    save_llm_key(tmp_path, "groq", api_key="gsk_saved_secret_1234567890", model="llama-3.1-8b-instant")
    provider = create_llm_provider(app_settings)
    assert isinstance(provider, GroqProvider)
    assert provider.model_name == "llama-3.1-8b-instant"

    statuses = {s["provider"]: s for s in get_provider_statuses(app_settings)}
    assert statuses["groq"]["configured"] is True
    assert statuses["groq"]["is_default"] is True
    assert statuses["openai"]["configured"] is False
    assert statuses["anthropic"]["configured"] is False
    assert "gsk_saved_secret" not in json.dumps(statuses)


def test_providers_endpoints_and_token_redaction(client) -> None:
    assert "[REDACTED]" in sanitize_text("bad key gsk_1234567890abcdefghij")

    resp = client.get("/runs/providers")
    assert resp.status_code == 200
    items = {item["provider"]: item for item in resp.json()}
    assert set(items.keys()) == {"gemini", "groq", "openai", "anthropic"}

    put_resp = client.put(
        "/runs/providers",
        json={"provider": "openai", "api_key": "sk-proj-secret1234567890", "model": "gpt-4o"},
    )
    assert put_resp.status_code == 200
    updated = {item["provider"]: item for item in put_resp.json()}
    assert updated["openai"]["configured"] is True
    assert updated["openai"]["default_model"] == "gpt-4o"
    assert "sk-proj-secret" not in put_resp.text


def test_groq_connectivity_preflight_and_exponential_backoff() -> None:
    groq_p = GroqProvider(api_key="gsk_secret_connectivity_1234567890", model_name="openai/gpt-oss-120b")

    # 1. Preflight detects DNS [Errno 8] cleanly without exposing credentials
    with patch("app.agent.provider.socket.getaddrinfo", side_effect=socket.gaierror(8, "nodename nor servname provided, or not known")):
        res_dns_fail = groq_p.check_connectivity(timeout_seconds=2.0)
    assert res_dns_fail["ok"] is False
    assert res_dns_fail["dns_ok"] is False
    assert res_dns_fail["error_category"] == "dns_resolution"
    assert "gsk_secret" not in json.dumps(res_dns_fail)

    # 2. Preflight hits lightweight GET /openai/v1/models when DNS resolves
    models_resp = _mock_httpx_response({"data": [{"id": "openai/gpt-oss-120b"}]})
    models_resp.status_code = 200
    with (
        patch("app.agent.provider.socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("104.18.38.236", 443))]),
        patch("app.agent.provider.httpx.Client") as mock_client_cls,
    ):
        client_inst = mock_client_cls.return_value.__enter__.return_value
        client_inst.get.return_value = models_resp
        res_ok = groq_p.check_connectivity(timeout_seconds=2.0)
    assert res_ok["ok"] is True
    assert res_ok["dns_ok"] is True
    assert res_ok["status_code"] == 200
    assert client_inst.get.call_args[0][0] == "https://api.groq.com/openai/v1/models"
    assert client_inst.post.called is False

    # 3. Bounded exponential backoff retries transient network failures & fast-fails non-retryable auth
    sleeps = []
    attempts = {"n": 0}

    def _flaky_op() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise LLMProviderError("Transient timeout", error_category="network_transport", retryable=True)
        return "recovered"

    val, count = _execute_with_backoff(_flaky_op, provider_name="groq", max_retries=2, base_delay_seconds=0.5, sleep_fn=sleeps.append)
    assert val == "recovered"
    assert count == 3
    assert sleeps == [0.5, 1.0]

    auth_resp = MagicMock()
    auth_resp.status_code = 401
    auth_resp.text = "Invalid API key"
    http_401 = httpx.HTTPStatusError("Unauthorized", request=MagicMock(), response=auth_resp)
    with patch("app.agent.provider.httpx.Client") as mock_client_cls, patch("app.agent.provider.time.sleep") as mock_sleep:
        client_inst = mock_client_cls.return_value.__enter__.return_value
        client_inst.post.side_effect = http_401
        with pytest.raises(LLMProviderError) as exc_info:
            groq_p.decide_next_action({"task_type": "classification"})
    assert exc_info.value.error_category == "auth_error"
    assert exc_info.value.retryable is False
    assert mock_sleep.call_count == 0


def test_graph_prevents_repeated_identical_api_failures_from_draining_budget() -> None:
    rng = np.random.default_rng(11)
    x1 = rng.normal(size=60)
    x2 = rng.normal(size=60)
    y = (x1 + x2 > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    t_idx, v_idx, _ = create_reproducible_splits(df, "target", "classification", "stratified", 0.2, 0.2, 42)
    tools = ToolRegistry(df.iloc[t_idx][["x1", "x2"]], df.iloc[t_idx]["target"].to_numpy(), df.iloc[v_idx][["x1", "x2"]], df.iloc[v_idx]["target"].to_numpy(), "classification", "f1", cv_folds=3, random_seed=42)

    class _RepeatingDNSFailProvider(LLMProvider):
        provider_name = "groq"
        model_name = "openai/gpt-oss-120b"

        def __init__(self) -> None:
            self.calls = 0

        def decide_next_action(self, sanitized_context):
            self.calls += 1
            raise LLMProviderError(
                "groq API call failed (DNS resolution): [Errno 8] nodename nor servname provided, or not known",
                error_category="dns_resolution",
                retryable=True,
                error_fingerprint="groq:dns_resolution",
            )

    prov = _RepeatingDNSFailProvider()
    state = create_initial_agent_state(
        run_id="run-dns-circuit",
        objective="Test circuit breaker",
        task_type="classification",
        primary_metric="f1",
        num_rows=60,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=6, max_tuning_trials=10, max_llm_calls=8, max_wall_clock_seconds=60),
    )
    graph = build_automl_graph(prov, tools, lambda *_: None, lambda: False)
    final_s = graph.invoke(state)
    assert final_s["status"] == "failed"
    assert prov.calls == 2  # Circuit-broken on 2nd identical error (before MAX_CONSECUTIVE_FAILURES=3)
    assert final_s["consumed_budget"]["llm_calls_used"] == 0  # Zero LLM budget drained on connectivity failures
    assert final_s["best_candidate"] is not None  # Mandatory baseline preserved intact


def test_worker_offline_preflight_fallback_and_interrupted_run_resume(client, db_session, test_settings, tmp_path: Path) -> None:
    cfg_settings = test_settings
    Session = sessionmaker(autocommit=False, autoflush=False, bind=db_session.get_bind())
    save_llm_key(cfg_settings.artifact_dir, "groq", api_key="gsk_offline_fallback_1234567890", model="openai/gpt-oss-120b")

    rng = np.random.default_rng(42)
    n = 100
    x1 = rng.normal(0, 1, n)
    x2 = rng.exponential(2.0, n)
    x_miss = x1.copy().astype(object)
    x_miss[:15] = np.nan
    y = (x1 + 0.5 * np.log1p(x2) > 0.3).astype(int)
    df = pd.DataFrame({"x1": x1, "x_skew": x2, "x_miss": x_miss, "target": y})
    up = client.post("/datasets", files={"file": ("offline.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert up.status_code == 201
    ds_id = up.json()["id"]
    cfg_resp = client.post(f"/datasets/{ds_id}/configure", json={"target_column": "target", "task_type": "classification", "primary_metric": "f1"})
    assert cfg_resp.status_code == 201
    cfg_id = cfg_resp.json()["id"]

    # 1. Offline DNS preflight triggers deterministic fallback cleanly with 0 LLM calls consumed
    r1 = client.post("/runs", json={"dataset_id": ds_id, "configuration_id": cfg_id, "objective": "Offline fallback test", "llm_provider": "groq"})
    assert r1.status_code == 201
    run1_id = r1.json()["id"]
    with patch("app.agent.provider.socket.getaddrinfo", side_effect=socket.gaierror(8, "nodename nor servname provided, or not known")):
        status1 = execute_run(run1_id, Session, cfg_settings)
    assert status1 == "completed"
    res1 = client.get(f"/runs/{run1_id}").json()
    assert res1["llm_usage"]["fallback_mode"] == "deterministic_data_centric"
    assert res1["consumed_budget"]["llm_calls_used"] == 0
    assert res1["best_candidate"] is not None
    with Session() as chk_db:
        evs1 = [r[0] for r in chk_db.query(RunEvent.event_type).filter(RunEvent.run_id == run1_id).all()]
    assert "provider_connectivity" in evs1
    assert "llm_fallback" in evs1
    assert "signal_diagnostics" in evs1

    # 2. Interrupted / failed run preserves checkpoint and resumes cleanly via POST /runs/{id}/resume
    r2 = client.post("/runs", json={"dataset_id": ds_id, "configuration_id": cfg_id, "objective": "Resume checkpoint test", "llm_provider": "groq"})
    assert r2.status_code == 201
    run2_id = r2.json()["id"]

    class _InterruptOnceProvider(LLMProvider):
        provider_name = "groq"
        model_name = "openai/gpt-oss-120b"

        def decide_next_action(self, sanitized_context):
            raise LLMProviderError("Network interrupted", error_category="network_transport", retryable=False, error_fingerprint="groq:net")

    fail_status = execute_run(run2_id, Session, cfg_settings, provider_override=_InterruptOnceProvider(), enable_pilot=True)
    assert fail_status == "failed"
    pre_resume = client.get(f"/runs/{run2_id}").json()
    assert len(pre_resume["candidates"]) >= 2  # Baseline + pilot preserved despite interruption!

    resumed_resp = client.post(f"/runs/{run2_id}/resume")
    assert resumed_resp.status_code == 200
    assert resumed_resp.json()["status"] == "queued"
    assert len(resumed_resp.json()["candidates"]) == len(pre_resume["candidates"])

    scripted_resume = ScriptedLLMProvider([AgentAction(action="stop", termination_category="objective_achieved", stop_reason="Resumed and finalized.")])
    ok_status = execute_run(run2_id, Session, cfg_settings, provider_override=scripted_resume, enable_pilot=False)
    assert ok_status == "completed"
    post_resume = client.get(f"/runs/{run2_id}").json()
    assert len(post_resume["candidates"]) >= len(pre_resume["candidates"])
    assert post_resume["finalized_at"] is not None
    # Cannot resume an already finalized run
    assert client.post(f"/runs/{run2_id}/resume").status_code == 409
