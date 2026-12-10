from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction, LLMProvider, build_sanitized_context
from app.agent.tools import ToolRegistry
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget


class ScriptedLLMProvider(LLMProvider):
    """Deterministic mock LLM provider for testing LangGraph orchestration."""

    provider_name = "mock-gemini"
    model_name = "mock-flash"

    def __init__(self, actions: List[AgentAction]) -> None:
        self._actions = list(actions)
        self.calls: List[Dict[str, Any]] = []

    def decide_next_action(self, sanitized_context: Dict[str, Any]) -> Tuple[AgentAction, Dict[str, int]]:
        self.calls.append(sanitized_context)
        idx = min(len(self.calls) - 1, len(self._actions) - 1)
        return self._actions[idx], {"input_tokens": 100, "output_tokens": 40}


def _make_tools(n: int = 60, is_cancelled=None, deadline=None) -> ToolRegistry:
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x1 + 0.5 * x2 > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    train_idx, val_idx, _ = create_reproducible_splits(
        df=df,
        target_column="target",
        task_type="classification",
        split_strategy="stratified",
        test_size=0.2,
        val_size=0.2,
        random_seed=42,
    )
    return ToolRegistry(
        X_train=df.iloc[train_idx][["x1", "x2"]],
        y_train=df.iloc[train_idx]["target"].to_numpy(),
        X_val=df.iloc[val_idx][["x1", "x2"]],
        y_val=df.iloc[val_idx]["target"].to_numpy(),
        task_type="classification",
        primary_metric="f1",
        cv_folds=3,
        random_seed=42,
        is_cancelled=is_cancelled,
        deadline=deadline,
    )


def test_agent_runs_mandatory_baseline_revises_and_stops() -> None:
    tools = _make_tools()
    # Note: mandatory baseline runs automatically before the first LLM call
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                plan_steps=["Train logistic regression", "Tune random forest"],
                rationale="Train linear model.",
                model_family="logistic_regression",
                preprocessing=PreprocessingConfig(scale_numeric=True),
            ),
            AgentAction(
                action="tune_candidate",
                rationale="Tune random forest based on validation results.",
                model_family="random_forest",
                n_trials=3,
            ),
            AgentAction(
                action="stop",
                rationale="Strong improvement over baseline achieved.",
                stop_reason="Best model selected.",
            ),
        ]
    )
    events: List[Tuple[str, str]] = []
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda ev, st, _s, _p: events.append((ev, st)),
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="run-1",
        objective="Predict target",
        task_type="classification",
        primary_metric="f1",
        num_rows=60,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=5, max_tuning_trials=10, max_llm_calls=10, max_wall_clock_seconds=120),
    )

    final = graph.invoke(state)
    assert final["status"] == "completed"
    # 1 mandatory baseline + 2 LLM-chosen candidates = 3
    assert len(final["candidate_results"]) == 3
    assert final["candidate_results"][0]["is_baseline"] is True
    assert len(provider.calls[0]["candidates_completed"]) == 1
    assert final["best_candidate"]["model_family"] != "dummy_baseline"
    assert final["consumed_budget"]["llm_calls_used"] == 3
    assert any(ev[0] == "plan_updated" for ev in events)
    assert any(ev[0] == "tool_completed" for ev in events)


def test_agent_recovers_from_invalid_tool_action_and_enforces_max_failures() -> None:
    tools = _make_tools()
    provider_recover = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="ridge", rationale="Invalid for classification"),
            AgentAction(action="train_candidate", model_family="logistic_regression", rationale="Recover"),
            AgentAction(action="stop", stop_reason="Done"),
        ]
    )
    graph = build_automl_graph(
        provider=provider_recover,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="run-2",
        objective="Predict",
        task_type="classification",
        primary_metric="f1",
        num_rows=60,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(),
    )
    final = graph.invoke(state)
    assert final["status"] == "completed"
    # Mandatory baseline + recovered logistic_regression
    assert len(final["candidate_results"]) == 2
    assert provider_recover.calls[1]["last_error"] is not None

    provider_fail = ScriptedLLMProvider(
        [AgentAction(action="train_candidate", model_family="ridge", rationale="Invalid")] * 5
    )
    graph_fail = build_automl_graph(
        provider=provider_fail,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    final_fail = graph_fail.invoke(state)
    assert final_fail["status"] == "failed"
    assert final_fail["consecutive_failures"] == 3


def test_agent_enforces_llm_budget_and_cancellation() -> None:
    tools = _make_tools()
    provider = ScriptedLLMProvider(
        [AgentAction(action="train_candidate", model_family="logistic_regression")] * 5
    )
    graph = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: False,
    )
    state = create_initial_agent_state(
        run_id="run-3",
        objective="Predict",
        task_type="classification",
        primary_metric="f1",
        num_rows=60,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=8, max_tuning_trials=20, max_llm_calls=2, max_wall_clock_seconds=120),
    )
    final = graph.invoke(state)
    assert final["status"] == "budget_exhausted"
    assert final["consumed_budget"]["llm_calls_used"] == 2

    graph_cancel = build_automl_graph(
        provider=provider,
        tools=tools,
        emit_event=lambda *_args: None,
        is_cancelled=lambda: True,
    )
    final_cancel = graph_cancel.invoke(state)
    assert final_cancel["status"] == "cancelled"


def test_sanitized_context_redacts_secrets_and_paths() -> None:
    ctx = build_sanitized_context(
        task_type="classification",
        primary_metric="f1",
        metric_direction="maximize",
        objective="Predict churn using api_key=AIzaSyDummySecret123456789012345 from /Users/alice/secret.csv",
        num_rows=100,
        num_features=3,
        numeric_feature_count=2,
        categorical_feature_count=1,
        candidates=[],
        remaining_budget={"llm_calls_remaining": 5},
        last_error="Failed connecting postgresql://admin:supersecret@db:5432/prod at /app/secret.py",
    )
    assert "AIzaSy" not in ctx["objective_excerpt"]
    assert "/Users/alice" not in ctx["objective_excerpt"]
    assert "supersecret" not in (ctx["last_error"] or "")
    assert "/app/secret.py" not in (ctx["last_error"] or "")
    assert "[REDACTED]" in ctx["objective_excerpt"]
    assert "[PATH]" in ctx["objective_excerpt"]
