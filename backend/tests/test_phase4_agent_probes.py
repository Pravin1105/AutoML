import numpy as np
import pandas as pd

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import AgentAction, SYSTEM_INSTRUCTION, build_sanitized_context
from app.agent.tools import ToolRegistry, compute_preprocessing_diff
from app.ml.splitter import create_reproducible_splits
from app.schemas.ml import PreprocessingConfig
from app.schemas.run import RunBudget
from tests.test_agent_graph import ScriptedLLMProvider


def test_data_centric_system_instruction_and_sanitized_context_deltas() -> None:
    assert "Data-Centric" in SYSTEM_INSTRUCTION
    assert "raw_baseline" in SYSTEM_INSTRUCTION
    assert "delta_vs_raw_baseline" in SYSTEM_INSTRUCTION or "validation deltas" in SYSTEM_INSTRUCTION

    diff = compute_preprocessing_diff(
        PreprocessingConfig(numeric_transform="log1p_abs", collinearity_threshold=0.95)
    )
    assert diff == {"collinearity_threshold": 0.95, "numeric_transform": "log1p_abs"}

    raw_cand = {
        "candidate_id": "cand_2_decision_tree",
        "model_family": "decision_tree",
        "is_baseline": False,
        "preprocessing": PreprocessingConfig(scale_numeric=False, scaler="none", categorical_encode="ordinal").model_dump(),
        "n_trials": 1,
        "cv_mean_score": 0.72,
        "cv_std_score": 0.03,
        "primary_val_score": 0.70,
        "val_metrics": {"f1": 0.70},
    }
    better_cand = {
        "candidate_id": "cand_3_logistic_regression",
        "model_family": "logistic_regression",
        "is_baseline": False,
        "preprocessing": PreprocessingConfig(numeric_transform="log1p_abs", scaler="robust").model_dump(),
        "n_trials": 1,
        "cv_mean_score": 0.91,
        "cv_std_score": 0.01,
        "primary_val_score": 0.92,
        "val_metrics": {"f1": 0.92},
    }
    ctx = build_sanitized_context(
        task_type="classification",
        primary_metric="f1",
        metric_direction="maximize",
        objective="Classify skewed dataset",
        num_rows=100,
        num_features=4,
        numeric_feature_count=4,
        categorical_feature_count=0,
        candidates=[raw_cand, better_cand],
        remaining_budget={"candidates_remaining": 4},
        raw_baseline_candidate=raw_cand,
    )
    assert ctx["data_centric_summary"]["raw_baseline_score"] == 0.70
    assert ctx["data_centric_summary"]["best_preprocessing_diff"] == {"scaler": "robust", "numeric_transform": "log1p_abs"}
    assert ctx["candidates_completed"][1]["delta_vs_raw_baseline"] == 0.22
    assert ctx["candidates_completed"][1]["probe_verdict"] == "improves_raw_baseline"


def test_agent_probe_loop_validates_transforms_and_rejects_unjustified_stacking() -> None:
    rng = np.random.RandomState(17)
    n = 160
    # Heavy skewed positive signal where log1p_abs on ridge probe outperforms raw ridge/tree cleanly
    x1 = np.exp(rng.normal(0.0, 1.5, size=n))
    x2 = rng.normal(0.0, 1.0, size=n)
    y = 3.0 * np.log1p(x1) + 0.5 * x2 + rng.normal(0.0, 0.25, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    train_idx, val_idx, _ = create_reproducible_splits(df, "target", "regression", "random", 0.2, 0.2, 42)
    feats = ["x1", "x2"]
    X_tr, y_tr = df.iloc[train_idx][feats], df.iloc[train_idx]["target"].to_numpy()
    X_va, y_va = df.iloc[val_idx][feats], df.iloc[val_idx]["target"].to_numpy()

    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "regression", "rmse", cv_folds=3, random_seed=42)
    events = []
    # First action tries invalid 3-way stacked transforms (rejected cleanly),
    # second validates log1p_abs on lightweight ridge probe (beats raw baseline cleanly),
    # then stops.
    provider = ScriptedLLMProvider(
        [
            AgentAction(
                action="train_candidate",
                model_family="ridge",
                preprocessing=PreprocessingConfig(
                    numeric_transform="yeo_johnson",
                    feature_interactions="poly_degree2",
                    pca_components=2,
                ),
                rationale="Over-stacked transform should trigger guardrail.",
            ),
            AgentAction(
                action="train_candidate",
                plan_steps=["Lock raw baseline", "Test log1p_abs on ridge probe"],
                model_family="ridge",
                preprocessing=PreprocessingConfig(numeric_transform="log1p_abs", scaler="robust"),
                rationale="Targeted log1p_abs handles strong right-skewed predictor.",
            ),
            AgentAction(
                action="stop",
                rationale="Data-centric log1p_abs representation substantially improved RMSE over raw baseline.",
                stop_reason="Selected validated representation.",
            ),
        ]
    )
    graph = build_automl_graph(provider, tools, lambda ev, st, sm, pl: events.append((ev, st, sm, pl)), lambda: False)
    state = create_initial_agent_state(
        run_id="run-p4",
        objective="Minimize RMSE via targeted transforms",
        task_type="regression",
        primary_metric="rmse",
        num_rows=len(df),
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=8, max_tuning_trials=16, max_llm_calls=8, max_wall_clock_seconds=60),
        enable_pilot=True,
    )
    final = graph.invoke(state)
    assert final["status"] == "completed"
    assert any(ev == "tool_failed" for ev, *_ in events)
    completed_probes = [pl for ev, st, _, pl in events if ev == "tool_completed" and st == "training"]
    assert len(completed_probes) == 1
    assert completed_probes[0]["verdict"] == "improves_raw_baseline"
    assert completed_probes[0]["delta_vs_raw_baseline"] > 0.0
    assert final["best_candidate"]["preprocessing"]["numeric_transform"] == "log1p_abs"
