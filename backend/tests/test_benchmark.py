import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer, load_diabetes

from app.agent.provider import AgentAction
from app.benchmark.live_benchmark import run_multi_seed_benchmark
from app.benchmark.runner import (
    run_benchmark_comparison,
    save_benchmark_report,
    summarize_benchmark_suite,
)
from tests.test_agent_graph import ScriptedLLMProvider


def test_benchmark_harness_classification_and_regression(tmp_path: Path) -> None:
    bc = load_breast_cancer(as_frame=True)
    bc_df = bc.frame.copy()
    # Mandatory baseline executes automatically; scripted actions train linear + tune xgboost
    bc_provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="logistic_regression"),
            AgentAction(action="tune_candidate", model_family="xgboost", n_trials=3),
            AgentAction(action="stop", stop_reason="Done"),
        ]
    )
    bc_res = run_benchmark_comparison(
        dataset_name="breast_cancer",
        df=bc_df,
        target_column="target",
        task_type="classification",
        primary_metric="f1",
        agent_provider=bc_provider,
        artifact_dir=tmp_path / "bc",
        tuning_trials_per_model=3,
        cv_folds=3,
        random_seed=42,
    )
    assert bc_res.deterministic.completed is True
    assert bc_res.agentic.completed is True
    assert bc_res.deterministic.test_score is not None
    assert bc_res.agentic.test_score is not None
    assert bc_res.agentic.candidates_evaluated == 3
    assert bc_res.deterministic.estimator_fits > bc_res.deterministic.candidates_evaluated
    assert bc_res.agentic.estimator_fits > bc_res.agentic.candidates_evaluated
    assert bc_res.agentic.llm_calls == 3

    diab = load_diabetes(as_frame=True)
    diab_df = diab.frame.copy()
    diab_provider = ScriptedLLMProvider(
        [
            AgentAction(action="train_candidate", model_family="ridge"),
            AgentAction(action="tune_candidate", model_family="random_forest", n_trials=3),
            AgentAction(action="stop", stop_reason="Done"),
        ]
    )
    diab_res = run_benchmark_comparison(
        dataset_name="diabetes",
        df=diab_df,
        target_column="target",
        task_type="regression",
        primary_metric="rmse",
        agent_provider=diab_provider,
        artifact_dir=tmp_path / "diab",
        tuning_trials_per_model=3,
        cv_folds=3,
        random_seed=42,
    )
    assert diab_res.deterministic.completed is True
    assert diab_res.agentic.completed is True
    assert diab_res.deterministic.test_score is not None
    assert diab_res.agentic.test_score is not None

    summary = summarize_benchmark_suite([bc_res, diab_res])
    assert summary.total_runs_per_mode == 2
    assert summary.deterministic_completion_rate == 1.0
    assert summary.agentic_completion_rate == 1.0
    assert summary.total_deterministic_estimator_fits > 0
    assert summary.total_agentic_estimator_fits > 0

    report_path = save_benchmark_report(summary, tmp_path)
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["total_runs_per_mode"] == 2


def test_multi_seed_benchmark_harness_with_scripted_provider(tmp_path: Path) -> None:
    def _factory():
        # Works for both classification and regression when scripted per task?
        # Here test with immediate stop after mandatory baseline to verify multi-dataset multi-seed aggregation
        return ScriptedLLMProvider([AgentAction(action="stop", stop_reason="Baseline evaluated.")])

    summary = run_multi_seed_benchmark(
        provider_factory=_factory,
        artifact_dir=tmp_path,
        seeds=[42, 123],
        tuning_trials_per_model=2,
        cv_folds=2,
    )
    # 4 datasets * 2 seeds = 8 comparisons
    assert summary.total_runs_per_mode == 8
    assert summary.deterministic_completion_rate == 1.0
    assert summary.agentic_completion_rate == 1.0
    # Baseline-only agent should lose to tuned deterministic models (reports negative/inferior outcome honestly)
    assert summary.deterministic_wins >= 4
