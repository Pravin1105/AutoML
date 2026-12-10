import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import LLMProvider, compute_training_metadata_summary
from app.agent.tools import ToolRegistry, ToolValidationError, TrainCandidateInput, TuneCandidateInput
from app.core.logging import sanitize_text
from app.ml.candidates import get_candidate_families
from app.ml.diagnostics import compute_predictive_signal_diagnostics, diagnose_experiment_state
from app.ml.engine import (
    WallClockTimeoutError,
    _prepare_targets,
    compare_candidates,
    run_deterministic_pipeline,
    train_candidate,
)
from app.ml.finalizer import finalize_and_evaluate
from app.ml.metrics import get_metric_direction
from app.ml.splitter import create_reproducible_splits
from app.schemas.dataset import PrimaryMetric, SplitStrategy, TaskType
from app.schemas.ml import CandidateResult, DeterministicRunConfig, PreprocessingConfig
from app.schemas.run import RunBudget


class BenchmarkModeResult(BaseModel):
    """Measured outcome for a single execution mode on a benchmark dataset and seed."""

    mode: str
    completed: bool
    status: str
    selected_model: Optional[str] = None
    val_score: Optional[float] = None
    test_score: Optional[float] = None
    candidates_evaluated: int = 0
    tuning_trials_used: int = 0
    estimator_fits: int = 0
    runtime_seconds: float
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    estimated_llm_cost_usd: float = 0.0
    error_message: Optional[str] = None


class BenchmarkComparison(BaseModel):
    """Side-by-side comparison of deterministic vs agentic modes on identical splits and compute budgets."""

    dataset_name: str
    task_type: TaskType
    primary_metric: PrimaryMetric
    random_seed: int
    num_rows: int
    num_features: int
    deterministic: BenchmarkModeResult
    agentic: BenchmarkModeResult
    winner: str = "inconclusive"


class AggregateBenchmarkSummary(BaseModel):
    """Aggregated comparison across multiple datasets and random seeds."""

    total_runs_per_mode: int
    deterministic_completion_rate: float
    agentic_completion_rate: float
    agentic_wins: int
    deterministic_wins: int
    ties_or_inconclusive: int
    total_deterministic_estimator_fits: int
    total_agentic_estimator_fits: int
    total_llm_calls: int
    total_llm_input_tokens: int
    total_llm_output_tokens: int
    total_estimated_llm_cost_usd: float
    comparisons: List[BenchmarkComparison] = Field(default_factory=list)


def _estimate_llm_cost_usd(input_tokens: int, output_tokens: int) -> float:
    # Approximate Gemini Flash token pricing ($0.15 / 1M input, $0.60 / 1M output)
    return round((input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000, 6)


def _determine_winner(
    det_mode: BenchmarkModeResult,
    ag_mode: BenchmarkModeResult,
    metric: PrimaryMetric,
    tol: float = 1e-4,
) -> str:
    if not det_mode.completed or not ag_mode.completed:
        return "inconclusive"
    if det_mode.test_score is None or ag_mode.test_score is None:
        return "inconclusive"
    if abs(ag_mode.test_score - det_mode.test_score) <= tol:
        return "tie"
    direction = get_metric_direction(metric)
    if direction == "maximize":
        return "agentic" if ag_mode.test_score > det_mode.test_score else "deterministic"
    return "agentic" if ag_mode.test_score < det_mode.test_score else "deterministic"


def run_benchmark_comparison(
    dataset_name: str,
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    agent_provider: Optional[LLMProvider],
    artifact_dir: Path,
    tuning_trials_per_model: int = 3,
    cv_folds: int = 3,
    random_seed: int = 42,
    max_wall_clock_seconds: int = 180,
    agent_init_error: Optional[str] = None,
    agent_mode_label: Optional[str] = None,
) -> BenchmarkComparison:
    """Run deterministic and agentic pipelines on identical splits, search space, and equivalent budgets."""
    provider_label = (
        f"agentic ({agent_provider.provider_name})"
        if agent_provider is not None
        else (agent_mode_label or "agentic (uninitialized)")
    )
    feature_columns = [c for c in df.columns if c != target_column]
    split_strategy: SplitStrategy = "stratified" if task_type == "classification" else "random"
    try:
        train_idx, val_idx, test_idx = create_reproducible_splits(
            df=df,
            target_column=target_column,
            task_type=task_type,
            split_strategy=split_strategy,
            test_size=0.2,
            val_size=0.2,
            random_seed=random_seed,
        )
    except Exception as exc:
        setup_err = sanitize_text(str(exc), max_length=250)
        det_failed = BenchmarkModeResult(
            mode="deterministic",
            completed=False,
            status="failed",
            runtime_seconds=0.0,
            error_message=setup_err,
        )
        ag_failed = BenchmarkModeResult(
            mode=provider_label,
            completed=False,
            status="failed",
            runtime_seconds=0.0,
            error_message=agent_init_error or setup_err,
        )
        return BenchmarkComparison(
            dataset_name=dataset_name,
            task_type=task_type,
            primary_metric=primary_metric,
            random_seed=random_seed,
            num_rows=len(df),
            num_features=len(feature_columns),
            deterministic=det_failed,
            agentic=ag_failed,
            winner="inconclusive",
        )

    run_suffix = f"{dataset_name}-seed{random_seed}"

    expected_candidates = len(get_candidate_families(task_type, include_baseline=True))
    expected_trials = 1 + (expected_candidates - 1) * tuning_trials_per_model

    # 1. Deterministic Phase 2 pipeline
    det_t0 = time.perf_counter()
    det_fit_counter = {"attempted_fits": 0}
    try:
        det_cfg = DeterministicRunConfig(
            task_type=task_type,
            primary_metric=primary_metric,
            target_column=target_column,
            feature_columns=feature_columns,
            cv_folds=cv_folds,
            tuning_trials_per_model=tuning_trials_per_model,
            max_wall_clock_seconds=max_wall_clock_seconds,
            random_seed=random_seed,
        )
        det_res = run_deterministic_pipeline(
            df=df,
            train_indices=train_idx,
            val_indices=val_idx,
            config=det_cfg,
            fit_counter=det_fit_counter,
        )
        det_final = finalize_and_evaluate(
            run_id=f"bench-det-{run_suffix}",
            best_candidate=det_res.best_candidate,
            df=df,
            train_indices=train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
            target_column=target_column,
            feature_columns=feature_columns,
            task_type=task_type,
            primary_metric=primary_metric,
            random_seed=random_seed,
            artifact_dir=artifact_dir / "deterministic",
            fit_counter=det_fit_counter,
        )
        det_runtime = round(time.perf_counter() - det_t0, 4)
        det_trials_used = sum(c.n_trials for c in det_res.leaderboard)
        det_fits = det_fit_counter["attempted_fits"]
        det_test_score = det_final["test_metrics"].get(primary_metric)
        det_valid = det_test_score is not None and math.isfinite(det_test_score)

        det_mode = BenchmarkModeResult(
            mode="deterministic",
            completed=det_valid,
            status="completed" if det_valid else "failed",
            selected_model=det_res.best_candidate.model_family,
            val_score=det_res.best_candidate.primary_val_score,
            test_score=det_test_score if det_valid else None,
            candidates_evaluated=len(det_res.leaderboard),
            tuning_trials_used=det_trials_used,
            estimator_fits=det_fits,
            runtime_seconds=det_runtime,
        )
    except WallClockTimeoutError as exc:
        det_runtime = round(time.perf_counter() - det_t0, 4)
        det_mode = BenchmarkModeResult(
            mode="deterministic",
            completed=False,
            status="budget_exhausted",
            estimator_fits=det_fit_counter["attempted_fits"],
            runtime_seconds=det_runtime,
            error_message=sanitize_text(str(exc), max_length=250),
        )
    except Exception as exc:
        det_runtime = round(time.perf_counter() - det_t0, 4)
        det_mode = BenchmarkModeResult(
            mode="deterministic",
            completed=False,
            status="failed",
            estimator_fits=det_fit_counter["attempted_fits"],
            runtime_seconds=det_runtime,
            error_message=sanitize_text(str(exc), max_length=250),
        )

    # 2. Agentic Phase 3+4 pipeline on identical splits and equivalent computational budget
    ag_t0 = time.perf_counter()
    ag_fit_counter = {"attempted_fits": 0}
    final_state = {}
    if agent_provider is None:
        ag_mode = BenchmarkModeResult(
            mode=provider_label,
            completed=False,
            status="failed",
            runtime_seconds=0.0,
            error_message=agent_init_error or "Agent provider could not be initialized.",
        )
    else:
        try:
            X_train = df.iloc[train_idx][feature_columns]
            X_val = df.iloc[val_idx][feature_columns]
            y_train, y_val = _prepare_targets(
                df.iloc[train_idx][target_column],
                df.iloc[val_idx][target_column],
                task_type=task_type,
            )
            train_meta = compute_training_metadata_summary(X_train, y_train, task_type=task_type)

            budget = RunBudget(
                max_candidates=expected_candidates,
                max_tuning_trials=expected_trials,
                max_llm_calls=12,
                max_wall_clock_seconds=max_wall_clock_seconds,
            )
            init_state = create_initial_agent_state(
                run_id=f"bench-ag-{run_suffix}",
                objective=f"Optimize {primary_metric} for {task_type}",
                task_type=task_type,
                primary_metric=primary_metric,
                num_rows=len(df),
                num_features=len(feature_columns),
                numeric_feature_count=train_meta["numeric_feature_count"],
                categorical_feature_count=train_meta["categorical_feature_count"],
                budget=budget,
                missingness_summary=train_meta["missingness_summary"],
                cardinality_summary=train_meta["cardinality_summary"],
                class_balance=train_meta["class_balance"],
            )
            tools = ToolRegistry(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
                primary_metric=primary_metric,
                cv_folds=cv_folds,
                random_seed=random_seed,
                deadline=init_state["deadline"],
                fit_counter=ag_fit_counter,
            )
            graph = build_automl_graph(
                provider=agent_provider,
                tools=tools,
                emit_event=lambda *_args: None,
                is_cancelled=lambda: False,
            )
            final_state = graph.invoke(init_state, config={"recursion_limit": 100})
            ag_status = final_state.get("status", "failed")
            best_dict = final_state.get("best_candidate")
            cand_objs = [CandidateResult.model_validate(c) for c in final_state.get("candidate_results", [])]

            ag_test_score: Optional[float] = None
            ag_val_score: Optional[float] = None
            ag_model: Optional[str] = None

            if ag_status in ("completed", "budget_exhausted") and best_dict is not None:
                best_cand = CandidateResult.model_validate(best_dict)
                ag_model = best_cand.model_family
                ag_val_score = best_cand.primary_val_score
                ag_final = finalize_and_evaluate(
                    run_id=f"bench-ag-{run_suffix}",
                    best_candidate=best_cand,
                    df=df,
                    train_indices=train_idx,
                    val_indices=val_idx,
                    test_indices=test_idx,
                    target_column=target_column,
                    feature_columns=feature_columns,
                    task_type=task_type,
                    primary_metric=primary_metric,
                    random_seed=random_seed,
                    artifact_dir=artifact_dir / "agentic",
                    fit_counter=ag_fit_counter,
                )
                ag_test_score = ag_final["test_metrics"].get(primary_metric)

            ag_runtime = round(time.perf_counter() - ag_t0, 4)
            ag_fits = ag_fit_counter["attempted_fits"]
            usage = final_state.get("llm_usage", {})
            consumed = final_state.get("consumed_budget", {})
            in_tok = int(usage.get("input_tokens", 0))
            out_tok = int(usage.get("output_tokens", 0))
            ag_valid = (
                ag_status in ("completed", "budget_exhausted")
                and ag_test_score is not None
                and math.isfinite(ag_test_score)
            )
            ag_error = (
                "; ".join(final_state.get("errors", [])) or final_state.get("stop_reason") or None
                if ag_status == "failed" or not ag_valid
                else None
            )

            ag_mode = BenchmarkModeResult(
                mode=provider_label,
                completed=ag_valid,
                status=ag_status,
                selected_model=ag_model,
                val_score=ag_val_score,
                test_score=ag_test_score if (ag_test_score is not None and math.isfinite(ag_test_score)) else None,
                candidates_evaluated=int(consumed.get("candidates_run", len(cand_objs))),
                tuning_trials_used=int(consumed.get("tuning_trials_used", 0)),
                estimator_fits=ag_fits,
                runtime_seconds=ag_runtime,
                llm_calls=int(usage.get("calls", 0)),
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                estimated_llm_cost_usd=_estimate_llm_cost_usd(in_tok, out_tok),
                error_message=ag_error,
            )
        except Exception as exc:
            ag_runtime = round(time.perf_counter() - ag_t0, 4)
            usage = final_state.get("llm_usage", {}) if isinstance(final_state, dict) else {}
            consumed = final_state.get("consumed_budget", {}) if isinstance(final_state, dict) else {}
            in_tok = int(usage.get("input_tokens", 0))
            out_tok = int(usage.get("output_tokens", 0))
            ag_mode = BenchmarkModeResult(
                mode=provider_label,
                completed=False,
                status="failed",
                candidates_evaluated=int(consumed.get("candidates_run", 0)),
                tuning_trials_used=int(consumed.get("tuning_trials_used", 0)),
                estimator_fits=ag_fit_counter["attempted_fits"],
                runtime_seconds=ag_runtime,
                llm_calls=int(usage.get("calls", 0)),
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                estimated_llm_cost_usd=_estimate_llm_cost_usd(in_tok, out_tok),
                error_message=sanitize_text(str(exc), max_length=250),
            )

    winner = _determine_winner(det_mode, ag_mode, primary_metric)
    return BenchmarkComparison(
        dataset_name=dataset_name,
        task_type=task_type,
        primary_metric=primary_metric,
        random_seed=random_seed,
        num_rows=len(df),
        num_features=len(feature_columns),
        deterministic=det_mode,
        agentic=ag_mode,
        winner=winner,
    )


def summarize_benchmark_suite(comparisons: List[BenchmarkComparison]) -> AggregateBenchmarkSummary:
    """Aggregate completion rates, estimator fits, outcomes, and LLM overhead."""
    n = len(comparisons)
    det_done = sum(1 for c in comparisons if c.deterministic.completed)
    ag_done = sum(1 for c in comparisons if c.agentic.completed)
    ag_wins = sum(1 for c in comparisons if c.winner == "agentic")
    det_wins = sum(1 for c in comparisons if c.winner == "deterministic")
    ties = sum(1 for c in comparisons if c.winner in ("tie", "inconclusive"))

    return AggregateBenchmarkSummary(
        total_runs_per_mode=n,
        deterministic_completion_rate=round(det_done / max(n, 1), 4),
        agentic_completion_rate=round(ag_done / max(n, 1), 4),
        agentic_wins=ag_wins,
        deterministic_wins=det_wins,
        ties_or_inconclusive=ties,
        total_deterministic_estimator_fits=sum(c.deterministic.estimator_fits for c in comparisons),
        total_agentic_estimator_fits=sum(c.agentic.estimator_fits for c in comparisons),
        total_llm_calls=sum(c.agentic.llm_calls for c in comparisons),
        total_llm_input_tokens=sum(c.agentic.llm_input_tokens for c in comparisons),
        total_llm_output_tokens=sum(c.agentic.llm_output_tokens for c in comparisons),
        total_estimated_llm_cost_usd=round(sum(c.agentic.estimated_llm_cost_usd for c in comparisons), 6),
        comparisons=comparisons,
    )


def save_benchmark_report(summary: AggregateBenchmarkSummary, output_dir: Path) -> Path:
    """Persist aggregated benchmark results as JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "benchmark_results.json"
    out_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return out_path


class MultiBaselineComparison(BaseModel):
    """Side-by-side comparison across Conventional ML, Fixed AutoML, and Generalized Adaptive AutoML."""

    dataset_name: str
    modality: str
    task_type: TaskType
    primary_metric: PrimaryMetric
    split_strategy: SplitStrategy
    random_seed: int
    num_rows: int
    num_features: int
    conventional_ml: BenchmarkModeResult
    deterministic_automl: BenchmarkModeResult
    generalized_adaptive: BenchmarkModeResult
    best_mode: str


def run_generalized_baseline_comparison(
    dataset_name: str,
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    artifact_dir: Path,
    modality: str = "tabular",
    modality_config: Optional[Dict[str, object]] = None,
    split_strategy: Optional[SplitStrategy] = None,
    tuning_trials_per_model: int = 3,
    cv_folds: int = 3,
    random_seed: int = 42,
    max_wall_clock_seconds: int = 180,
) -> MultiBaselineComparison:
    """Benchmark Conventional ML, Fixed Deterministic AutoML, and Generalized Adaptive AutoML under identical budgets."""
    feature_columns = [c for c in df.columns if c != target_column]
    resolved_split: SplitStrategy = split_strategy or ("stratified" if task_type == "classification" else "random")
    train_idx, val_idx, test_idx = create_reproducible_splits(
        df=df,
        target_column=target_column,
        task_type=task_type,
        split_strategy=resolved_split,
        test_size=0.2,
        val_size=0.2,
        random_seed=random_seed,
        feature_columns=feature_columns,
    )

    X_train = df.iloc[train_idx][feature_columns]
    X_val = df.iloc[val_idx][feature_columns]
    y_train, y_val = _prepare_targets(
        df.iloc[train_idx][target_column],
        df.iloc[val_idx][target_column],
        task_type=task_type,
    )
    suffix = f"{dataset_name}-seed{random_seed}"

    # 1. Conventional ML baseline (untuned linear + default RandomForest, basic median+standard scaling, no text TF-IDF/joint tuning)
    conv_t0 = time.perf_counter()
    conv_counter = {"attempted_fits": 0}
    conv_prep = PreprocessingConfig(text_encode="ignore")
    linear_fam = "logistic_regression" if task_type == "classification" else "ridge"
    conv_cands: List[CandidateResult] = []
    for idx, fam in enumerate((linear_fam, "random_forest")):
        conv_cands.append(
            train_candidate(
                candidate_id=f"conv_{idx}_{fam}",
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
                primary_metric=primary_metric,
                model_family=fam,  # type: ignore[arg-type]
                preprocessing=conv_prep,
                cv_folds=cv_folds,
                random_seed=random_seed,
                fit_counter=conv_counter,
            )
        )
    conv_best = compare_candidates(conv_cands, primary_metric)[0]
    conv_fin = finalize_and_evaluate(
        run_id=f"bench-conv-{suffix}",
        best_candidate=conv_best,
        df=df,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type=task_type,
        primary_metric=primary_metric,
        random_seed=random_seed,
        artifact_dir=artifact_dir / "conventional",
        fit_counter=conv_counter,
        modality=modality,
        modality_config=dict(modality_config or {}),
    )
    conv_test = conv_fin["test_metrics"].get(primary_metric)
    conv_mode = BenchmarkModeResult(
        mode="conventional_ml",
        completed=conv_test is not None and math.isfinite(conv_test),
        status="completed",
        selected_model=conv_best.model_family,
        val_score=conv_best.primary_val_score,
        test_score=conv_test,
        candidates_evaluated=len(conv_cands),
        tuning_trials_used=len(conv_cands),
        estimator_fits=conv_counter["attempted_fits"],
        runtime_seconds=round(time.perf_counter() - conv_t0, 4),
    )

    # 2. Fixed Deterministic AutoML (fixed PreprocessingConfig + Optuna tuning across core families)
    det_t0 = time.perf_counter()
    det_counter = {"attempted_fits": 0}
    det_cfg = DeterministicRunConfig(
        task_type=task_type,
        primary_metric=primary_metric,
        target_column=target_column,
        feature_columns=feature_columns,
        cv_folds=cv_folds,
        tuning_trials_per_model=tuning_trials_per_model,
        max_wall_clock_seconds=max_wall_clock_seconds,
        random_seed=random_seed,
    )
    det_res = run_deterministic_pipeline(
        df=df,
        train_indices=train_idx,
        val_indices=val_idx,
        config=det_cfg,
        fit_counter=det_counter,
    )
    det_fin = finalize_and_evaluate(
        run_id=f"bench-det2-{suffix}",
        best_candidate=det_res.best_candidate,
        df=df,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type=task_type,
        primary_metric=primary_metric,
        random_seed=random_seed,
        artifact_dir=artifact_dir / "deterministic_automl",
        fit_counter=det_counter,
        modality=modality,
        modality_config=dict(modality_config or {}),
    )
    det_test = det_fin["test_metrics"].get(primary_metric)
    det_mode = BenchmarkModeResult(
        mode="deterministic_automl",
        completed=det_test is not None and math.isfinite(det_test),
        status="completed",
        selected_model=det_res.best_candidate.model_family,
        val_score=det_res.best_candidate.primary_val_score,
        test_score=det_test,
        candidates_evaluated=len(det_res.leaderboard),
        tuning_trials_used=sum(c.n_trials for c in det_res.leaderboard),
        estimator_fits=det_counter["attempted_fits"],
        runtime_seconds=round(time.perf_counter() - det_t0, 4),
    )

    # 3. Generalized Adaptive AutoML (signal-aware pilots + representation adaptation + joint Optuna optimization)
    adap_t0 = time.perf_counter()
    adap_counter = {"attempted_fits": 0}
    total_trial_budget = det_mode.tuning_trials_used
    sig = compute_predictive_signal_diagnostics(X_train, y_train, task_type=task_type, random_seed=random_seed)
    tools = ToolRegistry(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type=task_type,
        primary_metric=primary_metric,
        cv_folds=cv_folds,
        random_seed=random_seed,
        deadline=time.monotonic() + max_wall_clock_seconds,
        fit_counter=adap_counter,
    )
    miss_sum = sig.get("missingness_summary") or {}
    card_sum = sig.get("cardinality_summary") or {}
    col_sum = sig.get("collinearity_summary") or {}
    is_imb = bool((sig.get("class_balance") or {}).get("is_imbalanced"))
    num_feat_n = int(sig.get("numeric_feature_count", 0))
    skew_n = int(sig.get("skewed_numeric_features", 0))
    out_n = int(sig.get("outlier_numeric_features", 0))

    if skew_n > 0:
        num_trans = "log1p_abs" if num_feat_n > 100 else "yeo_johnson"
    else:
        num_trans = "none"

    if modality == "image_archive" and is_imb:
        aug_choice = "image_spatial"
    elif is_imb:
        aug_choice = "minority_jitter"
    else:
        aug_choice = "none"

    adap_prep = PreprocessingConfig(
        add_missing_indicators=bool(miss_sum.get("features_with_missing", 0) > 0),
        drop_constant_nzv=bool(sig.get("constant_features", 0) > 0 or sig.get("near_zero_variance_features", 0) > 0),
        collinearity_threshold=0.95 if col_sum.get("collinear_pair_count", 0) > 0 else None,
        scaler="robust" if out_n > 0 else "standard",
        numeric_transform=num_trans,  # type: ignore[arg-type]
        outlier_clip="iqr" if out_n > 0 else "none",
        categorical_encode="frequency" if card_sum.get("high_cardinality_features", 0) > 0 else "onehot",
        rare_category_min_freq=0.02 if card_sum.get("rare_category_features", 0) > 0 else 0.0,
        text_encode="tfidf",
        class_weight="balanced" if is_imb else "none",
        augmentation=aug_choice,  # type: ignore[arg-type]
    )
    tree_adap_prep = adap_prep.model_copy(
        update={
            "numeric_transform": "none",
            "collinearity_threshold": None,
        }
    )
    adap_cands: List[CandidateResult] = []
    trials_used = 0
    for fam in ("dummy_baseline", linear_fam, "decision_tree", "random_forest", "xgboost", "svm"):
        if trials_used >= total_trial_budget:
            break
        if fam == "dummy_baseline":
            prep_for_fam = PreprocessingConfig()
        elif fam in ("decision_tree", "random_forest", "xgboost"):
            prep_for_fam = tree_adap_prep
        else:
            prep_for_fam = adap_prep
        try:
            res = tools.run_train_candidate(
                candidate_index=len(adap_cands),
                payload=TrainCandidateInput(model_family=fam, preprocessing=prep_for_fam),  # type: ignore[arg-type]
            )
            adap_cands.append(res)
            trials_used += 1
        except (ToolValidationError, Exception):
            continue

    diag_state = diagnose_experiment_state(
        candidates=[c.model_dump() for c in adap_cands],
        signal_diagnostics=sig,
        primary_metric=primary_metric,
        min_baseline_improvement=0.005,
    )
    if diag_state.get("meets_baseline_gate") and adap_cands:
        top_non_base = [
            c for c in compare_candidates(adap_cands, primary_metric) if not c.is_baseline
        ][:2]
        trials_left = total_trial_budget - trials_used
        for idx, top_c in enumerate(top_non_base):
            if trials_left < 2:
                break
            alloc = max(2, trials_left if idx == len(top_non_base) - 1 else trials_left // 2)
            alloc = min(alloc, trials_left, 50)
            try:
                tuned = tools.run_tune_candidate(
                    candidate_index=len(adap_cands),
                    payload=TuneCandidateInput(
                        model_family=top_c.model_family,
                        n_trials=alloc,
                        preprocessing=top_c.preprocessing,
                        tune_preprocessing=True,
                    ),
                )
                adap_cands.append(tuned)
                trials_used += tuned.n_trials
                trials_left -= tuned.n_trials
            except (ToolValidationError, Exception):
                continue

    adap_best = compare_candidates(adap_cands, primary_metric)[0]
    adap_fin = finalize_and_evaluate(
        run_id=f"bench-adap-{suffix}",
        best_candidate=adap_best,
        df=df,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type=task_type,
        primary_metric=primary_metric,
        random_seed=random_seed,
        artifact_dir=artifact_dir / "generalized_adaptive",
        fit_counter=adap_counter,
        modality=modality,
        modality_config=dict(modality_config or {}),
    )
    adap_test = adap_fin["test_metrics"].get(primary_metric)
    adap_mode = BenchmarkModeResult(
        mode="generalized_adaptive",
        completed=adap_test is not None and math.isfinite(adap_test),
        status="completed",
        selected_model=adap_best.model_family,
        val_score=adap_best.primary_val_score,
        test_score=adap_test,
        candidates_evaluated=len(adap_cands),
        tuning_trials_used=trials_used,
        estimator_fits=adap_counter["attempted_fits"],
        runtime_seconds=round(time.perf_counter() - adap_t0, 4),
    )

    direction = get_metric_direction(primary_metric)
    candidates_for_best = [
        ("conventional_ml", conv_mode.test_score),
        ("deterministic_automl", det_mode.test_score),
        ("generalized_adaptive", adap_mode.test_score),
    ]
    valid_scores = [(name, val) for name, val in candidates_for_best if val is not None]
    if not valid_scores:
        best_mode = "inconclusive"
    elif direction == "maximize":
        best_mode = max(valid_scores, key=lambda kv: kv[1])[0]
    else:
        best_mode = min(valid_scores, key=lambda kv: kv[1])[0]

    return MultiBaselineComparison(
        dataset_name=dataset_name,
        modality=modality,
        task_type=task_type,
        primary_metric=primary_metric,
        split_strategy=resolved_split,
        random_seed=random_seed,
        num_rows=len(df),
        num_features=len(feature_columns),
        conventional_ml=conv_mode,
        deterministic_automl=det_mode,
        generalized_adaptive=adap_mode,
        best_mode=best_mode,
    )
