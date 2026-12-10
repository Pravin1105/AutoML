import hashlib
import json
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from app.core.resources import ESTIMATOR_N_JOBS, OPTUNA_N_JOBS, limit_numerical_threads
from app.ml.augmentation import apply_training_augmentation
from app.ml.candidates import (
    create_estimator,
    get_candidate_families,
    select_promising_model_families,
    suggest_hyperparameters,
    suggest_joint_preprocessing,
)
from app.ml.diagnostics import compute_validation_error_analysis
from app.ml.metrics import compute_metrics, get_metric_direction, is_better_score
from app.ml.pipeline_builder import (
    ComposablePreprocessingPipeline,
    compute_pipeline_complexity,
    compute_pipeline_spec_hash,
)
from app.ml.preprocessing import build_preprocessor
from app.ml.profiler import DatasetValidationError
from app.schemas.dataset import PrimaryMetric, TaskType
from app.schemas.ml import (
    CandidateResult,
    DeterministicRunConfig,
    DeterministicRunResult,
    ModelFamily,
    PreprocessingConfig,
)
from app.schemas.preprocessing import PreprocessingPipelineSpec, TransformationValidationReport

optuna.logging.set_verbosity(optuna.logging.WARNING)


class RunCancelledError(InterruptedError):
    """Raised when cooperative cancellation is detected during ML execution."""


class WallClockTimeoutError(TimeoutError):
    """Raised when the configured wall-clock budget expires during ML execution."""


class CPUBudgetExhaustedError(TimeoutError):
    """Raised when process CPU time budget (or SIGXCPU) is reached during ML execution."""


_CPU_SIGNAL_EXCEEDED = False


def mark_cpu_signal_exceeded() -> None:
    """Record receipt of SIGXCPU from the OS kernel for cooperative unwinding."""
    global _CPU_SIGNAL_EXCEEDED
    _CPU_SIGNAL_EXCEEDED = True


def reset_cpu_signal_flag() -> None:
    global _CPU_SIGNAL_EXCEEDED
    _CPU_SIGNAL_EXCEEDED = False


def _record_fit_attempt(*counters: Optional[Dict[str, int]]) -> None:
    """Increment attempted estimator fit counters immediately before fitting."""
    for counter in counters:
        if counter is not None:
            counter["attempted_fits"] = counter.get("attempted_fits", 0) + 1


def _check_runtime_guards(
    is_cancelled: Optional[Callable[[], bool]] = None,
    deadline: Optional[float] = None,
    cpu_deadline: Optional[float] = None,
) -> None:
    if is_cancelled is not None and is_cancelled():
        raise RunCancelledError("Run cancelled by user.")
    if _CPU_SIGNAL_EXCEEDED:
        raise CPUBudgetExhaustedError("CPU time limit signal (SIGXCPU) triggered.")
    if cpu_deadline is not None and time.process_time() >= cpu_deadline:
        raise CPUBudgetExhaustedError("CPU time budget exhausted.")
    if deadline is not None and time.monotonic() >= deadline:
        raise WallClockTimeoutError("Wall-clock time budget exhausted.")


def _prepare_targets(
    y_train_raw: pd.Series,
    y_val_raw: pd.Series,
    task_type: TaskType,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode classification targets using training labels only, or cast regression targets."""
    if task_type == "classification":
        encoder = LabelEncoder()
        y_train = encoder.fit_transform(y_train_raw.to_numpy())
        try:
            y_val = encoder.transform(y_val_raw.to_numpy())
        except ValueError as exc:
            raise DatasetValidationError(
                f"Validation set contains unseen target label not present in training set: {exc}"
            ) from exc
        return y_train, y_val

    return y_train_raw.to_numpy(dtype=float), y_val_raw.to_numpy(dtype=float)


def _infer_n_classes(y_train: np.ndarray, task_type: TaskType) -> Optional[int]:
    if task_type != "classification":
        return None
    return int(len(np.unique(y_train)))


def create_cv_splitter(
    task_type: TaskType,
    n_splits: int,
    random_seed: int,
    y_train: Optional[np.ndarray] = None,
):
    """Create fixed CV splitter within the training partition."""
    if task_type == "classification":
        if y_train is not None:
            counts = np.bincount(y_train)
            min_count = int(counts[counts > 0].min())
            if min_count < 2:
                raise DatasetValidationError("Each class in training data must have at least 2 samples for CV.")
            effective_splits = min(n_splits, min_count)
        else:
            effective_splits = n_splits
        return StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_seed)

    effective_splits = min(n_splits, len(y_train)) if y_train is not None else n_splits
    if effective_splits < 2:
        raise DatasetValidationError("Training set too small for cross-validation.")
    return KFold(n_splits=effective_splits, shuffle=True, random_state=random_seed)


def _fit_pipeline_with_balancing(
    pipeline: Pipeline,
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    model_family: ModelFamily,
    task_type: TaskType,
    preprocessing: PreprocessingConfig,
    random_seed: int = 42,
) -> None:
    """Apply training-only augmentation/resampling and balanced sample weights before fitting."""
    X_eff, y_eff = apply_training_augmentation(
        X_fit,
        y_fit,
        task_type=task_type,
        preprocessing=preprocessing,
        model_family=model_family,
        random_seed=random_seed,
    )
    if task_type == "classification" and preprocessing.class_weight == "balanced" and model_family == "xgboost":
        sw = compute_sample_weight("balanced", y_eff)
        pipeline.fit(X_eff, y_eff, model__sample_weight=sw)
    else:
        pipeline.fit(X_eff, y_eff)


def _summarize_validation_report(report: TransformationValidationReport) -> Dict[str, Any]:
    """Build compact JSON-serializable before/after preprocessing summary for experiment telemetry."""
    return {
        "pipeline_version_id": report.pipeline_version_id,
        "spec_hash": report.spec_hash,
        "input_shape": list(report.input_shape),
        "output_shape": list(report.output_shape),
        "total_samples_before": report.total_samples_before,
        "total_samples_after": report.total_samples_after,
        "generated_samples": report.generated_samples,
        "removed_samples": report.removed_samples,
        "total_missing_before": report.total_missing_before,
        "total_missing_after": report.total_missing_after,
        "total_invalid_before": report.total_invalid_before,
        "total_invalid_after": report.total_invalid_after,
        "class_counts_before": report.class_counts_before,
        "class_counts_after": report.class_counts_after,
        "imbalance_ratio_before": report.imbalance_ratio_before,
        "imbalance_ratio_after": report.imbalance_ratio_after,
        "sample_lineage_count": report.sample_lineage_count,
        "sample_weights_applied": report.sample_weights_applied,
        "total_cpu_time_seconds": report.total_cpu_time_seconds,
        "estimated_memory_bytes": report.estimated_memory_bytes,
        "steps": [
            {
                "operation": s.operation,
                "category": s.category,
                "operation_mode": s.operation_mode,
                "input_shape": list(s.input_shape),
                "output_shape": list(s.output_shape),
                "added_features": list(s.added_features[:20]),
                "removed_features": list(s.removed_features[:20]),
                "explained_variance_ratio": s.explained_variance_ratio,
                "selection_criterion": s.selection_criterion,
            }
            for s in report.steps
        ],
    }


def compute_candidate_fingerprint(
    model_family: str,
    preprocessing: PreprocessingConfig,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    tune_preprocessing: bool = False,
    n_trials: int = 1,
) -> str:
    """Compute a deterministic fingerprint uniquely identifying a candidate's preprocessing + estimator config."""
    payload = {
        "model_family": model_family,
        "preprocessing": preprocessing.model_dump() if pipeline_spec is None else None,
        "pipeline_spec": pipeline_spec.model_dump() if pipeline_spec is not None else None,
        "hyperparameters": hyperparameters or {},
        "tune_preprocessing": bool(tune_preprocessing),
        "mode": "tune" if n_trials > 1 else "train",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _fit_estimator_core(
    estimator: Any,
    X_proc: Any,
    y_proc: np.ndarray,
    model_family: ModelFamily,
    task_type: TaskType,
    class_weight_mode: str = "none",
    sample_weights: Optional[np.ndarray] = None,
) -> None:
    """Fit an estimator cleanly with sample_weight support while respecting estimator capabilities."""
    supports_sw = model_family not in ("dummy_baseline", "knn")
    eff_sw = sample_weights
    if eff_sw is None and task_type == "classification" and class_weight_mode == "balanced" and model_family == "xgboost":
        eff_sw = compute_sample_weight("balanced", y_proc)
    if eff_sw is not None and supports_sw:
        estimator.fit(X_proc, y_proc, sample_weight=eff_sw)
    else:
        estimator.fit(X_proc, y_proc)


def fit_serving_pipeline_from_config(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    model_family: ModelFamily,
    task_type: TaskType,
    params: Dict[str, Any],
    preprocessing: PreprocessingConfig,
    random_seed: int,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
    modality: str = "tabular",
    fit_counter: Optional[Dict[str, int]] = None,
    local_fit_counter: Optional[Dict[str, int]] = None,
) -> Tuple[Pipeline, Optional[TransformationValidationReport]]:
    """Fit a training pipeline strictly inside X_fit and return an inference-only Pipeline + optional report."""
    if pipeline_spec is not None:
        eff_spec = pipeline_spec if pipeline_spec.task_type else pipeline_spec.model_copy(update={"task_type": task_type})
        builder = ComposablePreprocessingPipeline(spec=eff_spec, modality=modality)
        X_tr_proc, y_tr_proc, prep_report = builder.fit_transform_validated(X_fit, y_fit)
        resolved_cw = "balanced" if builder.class_weights_ is not None else "none"
        estimator = create_estimator(model_family, task_type, params, random_seed, class_weight=resolved_cw)
        _record_fit_attempt(fit_counter, local_fit_counter)
        _fit_estimator_core(
            estimator=estimator,
            X_proc=X_tr_proc,
            y_proc=np.asarray(y_tr_proc),
            model_family=model_family,
            task_type=task_type,
            class_weight_mode=resolved_cw,
            sample_weights=builder.sample_weights_,
        )
        serving_pipe = Pipeline([("preprocessor", builder.inference_pipeline_), ("model", estimator)])
        return serving_pipe, prep_report

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    X_fit,
                    preprocessing,
                    task_type=task_type,
                    random_seed=random_seed,
                ),
            ),
            ("model", create_estimator(model_family, task_type, params, random_seed, class_weight=preprocessing.class_weight)),
        ]
    )
    _record_fit_attempt(fit_counter, local_fit_counter)
    _fit_pipeline_with_balancing(
        pipeline,
        X_fit,
        y_fit,
        model_family,
        task_type,
        preprocessing,
        random_seed=random_seed,
    )
    return pipeline, None


def evaluate_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    model_family: ModelFamily,
    params: Dict[str, Any],
    preprocessing: PreprocessingConfig,
    cv_folds: int,
    random_seed: int,
    is_cancelled: Optional[Callable[[], bool]] = None,
    deadline: Optional[float] = None,
    cpu_deadline: Optional[float] = None,
    fit_counter: Optional[Dict[str, int]] = None,
    local_fit_counter: Optional[Dict[str, int]] = None,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
    modality: str = "tabular",
) -> Tuple[float, float]:
    """Evaluate a candidate configuration with fold-local preprocessing inside CV."""
    _check_runtime_guards(is_cancelled=is_cancelled, deadline=deadline, cpu_deadline=cpu_deadline)
    n_classes = _infer_n_classes(y_train, task_type)
    cv = create_cv_splitter(task_type=task_type, n_splits=cv_folds, random_seed=random_seed, y_train=y_train)
    fold_scores: List[float] = []

    with limit_numerical_threads(ESTIMATOR_N_JOBS):
        for fold_train_idx, fold_val_idx in cv.split(X_train, y_train):
            _check_runtime_guards(is_cancelled=is_cancelled, deadline=deadline, cpu_deadline=cpu_deadline)
            X_fold_train = X_train.iloc[fold_train_idx]
            y_fold_train = y_train[fold_train_idx]
            X_fold_val = X_train.iloc[fold_val_idx]
            y_fold_val = y_train[fold_val_idx]

            pipeline, _ = fit_serving_pipeline_from_config(
                X_fit=X_fold_train,
                y_fit=y_fold_train,
                model_family=model_family,
                task_type=task_type,
                params=params,
                preprocessing=preprocessing,
                random_seed=random_seed,
                pipeline_spec=pipeline_spec,
                modality=modality,
                fit_counter=fit_counter,
                local_fit_counter=local_fit_counter,
            )
            y_pred = pipeline.predict(X_fold_val)
            y_proba = (
                pipeline.predict_proba(X_fold_val)
                if hasattr(pipeline, "predict_proba") and task_type == "classification"
                else None
            )

            metrics = compute_metrics(
                y_fold_val,
                y_pred,
                task_type=task_type,
                y_proba=y_proba,
                n_classes=n_classes,
            )
            score = metrics.get(primary_metric)
            if score is None or not math.isfinite(score):
                raise DatasetValidationError(
                    f"Primary metric '{primary_metric}' is undefined on CV fold for '{model_family}'."
                )
            fold_scores.append(float(score))

    return float(np.mean(fold_scores)), float(np.std(fold_scores))


def _fit_and_validate(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    model_family: ModelFamily,
    params: Dict[str, Any],
    preprocessing: PreprocessingConfig,
    random_seed: int,
    is_cancelled: Optional[Callable[[], bool]] = None,
    deadline: Optional[float] = None,
    cpu_deadline: Optional[float] = None,
    fit_counter: Optional[Dict[str, int]] = None,
    local_fit_counter: Optional[Dict[str, int]] = None,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
    modality: str = "tabular",
) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]], float, Dict[str, Any], Optional[TransformationValidationReport]]:
    """Fit on full training partition and evaluate once on validation (and unaugmented train) partitions."""
    _check_runtime_guards(is_cancelled=is_cancelled, deadline=deadline, cpu_deadline=cpu_deadline)
    n_classes = _infer_n_classes(y_train, task_type)
    with limit_numerical_threads(ESTIMATOR_N_JOBS):
        pipeline, prep_report = fit_serving_pipeline_from_config(
            X_fit=X_train,
            y_fit=y_train,
            model_family=model_family,
            task_type=task_type,
            params=params,
            preprocessing=preprocessing,
            random_seed=random_seed,
            pipeline_spec=pipeline_spec,
            modality=modality,
            fit_counter=fit_counter,
            local_fit_counter=local_fit_counter,
        )
        y_pred = pipeline.predict(X_val)
        y_proba = (
            pipeline.predict_proba(X_val)
            if hasattr(pipeline, "predict_proba") and task_type == "classification"
            else None
        )
        y_tr_pred = pipeline.predict(X_train)
        y_tr_proba = (
            pipeline.predict_proba(X_train)
            if hasattr(pipeline, "predict_proba") and task_type == "classification"
            else None
        )

    train_metrics = compute_metrics(
        y_train,
        y_tr_pred,
        task_type=task_type,
        y_proba=y_tr_proba,
        n_classes=n_classes,
    )
    val_metrics = compute_metrics(
        y_val,
        y_pred,
        task_type=task_type,
        y_proba=y_proba,
        n_classes=n_classes,
    )
    primary_score = val_metrics.get(primary_metric)
    if primary_score is None or not math.isfinite(primary_score):
        raise DatasetValidationError(
            f"Primary metric '{primary_metric}' is undefined on validation set for '{model_family}'."
        )
    error_analysis = compute_validation_error_analysis(
        y_val,
        y_pred,
        task_type=task_type,
        y_proba=y_proba,
        X_val=X_val,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        primary_metric=primary_metric,
    )
    return train_metrics, val_metrics, float(primary_score), error_analysis, prep_report


def train_candidate(
    candidate_id: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    model_family: ModelFamily,
    params: Optional[Dict[str, Any]] = None,
    preprocessing: Optional[PreprocessingConfig] = None,
    cv_folds: int = 5,
    random_seed: int = 42,
    is_cancelled: Optional[Callable[[], bool]] = None,
    deadline: Optional[float] = None,
    cpu_deadline: Optional[float] = None,
    fit_counter: Optional[Dict[str, int]] = None,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
    modality: str = "tabular",
    hypothesis: Optional[Dict[str, Any]] = None,
) -> CandidateResult:
    """Train and evaluate a single candidate configuration without tuning."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    prep = preprocessing or PreprocessingConfig()
    hyperparams = dict(params or {})
    local_counter: Dict[str, int] = {"attempted_fits": 0}

    cv = create_cv_splitter(task_type=task_type, n_splits=cv_folds, random_seed=random_seed, y_train=y_train)
    effective_folds = cv.get_n_splits(X_train, y_train)

    cv_mean, cv_std = evaluate_cv(
        X_train=X_train,
        y_train=y_train,
        task_type=task_type,
        primary_metric=primary_metric,
        model_family=model_family,
        params=hyperparams,
        preprocessing=prep,
        cv_folds=effective_folds,
        random_seed=random_seed,
        is_cancelled=is_cancelled,
        deadline=deadline,
        cpu_deadline=cpu_deadline,
        fit_counter=fit_counter,
        local_fit_counter=local_counter,
        pipeline_spec=pipeline_spec,
        modality=modality,
    )
    train_metrics, val_metrics, primary_val_score, error_analysis, prep_report = _fit_and_validate(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type=task_type,
        primary_metric=primary_metric,
        model_family=model_family,
        params=hyperparams,
        preprocessing=prep,
        random_seed=random_seed,
        is_cancelled=is_cancelled,
        deadline=deadline,
        cpu_deadline=cpu_deadline,
        fit_counter=fit_counter,
        local_fit_counter=local_counter,
        pipeline_spec=pipeline_spec,
        modality=modality,
    )
    elapsed = round(time.perf_counter() - t0, 4)
    cpu_elapsed = round(time.process_time() - c0, 4)
    complexity = compute_pipeline_complexity(spec=pipeline_spec, preprocessing=prep if pipeline_spec is None else None)
    fp = compute_candidate_fingerprint(
        model_family=model_family,
        preprocessing=prep,
        pipeline_spec=pipeline_spec,
        hyperparameters=hyperparams,
    )
    mem_peak = (
        max([s.peak_traced_memory_bytes for s in prep_report.steps] + [prep_report.estimated_memory_bytes])
        if prep_report is not None
        else 0
    )

    return CandidateResult(
        candidate_id=candidate_id,
        model_family=model_family,
        is_baseline=(model_family == "dummy_baseline"),
        preprocessing=prep,
        pipeline_spec=pipeline_spec.model_dump() if pipeline_spec is not None else None,
        pipeline_fingerprint=fp,
        reference_estimator=model_family,
        hypothesis=hypothesis,
        preprocessing_validation=_summarize_validation_report(prep_report) if prep_report is not None else None,
        hyperparameters=hyperparams,
        n_trials=1,
        cv_mean_score=round(cv_mean, 6),
        cv_std_score=round(cv_std, 6),
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        primary_val_score=round(primary_val_score, 6),
        fit_time_seconds=elapsed,
        cpu_time_seconds=cpu_elapsed,
        estimator_fits=local_counter["attempted_fits"],
        memory_peak_bytes=mem_peak,
        transformation_complexity=complexity,
        error_analysis=error_analysis,
    )


def tune_candidate(
    candidate_id: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    model_family: ModelFamily,
    n_trials: int = 10,
    preprocessing: Optional[PreprocessingConfig] = None,
    tune_preprocessing: bool = False,
    cv_folds: int = 5,
    random_seed: int = 42,
    is_cancelled: Optional[Callable[[], bool]] = None,
    deadline: Optional[float] = None,
    cpu_deadline: Optional[float] = None,
    fit_counter: Optional[Dict[str, int]] = None,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
    modality: str = "tabular",
    hypothesis: Optional[Dict[str, Any]] = None,
) -> CandidateResult:
    """Tune hyperparameters (and optionally preprocessing) with Optuna using training CV folds only."""
    if model_family == "dummy_baseline" or n_trials <= 1 or (model_family == "linear_regression" and not tune_preprocessing):
        return train_candidate(
            candidate_id=candidate_id,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            task_type=task_type,
            primary_metric=primary_metric,
            model_family=model_family,
            params={},
            preprocessing=preprocessing,
            cv_folds=cv_folds,
            random_seed=random_seed,
            is_cancelled=is_cancelled,
            deadline=deadline,
            cpu_deadline=cpu_deadline,
            fit_counter=fit_counter,
            pipeline_spec=pipeline_spec,
            modality=modality,
            hypothesis=hypothesis,
        )

    _check_runtime_guards(is_cancelled=is_cancelled, deadline=deadline, cpu_deadline=cpu_deadline)
    t0 = time.perf_counter()
    c0 = time.process_time()
    prep = preprocessing or PreprocessingConfig()
    local_counter: Dict[str, int] = {"attempted_fits": 0}
    cv = create_cv_splitter(task_type=task_type, n_splits=cv_folds, random_seed=random_seed, y_train=y_train)
    effective_folds = cv.get_n_splits(X_train, y_train)
    direction = get_metric_direction(primary_metric)
    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(direction=direction, sampler=sampler)

    seen_configs: Dict[str, Tuple[float, float]] = {}
    opt_state: Dict[str, Any] = {
        "best_cv": None,
        "stale_unique": 0,
        "unique_count": 0,
        "consecutive_dups": 0,
    }
    min_warmup = min(4, max(3, int(n_trials) // 2))

    def objective(trial: optuna.Trial) -> float:
        _check_runtime_guards(is_cancelled=is_cancelled, deadline=deadline, cpu_deadline=cpu_deadline)
        trial_prep = (
            suggest_joint_preprocessing(
                trial=trial,
                X_sample=X_train,
                y_sample=y_train,
                model_family=model_family,
                task_type=task_type,
                base_config=prep,
            )
            if tune_preprocessing
            else prep
        )
        trial_params = suggest_hyperparameters(trial, model_family=model_family, task_type=task_type)
        cfg_key = json.dumps(
            {
                "params": trial_params,
                "prep": trial_prep.model_dump() if pipeline_spec is None else None,
                "spec": pipeline_spec.model_dump() if pipeline_spec is not None else None,
            },
            sort_keys=True,
            default=str,
        )
        if cfg_key in seen_configs:
            cv_mean, cv_std = seen_configs[cfg_key]
            trial.set_user_attr("cache_hit", True)
            opt_state["consecutive_dups"] += 1
            if opt_state["consecutive_dups"] >= 3 and opt_state["unique_count"] >= 2:
                study.stop()
        else:
            opt_state["consecutive_dups"] = 0
            opt_state["unique_count"] += 1
            cv_mean, cv_std = evaluate_cv(
                X_train=X_train,
                y_train=y_train,
                task_type=task_type,
                primary_metric=primary_metric,
                model_family=model_family,
                params=trial_params,
                preprocessing=trial_prep,
                cv_folds=effective_folds,
                random_seed=random_seed,
                is_cancelled=is_cancelled,
                deadline=deadline,
                cpu_deadline=cpu_deadline,
                fit_counter=fit_counter,
                local_fit_counter=local_counter,
                pipeline_spec=pipeline_spec,
                modality=modality,
            )
            seen_configs[cfg_key] = (cv_mean, cv_std)
            prev_best_cv = opt_state["best_cv"]
            if prev_best_cv is None:
                opt_state["best_cv"] = cv_mean
                opt_state["stale_unique"] = 0
            elif is_better_score(cv_mean, prev_best_cv, primary_metric) and abs(cv_mean - prev_best_cv) > 1e-4:
                opt_state["best_cv"] = cv_mean
                opt_state["stale_unique"] = 0
            else:
                opt_state["stale_unique"] += 1
            if opt_state["unique_count"] >= min_warmup and opt_state["stale_unique"] >= 4:
                study.stop()

        trial.set_user_attr("cv_std", cv_std)
        trial.set_user_attr("preprocessing_dict", trial_prep.model_dump())
        trial.set_user_attr("hyperparameters", dict(trial_params))
        return cv_mean

    timeouts: List[float] = []
    if deadline is not None:
        timeouts.append(max(0.01, deadline - time.monotonic()))
    if cpu_deadline is not None:
        timeouts.append(max(0.01, cpu_deadline - time.process_time()))
    timeout = min(timeouts) if timeouts else None

    with limit_numerical_threads(ESTIMATOR_N_JOBS):
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=OPTUNA_N_JOBS)

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        _check_runtime_guards(is_cancelled=is_cancelled, deadline=deadline, cpu_deadline=cpu_deadline)
        raise DatasetValidationError(f"Optuna tuning for '{model_family}' completed zero valid trials.")

    best_params = dict(study.best_trial.user_attrs.get("hyperparameters", study.best_trial.params))
    best_prep_dict = study.best_trial.user_attrs.get("preprocessing_dict")
    best_prep = PreprocessingConfig.model_validate(best_prep_dict) if best_prep_dict else prep
    best_cv_mean = float(study.best_trial.value)
    best_cv_std = float(study.best_trial.user_attrs.get("cv_std", 0.0))

    train_metrics, val_metrics, primary_val_score, error_analysis, prep_report = _fit_and_validate(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type=task_type,
        primary_metric=primary_metric,
        model_family=model_family,
        params=best_params,
        preprocessing=best_prep,
        random_seed=random_seed,
        is_cancelled=is_cancelled,
        deadline=deadline,
        cpu_deadline=cpu_deadline,
        fit_counter=fit_counter,
        local_fit_counter=local_counter,
        pipeline_spec=pipeline_spec,
        modality=modality,
    )
    elapsed = round(time.perf_counter() - t0, 4)
    cpu_elapsed = round(time.process_time() - c0, 4)
    complexity = compute_pipeline_complexity(spec=pipeline_spec, preprocessing=best_prep if pipeline_spec is None else None)
    fp = compute_candidate_fingerprint(
        model_family=model_family,
        preprocessing=best_prep,
        pipeline_spec=pipeline_spec,
        hyperparameters=best_params,
        tune_preprocessing=tune_preprocessing,
        n_trials=len(completed_trials),
    )

    return CandidateResult(
        candidate_id=candidate_id,
        model_family=model_family,
        is_baseline=False,
        preprocessing=best_prep,
        pipeline_spec=pipeline_spec.model_dump() if pipeline_spec is not None else None,
        pipeline_fingerprint=fp,
        reference_estimator=model_family,
        hypothesis=hypothesis,
        preprocessing_validation=_summarize_validation_report(prep_report) if prep_report is not None else None,
        hyperparameters=best_params,
        n_trials=len(completed_trials),
        cv_mean_score=round(best_cv_mean, 6),
        cv_std_score=round(best_cv_std, 6),
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        primary_val_score=round(primary_val_score, 6),
        fit_time_seconds=elapsed,
        cpu_time_seconds=cpu_elapsed,
        estimator_fits=local_counter["attempted_fits"],
        transformation_complexity=complexity,
        error_analysis=error_analysis,
    )


def compare_candidates(
    results: List[CandidateResult],
    primary_metric: PrimaryMetric,
) -> List[CandidateResult]:
    """Rank candidate results by primary validation metric."""
    if not results:
        raise DatasetValidationError("No candidate results to compare.")

    reverse = get_metric_direction(primary_metric) == "maximize"
    return sorted(
        results,
        key=lambda r: (r.primary_val_score, r.candidate_id),
        reverse=reverse,
    )


def select_best_pipeline_candidate(
    results: List[CandidateResult],
    primary_metric: PrimaryMetric,
    tolerance: float = 0.002,
) -> CandidateResult:
    """Select the strongest pipeline, preferring simpler/lower-variance configs on near-ties."""
    ranked = compare_candidates(results, primary_metric=primary_metric)
    top = ranked[0]
    if tolerance <= 0.0:
        return top
    near_ties = [
        r
        for r in ranked
        if abs(float(r.primary_val_score) - float(top.primary_val_score)) <= float(tolerance)
    ]
    if len(near_ties) == 1:
        return top
    return min(
        near_ties,
        key=lambda r: (
            int(r.transformation_complexity),
            round(float(r.cv_std_score), 6),
            round(float(r.cpu_time_seconds), 4),
            r.candidate_id,
        ),
    )


def run_deterministic_pipeline(
    df: pd.DataFrame,
    train_indices: List[int],
    val_indices: List[int],
    config: DeterministicRunConfig,
    fit_counter: Optional[Dict[str, int]] = None,
) -> DeterministicRunResult:
    """Run the complete non-agentic Phase 2 ML pipeline without touching test data."""
    t0 = time.perf_counter()
    tracker = fit_counter if fit_counter is not None else {"attempted_fits": 0}
    deadline = (
        time.monotonic() + config.max_wall_clock_seconds
        if config.max_wall_clock_seconds is not None
        else None
    )

    X_train = df.iloc[train_indices][config.feature_columns]
    X_val = df.iloc[val_indices][config.feature_columns]
    y_train, y_val = _prepare_targets(
        df.iloc[train_indices][config.target_column],
        df.iloc[val_indices][config.target_column],
        task_type=config.task_type,
    )

    results: List[CandidateResult] = []

    baseline = train_candidate(
        candidate_id="cand_0_dummy_baseline",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task_type=config.task_type,
        primary_metric=config.primary_metric,
        model_family="dummy_baseline",
        preprocessing=config.preprocessing,
        cv_folds=config.cv_folds,
        random_seed=config.random_seed,
        deadline=deadline,
        fit_counter=tracker,
    )
    results.append(baseline)

    for idx, family in enumerate(get_candidate_families(config.task_type, include_baseline=False), start=1):
        res = tune_candidate(
            candidate_id=f"cand_{idx}_{family}",
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            task_type=config.task_type,
            primary_metric=config.primary_metric,
            model_family=family,
            n_trials=config.tuning_trials_per_model,
            preprocessing=config.preprocessing,
            cv_folds=config.cv_folds,
            random_seed=config.random_seed,
            deadline=deadline,
            fit_counter=tracker,
        )
        results.append(res)

    leaderboard = compare_candidates(results, primary_metric=config.primary_metric)
    best_candidate = leaderboard[0]
    beats_baseline = is_better_score(
        best_candidate.primary_val_score,
        baseline.primary_val_score,
        config.primary_metric,
    )

    return DeterministicRunResult(
        task_type=config.task_type,
        primary_metric=config.primary_metric,
        metric_direction=get_metric_direction(config.primary_metric),
        baseline_score=baseline.primary_val_score,
        best_candidate=best_candidate,
        beats_baseline=beats_baseline,
        leaderboard=leaderboard,
        total_runtime_seconds=round(time.perf_counter() - t0, 4),
        total_estimator_fits=tracker["attempted_fits"],
    )


def select_top_preprocessing_configs(
    candidates: List[Dict[str, Any]],
    raw_baseline: Optional[Dict[str, Any]],
    primary_metric: PrimaryMetric,
    max_pipelines: int = 2,
) -> List[Dict[str, Any]]:
    """Return top validated preprocessing configs plus retained minimal baseline for cross-estimator evaluation."""
    non_baseline = [c for c in candidates if not c.get("is_baseline")]
    selected: List[Dict[str, Any]] = []
    seen_prep_keys = set()

    if non_baseline:
        parsed = [CandidateResult.model_validate(c) for c in non_baseline]
        ranked = compare_candidates(parsed, primary_metric=primary_metric)
        for cand in ranked:
            prep_key = json.dumps(
                cand.pipeline_spec if cand.pipeline_spec is not None else cand.preprocessing.model_dump(),
                sort_keys=True,
                default=str,
            )
            if prep_key not in seen_prep_keys:
                seen_prep_keys.add(prep_key)
                selected.append(
                    {
                        "label": f"best_phase4_{cand.candidate_id}",
                        "preprocessing": cand.preprocessing,
                        "pipeline_spec": PreprocessingPipelineSpec.model_validate(cand.pipeline_spec)
                        if cand.pipeline_spec is not None
                        else None,
                    }
                )
            if len(selected) >= max(1, max_pipelines - 1):
                break

    if raw_baseline is not None:
        raw_cand = CandidateResult.model_validate(raw_baseline)
        raw_key = json.dumps(
            raw_cand.pipeline_spec if raw_cand.pipeline_spec is not None else raw_cand.preprocessing.model_dump(),
            sort_keys=True,
            default=str,
        )
        if raw_key not in seen_prep_keys:
            seen_prep_keys.add(raw_key)
            selected.append(
                {
                    "label": "minimal_baseline_retained",
                    "preprocessing": raw_cand.preprocessing,
                    "pipeline_spec": PreprocessingPipelineSpec.model_validate(raw_cand.pipeline_spec)
                    if raw_cand.pipeline_spec is not None
                    else None,
                }
            )
    elif not selected:
        selected.append(
            {
                "label": "minimal_baseline_default",
                "preprocessing": PreprocessingConfig(),
                "pipeline_spec": None,
            }
        )
    return selected[:max_pipelines]


def run_phase5_selective_refinement(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    candidates: List[Dict[str, Any]],
    raw_baseline: Optional[Dict[str, Any]],
    signal_diagnostics: Optional[Dict[str, Any]] = None,
    unresolved_issues: Optional[List[str]] = None,
    cv_folds: int = 5,
    random_seed: int = 42,
    remaining_candidates: int = 4,
    remaining_tuning_trials: int = 8,
    has_unresolved_critical_defect: bool = False,
    baseline_gate_passed: bool = True,
    is_cancelled: Optional[Callable[[], bool]] = None,
    deadline: Optional[float] = None,
    cpu_deadline: Optional[float] = None,
    fit_counter: Optional[Dict[str, int]] = None,
    modality: str = "tabular",
    max_families: int = 3,
    enable_hpo: bool = True,
) -> Dict[str, Any]:
    """Evaluate selective promising model families across top Phase 4 & minimal preprocessing, plus targeted HPO."""
    updated = [dict(c) for c in candidates]
    if remaining_candidates <= 0 or not baseline_gate_passed:
        parsed_all = [CandidateResult.model_validate(c) for c in updated] if updated else []
        best = select_best_pipeline_candidate(parsed_all, primary_metric=primary_metric).model_dump() if parsed_all else None
        return {
            "candidates": updated,
            "best_candidate": best,
            "new_candidates_evaluated": 0,
            "tuning_trials_used": 0,
            "hpo_skipped_reason": "Baseline gate not met or candidate budget exhausted." if not baseline_gate_passed else "Candidate budget exhausted.",
            "selected_families": [],
            "evaluated_pipelines": [],
        }

    existing_fps = {
        str(c["pipeline_fingerprint"])
        for c in updated
        if c.get("pipeline_fingerprint")
    }
    for c in updated:
        c_prep = PreprocessingConfig.model_validate(c["preprocessing"])
        c_spec = PreprocessingPipelineSpec.model_validate(c["pipeline_spec"]) if c.get("pipeline_spec") else None
        existing_fps.add(
            compute_candidate_fingerprint(
                model_family=str(c["model_family"]),
                preprocessing=c_prep,
                pipeline_spec=c_spec,
                hyperparameters=c.get("hyperparameters") or {},
                tune_preprocessing=False,
                n_trials=int(c.get("n_trials", 1)),
            )
        )

    imbalance_ratio = 1.0
    if task_type == "classification" and len(y_train) > 0:
        _, cnts = np.unique(y_train, return_counts=True)
        if cnts.size:
            imbalance_ratio = float(cnts.max() / max(int(cnts.min()), 1))

    families = select_promising_model_families(
        task_type=task_type,
        n_rows=len(X_train),
        n_features=len(X_train.columns),
        prior_candidates=updated,
        has_high_dim=(len(X_train.columns) > 40 or modality == "image_archive"),
        imbalance_ratio=imbalance_ratio,
        max_families=max_families,
    )
    prep_configs = select_top_preprocessing_configs(
        candidates=updated,
        raw_baseline=raw_baseline,
        primary_metric=primary_metric,
        max_pipelines=2,
    )

    new_evals = 0
    trials_used = 0
    evaluated_pipelines: List[str] = []

    for p_cfg in prep_configs:
        prep = p_cfg["preprocessing"]
        spec = p_cfg["pipeline_spec"]
        for fam in families:
            if new_evals >= remaining_candidates or trials_used >= remaining_tuning_trials:
                break
            if is_cancelled and is_cancelled():
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            if cpu_deadline is not None and time.process_time() >= cpu_deadline:
                break
            fp = compute_candidate_fingerprint(
                model_family=fam,
                preprocessing=prep,
                pipeline_spec=spec,
                hyperparameters={},
                tune_preprocessing=False,
                n_trials=1,
            )
            if fp in existing_fps:
                continue
            cand_id = f"phase5_{len(updated)}_{fam}"
            try:
                res = train_candidate(
                    candidate_id=cand_id,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    task_type=task_type,
                    primary_metric=primary_metric,
                    model_family=fam,
                    params={},
                    preprocessing=prep,
                    cv_folds=cv_folds,
                    random_seed=random_seed,
                    is_cancelled=is_cancelled,
                    deadline=deadline,
                    cpu_deadline=cpu_deadline,
                    fit_counter=fit_counter,
                    pipeline_spec=spec,
                    modality=modality,
                )
            except (RunCancelledError, WallClockTimeoutError, CPUBudgetExhaustedError):
                break
            except Exception:
                continue
            existing_fps.add(fp)
            updated.append(res.model_dump())
            new_evals += 1
            trials_used += 1
            evaluated_pipelines.append(f"{fam}@{p_cfg['label']}")

    hpo_skipped_reason: Optional[str] = None
    hpo_ran = False
    if not enable_hpo:
        hpo_skipped_reason = "HPO disabled by configuration."
    elif has_unresolved_critical_defect:
        hpo_skipped_reason = "Blocked HPO: unresolved critical data defects explain error regime."
    elif remaining_candidates - new_evals < 1 or remaining_tuning_trials - trials_used < 3:
        hpo_skipped_reason = "Insufficient remaining search budget for selective HPO."
    else:
        parsed_now = [CandidateResult.model_validate(c) for c in updated if not c.get("is_baseline")]
        if parsed_now:
            top_cand = select_best_pipeline_candidate(parsed_now, primary_metric=primary_metric)
            if top_cand.model_family not in ("dummy_baseline", "linear_regression"):
                hpo_trials = min(5, max(3, remaining_tuning_trials - trials_used))
                top_spec = PreprocessingPipelineSpec.model_validate(top_cand.pipeline_spec) if top_cand.pipeline_spec else None
                fp_tuned = compute_candidate_fingerprint(
                    model_family=top_cand.model_family,
                    preprocessing=top_cand.preprocessing,
                    pipeline_spec=top_spec,
                    hyperparameters={},
                    tune_preprocessing=False,
                    n_trials=hpo_trials,
                )
                if fp_tuned not in existing_fps:
                    try:
                        tuned = tune_candidate(
                            candidate_id=f"phase5_{len(updated)}_{top_cand.model_family}_tuned",
                            X_train=X_train,
                            y_train=y_train,
                            X_val=X_val,
                            y_val=y_val,
                            task_type=task_type,
                            primary_metric=primary_metric,
                            model_family=top_cand.model_family,
                            n_trials=hpo_trials,
                            preprocessing=top_cand.preprocessing,
                            tune_preprocessing=False,
                            cv_folds=cv_folds,
                            random_seed=random_seed,
                            is_cancelled=is_cancelled,
                            deadline=deadline,
                            cpu_deadline=cpu_deadline,
                            fit_counter=fit_counter,
                            pipeline_spec=top_spec,
                            modality=modality,
                        )
                        existing_fps.add(fp_tuned)
                        updated.append(tuned.model_dump())
                        new_evals += 1
                        trials_used += tuned.n_trials
                        hpo_ran = True
                    except (RunCancelledError, WallClockTimeoutError, CPUBudgetExhaustedError):
                        hpo_skipped_reason = "Runtime budget reached before HPO completion."
                    except Exception as exc:
                        hpo_skipped_reason = f"Selective HPO skipped due to fit guard: {exc}"

    parsed_final = [CandidateResult.model_validate(c) for c in updated] if updated else []
    best_final = (
        select_best_pipeline_candidate(parsed_final, primary_metric=primary_metric).model_dump()
        if parsed_final
        else None
    )
    return {
        "candidates": updated,
        "best_candidate": best_final,
        "new_candidates_evaluated": new_evals,
        "tuning_trials_used": trials_used,
        "selected_families": families,
        "evaluated_pipelines": evaluated_pipelines,
        "hpo_ran": hpo_ran,
        "hpo_skipped_reason": hpo_skipped_reason,
    }
