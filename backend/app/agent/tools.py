from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.ml.candidates import get_candidate_families
from app.ml.capability_registry import default_capability_registry
from app.ml.cleaners import PreprocessingValidationError
from app.ml.diagnostics import compute_baseline_improvement
from app.ml.engine import compare_candidates, train_candidate, tune_candidate
from app.ml.pipeline_builder import ComposablePreprocessingPipeline
from app.ml.preprocessing import split_feature_roles
from app.schemas.agent import PreprocessingHypothesis
from app.schemas.dataset import PrimaryMetric, TaskType
from app.schemas.ml import CandidateResult, ModelFamily, PreprocessingConfig
from app.schemas.preprocessing import PreprocessingPipelineSpec

_DEFAULT_PREPROCESSING_DICT = PreprocessingConfig().model_dump()


def compute_preprocessing_diff(preprocessing: Union[PreprocessingConfig, Dict[str, Any]]) -> Dict[str, Any]:
    """Return only preprocessing fields that differ from default minimal preprocessing."""
    data = (
        preprocessing.model_dump()
        if isinstance(preprocessing, PreprocessingConfig)
        else PreprocessingConfig.model_validate(preprocessing).model_dump()
    )
    return {k: v for k, v in data.items() if _DEFAULT_PREPROCESSING_DICT.get(k) != v}


def summarize_probe_verdict(
    candidate: Dict[str, Any],
    raw_baseline: Optional[Dict[str, Any]],
    dummy_baseline: Optional[Dict[str, Any]],
    primary_metric: PrimaryMetric,
    tolerance: float = 0.002,
) -> Dict[str, Any]:
    """Compare candidate score against locked raw-feature and dummy baselines cleanly."""
    cand_score = float(candidate.get("primary_val_score", 0.0))
    delta_raw = (
        compute_baseline_improvement(cand_score, float(raw_baseline["primary_val_score"]), primary_metric)
        if raw_baseline is not None
        else None
    )
    delta_dummy = (
        compute_baseline_improvement(cand_score, float(dummy_baseline["primary_val_score"]), primary_metric)
        if dummy_baseline is not None
        else None
    )
    verdict = "uncompared"
    if delta_raw is not None:
        if delta_raw > tolerance:
            verdict = "improves_raw_baseline"
        elif delta_raw < -tolerance:
            verdict = "worse_than_raw_baseline"
        else:
            verdict = "ties_raw_baseline"
    elif delta_dummy is not None:
        verdict = "improves_dummy_baseline" if delta_dummy > tolerance else "no_dummy_gain"
    return {
        "delta_vs_raw_baseline": delta_raw,
        "delta_vs_dummy_baseline": delta_dummy,
        "verdict": verdict,
        "preprocessing_diff": compute_preprocessing_diff(candidate.get("preprocessing") or {}),
    }


class ToolValidationError(ValueError):
    """Raised when an agent tool call fails server-side schema or budget validation."""


class TrainCandidateInput(BaseModel):
    model_family: ModelFamily
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None
    hypothesis: Optional[PreprocessingHypothesis] = None


class EvaluatePipelineInput(BaseModel):
    """Typed Phase 4 input evaluating a registry-backed preprocessing pipeline with an evidence-backed hypothesis."""

    pipeline_spec: PreprocessingPipelineSpec
    reference_estimator: ModelFamily = "logistic_regression"
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    hypothesis: PreprocessingHypothesis


class TuneCandidateInput(BaseModel):
    model_family: ModelFamily
    n_trials: int = Field(default=5, ge=2, le=50)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None
    hypothesis: Optional[PreprocessingHypothesis] = None
    tune_preprocessing: bool = False


class ToolRegistry:
    """Allowlisted, server-validated ML tool executor wrapping Phase 2/3 composable pipelines and CV engine."""

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        task_type: TaskType,
        primary_metric: PrimaryMetric,
        cv_folds: int = 5,
        random_seed: int = 42,
        is_cancelled: Optional[Callable[[], bool]] = None,
        deadline: Optional[float] = None,
        cpu_deadline: Optional[float] = None,
        fit_counter: Optional[Dict[str, int]] = None,
        modality: str = "tabular",
    ) -> None:
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.task_type = task_type
        self.primary_metric = primary_metric
        self.cv_folds = cv_folds
        self.random_seed = random_seed
        self.is_cancelled = is_cancelled
        self.deadline = deadline
        self.cpu_deadline = cpu_deadline
        self.fit_counter: Dict[str, int] = fit_counter if fit_counter is not None else {"attempted_fits": 0}
        self.modality = modality
        self._allowed_families = set(
            get_candidate_families(task_type, include_baseline=True, include_instance_based=True)
        )

    def validate_expensive_transforms(
        self,
        model_family: ModelFamily,
        preprocessing: PreprocessingConfig,
        require_justification: bool = True,
        prior_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Prevent stacking unnecessary heavy transforms without experimental justification."""
        if not require_justification or model_family == "dummy_baseline":
            return
        n_rows, n_cols = self.X_train.shape
        num_cols, _, _ = split_feature_roles(self.X_train)
        n_num = len(num_cols)
        is_tree = model_family in ("decision_tree", "random_forest", "xgboost")

        heavy_flags = [
            preprocessing.numeric_transform in ("yeo_johnson", "quantile_normal"),
            preprocessing.feature_interactions == "poly_degree2",
            preprocessing.feature_selection == "kbest_mi" and n_cols > 50,
            preprocessing.pca_components is not None,
        ]
        if sum(1 for f in heavy_flags if f) >= 3:
            raise ToolValidationError(
                "Transform guard: cannot combine >= 3 expensive preprocessing transforms simultaneously "
                "(numeric_transform, poly_degree2, kbest_mi, PCA). Validate targeted single transforms first."
            )
        if preprocessing.collinearity_threshold is not None and n_num < 2:
            raise ToolValidationError(
                "Transform guard: 'collinearity_threshold' requires at least 2 numeric columns."
            )
        if (
            n_cols > 50
            and preprocessing.feature_selection in ("kbest_mi", "kbest_f")
            and preprocessing.pca_components is not None
        ):
            raise ToolValidationError(
                "Transform guard: do not combine supervised SelectKBest and PCA in the same pipeline without justification; "
                "use one dimensionality reduction method at a time."
            )
        if (
            is_tree
            and preprocessing.pca_components is None
            and preprocessing.numeric_transform in ("yeo_johnson", "quantile_normal")
            and n_num > 100
            and n_rows * n_num >= 40_000
        ):
            raise ToolValidationError(
                f"Transform guard: '{preprocessing.numeric_transform}' is monotonic and invariant for tree splits in "
                f"'{model_family}' without PCA on wide datasets ({n_rows}x{n_num}); omit numeric_transform."
            )
        if (
            n_cols > 150
            and n_rows >= 300
            and preprocessing.feature_selection == "kbest_mi"
            and prior_candidates is not None
        ):
            has_simpler_family = any(c.get("model_family") == model_family for c in prior_candidates)
            if not has_simpler_family:
                raise ToolValidationError(
                    f"Transform guard: evaluate '{model_family}' without slow high-dimensional kbest_mi first "
                    f"(or use faster 'kbest_f' / 'variance') before trying mutual-information selection."
                )

        aug = getattr(preprocessing, "augmentation", "none")
        if aug != "none":
            if self.task_type == "regression" and aug in ("minority_oversample", "minority_jitter", "image_spatial"):
                raise ToolValidationError(f"Augmentation '{aug}' is only supported for classification tasks.")
            if aug == "image_spatial":
                has_grid = any(str(c).startswith("grid_") and str(c)[5:].isdigit() for c in self.X_train.columns)
                if not has_grid:
                    raise ToolValidationError("Augmentation 'image_spatial' requires extracted 'grid_*' image features.")
            if len(self.X_train) > 50_000:
                raise ToolValidationError(
                    f"Resource guard: training augmentation '{aug}' disabled above 50,000 rows (got {len(self.X_train)})."
                )

    def estimate_trial_cost(
        self,
        model_family: ModelFamily,
        preprocessing: PreprocessingConfig,
        prior_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[float, float]:
        """Estimate (wall_seconds_per_trial, cpu_seconds_per_trial) from observed runs and dimensions."""
        prior = prior_candidates or []
        same_fam = [c for c in prior if c.get("model_family") == model_family and c.get("estimator_fits", 0) > 0]
        if same_fam:
            latest = same_fam[-1]
            n_trials_prev = max(int(latest.get("n_trials", 1)), 1)
            prev_wall = max(float(latest.get("fit_time_seconds", 0.05)) / n_trials_prev, 0.02)
            prev_cpu = max(float(latest.get("cpu_time_seconds", prev_wall)) / n_trials_prev, 0.02)
            prev_prep = latest.get("preprocessing") or {}
            extra = 0.0
            if preprocessing.feature_selection == "kbest_mi" and prev_prep.get("feature_selection") != "kbest_mi":
                extra += 0.0012 * len(self.X_train) * max(len(self.X_train.columns), 1) / 1000.0 * (self.cv_folds + 1)
            if preprocessing.numeric_transform in ("yeo_johnson", "quantile_normal") and prev_prep.get("numeric_transform") in ("none", None):
                extra += 0.0005 * len(self.X_train) * max(len(self.X_train.columns), 1) / 1000.0 * (self.cv_folds + 1)
            return round(prev_wall + extra, 4), round(prev_cpu + extra, 4)

        n_rows, n_cols = self.X_train.shape
        eff_cols = n_cols
        if preprocessing.feature_selection in ("kbest_mi", "kbest_f") and preprocessing.select_k is not None:
            eff_cols = min(eff_cols, preprocessing.select_k)
        if preprocessing.pca_components is not None:
            eff_cols = min(eff_cols, preprocessing.pca_components)
        cells_k = (n_rows * max(eff_cols, 1)) / 1000.0
        family_weight = {
            "dummy_baseline": 0.0005,
            "logistic_regression": 0.004,
            "linear_regression": 0.002,
            "ridge": 0.002,
            "lasso": 0.003,
            "decision_tree": 0.004,
            "knn": 0.008,
            "svm": 0.015,
            "random_forest": 0.020,
            "xgboost": 0.025,
        }.get(model_family, 0.015)
        n_fits = self.cv_folds + 1
        base_sec = max(0.03, cells_k * family_weight * n_fits)
        if preprocessing.feature_selection == "kbest_mi":
            base_sec += 0.0012 * (n_rows * n_cols / 1000.0) * n_fits
        if preprocessing.numeric_transform in ("yeo_johnson", "quantile_normal"):
            base_sec += 0.0005 * (n_rows * n_cols / 1000.0) * n_fits
        if getattr(preprocessing, "augmentation", "none") != "none":
            base_sec *= 1.6
        return round(base_sec, 4), round(base_sec, 4)

    def allocate_progressive_trials(
        self,
        model_family: ModelFamily,
        requested_trials: int,
        remaining_trials_budget: int,
        est_wall_per_trial: float,
        est_cpu_per_trial: float,
        wall_for_search: float,
        cpu_for_search: float,
        prior_candidates: Optional[List[Dict[str, Any]]] = None,
        primary_metric: Optional[PrimaryMetric] = None,
        best_val_score: Optional[float] = None,
        min_baseline_improvement: float = 0.005,
    ) -> Tuple[int, Optional[str]]:
        """Allocate tuning trials progressively based on measured trial cost and remaining headroom."""
        prior = prior_candidates or []
        max_by_wall = int(wall_for_search // max(est_wall_per_trial, 0.01))
        max_by_cpu = int(cpu_for_search // max(est_cpu_per_trial, 0.01))
        affordable = min(remaining_trials_budget, max_by_wall, max_by_cpu)
        if affordable < 2:
            return 0, (
                f"Insufficient remaining search budget for >=2 trials of '{model_family}' "
                f"(est {est_cpu_per_trial:.2f}s CPU/trial, cpu_for_search={cpu_for_search:.1f}s, "
                f"wall_for_search={wall_for_search:.1f}s)."
            )

        bounded = min(requested_trials, affordable)
        prior_tuned = [
            c
            for c in prior
            if c.get("model_family") == model_family
            and (int(c.get("n_trials", 1)) > 1 or str(c.get("candidate_id", "")).endswith(("_tuned", "_joint_tuned")))
        ]
        note: Optional[str] = None

        is_heavy = est_cpu_per_trial >= 0.5 or est_wall_per_trial >= 0.5
        if is_heavy:
            half_budget_cap = max(
                2,
                min(
                    int((0.45 * cpu_for_search) // max(est_cpu_per_trial, 0.01)) if est_cpu_per_trial > 0 else requested_trials,
                    int((0.45 * wall_for_search) // max(est_wall_per_trial, 0.01)) if est_wall_per_trial > 0 else requested_trials,
                ),
            )
            stage_cap = 3 if (est_cpu_per_trial >= 4.0 and not prior_tuned) else (5 if not prior_tuned else 8)
            if primary_metric in ("f1", "accuracy", "precision", "recall", "roc_auc", "r2") and best_val_score is not None:
                headroom = max(0.0, 1.0 - float(best_val_score))
                if headroom <= min_baseline_improvement:
                    stage_cap = min(stage_cap, 4)

            new_bounded = min(bounded, max(2, half_budget_cap), stage_cap)
            if new_bounded < bounded:
                note = (
                    f"Progressive trial cap applied for '{model_family}': requested {requested_trials}, "
                    f"allocated {new_bounded} (est {est_cpu_per_trial:.2f}s CPU/trial)."
                )
                bounded = new_bounded
        elif bounded < requested_trials:
            note = (
                f"Capped trials for '{model_family}' from {requested_trials} to {bounded} "
                "to preserve finalization and remaining search budget."
            )

        return bounded, note

    def validate_model_family(self, model_family: ModelFamily) -> None:
        if model_family not in self._allowed_families:
            raise ToolValidationError(
                f"Model family '{model_family}' is not allowed for task '{self.task_type}'. "
                f"Allowed: {sorted(self._allowed_families)}"
            )

    def validate_candidate_resources(
        self,
        model_family: ModelFamily,
        preprocessing: PreprocessingConfig,
        tune_preprocessing: bool = False,
    ) -> None:
        """Enforce resource-aware restrictions using dataset dimensions and computational cost."""
        n_rows, n_cols = self.X_train.shape
        effective_cols = n_cols
        if preprocessing.feature_selection in ("kbest_mi", "kbest_f") and preprocessing.select_k is not None:
            effective_cols = min(effective_cols, preprocessing.select_k)
        if preprocessing.pca_components is not None:
            effective_cols = min(effective_cols, preprocessing.pca_components)
        cost_cells = n_rows * effective_cols

        if model_family == "svm":
            if n_rows > 15_000:
                raise ToolValidationError(
                    f"Resource restriction: 'svm' is limited to <= 15000 training rows (got {n_rows})."
                )
            if not tune_preprocessing and (not preprocessing.scale_numeric or preprocessing.scaler == "none"):
                raise ToolValidationError("Resource restriction: 'svm' requires numeric feature scaling.")
            if not tune_preprocessing and cost_cells > 2_500_000:
                raise ToolValidationError(
                    f"Resource restriction: 'svm' computational cost ({n_rows} rows x {effective_cols} cols = {cost_cells:,} cells) "
                    "exceeds 2,500,000; apply pca_components or feature_selection."
                )
        elif model_family == "knn":
            if n_rows > 25_000:
                raise ToolValidationError(
                    f"Resource restriction: 'knn' is limited to <= 25000 training rows (got {n_rows})."
                )
            if not tune_preprocessing and (not preprocessing.scale_numeric or preprocessing.scaler == "none"):
                raise ToolValidationError("Resource restriction: 'knn' requires numeric feature scaling.")
            if not tune_preprocessing and cost_cells > 4_000_000:
                raise ToolValidationError(
                    f"Resource restriction: 'knn' computational cost ({n_rows} rows x {effective_cols} cols = {cost_cells:,} cells) "
                    "exceeds 4,000,000; apply pca_components or feature_selection."
                )

    def validate_pipeline_spec(
        self,
        pipeline_spec: PreprocessingPipelineSpec,
        model_family: ModelFamily,
        prior_candidates: Optional[List[Dict[str, Any]]] = None,
        rejected_operations: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Validate Phase 2/3 composable pipeline compatibility, stacking guards, and resource bounds."""
        self.validate_model_family(model_family)
        if not pipeline_spec.steps:
            raise ToolValidationError("pipeline_spec must include at least one validated preprocessing step.")
        eff_spec = (
            pipeline_spec
            if pipeline_spec.task_type == self.task_type
            else pipeline_spec.model_copy(update={"task_type": self.task_type})
        )
        builder = ComposablePreprocessingPipeline(
            spec=eff_spec,
            registry=default_capability_registry,
            modality=self.modality,
        )
        try:
            res_est = builder.validate_compatibility(self.X_train)
        except PreprocessingValidationError as exc:
            raise ToolValidationError(str(exc)) from exc

        step_ops = [s.operation for s in eff_spec.steps]
        if model_family == "knn" and "sample_weight" in step_ops:
            raise ToolValidationError("Compatibility error: 'knn' does not support 'sample_weight'; use resampling or a weighted estimator.")

        impute_ops = {"mean_impute", "median_impute", "mode_impute", "constant_impute", "knn_impute"}
        if (
            model_family in ("logistic_regression", "linear_regression", "ridge", "lasso", "svm", "knn")
            and not any(op in impute_ops for op in step_ops)
            and bool(self.X_train.select_dtypes(include=[np.number]).isna().any().any())
        ):
            raise ToolValidationError(
                f"Training data contains missing numeric values: include an imputation step (e.g. 'median_impute' or 'missing_indicator' followed by 'median_impute') in pipeline_spec before fitting '{model_family}'."
            )

        # Prevent blind heavy transform stacking unless simpler baselines exist
        heavy_ops = {
            "yeo_johnson_transform",
            "quantile_transform",
            "polynomial_features",
            "pca_reduce",
            "truncated_svd",
            "rfe_select",
            "smote",
            "smotenc",
            "borderline_smote",
            "adasyn",
            "image_spatial_augment",
        }
        heavy_used = [op for op in step_ops if op in heavy_ops]
        if len(heavy_used) >= 3 and (not prior_candidates or len(prior_candidates) < 3):
            raise ToolValidationError(
                f"Transform guard: cannot stack {len(heavy_used)} expensive operations ({heavy_used}) before validating simpler steps."
            )

        # Reject unmotivated repeat of an already-rejected non-plumbing strategy with identical parameters
        foundational_plumbing = {
            "invalid_value_clean",
            "type_correct",
            "mean_impute",
            "median_impute",
            "mode_impute",
            "constant_impute",
            "categorical_missing_handle",
            "standard_scale",
            "onehot_encode",
            "constant_empty_remove",
        }
        if rejected_operations:
            for s in eff_spec.steps:
                if s.operation in foundational_plumbing:
                    continue
                s_params = dict(s.params or {})
                for rej in rejected_operations:
                    if rej.get("operation") == s.operation and dict(rej.get("params") or {}) == s_params:
                        raise ToolValidationError(
                            f"Repeated rejected strategy: '{s.operation}' with identical parameters previously failed or degraded validation. Adjust parameters or select another capability."
                        )

        return res_est

    def estimate_pipeline_cost(
        self,
        pipeline_spec: PreprocessingPipelineSpec,
        model_family: ModelFamily,
        prior_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[float, float]:
        """Estimate (wall_seconds, cpu_seconds) for a Phase 2/3 composable pipeline evaluation."""
        res_est = default_capability_registry.estimate_pipeline_resources(pipeline_spec, self.X_train)
        est_wall, est_cpu = self.estimate_trial_cost(
            model_family=model_family,
            preprocessing=PreprocessingConfig(),
            prior_candidates=prior_candidates,
        )
        cpu_units = max(1.0, float(res_est.get("estimated_cpu_units", 1.0)))
        n_rows = max(int(res_est.get("estimated_rows_upper", len(self.X_train))), len(self.X_train))
        row_scale = max(1.0, n_rows / max(len(self.X_train), 1))
        factor = 1.0 + 0.08 * (cpu_units - 1.0)
        return round(est_wall * factor * row_scale, 4), round(est_cpu * factor * row_scale, 4)

    def run_evaluate_pipeline(
        self,
        candidate_index: int,
        payload: EvaluatePipelineInput,
        prior_candidates: Optional[List[Dict[str, Any]]] = None,
        rejected_operations: Optional[List[Dict[str, Any]]] = None,
    ) -> CandidateResult:
        """Validate compatibility/resources/hypothesis and execute a complete preprocessing pipeline candidate."""
        eff_spec = payload.pipeline_spec.model_copy(
            update={"task_type": self.task_type, "random_seed": payload.pipeline_spec.random_seed or self.random_seed}
        )
        self.validate_pipeline_spec(
            eff_spec,
            payload.reference_estimator,
            prior_candidates=prior_candidates,
            rejected_operations=rejected_operations,
        )
        candidate_id = f"cand_{candidate_index}_{eff_spec.version}_{payload.reference_estimator}"
        return train_candidate(
            candidate_id=candidate_id,
            X_train=self.X_train,
            y_train=self.y_train,
            X_val=self.X_val,
            y_val=self.y_val,
            task_type=self.task_type,
            primary_metric=self.primary_metric,
            model_family=payload.reference_estimator,
            params=payload.hyperparameters,
            preprocessing=PreprocessingConfig(),
            cv_folds=self.cv_folds,
            random_seed=eff_spec.random_seed,
            is_cancelled=self.is_cancelled,
            deadline=self.deadline,
            cpu_deadline=self.cpu_deadline,
            fit_counter=self.fit_counter,
            pipeline_spec=eff_spec,
            modality=self.modality,
            hypothesis=payload.hypothesis.model_dump(),
        )

    def run_train_candidate(
        self,
        candidate_index: int,
        payload: TrainCandidateInput,
    ) -> CandidateResult:
        self.validate_model_family(payload.model_family)
        if payload.pipeline_spec is not None:
            self.validate_pipeline_spec(payload.pipeline_spec, payload.model_family)
        else:
            self.validate_candidate_resources(payload.model_family, payload.preprocessing)
        candidate_id = f"cand_{candidate_index}_{payload.model_family}"
        return train_candidate(
            candidate_id=candidate_id,
            X_train=self.X_train,
            y_train=self.y_train,
            X_val=self.X_val,
            y_val=self.y_val,
            task_type=self.task_type,
            primary_metric=self.primary_metric,
            model_family=payload.model_family,
            params=payload.hyperparameters,
            preprocessing=payload.preprocessing,
            cv_folds=self.cv_folds,
            random_seed=self.random_seed,
            is_cancelled=self.is_cancelled,
            deadline=self.deadline,
            cpu_deadline=self.cpu_deadline,
            fit_counter=self.fit_counter,
            pipeline_spec=payload.pipeline_spec,
            modality=self.modality,
            hypothesis=payload.hypothesis.model_dump() if payload.hypothesis is not None else None,
        )

    def run_tune_candidate(
        self,
        candidate_index: int,
        payload: TuneCandidateInput,
    ) -> CandidateResult:
        self.validate_model_family(payload.model_family)
        if payload.pipeline_spec is not None:
            self.validate_pipeline_spec(payload.pipeline_spec, payload.model_family)
        else:
            self.validate_candidate_resources(
                payload.model_family,
                payload.preprocessing,
                tune_preprocessing=payload.tune_preprocessing,
            )
        if payload.model_family == "dummy_baseline":
            raise ToolValidationError("Cannot tune 'dummy_baseline'; use 'train_candidate' instead.")
        suffix = "joint_tuned" if payload.tune_preprocessing else "tuned"
        candidate_id = f"cand_{candidate_index}_{payload.model_family}_{suffix}"
        return tune_candidate(
            candidate_id=candidate_id,
            X_train=self.X_train,
            y_train=self.y_train,
            X_val=self.X_val,
            y_val=self.y_val,
            task_type=self.task_type,
            primary_metric=self.primary_metric,
            model_family=payload.model_family,
            n_trials=payload.n_trials,
            preprocessing=payload.preprocessing,
            tune_preprocessing=payload.tune_preprocessing,
            cv_folds=self.cv_folds,
            random_seed=self.random_seed,
            is_cancelled=self.is_cancelled,
            deadline=self.deadline,
            cpu_deadline=self.cpu_deadline,
            fit_counter=self.fit_counter,
            pipeline_spec=payload.pipeline_spec,
            modality=self.modality,
            hypothesis=payload.hypothesis.model_dump() if payload.hypothesis is not None else None,
        )

    def run_compare_candidates(self, results: List[CandidateResult]) -> List[CandidateResult]:
        if not results:
            raise ToolValidationError("No candidates have been trained yet to compare.")
        return compare_candidates(results, primary_metric=self.primary_metric)
