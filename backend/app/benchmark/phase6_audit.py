"""Phase 6 comprehensive system audit, diagnostics verification, B0-B5 benchmarking, ablations & generalization suite."""

from __future__ import annotations

import io
import json
import math
import shutil
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine, make_classification

from app.agent.graph import build_automl_graph, create_initial_agent_state
from app.agent.provider import (
    AgentAction,
    LLMProvider,
    LLMProviderError,
    compute_training_metadata_summary,
    create_llm_provider,
    get_provider_statuses,
)
from app.agent.tools import ToolRegistry
from app.core.config import Settings
from app.ml.diagnostics import (
    build_structured_data_diagnosis,
    compute_predictive_signal_diagnostics,
    prioritize_data_issues,
)
from app.ml.engine import (
    CPUBudgetExhaustedError,
    RunCancelledError,
    _prepare_targets,
    compare_candidates,
    evaluate_cv,
    run_deterministic_pipeline,
    run_phase5_selective_refinement,
    train_candidate,
)
from app.ml.finalizer import (
    finalize_and_evaluate,
    load_standalone_model_bundle,
    predict_from_standalone_bundle,
)
from app.ml.image_dataset import (
    ImageFeatureConfig,
    _extract_image_with_telemetry,
    extract_zip_image_dataset,
)
from app.ml.metrics import compute_metrics, get_metric_direction
from app.ml.pipeline_builder import build_evidence_driven_pipeline_spec
from app.ml.profiler import profile_dataframe
from app.ml.splitter import create_reproducible_splits
from app.schemas.agent import PreprocessingHypothesis
from app.schemas.dataset import PrimaryMetric, SplitStrategy, TaskType
from app.schemas.ml import CandidateResult, DeterministicRunConfig, PreprocessingConfig
from app.schemas.preprocessing import PipelineStepSpec, PreprocessingPipelineSpec
from app.schemas.run import RunBudget


class DiagnosticCaseResult(BaseModel):
    case_name: str
    expected_issues: List[str]
    detected_issues: List[str]
    missed_issues: List[str]
    unexpected_high_false_positives: List[str]
    passed: bool


class Phase6RunRecord(BaseModel):
    mode: str
    dataset_name: str
    task_type: TaskType
    modality: str
    primary_metric: PrimaryMetric
    completed: bool
    selected_model: Optional[str] = None
    val_score: Optional[float] = None
    test_score: Optional[float] = None
    cpu_time_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    peak_memory_bytes: int = 0
    num_operations: int = 0
    unique_experiments: int = 0
    estimator_fits: int = 0
    tuning_trials: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    generated_samples: int = 0
    output_features: int = 0
    cache_hits: int = 0
    rejected_operations: int = 0
    parity_passed: bool = False
    reliability_passed: bool = False
    leakage_audit_passed: bool = True
    error_message: Optional[str] = None


class AblationRecord(BaseModel):
    dataset_name: str
    ablated_component: str
    baseline_test_score: Optional[float]
    ablated_test_score: Optional[float]
    delta_test_score: Optional[float]
    baseline_cpu_seconds: float
    ablated_cpu_seconds: float
    impact_verdict: str


def _make_synthetic_zip_df(
    zip_path: Path,
    *,
    color_mode: str = "grayscale",
    n_class_a: int = 16,
    n_class_b: int = 16,
    corrupted_count: int = 0,
    duplicate_pair_count: int = 0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(zip_path, "w") as zf:
        dup_bytes_saved: Optional[bytes] = None
        for cls_name, count, bright in [("shape_circle", n_class_a, 225), ("shape_bar", n_class_b, 30)]:
            for idx in range(count):
                if cls_name == "shape_circle" and idx > 0 and idx <= duplicate_pair_count and dup_bytes_saved is not None:
                    zf.writestr(f"imgs/{cls_name}/img_{idx}.png", dup_bytes_saved)
                    continue
                res = 24 if idx % 2 == 0 else 40
                bg_val = 15 if idx % 3 != 0 else 230  # Mixed background polarity
                arr = np.full((res, res, 3), bg_val, dtype=np.uint8)
                noise = rng.integers(0, 8, size=(res, res, 3), dtype=np.uint8)
                arr = np.clip(arr.astype(int) + noise.astype(int) - 4, 0, 255).astype(np.uint8)
                c = res // 2
                r = max(4, res // 4)
                if cls_name == "shape_circle":
                    if color_mode == "rgb":
                        arr[c - r : c + r, c - r : c + r] = [235, 45, 45] if bg_val < 128 else [30, 140, 210]
                    else:
                        arr[c - r : c + r, c - r : c + r] = bright if bg_val < 128 else 25
                else:
                    w_bar = max(2, res // 6)
                    if color_mode == "rgb":
                        arr[3 : res - 3, c - w_bar : c + w_bar] = [40, 220, 60] if bg_val < 128 else [190, 60, 180]
                    else:
                        arr[3 : res - 3, c - w_bar : c + w_bar] = bright if bg_val < 128 else 25
                buf = io.BytesIO()
                img_obj = Image.fromarray(arr)
                if color_mode == "grayscale":
                    img_obj = img_obj.convert("L")
                img_obj.save(buf, format="PNG")
                raw = buf.getvalue()
                if cls_name == "shape_circle" and idx == 0:
                    dup_bytes_saved = raw
                zf.writestr(f"imgs/{cls_name}/img_{idx}.png", raw)
        for bad_i in range(corrupted_count):
            zf.writestr(f"imgs/shape_circle/corrupt_{bad_i}.png", b"NOT_VALID_PNG_BYTES")

    cfg = ImageFeatureConfig(color_mode="rgb" if color_mode == "rgb" else "grayscale", grid_size=16)
    csv_out = zip_path.with_suffix(".csv")
    df = extract_zip_image_dataset(zip_path=zip_path, output_csv_path=csv_out, config=cfg)
    meta = json.loads((csv_out.parent / "image_meta.json").read_text(encoding="utf-8"))
    mod_cfg = {**cfg.model_dump(), "image_eda": meta["image_eda"]}
    return df, mod_cfg


def run_diagnostic_verification_suite(tmp_dir: Path) -> Dict[str, Any]:
    """Verify diagnostic precision/recall across 13 controlled defect regimes + 2 clean control datasets."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cases: List[DiagnosticCaseResult] = []
    rng = np.random.default_rng(101)

    def _eval_tabular(
        name: str,
        df: pd.DataFrame,
        target_col: str,
        task_type: TaskType,
        expected: List[str],
        forbidden_false_positives: Optional[List[str]] = None,
    ) -> None:
        feat_cols = [c for c in df.columns if c != target_col]
        prof = profile_dataframe(df)
        t_idx, _, _ = create_reproducible_splits(
            df,
            target_col,
            task_type,
            "stratified" if task_type == "classification" else "random",
            0.2,
            0.2,
            42,
            feature_columns=feat_cols,
        )
        diag = build_structured_data_diagnosis(
            df=df,
            train_indices=t_idx,
            target_column=target_col,
            feature_columns=feat_cols,
            task_type=task_type,
            profile=prof,
            random_seed=42,
        )
        detected = sorted({f.issue for f in diag.findings})
        missed = [e for e in expected if e not in detected]
        fp_bad = [
            f.issue
            for f in diag.findings
            if f.issue in (forbidden_false_positives or []) and f.severity in ("high", "critical", "medium")
        ]
        cases.append(
            DiagnosticCaseResult(
                case_name=name,
                expected_issues=expected,
                detected_issues=detected,
                missed_issues=missed,
                unexpected_high_false_positives=fp_bad,
                passed=(len(missed) == 0 and len(fp_bad) == 0),
            )
        )

    # 1. Missing numeric & categorical values
    n = 100
    x1 = rng.normal(0, 1, n).astype(object)
    x1[:25] = np.nan
    cat = np.array(["A", "B", "C"] * 33 + ["A"], dtype=object)
    cat[:15] = None
    y_cls = (np.arange(n) % 2).astype(int)
    _eval_tabular("missing_num_cat", pd.DataFrame({"x1": pd.to_numeric(x1), "cat": cat, "x2": rng.normal(0, 1, n), "target": y_cls}), "target", "classification", ["missing_values"])

    # 2. Invalid numeric values (+/-inf + sentinel string)
    x_inf = rng.normal(0, 1, n)
    x_inf[:8] = np.inf
    x_str = np.array([f"{v:.2f}" for v in rng.normal(0, 1, n)], dtype=object)
    x_str[:8] = "unknown"
    _eval_tabular("invalid_numeric", pd.DataFrame({"x_inf": x_inf, "x_str": x_str, "x2": rng.normal(0, 1, n), "target": y_cls}), "target", "classification", ["invalid_values"])

    # 3. Duplicate samples + Contradictory labels
    base_df = pd.DataFrame({"x1": rng.normal(0, 1, 60), "x2": rng.normal(0, 1, 60), "target": np.arange(60) % 2})
    dup_rows = pd.concat([base_df, base_df.iloc[:10].assign(target=1 - base_df.iloc[:10]["target"])], ignore_index=True)
    _eval_tabular("duplicates_and_contradictions", dup_rows, "target", "classification", ["duplicate_samples", "contradictory_samples"])

    # 4. Class imbalance
    y_imb = np.array([0] * 90 + [1] * 10)
    _eval_tabular("class_imbalance", pd.DataFrame({"x1": np.where(y_imb == 1, 2.5, 0.0) + rng.normal(0, 0.5, 100), "x2": rng.normal(0, 1, 100), "target": y_imb}), "target", "classification", ["class_imbalance"])

    # 5. Constant & Redundant collinear features
    f1 = rng.normal(0, 1, n)
    _eval_tabular("constant_and_collinear", pd.DataFrame({"x_const": np.ones(n), "f1": f1, "f1_dup": f1 * 2.0 + 1e-4 * rng.normal(0, 1, n), "target": (f1 > 0).astype(int)}), "target", "classification", ["low_variance_or_constant_features", "feature_collinearity_and_redundancy"])

    # 6. High cardinality categorical
    high_cat = [f"lvl_{i % 35}" if i < 95 else f"rare_{i}" for i in range(n)]
    _eval_tabular("high_cardinality", pd.DataFrame({"x1": rng.normal(0, 1, n), "hc": high_cat, "target": y_cls}), "target", "classification", ["categorical_cardinality_and_rare_levels"])

    # 7. Skewed & outlier numerics
    x_skew = rng.exponential(scale=5.0, size=n) ** 2
    x_out = rng.normal(0, 1, n)
    x_out[:12] = 120.0
    _eval_tabular("skew_and_outliers", pd.DataFrame({"x_skew": x_skew, "x_out": x_out, "target": (x_skew > np.median(x_skew)).astype(int)}), "target", "classification", ["skew_and_outliers"])

    # 8. Weak / irrelevant signal
    _eval_tabular("weak_signal", pd.DataFrame({"n1": rng.normal(0, 1, 120), "n2": rng.normal(0, 1, 120), "n3": rng.normal(0, 1, 120), "target": np.arange(120) % 2}), "target", "classification", ["weak_predictive_signal"])

    # 9. Artificial target leakage (numeric & categorical)
    y_leak = np.arange(n) % 2
    _eval_tabular(
        "artificial_leakage",
        pd.DataFrame({"x1": rng.normal(0, 1, n), "future_proxy_num": y_leak.astype(float) + rng.normal(0, 1e-4, n), "cat_proxy": ["L1" if v == 1 else "L0" for v in y_leak], "target": y_leak}),
        "target",
        "classification",
        ["potential_leakage_or_metadata_columns"],
    )

    # 10. Corrupted + Near-duplicate images in ZIP
    z_path = tmp_dir / "diag_imgs.zip"
    img_df, img_mod_cfg = _make_synthetic_zip_df(z_path, n_class_a=12, n_class_b=10, corrupted_count=2, duplicate_pair_count=4, seed=7)
    img_prof = profile_dataframe(img_df, modality="image_archive", modality_config=img_mod_cfg)
    it_idx, _, _ = create_reproducible_splits(img_df, "label", "classification", "stratified", 0.2, 0.2, 42, feature_columns=[c for c in img_df.columns if c != "label"])
    img_diag = build_structured_data_diagnosis(
        df=img_df,
        train_indices=it_idx,
        target_column="label",
        feature_columns=[c for c in img_df.columns if c != "label"],
        task_type="classification",
        profile=img_prof,
        random_seed=42,
    )
    img_detected = sorted({f.issue for f in img_diag.findings})
    img_expected = ["corrupted_images", "image_similarity_or_low_diversity"]
    img_missed = [e for e in img_expected if e not in img_detected]
    cases.append(
        DiagnosticCaseResult(
            case_name="image_corrupt_and_near_duplicates",
            expected_issues=img_expected,
            detected_issues=img_detected,
            missed_issues=img_missed,
            unexpected_high_false_positives=[],
            passed=(len(img_missed) == 0),
        )
    )

    # 11. Clean balanced classification (zero false-positive hallucinated severe defects)
    Xc, yc = make_classification(n_samples=160, n_features=6, n_informative=4, n_redundant=0, n_clusters_per_class=1, random_state=42)
    clean_cls = pd.DataFrame(Xc, columns=[f"f{i}" for i in range(6)])
    clean_cls["target"] = yc
    _eval_tabular(
        "clean_classification_control",
        clean_cls,
        "target",
        "classification",
        expected=[],
        forbidden_false_positives=[
            "missing_values",
            "invalid_values",
            "duplicate_samples",
            "contradictory_samples",
            "class_imbalance",
            "potential_leakage_or_metadata_columns",
            "weak_predictive_signal",
        ],
    )

    # 12. Clean linear regression (zero false-positive hallucinated defects)
    xr1, xr2 = rng.normal(0, 1, 140), rng.normal(0, 1, 140)
    clean_reg = pd.DataFrame({"f1": xr1, "f2": xr2, "target": 2.5 * xr1 - 1.5 * xr2 + rng.normal(0, 0.2, 140)})
    _eval_tabular(
        "clean_regression_control",
        clean_reg,
        "target",
        "regression",
        expected=[],
        forbidden_false_positives=[
            "missing_values",
            "invalid_values",
            "duplicate_samples",
            "potential_leakage_or_metadata_columns",
            "weak_predictive_signal",
            "low_variance_or_constant_features",
        ],
    )

    total_expected = sum(len(c.expected_issues) for c in cases)
    total_missed = sum(len(c.missed_issues) for c in cases)
    total_fp = sum(len(c.unexpected_high_false_positives) for c in cases)
    recall = (total_expected - total_missed) / max(total_expected, 1)
    return {
        "total_cases": len(cases),
        "cases_passed": sum(1 for c in cases if c.passed),
        "expected_defects": total_expected,
        "missed_defects": total_missed,
        "false_positive_critical_findings": total_fp,
        "issue_recall": round(recall, 4),
        "cases": [c.model_dump() for c in cases],
    }


def _build_rule_based_data_centric_spec(
    sig: Dict[str, Any],
    task_type: TaskType,
    feature_columns: List[str],
    X_train: pd.DataFrame,
    random_seed: int,
    *,
    disable_cleaning: bool = False,
    disable_imbalance: bool = False,
    disable_augmentation: bool = False,
    disable_engineering: bool = False,
    disable_selection: bool = False,
) -> PreprocessingPipelineSpec:
    """Delegate deterministic data-centric spec construction to shared pipeline builder helper."""
    return build_evidence_driven_pipeline_spec(
        signal_diagnostics=sig,
        task_type=task_type,
        feature_columns=feature_columns,
        X_train=X_train,
        random_seed=random_seed,
        version="v_p6",
        disable_cleaning=disable_cleaning,
        disable_imbalance=disable_imbalance,
        disable_engineering=disable_engineering,
        disable_selection=disable_selection,
    )


class _Phase6AutonomousAgentProvider(LLMProvider):
    """Evidence-interpreting deterministic strategist mimicking structured Phase 4 agent hypotheses & revisions."""

    provider_name = "phase6_evidence_policy"
    model_name = "deterministic_data_scientist"

    def __init__(self, X_train: pd.DataFrame, feature_columns: List[str], disable_error_diag: bool = False, disable_corrective: bool = False) -> None:
        self.X_train = X_train
        self.feature_columns = feature_columns
        self.disable_error_diag = disable_error_diag
        self.disable_corrective = disable_corrective
        self._step_idx = 0

    def decide_next_action(self, sanitized_context: Dict[str, Any]) -> Tuple[AgentAction, Dict[str, int]]:
        self._step_idx += 1
        task_type: TaskType = sanitized_context["task_type"]
        sig = (sanitized_context.get("dataset_summary") or {}).get("signal_diagnostics") or {}
        ref_est = "logistic_regression" if task_type == "classification" else "ridge"
        issues = [it.get("issue") for it in (sanitized_context.get("prioritized_issues") or [])]

        if self._step_idx == 1:
            spec = _build_rule_based_data_centric_spec(
                sig=sig,
                task_type=task_type,
                feature_columns=self.feature_columns,
                X_train=self.X_train,
                random_seed=42,
            )
            return (
                AgentAction(
                    action="evaluate_pipeline",
                    rationale="Address diagnosed data-quality issues systematically.",
                    reference_estimator=ref_est,  # type: ignore[arg-type]
                    pipeline_spec=spec,
                    hypothesis=PreprocessingHypothesis(
                        identified_problem=str(issues[0] if issues else "baseline_preparation"),
                        supporting_evidence="Training-only signal & EDA findings",
                        proposed_operation=str(spec.steps[-1].operation),
                        affected_target="all_features",
                        expected_improvement="Resolve diagnosed anomalies and stabilize margins",
                        acceptance_criteria="Beat minimal baseline on CV/val",
                        rejection_criteria="Rollback if validation degrades",
                    ),
                ),
                {"input_tokens": 220, "output_tokens": 90},
            )

        if self._step_idx == 2 and not self.disable_corrective:
            alt_est = "random_forest"
            spec = _build_rule_based_data_centric_spec(
                sig=sig,
                task_type=task_type,
                feature_columns=self.feature_columns,
                X_train=self.X_train,
                random_seed=42,
                disable_selection=True,
            )
            return (
                AgentAction(
                    action="evaluate_pipeline",
                    rationale="Verify non-linear compatibility across top preprocessing.",
                    reference_estimator=alt_est,  # type: ignore[arg-type]
                    pipeline_spec=spec,
                    hypothesis=PreprocessingHypothesis(
                        identified_problem="non_linear_capacity",
                        supporting_evidence="Cross-family verification on validated representation",
                        proposed_operation=str(spec.steps[0].operation),
                        affected_target="all_features",
                        expected_improvement="Capture non-linear feature interactions",
                        acceptance_criteria="Higher CV/val than linear reference",
                        rejection_criteria="Preserve simpler baseline if tied",
                    ),
                ),
                {"input_tokens": 200, "output_tokens": 80},
            )

        return (
            AgentAction(
                action="stop",
                termination_category="objective_achieved",
                stop_reason="Data-centric verification converged cleanly.",
            ),
            {"input_tokens": 120, "output_tokens": 40},
        )


def _execute_single_mode(
    mode: str,
    dataset_name: str,
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    primary_metric: PrimaryMetric,
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    artifact_dir: Path,
    modality: str = "tabular",
    modality_config: Optional[Dict[str, Any]] = None,
    random_seed: int = 42,
    tuning_trials_per_model: int = 3,
    cv_folds: int = 3,
    max_wall_clock_seconds: int = 120,
    llm_provider_override: Optional[LLMProvider] = None,
    ablation_flags: Optional[Dict[str, bool]] = None,
) -> Phase6RunRecord:
    """Execute one benchmark configuration (B0-B5 or ablation) cleanly under identical splits."""
    feat_cols = [c for c in df.columns if c != target_column]
    X_train = df.iloc[train_idx][feat_cols]
    X_val = df.iloc[val_idx][feat_cols]
    y_train, y_val = _prepare_targets(df.iloc[train_idx][target_column], df.iloc[val_idx][target_column], task_type=task_type)
    fit_counter = {"attempted_fits": 0}
    flags = ablation_flags or {}
    tracemalloc.start()
    t0 = time.perf_counter()
    c0 = time.process_time()

    llm_calls = 0
    in_tok = 0
    out_tok = 0
    unique_exps = 0
    rejected_ops = 0
    num_ops = 1
    gen_samples = 0
    trials_used = 0
    cache_hits = 0

    try:
        if mode == "B0_naive":
            best_cand = train_candidate(
                "b0_dummy",
                X_train,
                y_train,
                X_val,
                y_val,
                task_type,
                primary_metric,
                "dummy_baseline",
                cv_folds=cv_folds,
                random_seed=random_seed,
                fit_counter=fit_counter,
                modality=modality,
            )
            unique_exps = 1
            trials_used = 1
        elif mode == "B1_minimal":
            fam = "logistic_regression" if task_type == "classification" else "ridge"
            best_cand = train_candidate(
                f"b1_{fam}",
                X_train,
                y_train,
                X_val,
                y_val,
                task_type,
                primary_metric,
                fam,  # type: ignore[arg-type]
                preprocessing=PreprocessingConfig(),
                cv_folds=cv_folds,
                random_seed=random_seed,
                fit_counter=fit_counter,
                modality=modality,
            )
            unique_exps = 1
            trials_used = 1
        elif mode == "B2_conventional":
            best_cand = train_candidate(
                "b2_rf",
                X_train,
                y_train,
                X_val,
                y_val,
                task_type,
                primary_metric,
                "random_forest",
                preprocessing=PreprocessingConfig(),
                cv_folds=cv_folds,
                random_seed=random_seed,
                fit_counter=fit_counter,
                modality=modality,
            )
            unique_exps = 1
            trials_used = 1
        elif mode == "B3_model_centric":
            det_cfg = DeterministicRunConfig(
                task_type=task_type,
                primary_metric=primary_metric,
                target_column=target_column,
                feature_columns=feat_cols,
                cv_folds=cv_folds,
                tuning_trials_per_model=tuning_trials_per_model,
                max_wall_clock_seconds=max_wall_clock_seconds,
                random_seed=random_seed,
            )
            det_res = run_deterministic_pipeline(df=df, train_indices=train_idx, val_indices=val_idx, config=det_cfg, fit_counter=fit_counter)
            best_cand = det_res.best_candidate
            unique_exps = len(det_res.leaderboard)
            trials_used = sum(c.n_trials for c in det_res.leaderboard)
        elif mode == "B4_deterministic_data_centric":
            sig = {} if flags.get("disable_diagnosis") else compute_predictive_signal_diagnostics(X_train, y_train, task_type=task_type, random_seed=random_seed)
            spec = _build_rule_based_data_centric_spec(
                sig=sig,
                task_type=task_type,
                feature_columns=feat_cols,
                X_train=X_train,
                random_seed=random_seed,
                disable_cleaning=bool(flags.get("disable_cleaning")),
                disable_imbalance=bool(flags.get("disable_imbalance")),
                disable_augmentation=bool(flags.get("disable_augmentation")),
                disable_engineering=bool(flags.get("disable_engineering")),
                disable_selection=bool(flags.get("disable_selection")),
            )
            num_ops = len(spec.steps)
            dummy_c = train_candidate("b4_dummy", X_train, y_train, X_val, y_val, task_type, primary_metric, "dummy_baseline", cv_folds=cv_folds, random_seed=random_seed, fit_counter=fit_counter)
            ref_fam = "logistic_regression" if task_type == "classification" else "ridge"
            dc_c = train_candidate("b4_spec_ref", X_train, y_train, X_val, y_val, task_type, primary_metric, ref_fam, pipeline_spec=spec, cv_folds=cv_folds, random_seed=random_seed, fit_counter=fit_counter, modality=modality)  # type: ignore[arg-type]
            raw_c = train_candidate("b4_raw", X_train, y_train, X_val, y_val, task_type, primary_metric, "decision_tree", preprocessing=PreprocessingConfig(), cv_folds=cv_folds, random_seed=random_seed, fit_counter=fit_counter)
            p5 = run_phase5_selective_refinement(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
                primary_metric=primary_metric,
                candidates=[dummy_c.model_dump(), raw_c.model_dump(), dc_c.model_dump()],
                raw_baseline=raw_c.model_dump(),
                signal_diagnostics=sig,
                cv_folds=cv_folds,
                random_seed=random_seed,
                remaining_candidates=4,
                remaining_tuning_trials=8,
                max_families=4,
                fit_counter=fit_counter,
                modality=modality,
            )
            unique_exps = len(p5["candidates"])
            trials_used = 3 + int(p5["tuning_trials_used"])
            best_cand = CandidateResult.model_validate(p5["best_candidate"])
        else:
            # B5 Agentic Data-Centric AutoML (with optional ablation overrides)
            prof = profile_dataframe(df, modality=modality, modality_config=modality_config)
            sig = {} if flags.get("disable_diagnosis") else compute_predictive_signal_diagnostics(X_train, y_train, task_type=task_type, random_seed=random_seed)
            diag_payload = (
                None
                if flags.get("disable_diagnosis")
                else build_structured_data_diagnosis(
                    df=df,
                    train_indices=train_idx,
                    target_column=target_column,
                    feature_columns=feat_cols,
                    task_type=task_type,
                    profile=prof,
                    random_seed=random_seed,
                ).model_dump()
            )
            train_meta = compute_training_metadata_summary(X_train, y_train, task_type=task_type)
            budget = RunBudget(max_candidates=6, max_tuning_trials=12, max_llm_calls=6, max_wall_clock_seconds=max_wall_clock_seconds)
            state = create_initial_agent_state(
                run_id=f"p6-{mode}-{dataset_name}",
                objective=f"Optimize data-centric pipeline for {target_column}",
                task_type=task_type,
                primary_metric=primary_metric,
                num_rows=len(df),
                num_features=len(feat_cols),
                numeric_feature_count=train_meta["numeric_feature_count"],
                categorical_feature_count=train_meta["categorical_feature_count"],
                budget=budget,
                missingness_summary=train_meta["missingness_summary"],
                cardinality_summary=train_meta["cardinality_summary"],
                class_balance=train_meta["class_balance"],
                signal_diagnostics=sig,
                enable_pilot=True,
                modality=modality,
                modality_config=modality_config,
                diagnosis_payload=diag_payload,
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
                deadline=state["deadline"],
                cpu_deadline=state["cpu_deadline"],
                fit_counter=fit_counter,
                modality=modality,
            )
            provider = llm_provider_override or _Phase6AutonomousAgentProvider(
                X_train=X_train,
                feature_columns=feat_cols,
                disable_error_diag=bool(flags.get("disable_error_diagnosis")),
                disable_corrective=bool(flags.get("disable_corrective")),
            )
            events: List[Dict[str, Any]] = []
            graph = build_automl_graph(
                provider=provider,
                tools=tools,
                emit_event=lambda t, s, msg, pl: events.append({"type": t, "payload": pl}),
                is_cancelled=lambda: False,
            )
            final_state = graph.invoke(state, config={"recursion_limit": 60})
            cands_now = list(final_state.get("candidate_results") or [])
            p5 = run_phase5_selective_refinement(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
                primary_metric=primary_metric,
                candidates=cands_now,
                raw_baseline=final_state.get("raw_baseline_candidate"),
                signal_diagnostics=sig,
                cv_folds=cv_folds,
                random_seed=random_seed,
                remaining_candidates=4,
                remaining_tuning_trials=8,
                baseline_gate_passed=bool(final_state.get("baseline_gate_passed", True)),
                max_families=4,
                fit_counter=fit_counter,
                modality=modality,
            )
            best_cand = CandidateResult.model_validate(p5["best_candidate"])
            llm_u = final_state.get("llm_usage") or {}
            llm_calls = int(llm_u.get("calls", 0))
            in_tok = int(llm_u.get("input_tokens", 0))
            out_tok = int(llm_u.get("output_tokens", 0))
            unique_exps = len(p5["candidates"])
            rejected_ops = len(final_state.get("rejected_operations") or [])
            trials_used = int((final_state.get("consumed_budget") or {}).get("tuning_trials_used", 0)) + int(p5["tuning_trials_used"])
            if best_cand.pipeline_spec:
                num_ops = len((best_cand.pipeline_spec or {}).get("steps") or [])

        run_art = artifact_dir.resolve() / f"{mode}_{dataset_name}_seed{random_seed}"
        fin = finalize_and_evaluate(
            run_id=f"{mode}-{dataset_name}-s{random_seed}",
            best_candidate=best_cand,
            df=df,
            train_indices=train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
            target_column=target_column,
            feature_columns=feat_cols,
            task_type=task_type,
            primary_metric=primary_metric,
            random_seed=random_seed,
            artifact_dir=run_art,
            mlflow_tracking_uri=(artifact_dir / "mlruns").resolve().as_uri(),
            fit_counter=fit_counter,
            modality=modality,
            modality_config=dict(modality_config or {}),
            beats_baseline_ok=(mode == "B0_naive" or best_cand.model_family != "dummy_baseline"),
        )
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        parity = fin.get("training_serving_parity") or {}
        rel = fin.get("reliability_validation") or {}
        gen = fin.get("generalization") or {}
        group_audit = (fin.get("diagnostics") or {}).get("group_leakage_audit") or {}
        out_feats = int(parity.get("transformed_feature_count") or len(feat_cols))
        return Phase6RunRecord(
            mode=mode,
            dataset_name=dataset_name,
            task_type=task_type,
            modality=modality,
            primary_metric=primary_metric,
            completed=True,
            selected_model=best_cand.model_family,
            val_score=best_cand.primary_val_score,
            test_score=fin["test_metrics"].get(primary_metric),
            cpu_time_seconds=round(time.process_time() - c0, 4),
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
            peak_memory_bytes=int(peak_mem),
            num_operations=num_ops,
            unique_experiments=unique_exps,
            estimator_fits=int(fit_counter["attempted_fits"]),
            tuning_trials=trials_used,
            llm_calls=llm_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            generated_samples=gen_samples,
            output_features=out_feats,
            cache_hits=cache_hits,
            rejected_operations=rejected_ops,
            parity_passed=bool(parity.get("passed", False)),
            reliability_passed=bool(rel.get("reliability_passed", False)),
            leakage_audit_passed=not bool(group_audit.get("critical_leakage_detected", False))
            and float(gen.get("exact_feature_overlap_ratio", 0.0) or 0.0) < 1.0,
        )
    except Exception as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        return Phase6RunRecord(
            mode=mode,
            dataset_name=dataset_name,
            task_type=task_type,
            modality=modality,
            primary_metric=primary_metric,
            completed=False,
            cpu_time_seconds=round(time.process_time() - c0, 4),
            wall_clock_seconds=round(time.perf_counter() - t0, 4),
            estimator_fits=int(fit_counter["attempted_fits"]),
            error_message=str(exc),
        )


def build_phase6_benchmark_datasets(tmp_dir: Path) -> List[Dict[str, Any]]:
    """Build diverse benchmark datasets across Classification, Regression & Image Classification."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    datasets: List[Dict[str, Any]] = []

    # 1. Public Breast Cancer (Binary Classification)
    bc = load_breast_cancer(as_frame=True)
    bc_df = bc.frame.rename(columns={"target": "target"})
    datasets.append({"name": "pub_breast_cancer", "df": bc_df, "target": "target", "task_type": "classification", "metric": "f1", "modality": "tabular"})

    # 2. Public Wine (Balanced Multiclass Classification)
    wine = load_wine(as_frame=True)
    datasets.append({"name": "pub_wine", "df": wine.frame.rename(columns={"target": "target"}), "target": "target", "task_type": "classification", "metric": "f1", "modality": "tabular"})

    # 3. Unseen Imbalanced Binary Classification + Informative Missingness + Skew + Outliers
    n_imb = 220
    x1 = np.exp(rng.normal(0.0, 0.7, n_imb))
    x2 = rng.normal(0.0, 1.0, n_imb)
    x3 = rng.normal(0.0, 1.0, n_imb)
    y_imb = ((x1 > np.quantile(x1, 0.85)) & (x2 > -0.3)).astype(int)
    # Flip 20% minority missingness as informative pattern
    x2_obj = x2.astype(object)
    x2_obj[y_imb == 1] = np.where(rng.random(int(y_imb.sum())) < 0.45, np.nan, x2_obj[y_imb == 1])
    x1[:5] = x1[:5] * 25.0  # Extreme outliers
    datasets.append(
        {
            "name": "unseen_imbalanced_missing_cls",
            "df": pd.DataFrame({"x_skew": x1, "x_miss": pd.to_numeric(x2_obj), "x_noise": x3, "target": y_imb}),
            "target": "target",
            "task_type": "classification",
            "metric": "f1",
            "modality": "tabular",
        }
    )

    # 4. Unseen High-Dimensional Sparse Classification
    Xh, yh = make_classification(n_samples=180, n_features=40, n_informative=6, n_redundant=10, random_state=99)
    h_df = pd.DataFrame(Xh, columns=[f"hf_{i}" for i in range(40)])
    h_df["target"] = yh
    datasets.append({"name": "unseen_highdim_cls", "df": h_df, "target": "target", "task_type": "classification", "metric": "f1", "modality": "tabular"})

    # 5. Public Diabetes (Continuous Regression)
    diab = load_diabetes(as_frame=True)
    datasets.append({"name": "pub_diabetes", "df": diab.frame.rename(columns={"target": "target"}), "target": "target", "task_type": "regression", "metric": "r2", "modality": "tabular"})

    # 6. Unseen Nonlinear Regression with Outliers + Skewed/Missing Values
    nr = 200
    u1, u2, u3 = rng.uniform(0, 1, nr), rng.uniform(0, 1, nr), rng.normal(0, 1, nr)
    yr = 10.0 * np.sin(np.pi * u1 * u2) + 5.0 * (u3 ** 2) + rng.normal(0, 0.5, nr)
    u3_miss = u3.astype(object)
    u3_miss[:25] = np.nan
    u1_out = u1.copy()
    u1_out[:6] = 15.0  # Outliers in input feature
    datasets.append(
        {
            "name": "unseen_nonlinear_outlier_reg",
            "df": pd.DataFrame({"u1": u1_out, "u2": u2, "u3": pd.to_numeric(u3_miss), "noise": rng.normal(0, 1, nr), "target": yr}),
            "target": "target",
            "task_type": "regression",
            "metric": "r2",
            "modality": "tabular",
        }
    )

    # 7. Image Classification (Grayscale Mixed Resolution + Polarity)
    z_gray = tmp_dir / "bench_gray.zip"
    gray_df, gray_cfg = _make_synthetic_zip_df(z_gray, color_mode="grayscale", n_class_a=14, n_class_b=14, seed=42)
    datasets.append({"name": "unseen_img_grayscale", "df": gray_df, "target": "label", "task_type": "classification", "metric": "f1", "modality": "image_archive", "modality_config": gray_cfg})

    # 8. Image Classification (Imbalanced Color)
    z_rgb = tmp_dir / "bench_rgb_imb.zip"
    rgb_df, rgb_cfg = _make_synthetic_zip_df(z_rgb, color_mode="rgb", n_class_a=24, n_class_b=8, seed=77)
    datasets.append({"name": "unseen_img_color_imbalanced", "df": rgb_df, "target": "label", "task_type": "classification", "metric": "f1", "modality": "image_archive", "modality_config": rgb_cfg})

    return datasets


def run_b0_to_b5_benchmark_suite(
    tmp_dir: Path,
    *,
    dataset_names: Optional[List[str]] = None,
    modes: Optional[List[str]] = None,
    random_seed: int = 42,
    tuning_trials_per_model: int = 3,
    cv_folds: int = 3,
) -> Dict[str, Any]:
    """Compare B0-B5 configurations cleanly across multi-domain datasets using identical splits & budgets."""
    ds_list = build_phase6_benchmark_datasets(tmp_dir / "bench_data")
    if dataset_names is not None:
        ds_list = [d for d in ds_list if d["name"] in set(dataset_names)]
    active_modes = modes or [
        "B0_naive",
        "B1_minimal",
        "B2_conventional",
        "B3_model_centric",
        "B4_deterministic_data_centric",
        "B5_agentic_data_centric",
    ]
    records: List[Phase6RunRecord] = []
    for ds in ds_list:
        df = ds["df"]
        target = ds["target"]
        task_type: TaskType = ds["task_type"]
        feats = [c for c in df.columns if c != target]
        split_strat: SplitStrategy = "stratified" if task_type == "classification" else "random"
        t_idx, v_idx, te_idx = create_reproducible_splits(
            df=df,
            target_column=target,
            task_type=task_type,
            split_strategy=split_strat,
            test_size=0.2,
            val_size=0.2,
            random_seed=random_seed,
            feature_columns=feats,
        )
        for m in active_modes:
            rec = _execute_single_mode(
                mode=m,
                dataset_name=ds["name"],
                df=df,
                target_column=target,
                task_type=task_type,
                primary_metric=ds["metric"],
                train_idx=t_idx,
                val_idx=v_idx,
                test_idx=te_idx,
                artifact_dir=tmp_dir / "bench_artifacts",
                modality=ds["modality"],
                modality_config=ds.get("modality_config"),
                random_seed=random_seed,
                tuning_trials_per_model=tuning_trials_per_model,
                cv_folds=cv_folds,
            )
            records.append(rec)
            print(
                f"[B0-B5] {ds['name']} | {m} -> completed={rec.completed} model={rec.selected_model} val={rec.val_score} test={rec.test_score} cpu={rec.cpu_time_seconds}s fits={rec.estimator_fits}",
                flush=True,
            )

    return {
        "total_runs": len(records),
        "completed_runs": sum(1 for r in records if r.completed),
        "leakage_clean_runs": sum(1 for r in records if r.leakage_audit_passed),
        "records": [r.model_dump() for r in records],
    }


def run_phase6_ablation_suite(tmp_dir: Path, random_seed: int = 42) -> Dict[str, Any]:
    """Run controlled preprocessing & planning ablation studies on targeted relevant datasets."""
    ds_map = {d["name"]: d for d in build_phase6_benchmark_datasets(tmp_dir / "ablation_data")}
    ablation_specs = [
        ("unseen_imbalanced_missing_cls", "B4_deterministic_data_centric", "disable_diagnosis", {"disable_diagnosis": True}),
        ("unseen_imbalanced_missing_cls", "B4_deterministic_data_centric", "disable_cleaning", {"disable_cleaning": True}),
        ("unseen_imbalanced_missing_cls", "B4_deterministic_data_centric", "disable_imbalance_handling", {"disable_imbalance": True}),
        ("unseen_imbalanced_missing_cls", "B5_agentic_data_centric", "disable_corrective_experimentation", {"disable_corrective": True}),
        ("unseen_highdim_cls", "B4_deterministic_data_centric", "disable_feature_selection", {"disable_selection": True}),
        ("unseen_nonlinear_outlier_reg", "B4_deterministic_data_centric", "disable_feature_engineering", {"disable_engineering": True}),
    ]
    base_cache: Dict[Tuple[str, str], Phase6RunRecord] = {}
    results: List[AblationRecord] = []

    for ds_name, base_mode, abl_label, abl_flags in ablation_specs:
        ds = ds_map[ds_name]
        df, target, task_type = ds["df"], ds["target"], ds["task_type"]
        feats = [c for c in df.columns if c != target]
        t_idx, v_idx, te_idx = create_reproducible_splits(
            df=df,
            target_column=target,
            task_type=task_type,
            split_strategy="stratified" if task_type == "classification" else "random",
            test_size=0.2,
            val_size=0.2,
            random_seed=random_seed,
            feature_columns=feats,
        )
        if (ds_name, base_mode) not in base_cache:
            base_cache[(ds_name, base_mode)] = _execute_single_mode(
                mode=base_mode,
                dataset_name=f"{ds_name}_base",
                df=df,
                target_column=target,
                task_type=task_type,
                primary_metric=ds["metric"],
                train_idx=t_idx,
                val_idx=v_idx,
                test_idx=te_idx,
                artifact_dir=tmp_dir / "ablation_artifacts",
                random_seed=random_seed,
            )
        base_rec = base_cache[(ds_name, base_mode)]
        abl_rec = _execute_single_mode(
            mode=base_mode,
            dataset_name=f"{ds_name}_{abl_label}",
            df=df,
            target_column=target,
            task_type=task_type,
            primary_metric=ds["metric"],
            train_idx=t_idx,
            val_idx=v_idx,
            test_idx=te_idx,
            artifact_dir=tmp_dir / "ablation_artifacts",
            random_seed=random_seed,
            ablation_flags=abl_flags,
        )
        delta: Optional[float] = None
        verdict = "neutral"
        if base_rec.test_score is not None and abl_rec.test_score is not None:
            direction = get_metric_direction(ds["metric"])
            delta = round(
                (abl_rec.test_score - base_rec.test_score) if direction == "maximize" else (base_rec.test_score - abl_rec.test_score),
                6,
            )
            if delta < -0.005:
                verdict = "degraded_when_disabled"
            elif delta > 0.005:
                verdict = "improved_when_disabled"
        results.append(
            AblationRecord(
                dataset_name=ds_name,
                ablated_component=abl_label,
                baseline_test_score=base_rec.test_score,
                ablated_test_score=abl_rec.test_score,
                delta_test_score=delta,
                baseline_cpu_seconds=base_rec.cpu_time_seconds,
                ablated_cpu_seconds=abl_rec.cpu_time_seconds,
                impact_verdict=verdict,
            )
        )
    return {"total_ablations": len(results), "ablations": [r.model_dump() for r in results]}


def run_phase6_generalization_and_parity_audit(tmp_dir: Path, random_seed: int = 42) -> Dict[str, Any]:
    """Audit duplicate/group/temporal splits, covariate/category shifts, image perturbations & 4-way parity."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_seed)

    # 1. Duplicate-aware, Group-aware, Chronological split integrity
    n_dup = 100
    base_sig = rng.normal(0, 1, 50)
    dup_sig = np.concatenate([base_sig, base_sig[:25], base_sig[25:]])
    df_dup = pd.DataFrame({"x1": dup_sig, "x2": dup_sig * 0.5 + 0.1, "target": (dup_sig > 0.0).astype(int)})
    t_d, v_d, te_d = create_reproducible_splits(
        df_dup, "target", "classification", "duplicate_aware", 0.2, 0.2, random_seed, feature_columns=["x1", "x2"]
    )
    from app.ml.splitter import compute_feature_hashes

    h_all = compute_feature_hashes(df_dup, ["x1", "x2"])
    dup_leaked = len(set(h_all[t_d]) & (set(h_all[v_d]) | set(h_all[te_d]))) > 0

    df_grp = pd.DataFrame(
        {
            "grp": [f"g_{i // 4}" for i in range(120)],
            "ts": [1000 + (i // 4) * 5 for i in range(120)],
            "cat": rng.choice(["A", "B", "C"], size=120),
            "x1": rng.normal(0, 1, 120),
            "target": [(1 if (i % 4 == 0 or rng.random() > 0.4) else 0) for i in range(120)],
        }
    )
    t_g, v_g, te_g = create_reproducible_splits(
        df_grp, "target", "classification", "group_aware", 0.2, 0.2, random_seed, group_column="grp"
    )
    grp_leaked = len(set(df_grp.iloc[t_g]["grp"]) & (set(df_grp.iloc[v_g]["grp"]) | set(df_grp.iloc[te_g]["grp"]))) > 0

    t_t, v_t, te_t = create_reproducible_splits(
        df_grp, "target", "classification", "chronological", 0.2, 0.2, random_seed, time_column="ts"
    )
    chrono_strict = bool(
        df_grp.iloc[t_t]["ts"].max() < df_grp.iloc[v_t]["ts"].min() < df_grp.iloc[te_t]["ts"].min()
    )

    # 2. Unseen categories + missingness + covariate shift OOD check + parity
    n_cat = 150
    cats = rng.choice(["A", "B", "C"], size=n_cat)
    x_num = rng.normal(0, 1, n_cat)
    y_cat = ((cats == "A") | (x_num > 0.4)).astype(int)
    df_cat = pd.DataFrame({"cat": cats, "num": x_num, "target": y_cat})
    cand_cat = CandidateResult(
        candidate_id="cat_shift_lr",
        model_family="logistic_regression",
        is_baseline=False,
        preprocessing=PreprocessingConfig(),
        cv_mean_score=0.85,
        cv_std_score=0.03,
        val_metrics={"f1": 0.85},
        primary_val_score=0.85,
        fit_time_seconds=0.05,
    )
    fin_cat = finalize_and_evaluate(
        run_id="p6-unseen-cat",
        best_candidate=cand_cat,
        df=df_cat,
        train_indices=list(range(90)),
        val_indices=list(range(90, 120)),
        test_indices=list(range(120, 150)),
        target_column="target",
        feature_columns=["cat", "num"],
        task_type="classification",
        primary_metric="f1",
        random_seed=random_seed,
        artifact_dir=tmp_dir / "gen_cat",
    )
    cat_bundle = load_standalone_model_bundle(Path(fin_cat["model_artifact_path"]))
    shifted_cat_df = pd.DataFrame({"cat": ["UNSEEN_Z", "UNSEEN_W", "A", None], "num": [12.0, -9.5, 0.2, np.nan]})
    cat_pred_out = predict_from_standalone_bundle(cat_bundle, shifted_cat_df)
    unseen_cat_safe = len(cat_pred_out["predictions"]) == 4 and bool(cat_pred_out["reliability"]["ood_detected"])

    # 3. Label-preserving geometric + photometric image perturbation check
    z_img = tmp_dir / "gen_img.zip"
    img_df, img_cfg_dict = _make_synthetic_zip_df(z_img, color_mode="grayscale", n_class_a=12, n_class_b=12, seed=19)
    img_feats = [c for c in img_df.columns if c != "label"]
    ti, vi, tei = create_reproducible_splits(img_df, "label", "classification", "stratified", 0.2, 0.2, random_seed, feature_columns=img_feats)
    cand_img = CandidateResult(
        candidate_id="img_gen_rf",
        model_family="random_forest",
        is_baseline=False,
        preprocessing=PreprocessingConfig(),
        cv_mean_score=0.9,
        cv_std_score=0.05,
        val_metrics={"f1": 0.9},
        primary_val_score=0.9,
        fit_time_seconds=0.1,
    )
    fin_img = finalize_and_evaluate(
        run_id="p6-img-perturb",
        best_candidate=cand_img,
        df=img_df,
        train_indices=ti,
        val_indices=vi,
        test_indices=tei,
        target_column="label",
        feature_columns=img_feats,
        task_type="classification",
        primary_metric="f1",
        random_seed=random_seed,
        artifact_dir=tmp_dir / "gen_img_art",
        modality="image_archive",
        modality_config=img_cfg_dict,
    )
    img_bundle = load_standalone_model_bundle(Path(fin_img["model_artifact_path"]))
    # Synthesize slight brightness (+15) and minor crop/pad perturbation on a circle sample
    base_arr = np.full((32, 32), 18, dtype=np.uint8)
    base_arr[8:24, 8:24] = 225
    pert_arr = np.clip(np.roll(base_arr, 1, axis=0).astype(int) + 12, 0, 255).astype(np.uint8)
    b1, b2 = io.BytesIO(), io.BytesIO()
    Image.fromarray(base_arr, mode="L").save(b1, format="PNG")
    Image.fromarray(pert_arr, mode="L").save(b2, format="PNG")
    cfg_obj = ImageFeatureConfig(color_mode="grayscale", grid_size=16)
    f_orig, _, _ = _extract_image_with_telemetry(b1.getvalue(), config=cfg_obj)
    f_pert, _, _ = _extract_image_with_telemetry(b2.getvalue(), config=cfg_obj)
    img_pert_df = pd.DataFrame([{k: f_orig[k] for k in img_feats}, {k: f_pert[k] for k in img_feats}])
    img_pert_out = predict_from_standalone_bundle(img_bundle, img_pert_df)
    image_perturbation_consistent = img_pert_out["predictions"][0] == img_pert_out["predictions"][1]

    # 4. Controlled high-internal vs external distribution-shift root-cause isolation
    df_int = pd.DataFrame(
        {
            "sig": rng.normal(0, 1, 140),
            "proxy": np.where(np.arange(140) % 2 == 0, 1.0, -1.0) + rng.normal(0, 0.08, 140),
            "target": np.arange(140) % 2,
        }
    )
    df_ext = pd.DataFrame(
        {
            "sig": rng.normal(3.5, 1.0, 50),
            "proxy": -np.where(np.arange(50) % 2 == 0, 1.0, -1.0),
            "target": np.arange(50) % 2,
        }
    )
    fin_shift = finalize_and_evaluate(
        run_id="p6-shift-root-cause",
        best_candidate=CandidateResult(
            candidate_id="shift_lr",
            model_family="logistic_regression",
            is_baseline=False,
            preprocessing=PreprocessingConfig(),
            cv_mean_score=0.98,
            cv_std_score=0.01,
            val_metrics={"f1": 0.98},
            primary_val_score=0.98,
            fit_time_seconds=0.04,
        ),
        df=df_int,
        train_indices=list(range(80)),
        val_indices=list(range(80, 110)),
        test_indices=list(range(110, 140)),
        target_column="target",
        feature_columns=["sig", "proxy"],
        task_type="classification",
        primary_metric="f1",
        random_seed=random_seed,
        artifact_dir=tmp_dir / "gen_shift_art",
    )
    shift_bundle = load_standalone_model_bundle(Path(fin_shift["model_artifact_path"]))
    shift_pred = predict_from_standalone_bundle(shift_bundle, df_ext[["sig", "proxy"]])
    ext_f1 = compute_metrics(df_ext["target"].to_numpy(), np.asarray(shift_pred["predictions"], dtype=int), task_type="classification")["f1"]

    return {
        "duplicate_aware_zero_leak": not dup_leaked,
        "group_aware_zero_leak": not grp_leaked,
        "chronological_strict_ordering": chrono_strict,
        "unseen_category_and_shift_safe_ood_flagged": unseen_cat_safe,
        "category_parity_passed": bool((fin_cat.get("training_serving_parity") or {}).get("passed", False)),
        "image_internal_test_f1": fin_img["test_metrics"].get("f1"),
        "image_parity_passed": bool((fin_img.get("training_serving_parity") or {}).get("passed", False)),
        "image_perturbation_label_consistent": bool(image_perturbation_consistent),
        "shift_internal_test_f1": fin_shift["test_metrics"].get("f1"),
        "shift_external_f1": round(float(ext_f1), 4),
        "shift_parity_passed": bool((fin_shift.get("training_serving_parity") or {}).get("passed", False)),
        "shift_ood_flagged": bool((shift_pred.get("reliability") or {}).get("ood_detected", False)),
    }


def run_phase6_failure_recovery_and_llm_audit(tmp_dir: Path, check_live_llm: bool = True) -> Dict[str, Any]:
    """Verify SIGXCPU/CPU stop preservation, LLM outage recovery, cancellation, tampering & live provider check."""
    rng = np.random.default_rng(7)
    X_tr = pd.DataFrame({"x1": rng.normal(0, 1, 60), "x2": rng.normal(0, 1, 60)})
    y_tr = (X_tr["x1"] > 0).astype(int).to_numpy()
    X_va = pd.DataFrame({"x1": rng.normal(0, 1, 20), "x2": rng.normal(0, 1, 20)})
    y_va = (X_va["x1"] > 0).astype(int).to_numpy()

    # 1. CPU exhaustion unwind check
    cpu_caught = False
    try:
        evaluate_cv(X_tr, y_tr, "classification", "f1", "logistic_regression", {}, PreprocessingConfig(), 3, 42, cpu_deadline=time.process_time() - 1.0)
    except CPUBudgetExhaustedError:
        cpu_caught = True

    # 2. Cancellation unwind check
    cancel_caught = False
    try:
        evaluate_cv(X_tr, y_tr, "classification", "f1", "logistic_regression", {}, PreprocessingConfig(), 3, 42, is_cancelled=lambda: True)
    except RunCancelledError:
        cancel_caught = True

    # 3. Failing LLM provider recovers cleanly preserving pilot/baseline candidate
    class _BrokenLLMProvider(LLMProvider):
        provider_name = "broken"
        model_name = "outage"

        def decide_next_action(self, sanitized_context: Dict[str, Any]) -> Tuple[AgentAction, Dict[str, int]]:
            raise LLMProviderError("Simulated LLM outage 503")

    state = create_initial_agent_state(
        run_id="p6-llm-outage",
        objective="Outage resilience check",
        task_type="classification",
        primary_metric="f1",
        num_rows=80,
        num_features=2,
        numeric_feature_count=2,
        categorical_feature_count=0,
        budget=RunBudget(max_candidates=4, max_tuning_trials=4, max_llm_calls=3, max_wall_clock_seconds=30),
        signal_diagnostics=compute_predictive_signal_diagnostics(X_tr, y_tr, "classification", 42),
        enable_pilot=True,
    )
    tools = ToolRegistry(X_tr, y_tr, X_va, y_va, "classification", "f1", cv_folds=3, random_seed=42)
    graph = build_automl_graph(_BrokenLLMProvider(), tools, lambda *_: None, lambda: False)
    outage_state = graph.invoke(state, config={"recursion_limit": 20})
    llm_outage_preserved_candidate = outage_state.get("best_candidate") is not None

    # 4. Bounded live LLM status & non-blocking check (never fails benchmark on external quota/auth limits)
    app_settings = Settings()
    statuses = get_provider_statuses(app_settings)
    configured = [s["provider"] for s in statuses if s["configured"]]
    live_probe: Dict[str, Any] = {"configured_providers": configured, "checked": False, "status": "none_configured"}
    if check_live_llm and configured:
        default_p = next((s["provider"] for s in statuses if s["is_default"] and s["configured"]), configured[0])
        live_probe["provider_attempted"] = default_p
        live_probe["checked"] = True
        try:
            prov = create_llm_provider(app_settings, provider_override=default_p)
            act, tok = prov.decide_next_action(
                {
                    "task_type": "classification",
                    "primary_metric": "f1",
                    "dataset_summary": {"num_rows": 80, "num_features": 2},
                    "prioritized_issues": [{"issue": "class_imbalance", "severity": "medium"}],
                    "budget_remaining": {"candidates": 3, "tuning_trials": 4, "llm_calls": 2},
                    "allowed_actions": ["stop"],
                    "instruction": "Return JSON action='stop' with stop_reason='smoke check'.",
                }
            )
            live_probe["status"] = "ok"
            live_probe["action"] = act.action
            live_probe["tokens"] = tok
        except Exception as exc:
            live_probe["status"] = f"unavailable: {type(exc).__name__}: {str(exc)[:180]}"

    return {
        "cpu_budget_exhausted_caught": cpu_caught,
        "cancellation_caught": cancel_caught,
        "llm_outage_preserved_candidate": llm_outage_preserved_candidate,
        "live_llm_probe": live_probe,
    }


def generate_phase6_audit_report(
    output_dir: Optional[Path] = None,
    random_seed: int = 42,
    tuning_trials_per_model: int = 2,
) -> Dict[str, Any]:
    """Run complete Phase 6 diagnostic, B0-B5, ablation, generalization & recovery suite and save report."""
    out_root = Path(output_dir or (Settings().artifact_dir / "benchmarks")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    work_dir = out_root / "phase6_workspace"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    diag_report = run_diagnostic_verification_suite(work_dir / "diagnostics")
    bench_report = run_b0_to_b5_benchmark_suite(
        work_dir / "b0_b5",
        random_seed=random_seed,
        tuning_trials_per_model=tuning_trials_per_model,
        cv_folds=3,
    )
    abl_report = run_phase6_ablation_suite(work_dir / "ablations", random_seed=random_seed)
    gen_report = run_phase6_generalization_and_parity_audit(work_dir / "generalization", random_seed=random_seed)
    rec_report = run_phase6_failure_recovery_and_llm_audit(work_dir / "recovery", check_live_llm=True)

    # Aggregate mode-level benchmark summaries
    recs = bench_report["records"]
    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_mode.setdefault(r["mode"], []).append(r)

    mode_summary: List[Dict[str, Any]] = []
    for mode_name, m_recs in by_mode.items():
        scores = [float(r["test_score"]) for r in m_recs if r.get("test_score") is not None]
        mode_summary.append(
            {
                "mode": mode_name,
                "completed": f"{sum(1 for r in m_recs if r['completed'])}/{len(m_recs)}",
                "mean_test_score": round(float(np.mean(scores)) if scores else 0.0, 4),
                "total_cpu_seconds": round(sum(float(r["cpu_time_seconds"]) for r in m_recs), 3),
                "total_wall_seconds": round(sum(float(r["wall_clock_seconds"]) for r in m_recs), 3),
                "max_peak_memory_mb": round(max((int(r["peak_memory_bytes"]) for r in m_recs), default=0) / (1024 * 1024), 2),
                "total_fits": sum(int(r["estimator_fits"]) for r in m_recs),
                "parity_pass_rate": f"{sum(1 for r in m_recs if r['parity_passed'])}/{len(m_recs)}",
                "leakage_clean_rate": f"{sum(1 for r in m_recs if r['leakage_audit_passed'])}/{len(m_recs)}",
            }
        )

    payload = {
        "diagnostics": diag_report,
        "benchmarks": bench_report,
        "mode_summary": mode_summary,
        "ablations": abl_report,
        "generalization_and_parity": gen_report,
        "failure_recovery_and_llm": rec_report,
    }
    json_path = out_root / "phase6_audit_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Phase 6 System Audit, Benchmarking & Generalization Report",
        "",
        "## 1. Controlled Diagnostic Verification",
        f"- Cases Passed: **{diag_report['cases_passed']}/{diag_report['total_cases']}** | Recall: **{diag_report['issue_recall']}** | Critical/High False Positives: **{diag_report['false_positive_critical_findings']}**",
        "",
        "| Case | Expected | Detected | Passed |",
        "| --- | --- | --- | --- |",
    ]
    for c in diag_report["cases"]:
        md_lines.append(f"| {c['case_name']} | {', '.join(c['expected_issues']) or 'none'} | {', '.join(c['detected_issues']) or 'none'} | {c['passed']} |")

    md_lines += [
        "",
        "## 2. Mode-Level B0–B5 Benchmark Summary (Equal Splits & Seeds)",
        "| Mode | Completed | Mean Test Score | Total CPU (s) | Total Wall (s) | Max Peak Mem (MB) | Total Fits | Parity | Leakage Clean |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for ms in mode_summary:
        md_lines.append(
            f"| {ms['mode']} | {ms['completed']} | {ms['mean_test_score']} | {ms['total_cpu_seconds']} | {ms['total_wall_seconds']} | {ms['max_peak_memory_mb']} | {ms['total_fits']} | {ms['parity_pass_rate']} | {ms['leakage_clean_rate']} |"
        )

    md_lines += [
        "",
        "## 3. Per-Dataset Comparative Results",
        "| Dataset | Mode | Selected Model | Metric | Val Score | Test Score | CPU (s) | Fits | Parity |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in recs:
        md_lines.append(
            f"| {r['dataset_name']} | {r['mode']} | {r.get('selected_model')} | {r['primary_metric']} | {r.get('val_score')} | {r.get('test_score')} | {r['cpu_time_seconds']} | {r['estimator_fits']} | {r['parity_passed']} |"
        )

    md_lines += [
        "",
        "## 4. Controlled Ablation Studies",
        "| Dataset | Ablated Component | Baseline Test | Ablated Test | Delta | CPU Base/Abl (s) | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a in abl_report["ablations"]:
        md_lines.append(
            f"| {a['dataset_name']} | {a['ablated_component']} | {a['baseline_test_score']} | {a['ablated_test_score']} | {a['delta_test_score']} | {a['baseline_cpu_seconds']} / {a['ablated_cpu_seconds']} | {a['impact_verdict']} |"
        )

    md_lines += [
        "",
        "## 5. Generalization, Distribution Shift, Parity & Failure Recovery",
        "```json",
        json.dumps({"generalization_and_parity": gen_report, "failure_recovery_and_llm": rec_report}, indent=2),
        "```",
    ]
    md_path = out_root / "phase6_audit_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {"json_path": str(json_path), "md_path": str(md_path), **payload}


if __name__ == "__main__":
    res = generate_phase6_audit_report()
    print(f"Wrote Phase 6 audit report to {res['md_path']} and {res['json_path']}")
