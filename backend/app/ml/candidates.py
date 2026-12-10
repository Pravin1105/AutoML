from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from app.core.resources import ESTIMATOR_N_JOBS
from app.ml.preprocessing import split_feature_roles
from app.schemas.dataset import TaskType
from app.schemas.ml import ModelFamily, PreprocessingConfig

CLASSIFICATION_CANDIDATES: List[ModelFamily] = [
    "dummy_baseline",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]

REGRESSION_CANDIDATES: List[ModelFamily] = [
    "dummy_baseline",
    "linear_regression",
    "ridge",
    "lasso",
    "decision_tree",
    "random_forest",
    "xgboost",
]


def select_promising_model_families(
    task_type: TaskType,
    n_rows: int,
    n_features: int,
    prior_candidates: Optional[List[Dict[str, Any]]] = None,
    has_high_dim: bool = False,
    imbalance_ratio: float = 1.0,
    max_families: int = 4,
) -> List[ModelFamily]:
    """Select a focused subset of 2-4 strong candidate model families from data profile and prior probes."""
    ranked: List[ModelFamily] = []
    if task_type == "classification":
        linear_fam: ModelFamily = "logistic_regression"
        if prior_candidates:
            linear_scores = [
                float(c.get("primary_val_score", 0.0))
                for c in prior_candidates
                if c.get("model_family") == linear_fam and not c.get("is_baseline")
            ]
            tree_scores = [
                float(c.get("primary_val_score", 0.0))
                for c in prior_candidates
                if c.get("model_family") in ("decision_tree", "random_forest", "xgboost")
            ]
            best_lin = max(linear_scores) if linear_scores else None
            best_tree = max(tree_scores) if tree_scores else None
            if best_tree is not None and (best_lin is None or best_tree >= best_lin - 0.01):
                ranked.extend(["xgboost", "random_forest", "logistic_regression"])
            else:
                ranked.extend(["logistic_regression", "random_forest", "xgboost"])
        else:
            if has_high_dim or n_features > max(40, n_rows // 3):
                ranked.extend(["logistic_regression", "random_forest", "xgboost"])
            elif imbalance_ratio >= 3.0:
                ranked.extend(["random_forest", "xgboost", "logistic_regression"])
            else:
                ranked.extend(["logistic_regression", "random_forest", "xgboost"])

        if n_rows <= 5000 and n_rows * max(n_features, 1) <= 1_000_000:
            ranked.append("svm")
        elif n_rows <= 2500:
            ranked.append("knn")
    else:
        if has_high_dim or n_features > max(30, n_rows // 4):
            ranked.extend(["ridge", "lasso", "random_forest", "xgboost"])
        elif n_rows < 250:
            ranked.extend(["ridge", "lasso", "decision_tree", "random_forest"])
        else:
            ranked.extend(["ridge", "random_forest", "xgboost", "lasso"])
        if prior_candidates:
            scored: Dict[ModelFamily, float] = {}
            for c in prior_candidates:
                fam = c.get("model_family")
                if fam and fam != "dummy_baseline":
                    scored[fam] = float(c.get("primary_val_score", 0.0))
            if "linear_regression" in scored:
                ranked.append("linear_regression")

    dedup: List[ModelFamily] = []
    for fam in ranked:
        if fam not in dedup:
            dedup.append(fam)
    return dedup[: max(2, max_families)]


def get_candidate_families(
    task_type: TaskType,
    include_baseline: bool = True,
    include_instance_based: bool = False,
) -> List[ModelFamily]:
    """Return allowlisted candidate model families for the given task."""
    candidates = list(CLASSIFICATION_CANDIDATES if task_type == "classification" else REGRESSION_CANDIDATES)
    if include_instance_based:
        candidates.extend(["svm", "knn"])
    if include_baseline:
        return candidates
    return [c for c in candidates if c != "dummy_baseline"]


def create_estimator(
    model_family: ModelFamily,
    task_type: TaskType,
    params: Dict[str, Any],
    random_seed: int,
    class_weight: str = "none",
) -> BaseEstimator:
    """Instantiate an allowlisted scikit-learn or XGBoost estimator."""
    resolved_cw = "balanced" if class_weight == "balanced" else None
    if model_family == "dummy_baseline":
        if task_type == "classification":
            return DummyClassifier(strategy="most_frequent")
        return DummyRegressor(strategy="median")

    if task_type == "classification":
        if model_family == "logistic_regression":
            return LogisticRegression(
                C=float(params.get("C", 1.0)),
                class_weight=resolved_cw,
                max_iter=1000,
                random_state=random_seed,
            )
        if model_family == "decision_tree":
            return DecisionTreeClassifier(
                max_depth=int(params.get("max_depth", 4)),
                min_samples_split=int(params.get("min_samples_split", 4)),
                class_weight=resolved_cw,
                random_state=random_seed,
            )
        if model_family == "random_forest":
            return RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=params.get("max_depth", None),
                min_samples_split=int(params.get("min_samples_split", 2)),
                class_weight=resolved_cw,
                random_state=random_seed,
                n_jobs=ESTIMATOR_N_JOBS,
            )
        if model_family == "xgboost":
            return XGBClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=int(params.get("max_depth", 4)),
                learning_rate=float(params.get("learning_rate", 0.1)),
                subsample=float(params.get("subsample", 0.8)),
                colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                random_state=random_seed,
                n_jobs=ESTIMATOR_N_JOBS,
                nthread=ESTIMATOR_N_JOBS,
                eval_metric="logloss",
            )
        if model_family == "svm":
            return SVC(
                C=float(params.get("C", 1.0)),
                kernel=str(params.get("kernel", "rbf")),
                gamma=str(params.get("gamma", "scale")),
                class_weight=resolved_cw,
                probability=True,
                max_iter=5000,
                cache_size=200,
                random_state=random_seed,
            )
        if model_family == "knn":
            return KNeighborsClassifier(
                n_neighbors=int(params.get("n_neighbors", 5)),
                weights=str(params.get("weights", "distance")),
                p=int(params.get("p", 2)),
                n_jobs=ESTIMATOR_N_JOBS,
            )
        raise ValueError(f"Unsupported classification model family: '{model_family}'")

    # Regression
    if model_family == "linear_regression":
        return LinearRegression(n_jobs=ESTIMATOR_N_JOBS)
    if model_family == "ridge":
        return Ridge(
            alpha=float(params.get("alpha", 1.0)),
            random_state=random_seed,
        )
    if model_family == "lasso":
        return Lasso(
            alpha=float(params.get("alpha", 0.1)),
            max_iter=int(params.get("max_iter", 5000)),
            random_state=random_seed,
        )
    if model_family == "decision_tree":
        return DecisionTreeRegressor(
            max_depth=int(params.get("max_depth", 4)),
            min_samples_split=int(params.get("min_samples_split", 4)),
            random_state=random_seed,
        )
    if model_family == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=params.get("max_depth", None),
            min_samples_split=int(params.get("min_samples_split", 2)),
            random_state=random_seed,
            n_jobs=ESTIMATOR_N_JOBS,
        )
    if model_family == "xgboost":
        return XGBRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=int(params.get("max_depth", 4)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            random_state=random_seed,
            n_jobs=ESTIMATOR_N_JOBS,
            nthread=ESTIMATOR_N_JOBS,
        )
    if model_family == "svm":
        return SVR(
            C=float(params.get("C", 1.0)),
            kernel=str(params.get("kernel", "rbf")),
            gamma=str(params.get("gamma", "scale")),
            epsilon=float(params.get("epsilon", 0.1)),
            max_iter=5000,
            cache_size=200,
        )
    if model_family == "knn":
        return KNeighborsRegressor(
            n_neighbors=int(params.get("n_neighbors", 5)),
            weights=str(params.get("weights", "distance")),
            p=int(params.get("p", 2)),
            n_jobs=ESTIMATOR_N_JOBS,
        )
    raise ValueError(f"Unsupported regression model family: '{model_family}'")


def suggest_hyperparameters(
    trial: optuna.Trial,
    model_family: ModelFamily,
    task_type: TaskType,
) -> Dict[str, Any]:
    """Sample hyperparameters for a candidate family within bounded search spaces."""
    if model_family == "dummy_baseline":
        return {}

    if model_family == "logistic_regression" and task_type == "classification":
        return {
            "C": trial.suggest_float("C", 1e-2, 100.0, log=True),
        }

    if model_family == "linear_regression" and task_type == "regression":
        return {}

    if model_family in ("ridge", "lasso") and task_type == "regression":
        low = 1e-4 if model_family == "lasso" else 1e-2
        high = 10.0 if model_family == "lasso" else 100.0
        return {
            "alpha": trial.suggest_float("alpha", low, high, log=True),
        }

    if model_family == "decision_tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        }

    if model_family == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 30, 200, step=10),
            "max_depth": trial.suggest_categorical("max_depth", [6, 12, 20, None]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        }

    if model_family == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 30, 200, step=10),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }

    if model_family == "svm":
        params: Dict[str, Any] = {
            "C": trial.suggest_float("C", 0.1, 50.0, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }
        if task_type == "regression":
            params["epsilon"] = trial.suggest_float("epsilon", 0.01, 1.0, log=True)
        return params

    if model_family == "knn":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 25),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_categorical("p", [1, 2]),
        }

    raise ValueError(f"No search space defined for '{model_family}' ({task_type})")


def suggest_joint_preprocessing(
    trial: optuna.Trial,
    X_sample: pd.DataFrame,
    y_sample: np.ndarray,
    model_family: ModelFamily,
    task_type: TaskType,
    base_config: Optional[PreprocessingConfig] = None,
) -> PreprocessingConfig:
    """Sample a resource-aware, data-driven PreprocessingConfig jointly without redundant heavy stacking."""
    base = base_config or PreprocessingConfig()
    num_cols, cat_cols, text_cols = split_feature_roles(X_sample)
    n_rows, n_cols = X_sample.shape
    is_tree_family = model_family in ("decision_tree", "random_forest", "xgboost")

    scaler_choices = ["standard", "robust", "minmax"]
    if is_tree_family:
        scaler_choices.append("none")
    scaler = trial.suggest_categorical("prep_scaler", scaler_choices)

    # Choose at most ONE dimensionality reduction mechanism (none/variance, kbest, or PCA)
    pca_components: Optional[int] = base.pca_components
    effective_for_pca = n_cols
    can_use_pca = effective_for_pca >= 24 and min(n_rows - 1, effective_for_pca) >= 8
    use_pca = trial.suggest_categorical("prep_use_pca", [False, True]) if can_use_pca else False

    if use_pca:
        upper_pca = min(64, max(8, effective_for_pca // 2), max(8, n_rows // 3))
        pca_components = trial.suggest_int("prep_pca_components", 4, max(4, upper_pca))
        feature_selection = trial.suggest_categorical("prep_feat_sel_pca", ["none", "variance"])
        select_k: Optional[int] = None
    else:
        pca_components = None
        if (model_family == "svm" and n_rows * n_cols > 2_500_000) or (
            model_family == "knn" and n_rows * n_cols > 4_000_000
        ):
            max_safe = max(2, min(64, (2_400_000 if model_family == "svm" else 3_800_000) // max(n_rows, 1)))
            pca_components = min(base.pca_components or max_safe, max_safe)

        sel_choices = ["none", "variance"]
        if n_cols >= 6 or bool(text_cols) or len(cat_cols) > 0:
            # Prefer vectorized ANOVA-F over O(d*n log n) mutual info on wide tables
            sel_choices.append("kbest_f" if (n_cols > 150 and n_rows >= 300) else "kbest_mi")
        feature_selection = trial.suggest_categorical("prep_feat_selection", sel_choices)
        select_k = None
        if feature_selection in ("kbest_mi", "kbest_f"):
            max_k = min(128, max(2, n_cols + len(text_cols) * 40))
            low_k = min(4, max_k)
            select_k = trial.suggest_int("prep_select_k", low_k, max_k)

    numeric_transform = "none"
    outlier_clip = "none"
    add_missing_indicators = base.add_missing_indicators
    if num_cols:
        # Skip monotonic transforms for axis-aligned tree families unless PCA uses linear combinations
        if is_tree_family and pca_components is None:
            numeric_transform = "none"
            outlier_clip = trial.suggest_categorical("prep_outlier_clip", ["none", "iqr"])
        else:
            if len(num_cols) > 150 and n_rows * len(num_cols) > 50_000:
                t_choices = ["none", "log1p_abs"]
            else:
                t_choices = ["none", "yeo_johnson", "log1p_abs"]
            numeric_transform = trial.suggest_categorical("prep_num_transform", t_choices)
            outlier_clip = trial.suggest_categorical("prep_outlier_clip", ["none", "iqr"])
        if bool(X_sample[num_cols].isna().any().any()):
            add_missing_indicators = trial.suggest_categorical("prep_missing_ind", [False, True])

    text_encode = base.text_encode
    if text_cols:
        text_encode = trial.suggest_categorical("prep_text_encode", ["tfidf", "tfidf_svd"])

    class_weight = base.class_weight
    if task_type == "classification" and model_family in (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "svm",
    ):
        _, counts = np.unique(y_sample, return_counts=True)
        expected_uniform = 1.0 / max(int(counts.size), 1)
        imbalance_ratio = float(counts.max() / max(int(counts.min()), 1)) if counts.size else 1.0
        min_ratio = float(counts.min() / max(len(y_sample), 1)) if counts.size else 1.0
        if imbalance_ratio >= 3.0 or min_ratio < 0.5 * expected_uniform:
            class_weight = trial.suggest_categorical("prep_class_weight", ["none", "balanced"])

    return PreprocessingConfig(
        numeric_impute=base.numeric_impute,
        add_missing_indicators=add_missing_indicators,
        drop_constant_nzv=base.drop_constant_nzv,
        collinearity_threshold=base.collinearity_threshold,
        scale_numeric=(scaler != "none"),
        scaler=scaler,  # type: ignore[arg-type]
        numeric_transform=numeric_transform,  # type: ignore[arg-type]
        outlier_clip=outlier_clip,  # type: ignore[arg-type]
        feature_interactions=base.feature_interactions,
        feature_selection=feature_selection,  # type: ignore[arg-type]
        select_k=select_k,
        pca_components=pca_components,
        categorical_encode=base.categorical_encode,
        rare_category_min_freq=base.rare_category_min_freq,
        max_onehot_categories=base.max_onehot_categories,
        text_encode=text_encode,  # type: ignore[arg-type]
        text_max_features=base.text_max_features,
        text_svd_components=base.text_svd_components,
        class_weight=class_weight,  # type: ignore[arg-type]
        augmentation=base.augmentation,
    )
