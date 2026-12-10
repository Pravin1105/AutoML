import sys
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine, make_friedman1

from app.agent.provider import GeminiProvider, LLMProvider
from app.benchmark.runner import (
    AggregateBenchmarkSummary,
    BenchmarkComparison,
    BenchmarkModeResult,
    run_benchmark_comparison,
    save_benchmark_report,
    summarize_benchmark_suite,
)
from app.core.config import settings
from app.core.logging import sanitize_text
from app.schemas.dataset import PrimaryMetric, TaskType


def _make_friedman_df() -> pd.DataFrame:
    X, y = make_friedman1(n_samples=300, n_features=10, noise=1.0, random_state=42)
    df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(10)])
    df["target"] = y
    return df


BENCHMARK_DATASETS: List[Tuple[str, Callable[[], pd.DataFrame], str, TaskType, PrimaryMetric]] = [
    ("breast_cancer", lambda: load_breast_cancer(as_frame=True).frame.copy(), "target", "classification", "f1"),
    ("wine", lambda: load_wine(as_frame=True).frame.copy(), "target", "classification", "f1"),
    ("diabetes", lambda: load_diabetes(as_frame=True).frame.copy(), "target", "regression", "rmse"),
    ("friedman1", _make_friedman_df, "target", "regression", "rmse"),
]


def run_multi_seed_benchmark(
    provider_factory: Callable[[], LLMProvider],
    artifact_dir: Path,
    seeds: Optional[List[int]] = None,
    tuning_trials_per_model: int = 3,
    cv_folds: int = 3,
    max_wall_clock_seconds: int = 180,
) -> AggregateBenchmarkSummary:
    """Run controlled deterministic vs agentic benchmarks across multiple datasets and seeds."""
    seed_list = seeds or [42, 123, 456]
    comparisons: List[BenchmarkComparison] = []

    for name, loader, target, task_type, metric in BENCHMARK_DATASETS:
        try:
            df = loader()
        except Exception as exc:
            load_err = sanitize_text(str(exc), max_length=250)
            for seed in seed_list:
                comparisons.append(
                    BenchmarkComparison(
                        dataset_name=name,
                        task_type=task_type,
                        primary_metric=metric,
                        random_seed=seed,
                        num_rows=0,
                        num_features=0,
                        deterministic=BenchmarkModeResult(
                            mode="deterministic",
                            completed=False,
                            status="failed",
                            runtime_seconds=0.0,
                            error_message=load_err,
                        ),
                        agentic=BenchmarkModeResult(
                            mode="agentic (uninitialized)",
                            completed=False,
                            status="failed",
                            runtime_seconds=0.0,
                            error_message=load_err,
                        ),
                        winner="inconclusive",
                    )
                )
            continue

        num_features = max(len(df.columns) - (1 if target in df.columns else 0), 0)
        for seed in seed_list:
            provider: Optional[LLMProvider] = None
            provider_err: Optional[str] = None
            try:
                provider = provider_factory()
            except Exception as exc:
                provider_err = sanitize_text(str(exc), max_length=250)

            try:
                comp = run_benchmark_comparison(
                    dataset_name=name,
                    df=df,
                    target_column=target,
                    task_type=task_type,
                    primary_metric=metric,
                    agent_provider=provider,
                    artifact_dir=artifact_dir / f"{name}_seed{seed}",
                    tuning_trials_per_model=tuning_trials_per_model,
                    cv_folds=cv_folds,
                    random_seed=seed,
                    max_wall_clock_seconds=max_wall_clock_seconds,
                    agent_init_error=provider_err,
                )
            except Exception as exc:
                err_msg = sanitize_text(str(exc), max_length=250)
                ag_label = f"agentic ({provider.provider_name})" if provider is not None else "agentic (uninitialized)"
                comp = BenchmarkComparison(
                    dataset_name=name,
                    task_type=task_type,
                    primary_metric=metric,
                    random_seed=seed,
                    num_rows=len(df),
                    num_features=num_features,
                    deterministic=BenchmarkModeResult(
                        mode="deterministic",
                        completed=False,
                        status="failed",
                        runtime_seconds=0.0,
                        error_message=err_msg,
                    ),
                    agentic=BenchmarkModeResult(
                        mode=ag_label,
                        completed=False,
                        status="failed",
                        runtime_seconds=0.0,
                        error_message=provider_err or err_msg,
                    ),
                    winner="inconclusive",
                )
            comparisons.append(comp)

    return summarize_benchmark_suite(comparisons)


def main() -> int:
    if not settings.gemini_api_key:
        print("GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env to run the live Gemini benchmark.")
        return 1

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        summary = run_multi_seed_benchmark(
            provider_factory=lambda: GeminiProvider(
                api_key=settings.gemini_api_key,
                model_name=settings.gemini_model,
            ),
            artifact_dir=tmp_dir,
            seeds=[42, 123, 456],
            tuning_trials_per_model=3,
            cv_folds=3,
        )
        out = save_benchmark_report(summary, Path("./data/benchmarks"))
        print(summary.model_dump_json(indent=2))
        print(f"Saved live benchmark report to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
