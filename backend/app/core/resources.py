import os
from contextlib import nullcontext
from typing import Dict

# Central single-process parallelism limits to avoid BLAS/OpenMP/Accelerate thread oversubscription.
ESTIMATOR_N_JOBS = 1
CV_N_JOBS = 1
OPTUNA_N_JOBS = 1

_THREAD_ENV_VARS: Dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def get_single_thread_env_overrides() -> Dict[str, str]:
    """Return environment variable mapping that restricts numerical libraries to single-thread execution."""
    return dict(_THREAD_ENV_VARS)


def configure_single_thread_runtime_env() -> None:
    """Apply single-thread numerical library settings in the current process environment."""
    for key, val in _THREAD_ENV_VARS.items():
        os.environ[key] = val


def limit_numerical_threads(max_threads: int = 1):
    """Context manager limiting already-loaded BLAS/OpenMP threadpools cleanly when threadpoolctl is available."""
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=max_threads)
    except Exception:
        return nullcontext()
