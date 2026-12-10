from app.core.resources import configure_single_thread_runtime_env

configure_single_thread_runtime_env()

import signal
import time

from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.db.session import SessionLocal, init_db
from app.worker.runner import (
    acquire_single_worker_lock,
    claim_next_queued_run,
    recover_interrupted_runs,
    run_isolated_job,
)

logger = get_logger(__name__)
_SHUTDOWN = False


def _handle_signal(signum, _frame) -> None:
    global _SHUTDOWN
    logger.info("Worker received shutdown signal", extra={"extra_fields": {"signal": signum}})
    _SHUTDOWN = True


def main() -> None:
    """Enforce single-worker lock, recover crashed runs, and execute queued runs in child processes."""
    configure_logging(settings.log_level)
    init_db()
    lock_file = acquire_single_worker_lock(settings.artifact_dir)

    try:
        recovered = recover_interrupted_runs(SessionLocal)
        if recovered:
            logger.warning(
                "Recovered interrupted runs from previous worker session",
                extra={"extra_fields": {"recovered_count": recovered}},
            )

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        logger.info("AutoML background worker started (single-worker mode)")
        while not _SHUTDOWN:
            queued_run_id = claim_next_queued_run(SessionLocal)
            if queued_run_id is not None:
                run_isolated_job(
                    run_id=queued_run_id,
                    session_factory=SessionLocal,
                    app_settings=settings,
                )
            else:
                time.sleep(settings.worker_poll_interval_seconds)
    finally:
        lock_file.close()
        logger.info("AutoML background worker stopped")


if __name__ == "__main__":
    main()
